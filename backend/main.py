"""FastAPI inference service for the Roman Urdu hate-speech model."""
from __future__ import annotations

import csv
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1])).resolve()
TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "2.1"))
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.697"))
MAX_LENGTH = 128
DEVICE = "cpu"
MODEL = TOKENIZER = CHAR_PIPELINE = None
LEXICON: dict[str, dict[str, Any]] = {}
MODEL_ERROR: str | None = None
DEFAULT_PARAMS = True
FUZZY_CONFIG: dict[str, Any] = {}
BASELINE_METRICS: dict[str, Any] = {}

app = FastAPI(title="HateGuard RU API", version="1.0.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


class PredictBody(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class BatchBody(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=500)


class ThresholdBody(BaseModel):
    threshold: float = Field(ge=0, le=1)


def load_artifacts() -> None:
    """Load local model and optional review artifacts. Missing files stay unavailable."""
    global MODEL, TOKENIZER, DEVICE, CHAR_PIPELINE, LEXICON, MODEL_ERROR, DEFAULT_PARAMS, FUZZY_CONFIG, BASELINE_METRICS
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        required = [MODEL_DIR / "config.json", MODEL_DIR / "model.safetensors", MODEL_DIR / "tokenizer.json"]
        missing = [p.name for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files in {MODEL_DIR}: {', '.join(missing)}")
        TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        MODEL = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True).to(DEVICE).eval()
        MODEL_ERROR = None
    except Exception as exc:  # The API remains available so the UI can report model status.
        MODEL = TOKENIZER = None
        MODEL_ERROR = f"{type(exc).__name__}: {exc}"
    char_path = MODEL_DIR / "char_tfidf.joblib"
    if char_path.is_file():
        try:
            import joblib
            artifact = joblib.load(char_path)
            if isinstance(artifact, dict):
                vectorizer, classifier = artifact.get("vectorizer"), artifact.get("classifier")
                if vectorizer is None or classifier is None:
                    raise ValueError("Expected vectorizer and classifier keys")
                CHAR_PIPELINE = (vectorizer, classifier)
            elif isinstance(artifact, (tuple, list)) and len(artifact) == 2:
                CHAR_PIPELINE = tuple(artifact)
            else:
                CHAR_PIPELINE = artifact
        except Exception:
            CHAR_PIPELINE = None
    lex_path = MODEL_DIR / "lexicon.json"
    if lex_path.is_file():
        try:
            raw = json.loads(lex_path.read_text(encoding="utf-8"))
            entries = raw.get("lexicon", raw) if isinstance(raw, dict) else raw
            if isinstance(entries, list):
                for item in entries:
                    if isinstance(item, str):
                        LEXICON[item.lower()] = {"hateful_count": None, "normal_count": None, "log_odds": None}
                    elif isinstance(item, dict) and item.get("word"):
                        LEXICON[str(item["word"]).lower()] = {"hateful_count": item.get("hateful_count", item.get("in_hateful")), "normal_count": item.get("normal_count", item.get("in_normal")), "log_odds": item.get("log_odds")}
            elif isinstance(entries, dict):
                for word, data in entries.items():
                    LEXICON[str(word).lower()] = data if isinstance(data, dict) else {"hateful_count": None, "normal_count": None, "log_odds": None}
        except Exception:
            LEXICON = {}
    fuzzy_path = MODEL_DIR / "fuzzy_config.json"
    if fuzzy_path.is_file():
        try:
            FUZZY_CONFIG = json.loads(fuzzy_path.read_text(encoding="utf-8"))
            DEFAULT_PARAMS = False
            if TEMPERATURE == 2.1:
                globals()["TEMPERATURE"] = float(FUZZY_CONFIG.get("temperature", TEMPERATURE))
            if REVIEW_THRESHOLD == 0.697:
                globals()["REVIEW_THRESHOLD"] = float(FUZZY_CONFIG.get("review_threshold", REVIEW_THRESHOLD))
            # The explicit lexicon.json artifact is required for lexicon availability.
        except Exception:
            FUZZY_CONFIG, DEFAULT_PARAMS = {}, True
    metrics_path = MODEL_DIR / "baseline_metrics.json"
    if metrics_path.is_file():
        try:
            BASELINE_METRICS = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            BASELINE_METRICS = {}


load_artifacts()


def normalize(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|@\w+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\u0600-\u06ff\s]", " ", text)
    return text.split()


def _tri(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    return max(0.0, (x - a) / (b - a) if x < b and b > a else (c - x) / (c - b) if c > b else 0.0)


def _trap(x: float, a: float, b: float, c: float, d: float) -> float:
    if b <= x <= c:
        return 1.0
    if x <= a or x >= d:
        return 0.0
    if x < b:
        return max(0.0, (x - a) / max(b - a, 1e-12))
    return max(0.0, (d - x) / max(d - c, 1e-12))


def _confidence_memberships(confidence: float) -> dict[str, float]:
    sets = FUZZY_CONFIG.get("confidence_sets", {})
    u = sets.get("uncertain", [0.5, 0.5, 0.80, 0.87])
    b = sets.get("borderline", [0.78, 0.86, 0.94])
    c = sets.get("confident", [0.88, 0.94, 1.0, 1.0])
    return {"uncertain": _trap(confidence, *u), "borderline": _tri(confidence, *b), "confident": _trap(confidence, *c)}


def review_details(confidence: float, disagreement: float | None, hits: int | None, predicted_normal: bool) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """Mamdani-style rules; with missing signals, use only confidence rules."""
    cm = _confidence_memberships(confidence)
    # If configuration supplies disagreement breakpoints, retain the notebook's quantile-based sets.
    q = FUZZY_CONFIG.get("disagreement_quantile_breakpoints", [0.08, 0.16, 0.35])
    q = sorted(max(1e-6, min(.999, float(v))) for v in q)
    dm = {"agree": 0.0, "partly": 0.0, "disagree": 0.0}
    if disagreement is not None:
        dm = {"agree": _trap(disagreement, 0, 0, q[0], q[1]), "partly": _tri(disagreement, q[0], q[1], q[2]), "disagree": _trap(disagreement, q[1], q[2], 1, 1)}
    lm = {"none": 0.0, "some": 0.0, "many": 0.0}
    if hits is not None:
        lm = {"none": _trap(hits, 0, 0, 0, 1), "some": _tri(hits, 0, 1, 2), "many": _trap(hits, 1, 2, 5, 5)}
    inputs_available = disagreement is not None and hits is not None
    rules: list[tuple[str, float, str]] = [
        ("R1", cm["confident"], "low"), ("R2", cm["borderline"], "medium"), ("R3", cm["uncertain"], "high")]
    if inputs_available:
        rules += [("R4", min(cm["confident"], dm["disagree"]), "medium"), ("R5", min(cm["borderline"], dm["disagree"]), "high")]
        if predicted_normal:
            rules += [("R6", lm["many"], "high"), ("R7", min(lm["some"], cm["borderline"]), "high"), ("R8", min(lm["some"], cm["confident"]), "medium")]
    out = np.linspace(0, 1, 201)
    out_sets = {"low": np.array([_trap(float(x), 0, 0, .2, .4) for x in out]), "medium": np.array([_tri(float(x), .3, .5, .7) for x in out]), "high": np.array([_trap(float(x), .6, .8, 1, 1) for x in out])}
    agg = np.zeros_like(out)
    fired = []
    for rule_id, strength, consequent in rules:
        if strength > .01:
            fired.append({"id": rule_id, "strength": round(float(strength), 4), "consequent": consequent})
        agg = np.maximum(agg, np.minimum(strength, out_sets[consequent]))
    area = agg.sum()
    score = float((agg * out).sum() / area) if area > 1e-12 else 0.5
    memberships = {"confidence": {k: round(float(v), 4) for k, v in cm.items()}, "disagreement": {k: round(float(v), 4) for k, v in dm.items()}, "lexicon": {k: round(float(v), 4) for k, v in lm.items()}, "parameters": "default parameters" if DEFAULT_PARAMS else "fuzzy_config.json"}
    return score, memberships, fired


def _predict_chunk(texts: list[str]) -> list[dict[str, Any]]:
    if MODEL is None or TOKENIZER is None:
        raise HTTPException(status_code=503, detail=f"Model is not loaded. {MODEL_ERROR or 'Check MODEL_DIR and backend dependencies.'}")
    import torch
    encoded = TOKENIZER(texts, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
    lengths = [len(TOKENIZER(t, truncation=False, add_special_tokens=True)["input_ids"]) for t in texts]
    truncated = [n > MAX_LENGTH for n in lengths]
    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
    with torch.inference_mode():
        logits = MODEL(**encoded).logits.float()
        raw = torch.softmax(logits, dim=1).cpu().numpy()
        calibrated = torch.softmax(logits / TEMPERATURE, dim=1).cpu().numpy()
    char_ps: list[float | None] = [None] * len(texts)
    if CHAR_PIPELINE is not None:
        try:
            if isinstance(CHAR_PIPELINE, tuple):
                vectorizer, classifier = CHAR_PIPELINE
                char_ps = classifier.predict_proba(vectorizer.transform(texts))[:, list(classifier.classes_).index(0)].astype(float).tolist()
            else:
                char_ps = CHAR_PIPELINE.predict_proba(texts)[:, 0].astype(float).tolist()
        except Exception:
            char_ps = [None] * len(texts)
    results = []
    for i, text in enumerate(texts):
        label_id = int(np.argmax(calibrated[i]))
        label = "HATEFUL" if label_id == 0 else "NORMAL"
        p_hateful = float(calibrated[i, 0])
        disagreement = abs(p_hateful - char_ps[i]) if char_ps[i] is not None else None
        tokens = normalize(text)
        matched = sorted(set(tokens).intersection(LEXICON)) if LEXICON else []
        # Match the notebook's occurrence-based lexicon signal while exposing
        # distinct matched words separately for the UI.
        hits = min(sum(token in LEXICON for token in tokens), 5) if LEXICON else None
        confidence = float(calibrated[i, label_id])
        score, memberships, fired = review_details(confidence, disagreement, hits, label_id == 1)
        action = "SEND TO HUMAN" if score >= REVIEW_THRESHOLD else "ALLOW" if label_id == 1 else "FLAG"
        results.append({"text": text, "label": label, "raw_probs": {"HATEFUL": float(raw[i, 0]), "NORMAL": float(raw[i, 1])}, "calibrated_probs": {"HATEFUL": p_hateful, "NORMAL": float(calibrated[i, 1])}, "confidence": confidence, "p_hateful": p_hateful, "char_p_hateful": char_ps[i], "disagreement": disagreement, "lexicon_hits": hits, "matched_words": matched, "memberships": memberships, "fired_rules": fired, "review_score": score, "threshold": REVIEW_THRESHOLD, "action": action, "truncated": truncated[i], "token_count": lengths[i], "timestamp": datetime.now(timezone.utc).isoformat()})
    return results


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"model_loaded": MODEL is not None, "device": DEVICE, "temperature": TEMPERATURE, "threshold": REVIEW_THRESHOLD, "fuzzy_signals_available": {"char_tfidf": CHAR_PIPELINE is not None, "lexicon": bool(LEXICON)}, "default_parameters": DEFAULT_PARAMS, "model_error": MODEL_ERROR}


@app.post("/api/predict")
def predict(body: PredictBody) -> dict[str, Any]:
    return _predict_chunk([body.text])[0]


@app.post("/api/predict-batch")
def predict_batch(body: BatchBody) -> list[dict[str, Any]]:
    results = []
    for start in range(0, len(body.texts), 16):
        results.extend(_predict_chunk(body.texts[start:start + 16]))
    return results


@app.post("/api/predict-csv")
async def predict_csv(file: UploadFile = File(...), column: str = Form(...)) -> list[dict[str, Any]]:
    raw = await file.read()
    try:
        decoded = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames or column not in reader.fieldnames:
            raise HTTPException(status_code=400, detail="Selected text column was not found in the CSV.")
        texts = [(row.get(column) or "").strip() for row in reader]
        texts = [t for t in texts if t]
        if not texts:
            raise HTTPException(status_code=400, detail="The selected column has no text rows.")
        if len(texts) > 500:
            raise HTTPException(status_code=413, detail="CSV is limited to 500 non-empty rows per request.")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded.") from exc
    results = []
    for start in range(0, len(texts), 16):
        results.extend(_predict_chunk(texts[start:start + 16]))
    return results


@app.get("/api/lexicon")
def lexicon() -> list[dict[str, Any]]:
    return [{"word": word, **data} for word, data in sorted(LEXICON.items(), key=lambda row: float(row[1].get("log_odds") or 0), reverse=True)]


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {"temperature": TEMPERATURE, "threshold": REVIEW_THRESHOLD, "max_length": MAX_LENGTH, "confidence_sets": FUZZY_CONFIG.get("confidence_sets", {"uncertain": [0.5, 0.5, 0.8, 0.87], "borderline": [0.78, 0.86, 0.94], "confident": [0.88, 0.94, 1, 1]}), "disagreement_quantile_breakpoints": FUZZY_CONFIG.get("disagreement_quantile_breakpoints", [0.08, 0.16, 0.35]), "default_parameters": DEFAULT_PARAMS, "fuzzy_signals_available": {"char_tfidf": CHAR_PIPELINE is not None, "lexicon": bool(LEXICON)}, "baseline_metrics": BASELINE_METRICS}


@app.patch("/api/config")
def update_config(body: ThresholdBody) -> dict[str, Any]:
    global REVIEW_THRESHOLD
    REVIEW_THRESHOLD = body.threshold
    return {"temperature": TEMPERATURE, "threshold": REVIEW_THRESHOLD, "default_parameters": DEFAULT_PARAMS}
