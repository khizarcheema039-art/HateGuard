"""Rebuild the notebook's character TF-IDF, training-only lexicon and fuzzy config.

Run with the FastAPI model service already running so validation disagreement
breakpoints are calculated from the saved XLM-R model's actual outputs.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1])).resolve()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TRAIN_URL = "hf://datasets/community-datasets/roman_urdu_hate_speech/Coarse_Grained/train-00000-of-00001.parquet"
VALID_URL = "hf://datasets/community-datasets/roman_urdu_hate_speech/Coarse_Grained/validation-00000-of-00001.parquet"


def normalize(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|@\w+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\u0600-\u06ff\s]", " ", text)
    return text.split()


def api_predict(texts: list[str]) -> list[dict]:
    rows: list[dict] = []
    for start in range(0, len(texts), 16):
        body = json.dumps({"texts": texts[start:start + 16]}).encode("utf-8")
        req = urllib.request.Request(f"{API_URL}/api/predict-batch", data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                rows.extend(json.loads(response.read().decode("utf-8")))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach the loaded model API at {API_URL}: {exc}") from exc
    return rows


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    health_req = urllib.request.Request(f"{API_URL}/api/health")
    with urllib.request.urlopen(health_req, timeout=15) as response:
        health = json.loads(response.read().decode("utf-8"))
    if not health.get("model_loaded"):
        raise RuntimeError("The local API does not report a loaded XLM-R model. Start backend.main first.")

    print("Loading the notebook's public train and validation parquet files…")
    train_df = pd.read_parquet(TRAIN_URL)
    val_df = pd.read_parquet(VALID_URL)
    x_train, x_test, y_train, y_test = train_test_split(
        train_df["tweet"], train_df["label"], test_size=0.20, random_state=42, stratify=train_df["label"]
    )

    print("Fitting notebook-equivalent word and character TF-IDF baselines…")
    word_tfidf = TfidfVectorizer()
    word_lr = LogisticRegression(max_iter=1000).fit(word_tfidf.fit_transform(x_train), y_train)
    word_accuracy = float(word_lr.score(word_tfidf.transform(x_test), y_test))

    char_tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=50000)
    char_lr = LogisticRegression(max_iter=1000).fit(char_tfidf.fit_transform(x_train), y_train)
    char_accuracy = float(char_lr.score(char_tfidf.transform(x_test), y_test))
    joblib.dump((char_tfidf, char_lr), MODEL_DIR / "char_tfidf.joblib", compress=3)

    print("Building the lexicon from the training split only…")
    hate_counts, norm_counts = Counter(), Counter()
    y_train_arr = np.asarray(y_train)
    for tweet, label in zip(x_train, y_train_arr):
        (hate_counts if label == 0 else norm_counts).update(set(normalize(tweet)))
    n_hate, n_norm = int((y_train_arr == 0).sum()), int((y_train_arr == 1).sum())
    lexicon_rows = []
    for word, hate_count in hate_counts.items():
        normal_count = norm_counts[word]
        if hate_count < 8:
            continue
        log_odds = float(np.log((hate_count + 1) / (n_hate + 2)) - np.log((normal_count + 1) / (n_norm + 2)))
        if log_odds >= 1.5:
            lexicon_rows.append({"word": word, "hateful_count": int(hate_count), "normal_count": int(normal_count), "log_odds": log_odds})
    lexicon_rows.sort(key=lambda row: row["log_odds"], reverse=True)
    (MODEL_DIR / "lexicon.json").write_text(json.dumps(lexicon_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Scoring {len(val_df)} validation tweets with the loaded XLM-R API…")
    val_texts = val_df["tweet"].astype(str).tolist()
    val_output = api_predict(val_texts)
    p_xlmr = np.asarray([row["p_hateful"] for row in val_output], dtype=float)
    p_char = char_lr.predict_proba(char_tfidf.transform(val_texts))[:, list(char_lr.classes_).index(0)]
    disagreement = np.abs(p_xlmr - p_char)
    q = np.clip(np.quantile(disagreement, [0.40, 0.65, 0.90]), 1e-6, 0.999)

    fuzzy_config = {
        "temperature": 2.1,
        "review_threshold": 0.697,
        "target_deferral_on_validation": 0.15,
        "lexicon_rule": {"min_count": 8, "min_log_odds": 1.5, "built_from": "training split only"},
        "confidence_sets": {"uncertain": [0.5, 0.5, 0.80, 0.87], "borderline": [0.78, 0.86, 0.94], "confident": [0.88, 0.94, 1.0, 1.0]},
        "disagreement_quantile_breakpoints": [float(x) for x in q],
        "active_rule_groups": ["conf", "disagree", "lex"],
        "label_convention": {"0": "hateful", "1": "normal"},
    }
    (MODEL_DIR / "fuzzy_config.json").write_text(json.dumps(fuzzy_config, indent=2), encoding="utf-8")
    baselines = {
        "word_tfidf_accuracy": word_accuracy,
        "char_tfidf_accuracy": char_accuracy,
        "holdout_size": int(len(x_test)),
        "training_size": int(len(x_train)),
        "lexicon_size": len(lexicon_rows),
    }
    (MODEL_DIR / "baseline_metrics.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    print(json.dumps({**baselines, "disagreement_breakpoints": fuzzy_config["disagreement_quantile_breakpoints"]}, indent=2))
    print("Saved char_tfidf.joblib, lexicon.json, fuzzy_config.json and baseline_metrics.json.")
    print("Restart the API service to load the regenerated review artifacts.")


if __name__ == "__main__":
    main()
