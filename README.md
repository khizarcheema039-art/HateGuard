# HateGuard RU

HateGuard RU is a local web application for analyzing Roman Urdu text with a fine-tuned XLM-RoBERTa classifier. It includes a React dashboard and a FastAPI inference service. Its labels are `HATEFUL` (class 0) and `NORMAL` (class 1). `NORMAL` means the dataset's non-hateful class; it does not necessarily mean polite language.

The app can return live predictions from the model files in this project folder. When demo mode is enabled, predictions are illustrative and clearly marked as demo output.

## Features

- Analyze one Roman Urdu text and view its predicted label, raw and calibrated probabilities, confidence, character-model probability, disagreement, lexicon matches, fuzzy memberships, fired rules, review score, action, and truncation status.
- Analyze batches of pasted text, TXT files, or CSV files. CSV analysis lets you select the text column.
- Review items routed to a human, record a decision and note, and compare the decision with the original model output.
- View recent analyses, probability charts, snapshots, and the threshold on the Dashboard.
- Filter, inspect, delete, print, and export analysis history as CSV or JSON.
- View model configuration and the project's reported evaluation and calibration results.
- Adjust the review threshold, backend URL, demo mode, and dark mode in Settings.
- Store history, review decisions, and settings in this browser's local storage.
- Use a responsive layout on desktop, tablet, and mobile.

The XLM-R model and review artifacts are loaded locally by the backend. In normal mode, the frontend sends text to the configured local API. Browser history and settings remain in local storage and are not uploaded by this application.

## Model and review logic

The primary classifier is a fine-tuned XLM-RoBERTa base sequence classifier. It was trained for five epochs with a learning rate of `2e-5`, batch size `16`, weight decay `0.01`, and maximum sequence length `128`. Inputs longer than 128 tokenizer tokens are truncated; the app warns about truncation and the API returns a `truncated` flag and token count.

The API returns raw softmax probabilities and temperature-scaled probabilities. Temperature scaling uses `T = 2.1`. The predicted class is selected from the model logits; calibration changes the probability values, not the selected class.

The review layer uses:

1. Calibrated confidence for the chosen class.
2. Absolute disagreement between calibrated XLM-R hateful probability and the character TF-IDF plus logistic regression hateful probability.
3. Hits in a 159-term dataset-derived lexicon, counted on normalized text and capped at five.

The fuzzy layer combines overlapping confidence, disagreement, and lexicon memberships with eight review rules. Its score ranges from zero to one. The default review threshold is `0.697`. At or above the threshold the action is `SEND TO HUMAN`; below it, `NORMAL` is `ALLOW` and `HATEFUL` is `FLAG`.

The optional review artifacts are `char_tfidf.joblib`, `lexicon.json`, and `fuzzy_config.json`. If an artifact is missing or cannot be loaded, unavailable signals are returned as `null` and review scoring falls back to confidence-only rules. The app identifies unavailable signals; it does not fabricate their values.

## Reported project results

These are evaluation results reported by the project notebook. They are static project results, not the output of the current text being analyzed.

### Hold-out split

The hold-out set contains 1,442 tweets and is the 20% split of the training data used for tuning and comparisons.

| Model | Accuracy |
| --- | ---: |
| Word TF-IDF + logistic regression | 83.63% |
| Character TF-IDF + logistic regression | 85.09% |
| Fine-tuned XLM-RoBERTa | 86.48% |

The word TF-IDF score was recomputed using the notebook's seeded split. The character score was also reproduced by the artifact builder.

### Official test set

The official test set contains 2,003 tweets: 933 hateful and 1,070 normal.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Hateful | 0.918 | 0.895 | 0.906 | 933 |
| Normal | 0.910 | 0.930 | 0.920 | 1,070 |

The reported overall accuracy is 91.36%, and macro F1 is 0.9131.

The reported official-test accuracy is 91.36%. After temperature scaling, official-test expected calibration error changed from `0.0617` to `0.0263`.

### Human review and robustness

At the frozen threshold of `0.697`, 14.2% of official-test items were sent to human review. Accuracy on the remaining automated items was 94.59%, compared with 91.36% with no deferral. On the hold-out split, 16.5% were sent to review and automated accuracy was 92.86%, compared with 86.48% before deferral.

The notebook reports error-ranking AUROC of `0.8141` for plain `1 - confidence` and `0.8418` for the fuzzy score on hold-out, and `0.7838` and `0.8099`, respectively, on official test. Detailed comparisons and limitations are shown on the Model & Calibration page.

## Project structure

```text
.
├── backend/
│   ├── main.py                    FastAPI inference API
│   ├── build_review_artifacts.py  Rebuilds auxiliary review artifacts
│   └── requirements.txt           Python dependencies
├── src/
│   ├── App.jsx                    React pages and interactions
│   ├── api.js                     API client and demo predictions
│   ├── main.jsx                   React entry point
│   └── style.css                  Responsive styles and dark theme
├── config.json                    XLM-R model configuration
├── model.safetensors              Fine-tuned model weights
├── tokenizer.json                 Tokenizer vocabulary and merges
├── tokenizer_config.json          Tokenizer settings
├── training_args.bin              Saved training arguments
├── char_tfidf.joblib              Character TF-IDF model and classifier
├── lexicon.json                   Dataset-derived review lexicon
├── fuzzy_config.json              Calibration and fuzzy parameters
├── baseline_metrics.json          Recomputed word and character baselines
├── NNFL_HATEFULSPEECH_clean.ipynb Project notebook
├── package.json                   Frontend dependencies and scripts
├── requirements.txt               Root shortcut to backend requirements
├── .env.example                   Frontend environment example
└── README.md
```

Keep the model files together in the directory referenced by `MODEL_DIR`. By default, the backend looks for the model in the project root. The included `model.safetensors` file is approximately 1.11 GB. Use Git LFS or another model-artifact host for this file when publishing the repository; standard Git hosting may reject very large files.

## Requirements

- Windows 10 or 11
- Python 3.10 or later; Python 3.11 or 3.12 is recommended for broad ML package compatibility
- Node.js 18 or later with npm
- Enough memory to load the 1.11 GB model weights. The backend uses CUDA when PyTorch detects an available GPU; otherwise it runs on CPU.

## Run locally on Windows

Run the backend and frontend in separate PowerShell windows from the project directory.

### 1. Install backend dependencies and start the API

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
$env:MODEL_DIR = (Get-Location).Path
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

If the Python launcher does not have a `-3.11` installation, use an installed Python version supported by the listed packages to create the virtual environment.

The API health endpoint is `http://127.0.0.1:8000/api/health`. A working real-model setup reports `model_loaded: true`. With the included auxiliary files present and loadable, it also reports `char_tfidf: true` and `lexicon: true` under `fuzzy_signals_available`.

### 2. Install frontend dependencies and start Vite

In a second PowerShell window, from the project directory:

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://127.0.0.1:5173`. The example environment selects real mode and connects to `http://127.0.0.1:8000`. Keep both servers running while using the application. If `.env` values are changed, restart Vite.

To create a production frontend build, run:

```powershell
npm run build
```

### Demo mode

To run the frontend without calling the model API, set `VITE_USE_MOCK=true` in `.env` and restart Vite. The app displays a permanent banner stating that demo data is not real model output. Set `VITE_USE_MOCK=false` for live model predictions.

## Rebuild auxiliary review artifacts

The project folder already includes `char_tfidf.joblib`, `lexicon.json`, `fuzzy_config.json`, and `baseline_metrics.json`. If they are missing and you want to reproduce them, start the backend first, wait for `/api/health` to report the XLM-R model loaded, then run this in a third PowerShell window:

```powershell
$env:MODEL_DIR = (Get-Location).Path
python backend\build_review_artifacts.py
```

The builder downloads the notebook's public train and validation parquet files, recreates the notebook's stratified 80/20 training split with `random_state=42`, trains the word and character TF-IDF baselines, builds the lexicon from the training split, and obtains validation predictions from the running local XLM-R API. After it completes, restart the backend to load the generated artifacts. Internet access is required only for this rebuild step.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Model status, device, temperature, threshold, and optional-signal availability |
| `POST` | `/api/predict` | Predict one text. JSON body: `{"text":"..."}` |
| `POST` | `/api/predict-batch` | Predict a list of texts. JSON body: `{"texts":["...","..."]}` |
| `POST` | `/api/predict-csv` | Multipart CSV upload with `file` and selected `column` fields |
| `GET` | `/api/lexicon` | Return loaded dataset lexicon entries |
| `GET` | `/api/config` | Temperature, threshold, membership parameters, and baseline metrics |
| `PATCH` | `/api/config` | Update the in-memory review threshold. JSON body: `{"threshold":0.697}` |

Predictions include the text, label, raw and calibrated probabilities, confidence, calibrated hateful probability, available character and lexicon signals, fuzzy memberships and fired rules, review score, action, truncation status, token count, and timestamp. Batch and CSV analysis are processed in mini-batches of 16. CSV upload accepts up to 500 non-empty text rows per request.

The threshold updated through Settings is sent to the running backend and saved in browser settings. The backend returns to its configured or default threshold after restart unless `REVIEW_THRESHOLD` is set in its environment.

## Limitations

- Roman Urdu spelling variation can reduce accuracy.
- The model can produce false positives and false negatives. A confident result can still be incorrect.
- The dataset-derived lexicon is statistical and context-blind; a matching term is not proof of hate speech.
- `NORMAL` means non-hateful according to the source dataset, not necessarily polite.
- Reported evaluation results depend on the notebook's datasets and splits and do not guarantee performance on all Roman Urdu text.
- Human review is a workflow recommendation, not a guarantee that a decision is correct.
