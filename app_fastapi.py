# app_fastapi.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
import joblib
import re
import contractions

from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="Sentiment Analyzer API", version="1.0")

# ---- Config: model filename ----
MODEL_PATHS = ["tfidf_logreg_tuned.joblib", "tfidf_logreg.joblib"]
MODEL = None
for p in MODEL_PATHS:
    try:
        MODEL = joblib.load(p)
        print("Loaded model:", p)
        break
    except Exception as e:
        # continue trying
        pass

if MODEL is None:
    raise RuntimeError("No model found. Place tfidf_logreg_tuned.joblib or tfidf_logreg.joblib in project root.")

# Label mapping used during preprocessing (match your train mapping)
LABEL_MAP = {0: "negative", 1: "positive", 2: "neutral"}

# ---- Simple preprocessing that mirrors preprocess.py's light transform for transformer route.
def preprocess_input(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    # remove urls, mentions
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'@\w+', ' ', s)
    s = s.replace('\n', ' ').replace('\r', ' ')
    s = contractions.fix(s)  # expand contractions
    # For TF-IDF model we used full lower/clean pipeline; keep minimal normalization:
    s = s.lower()
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    label_id: int
    score: float
    probs: List[float]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],       # Allow all HTTP methods (POST, GET, OPTIONS)
    allow_headers=["*"],       # Allow all headers
)

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    txt = req.text
    clean = preprocess_input(txt)
    # Model expects raw or preprocessed text depending on pipeline. Our pipeline includes TF-IDF so pass the cleaned string.
    probs = MODEL.predict_proba([clean])[0] if hasattr(MODEL, "predict_proba") else None
    pred_id = int(MODEL.predict([clean])[0])
    pred_label = LABEL_MAP.get(pred_id, str(pred_id))
    score = float(probs.max()) if probs is not None else 1.0
    probs_list = [float(x) for x in probs] if probs is not None else []
    return PredictResponse(label=pred_label, label_id=pred_id, score=score, probs=probs_list)

@app.get("/")
def root():
    return {"status": "ok", "model_loaded": True}
