"""Load whichever saved model is available and score text with it."""
import json
import os
from pathlib import Path

import joblib

from src.text import clean_text

MODELS = Path(__file__).resolve().parents[1] / "models"


class Baseline:
    name = "tfidf-logreg"

    def __init__(self, path=MODELS / "baseline.joblib"):
        self.pipeline = joblib.load(path)

    def predict_proba(self, texts):
        return self.pipeline.predict_proba([clean_text(t) for t in texts])[:, 1].tolist()


class DistilBert:
    name = "distilbert"

    def __init__(self, path=MODELS / "distilbert"):
        # Imported here so the baseline can be served without torch installed.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        if torch.cuda.is_available():
            self.model.to("cuda")
        self.max_len = json.loads((Path(path) / "settings.json").read_text())["max_len"]

    def predict_proba(self, texts):
        from src.bert import predict_proba

        texts = [clean_text(t) for t in texts]
        return predict_proba(self.model, self.tokenizer, texts, self.max_len)


def load_model():
    """MODEL can be 'auto' (default), 'baseline' or 'distilbert'."""
    choice = os.getenv("MODEL", "auto").lower()
    if choice not in {"auto", "baseline", "distilbert"}:
        raise ValueError(f"Unknown MODEL value: {choice}")
    if choice == "auto":
        choice = "distilbert" if (MODELS / "distilbert").is_dir() else "baseline"
    return DistilBert() if choice == "distilbert" else Baseline()
