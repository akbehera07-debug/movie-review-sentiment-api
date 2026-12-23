"""Sentiment API. Run with: uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model import load_model
from src.text import clean_text

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()
    yield
    state.clear()


app = FastAPI(
    title="Review Sentiment API",
    description="Labels a movie review positive or negative and returns a confidence score.",
    version="1.0.0",
    lifespan=lifespan,
)


class Review(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=20_000,
        examples=["The acting was superb and I was never bored."],
    )


class Prediction(BaseModel):
    label: Literal["positive", "negative"]
    confidence: float = Field(description="Model probability of the returned label, 0.5 to 1.")
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model": state["model"].name}


@app.post("/predict", response_model=Prediction)
def predict(review: Review):
    if not clean_text(review.text):
        raise HTTPException(status_code=422, detail="No text left after removing HTML.")
    p = state["model"].predict_proba([review.text])[0]
    return Prediction(
        label="positive" if p >= 0.5 else "negative",
        confidence=round(max(p, 1 - p), 4),
        model=state["model"].name,
    )
