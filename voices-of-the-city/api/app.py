import os
from functools import lru_cache
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.common import ART
from src.train import scores

app = FastAPI(title="Voices of the City router")


class Message(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=3, max_length=2000)
    lang: Literal["en", "ru", "kk", "tr", "de"] | None = None


class Route(BaseModel):
    topic: str
    confidence: float
    needs_human: bool
    model_version: str


@lru_cache
def model():
    # joblib = pickle: load only model files you built yourself
    return joblib.load(os.getenv("MODEL_PATH", ART / "model.joblib"))


@app.get("/health")
def health():
    try:
        return {"status": "ok", "model_version": model()["version"]}
    except FileNotFoundError:
        raise HTTPException(503, "model not trained") from None


@app.post("/predict", response_model=Route)
def predict(msg: Message):
    m = model()
    p, conf, _ = scores(m, m["encoder"]([msg.text]), [msg.lang])
    return Route(topic=m["clf"].classes_[p[0].argmax()], confidence=float(conf[0]),
                 needs_human=bool(conf[0] < 0.5), model_version=m["version"])
