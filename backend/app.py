"""Income check: API and page.   uvicorn backend.app:app"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .features import EMPLOYERS, FAMILIES, JOBS

ROOT = Path(__file__).resolve().parent.parent
# "async def" everywhere: requests run one after another, so a model is never loaded twice at the same time
app = FastAPI(title="Income check")


class Person(BaseModel):
    age: int = Field(ge=17, le=90)
    education: int = Field(ge=1, le=16)  # 9 school diploma, 13 bachelor, 14 master, 16 doctorate
    hours: int = Field(ge=5, le=80)
    gains: int = Field(default=0, ge=0, le=99_999)
    job: Literal[*JOBS]
    employer: Literal[*EMPLOYERS]
    family: Literal[*FAMILIES]


@lru_cache(maxsize=1)
def model():
    import joblib
    stack = joblib.load(ROOT / "model" / "model.joblib")
    for part in stack.estimators_:
        part.steps[-1][1].set_params(**({"n_jobs": 1} if "n_jobs" in part.steps[-1][1].get_params() else {}))
    return stack


@app.get("/api/report")
async def report():
    return json.loads((ROOT / "model" / "report.json").read_text())


@app.post("/api/predict")
async def predict(person: Person):
    import pandas as pd
    row = pd.DataFrame([person.model_dump()])
    votes = [float(part.predict_proba(row)[0, 1]) for part in model().estimators_]
    return {"chance": float(model().predict_proba(row)[0, 1]), "votes": dict(zip(("linear", "forest", "boosting"), votes))}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
