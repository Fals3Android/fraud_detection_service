import uvicorn
import json

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

app = FastAPI(title="Fraud Detection API")

METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics.json"


class ModelMetrics(BaseModel):
    auc: float
    classification_report: Dict
    confusion_matrix: list[list[int]]


class MetricsResponse(BaseModel):
    models: Dict[str, ModelMetrics]


@app.get("/metrics", response_model=MetricsResponse)
async def read_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found")
    data = json.loads(METRICS_PATH.read_text())
    return MetricsResponse(models=data)


@app.get("/metrics/best", response_model=str)
async def best_model():
    data = json.loads(METRICS_PATH.read_text())
    best_name = max(data, key=lambda n: data[n]["auc"])
    return best_name


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8080, reload=True)
