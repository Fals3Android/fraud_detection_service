import json
from pathlib import Path
from typing import Dict, Any

METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics.json"


def load_metrics() -> Dict[str, Any]:
    return json.loads(METRICS_PATH.read_text())


def best_model_and_threshold(
    metrics: Dict[str, Any], target_precision: float = 0.95
) -> tuple[str | None, float]:
    best_auc = 0
    best_name = None
    best_thresh = 0.5  # TODO: apply the precision or lose the threshold

    for name, model in metrics.items():
        auc = model["auc"]
        if auc > best_auc:
            best_auc = auc
            best_name = name

    return best_name, best_thresh
