import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    metrics = json.loads((DATA_DIR / "metrics.json").read_text())
    for name, m in metrics.items():
        print(f"\n=== {name} ===")
        print(f"AUC: {m['auc']:.4f}")
        print("Confusion matrix:", m["confusion_matrix"])
        print("Classification report:")
        print(json.dumps(m["classification_report"], indent=2))


if __name__ == "__main__":
    main()
