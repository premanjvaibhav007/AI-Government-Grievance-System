"""
ml/urgency/evaluate_urgency.py
==============================
Evaluates NLI-based Urgency Prediction against ground-truth/proxy labels:
  1. BanglaPSG Test Split: GOLD STANDARD human-annotated severity (Low, Medium, High).
  2. NYC 311 Test Split: PROXY labels derived from complaint type keywords.

Strict Research Integrity:
- Reports category accuracy vs urgency accuracy completely separately.
- Never conflates proxy labels with human-annotated gold standard.
- Reports macro-F1, per-class recall, precision, and confusion matrices.
- Flags uncertain cases for human administrative review.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ml.evaluation.metrics import compute_metrics, save_metrics, plot_confusion_matrix
from ml.urgency.nli_urgency import NLIUrgencyPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RESULT_DIR = ROOT / "results" / "nli"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

URGENCY_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def evaluate_dataset_urgency(
    dataset_name: str,
    test_csv: Path,
    text_col: str,
    label_col: str,
    is_gold_standard: bool,
    language: str,
    model_name: str,
    sample_limit: int = 500
):
    log.info("\n" + "=" * 60)
    log.info("NLI Urgency Evaluation: %s (%s)", dataset_name, "GOLD STANDARD" if is_gold_standard else "PROXY LABELS")
    log.info("=" * 60)

    df = pd.read_csv(test_csv, encoding="utf-8").dropna(subset=[text_col, label_col])
    if len(df) > sample_limit:
        log.info("Subsampling test set from %d to %d records for NLI inference benchmark...", len(df), sample_limit)
        df = df.sample(n=sample_limit, random_state=42).copy()

    texts = df[text_col].astype(str).tolist()
    ground_truth = df[label_col].astype(str).tolist()

    # Normalize ground truth labels to High/Medium/Low
    clean_gt = []
    for g in ground_truth:
        g_clean = str(g).strip().capitalize()
        if g_clean in URGENCY_ORDER:
            clean_gt.append(g_clean)
        else:
            clean_gt.append("Medium")

    y_true = [URGENCY_ORDER[g] for g in clean_gt]

    # Initialize predictor
    predictor = NLIUrgencyPredictor(model_name=model_name, language=language)

    log.info("Running NLI zero-shot inference on %d samples ...", len(texts))
    predictions = []
    for t in tqdm(texts, desc=f"NLI Urgency ({dataset_name})"):
        pred = predictor.predict_single(t)
        predictions.append(pred)

    y_pred_labels = [p["predicted_urgency"] for p in predictions]
    y_pred = [URGENCY_ORDER[p] for p in y_pred_labels]
    needs_review = [p["needs_human_review"] for p in predictions]

    label_names = ["Low", "Medium", "High"]
    metrics = compute_metrics(y_true, y_pred, label_names=label_names, split="test")

    # Add metadata
    metrics["dataset"] = dataset_name
    metrics["is_gold_standard"] = is_gold_standard
    metrics["model_used"] = model_name
    metrics["uncertainty_rate"] = round(sum(needs_review) / len(needs_review), 4)

    save_metrics(metrics, RESULT_DIR, prefix=f"{dataset_name}__NLI_urgency")
    plot_confusion_matrix(
        metrics["confusion_matrix"], label_names, RESULT_DIR,
        title=f"{dataset_name} NLI Urgency Confusion Matrix"
    )

    # Save detailed prediction samples
    out_records = []
    for i in range(len(texts)):
        out_records.append({
            "text": texts[i],
            "true_urgency": clean_gt[i],
            "predicted_urgency": y_pred_labels[i],
            "confidence": predictions[i]["confidence"],
            "entailment_scores": predictions[i]["entailment_scores"],
            "selected_hypothesis": predictions[i]["selected_hypothesis"],
            "needs_human_review": predictions[i]["needs_human_review"],
            "is_proxy_label": not is_gold_standard
        })

    with open(RESULT_DIR / f"{dataset_name}__nli_detailed_predictions.json", "w", encoding="utf-8") as f:
        json.dump(out_records[:100], f, indent=2, ensure_ascii=False)

    log.info("[DONE] Completed NLI Urgency for %s: Acc=%.4f, Macro-F1=%.4f, Uncertainty=%.2f%%",
             dataset_name, metrics["accuracy"], metrics["macro_f1"], metrics["uncertainty_rate"] * 100)

    return metrics


def main():
    nyc_test  = ROOT / "data" / "processed" / "nyc311" / "test.csv"
    bang_test = ROOT / "data" / "processed" / "banglapsg" / "test.csv"

    results = {}

    # 1. BanglaPSG: GOLD STANDARD Human Severity Annotations
    results["banglapsg"] = evaluate_dataset_urgency(
        dataset_name="banglapsg",
        test_csv=bang_test,
        text_col="grievance_text",
        label_col="severity",
        is_gold_standard=True,
        language="bn",
        model_name="symanto/xlm-roberta-base-snli-mnli-anli-xnli",
        sample_limit=500
    )

    # 2. NYC 311: PROXY Labels (Keyword-Derived)
    results["nyc311"] = evaluate_dataset_urgency(
        dataset_name="nyc311",
        test_csv=nyc_test,
        text_col="complaint_text",
        label_col="urgency_proxy",
        is_gold_standard=False,
        language="en",
        model_name="cross-encoder/nli-deberta-v3-small",
        sample_limit=500
    )

    with open(RESULT_DIR / "nli_urgency_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("NLI ZERO-SHOT URGENCY PREDICTION SUMMARY")
    print("=" * 60)
    for ds, m in results.items():
        gt_type = "GOLD STANDARD" if m["is_gold_standard"] else "PROXY LABELS"
        print(f"\n{ds.upper()} ({gt_type}):")
        print(f"  Model:        {m['model_used']}")
        print(f"  Accuracy:     {m['accuracy']:.4f}")
        print(f"  Macro-F1:     {m['macro_f1']:.4f}")
        print(f"  Macro-Recall: {m['macro_recall']:.4f}")
        print(f"  Review Rate:  {m['uncertainty_rate'] * 100:.1f}%")

    print("\n[DONE] Urgency evaluation complete.")


if __name__ == "__main__":
    main()

