"""
ml/category/train_hybrid.py
===========================
Hybrid Category Classification combining TF-IDF + Logistic Regression and Transformer.

Implements two distinct validation-driven strategies:
  Strategy A: Probability-Level Soft Ensemble
    P_hybrid = w * P_transformer + (1 - w) * P_lr
    Weight w in [0.0, 1.0] is searched over the validation set with step 0.05.

  Strategy B: Confidence-Based Fallback
    If max(P_primary) >= tau, use primary model prediction.
    Otherwise fallback to secondary model.
    Primary model and threshold tau are chosen on the validation set.

Rules:
- Weights and thresholds tuned strictly on VALIDATION split.
- Selected strategy is evaluated on the untouched TEST split.
- Saves predictions, metrics, confusion matrices, and decision parameters.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ml.evaluation.metrics import compute_metrics, save_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_DIR  = ROOT / "ml" / "saved_models"
RESULT_DIR = ROOT / "results" / "hybrid"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def get_lr_probabilities(exp_name: str, train_csv: Path, val_csv: Path, test_csv: Path, text_col: str, label_col: str):
    """Load or compute LR probability distributions for val and test splits."""
    tfidf_path = MODEL_DIR / f"{exp_name}__LR__tfidf.joblib"
    lr_path    = MODEL_DIR / f"{exp_name}__LR__model.joblib"

    if not tfidf_path.exists() or not lr_path.exists():
        raise FileNotFoundError(f"LR model artifacts missing for {exp_name}. Run train_logistic_regression.py first.")

    tfidf = joblib.load(tfidf_path)
    lr    = joblib.load(lr_path)

    val_df  = pd.read_csv(val_csv).dropna(subset=[text_col, label_col])
    test_df = pd.read_csv(test_csv).dropna(subset=[text_col, label_col])

    X_val  = tfidf.transform(val_df[text_col].astype(str))
    X_test = tfidf.transform(test_df[text_col].astype(str))

    val_probs  = lr.predict_proba(X_val)
    test_probs = lr.predict_proba(X_test)
    y_val      = val_df[label_col].values.astype(int)
    y_test     = test_df[label_col].values.astype(int)

    return val_probs, test_probs, y_val, y_test


def get_bert_probabilities(exp_name: str):
    """Load cached transformer probability distributions for val and test splits."""
    val_p_path  = MODEL_DIR / f"{exp_name}__bert_val_probs.npy"
    test_p_path = MODEL_DIR / f"{exp_name}__bert_test_probs.npy"

    if not val_p_path.exists() or not test_p_path.exists():
        raise FileNotFoundError(f"BERT probability artifacts missing for {exp_name}. Run train_indicbert.py first.")

    val_probs  = np.load(val_p_path)
    test_probs = np.load(test_p_path)
    return val_probs, test_probs


def optimize_soft_ensemble(val_probs_lr, val_probs_bert, y_val):
    """Grid search weight w in [0.0, 1.0] on validation set to maximize macro-F1."""
    best_w = 0.5
    best_f1 = -1.0
    best_acc = -1.0

    weights = np.linspace(0.0, 1.0, 21)
    for w in weights:
        # w is weight for transformer, (1-w) for LR
        combined = w * val_probs_bert + (1.0 - w) * val_probs_lr
        preds = np.argmax(combined, axis=1)
        score = f1_score(y_val, preds, average="macro", zero_division=0)
        acc   = accuracy_score(y_val, preds)
        if score > best_f1:
            best_f1 = score
            best_acc = acc
            best_w = w

    log.info("Soft Ensemble Val Optimization: best_w_bert=%.2f (w_lr=%.2f) | Val F1=%.4f | Val Acc=%.4f",
             best_w, 1.0 - best_w, best_f1, best_acc)
    return best_w, best_f1, best_acc


def optimize_fallback(val_probs_lr, val_probs_bert, y_val):
    """
    Search confidence threshold for fallback on validation set.
    Tests Primary=BERT (fallback=LR) and Primary=LR (fallback=BERT).
    """
    bert_val_f1 = f1_score(y_val, np.argmax(val_probs_bert, axis=1), average="macro", zero_division=0)
    lr_val_f1   = f1_score(y_val, np.argmax(val_probs_lr, axis=1), average="macro", zero_division=0)

    if bert_val_f1 >= lr_val_f1:
        primary_name, primary_probs = "BERT", val_probs_bert
        secondary_name, secondary_probs = "LR", val_probs_lr
    else:
        primary_name, primary_probs = "LR", val_probs_lr
        secondary_name, secondary_probs = "BERT", val_probs_bert

    best_tau = 0.5
    best_f1 = -1.0
    best_acc = -1.0

    for tau in np.linspace(0.3, 0.95, 20):
        conf = np.max(primary_probs, axis=1)
        preds = []
        for i, c in enumerate(conf):
            if c >= tau:
                preds.append(np.argmax(primary_probs[i]))
            else:
                preds.append(np.argmax(secondary_probs[i]))
        preds = np.array(preds)
        score = f1_score(y_val, preds, average="macro", zero_division=0)
        acc   = accuracy_score(y_val, preds)
        if score > best_f1:
            best_f1 = score
            best_acc = acc
            best_tau = tau

    log.info("Fallback Val Optimization: Primary=%s, tau=%.2f | Val F1=%.4f | Val Acc=%.4f",
             primary_name, best_tau, best_f1, best_acc)
    return primary_name, best_tau, best_f1, best_acc


def run_hybrid_experiment(exp_name: str, train_csv: Path, val_csv: Path, test_csv: Path, text_col: str, label_col: str):
    log.info("\n" + "=" * 60)
    log.info("Running Hybrid Classifier Evaluation for: %s", exp_name)
    log.info("=" * 60)

    val_lr, test_lr, y_val, y_test = get_lr_probabilities(exp_name, train_csv, val_csv, test_csv, text_col, label_col)
    val_bert, test_bert = get_bert_probabilities(exp_name)

    num_classes = val_lr.shape[1]
    lmap_path = train_csv.parent / f"{label_col.replace('_id','')}_label_map.json"
    label_names = None
    if lmap_path.exists():
        with open(lmap_path, "r", encoding="utf-8") as f:
            lm = json.load(f)
        label_names = [lm[str(i)] for i in range(num_classes)]

    # 1. Optimize Strategy A: Soft Ensemble
    best_w, ens_val_f1, ens_val_acc = optimize_soft_ensemble(val_lr, val_bert, y_val)
    test_ens_probs = best_w * test_bert + (1.0 - best_w) * test_lr
    test_ens_preds = np.argmax(test_ens_probs, axis=1)

    # 2. Optimize Strategy B: Fallback
    primary_name, best_tau, fb_val_f1, fb_val_acc = optimize_fallback(val_lr, val_bert, y_val)
    if primary_name == "BERT":
        p_test, s_test = test_bert, test_lr
    else:
        p_test, s_test = test_lr, test_bert

    conf_test = np.max(p_test, axis=1)
    test_fb_preds = np.array([
        np.argmax(p_test[i]) if conf_test[i] >= best_tau else np.argmax(s_test[i])
        for i in range(len(conf_test))
    ])

    # Select best strategy on VALIDATION split
    if ens_val_f1 >= fb_val_f1:
        chosen_strategy = "Soft Ensemble (Strategy A)"
        final_test_preds = test_ens_preds
        val_f1 = ens_val_f1
        val_acc = ens_val_acc
    else:
        chosen_strategy = f"Confidence Fallback (Strategy B, Primary={primary_name})"
        final_test_preds = test_fb_preds
        val_f1 = fb_val_f1
        val_acc = fb_val_acc

    log.info("Selected Strategy based on Val Macro-F1: %s", chosen_strategy)

    test_metrics = compute_metrics(y_test.tolist(), final_test_preds.tolist(), label_names, split="test")
    save_metrics(test_metrics, RESULT_DIR, prefix=f"{exp_name}__Hybrid__test")

    if label_names:
        plot_confusion_matrix(test_metrics["confusion_matrix"], label_names, RESULT_DIR,
                              title=f"{exp_name} Hybrid Confusion Matrix")

    # Save complete summary
    result_summary = {
        "experiment": exp_name,
        "selected_strategy": chosen_strategy,
        "validation_tuning": {
            "soft_ensemble": {"weight_bert": float(best_w), "val_f1": float(ens_val_f1), "val_acc": float(ens_val_acc)},
            "confidence_fallback": {"primary": primary_name, "threshold": float(best_tau), "val_f1": float(fb_val_f1), "val_acc": float(fb_val_acc)}
        },
        "test_results": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"]
        }
    }

    with open(RESULT_DIR / f"{exp_name}__hybrid_summary.json", "w", encoding="utf-8") as f:
        json.dump(result_summary, f, indent=2)

    return result_summary


def main():
    nyc  = ROOT / "data" / "processed" / "nyc311"
    bang = ROOT / "data" / "processed" / "banglapsg"

    results = {}
    results["nyc311_category"] = run_hybrid_experiment(
        "nyc311__category",
        nyc / "train.csv", nyc / "val.csv", nyc / "test.csv",
        "complaint_text", "category_id"
    )
    results["nyc311_urgency_proxy"] = run_hybrid_experiment(
        "nyc311__urgency_proxy",
        nyc / "train.csv", nyc / "val.csv", nyc / "test.csv",
        "complaint_text", "urgency_id"
    )
    results["banglapsg_category"] = run_hybrid_experiment(
        "banglapsg__category",
        bang / "train.csv", bang / "val.csv", bang / "test.csv",
        "grievance_text", "category_id"
    )
    results["banglapsg_severity"] = run_hybrid_experiment(
        "banglapsg__severity",
        bang / "train.csv", bang / "val.csv", bang / "test.csv",
        "grievance_text", "severity_id"
    )

    print("\n" + "=" * 60)
    print("HYBRID CLASSIFICATION SUMMARY")
    print("=" * 60)
    for k, v in results.items():
        print(f"\n{k}:")
        print(f"  Selected: {v['selected_strategy']}")
        print(f"  Test Accuracy: {v['test_results']['accuracy']:.4f}")
        print(f"  Test Macro-F1: {v['test_results']['macro_f1']:.4f}")
    print("\n[DONE] Hybrid evaluation complete.")


if __name__ == "__main__":
    main()

