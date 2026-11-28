"""
ml/category/train_logistic_regression.py
==========================================
TF-IDF + Logistic Regression baseline on:
  1. NYC 311 — complaint_type category classification
  2. NYC 311 — urgency_proxy classification
  3. BanglaPSG — category classification
  4. BanglaPSG — severity classification

Rules
-----
- TF-IDF vectorizer ONLY fitted on train split
- No test-set hyperparameter tuning
- Saves model + vectorizer + label_encoder + metrics
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ml.evaluation.metrics import compute_metrics, save_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SEED = 42
MODEL_DIR  = ROOT / "ml" / "saved_models"
RESULT_DIR = ROOT / "results" / "baselines"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def run_experiment(
    name: str,
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    text_col: str,
    label_col: str,
    tfidf_kwargs: dict,
    lr_kwargs: dict,
):
    log.info("\n" + "="*60)
    log.info("Experiment: %s", name)
    log.info("="*60)

    train = pd.read_csv(train_csv, encoding="utf-8")
    val   = pd.read_csv(val_csv,   encoding="utf-8")
    test  = pd.read_csv(test_csv,  encoding="utf-8")

    # Drop rows with missing text or label
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        before = len(split_df)
        split_df.dropna(subset=[text_col, label_col], inplace=True)
        if len(split_df) < before:
            log.warning("%s: dropped %d rows with NaN in %s/%s",
                        split_name, before - len(split_df), text_col, label_col)

    X_train_raw = train[text_col].astype(str).tolist()
    X_val_raw   = val[text_col].astype(str).tolist()
    X_test_raw  = test[text_col].astype(str).tolist()

    # ── Label encoding (use existing numeric IDs if present) ─────────────────
    if label_col.endswith("_id"):
        y_train = train[label_col].values
        y_val   = val[label_col].values
        y_test  = test[label_col].values
        # Load label names from JSON
        lmap_path = train_csv.parent / f"{label_col.replace('_id','')}_label_map.json"
        if lmap_path.exists():
            with open(lmap_path) as f:
                lmap = json.load(f)
            label_names = [lmap[str(i)] for i in sorted(map(int, lmap.keys()))]
        else:
            label_names = None
    else:
        le = LabelEncoder()
        y_train = le.fit_transform(train[label_col].astype(str))
        y_val   = le.transform(val[label_col].astype(str))
        y_test  = le.transform(test[label_col].astype(str))
        label_names = list(le.classes_)
        joblib.dump(le, MODEL_DIR / f"{name}__label_encoder.joblib")

    log.info("Train: %d | Val: %d | Test: %d | Classes: %d",
             len(y_train), len(y_val), len(y_test),
             len(set(y_train)))

    # ── TF-IDF — fit ONLY on train ────────────────────────────────────────────
    log.info("Fitting TF-IDF …")
    tfidf = TfidfVectorizer(**tfidf_kwargs)
    X_train = tfidf.fit_transform(X_train_raw)
    X_val   = tfidf.transform(X_val_raw)
    X_test  = tfidf.transform(X_test_raw)
    log.info("TF-IDF vocab size: %d", len(tfidf.vocabulary_))

    # ── Logistic Regression ───────────────────────────────────────────────────
    log.info("Training Logistic Regression …")
    clf = LogisticRegression(**lr_kwargs)
    clf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    val_pred  = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    val_metrics  = compute_metrics(y_val,  val_pred,  label_names, split="val")
    test_metrics = compute_metrics(y_test, test_pred, label_names, split="test")

    save_metrics(val_metrics,  RESULT_DIR, prefix=f"{name}__LR__val")
    save_metrics(test_metrics, RESULT_DIR, prefix=f"{name}__LR__test")

    if label_names:
        plot_confusion_matrix(
            test_metrics["confusion_matrix"], label_names, RESULT_DIR,
            title=f"{name} LR Confusion Matrix"
        )

    # ── Save model artifacts ──────────────────────────────────────────────────
    joblib.dump(tfidf, MODEL_DIR / f"{name}__LR__tfidf.joblib")
    joblib.dump(clf,   MODEL_DIR / f"{name}__LR__model.joblib")
    log.info("Model saved: %s__LR", name)

    return {"val": val_metrics, "test": test_metrics}


def main():
    TFIDF_PARAMS = dict(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    LR_PARAMS = dict(
        C=5.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=SEED,
        n_jobs=-1,
    )

    nyc_proc  = ROOT / "data" / "processed" / "nyc311"
    bang_proc = ROOT / "data" / "processed" / "banglapsg"

    all_results = {}

    # ── 1. NYC 311 -> Category ────────────────────────────────────────────────
    all_results["nyc311_category"] = run_experiment(
        name       = "nyc311__category",
        train_csv  = nyc_proc / "train.csv",
        val_csv    = nyc_proc / "val.csv",
        test_csv   = nyc_proc / "test.csv",
        text_col   = "complaint_text",
        label_col  = "category_id",
        tfidf_kwargs = TFIDF_PARAMS,
        lr_kwargs    = LR_PARAMS,
    )

    # ── 2. NYC 311 -> Urgency (proxy) ─────────────────────────────────────────
    LR_URGENCY = dict(C=1.0, max_iter=1000, solver="lbfgs",
                      random_state=SEED, n_jobs=-1)
    all_results["nyc311_urgency_proxy"] = run_experiment(
        name       = "nyc311__urgency_proxy",
        train_csv  = nyc_proc / "train.csv",
        val_csv    = nyc_proc / "val.csv",
        test_csv   = nyc_proc / "test.csv",
        text_col   = "complaint_text",
        label_col  = "urgency_id",
        tfidf_kwargs = TFIDF_PARAMS,
        lr_kwargs    = LR_URGENCY,
    )

    # ── 3. BanglaPSG -> Category ───────────────────────────────────────────────
    TFIDF_BANGLA = dict(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        analyzer="char_wb",   # character n-grams work better for Bangla
    )
    all_results["banglapsg_category"] = run_experiment(
        name       = "banglapsg__category",
        train_csv  = bang_proc / "train.csv",
        val_csv    = bang_proc / "val.csv",
        test_csv   = bang_proc / "test.csv",
        text_col   = "grievance_text",
        label_col  = "category_id",
        tfidf_kwargs = TFIDF_BANGLA,
        lr_kwargs    = LR_PARAMS,
    )

    # ── 4. BanglaPSG -> Severity ───────────────────────────────────────────────
    all_results["banglapsg_severity"] = run_experiment(
        name       = "banglapsg__severity",
        train_csv  = bang_proc / "train.csv",
        val_csv    = bang_proc / "val.csv",
        test_csv   = bang_proc / "test.csv",
        text_col   = "grievance_text",
        label_col  = "severity_id",
        tfidf_kwargs = TFIDF_BANGLA,
        lr_kwargs    = LR_URGENCY,
    )

    # ── Save combined summary ─────────────────────────────────────────────────
    summary = {
        exp: {
            "val_acc":   r["val"]["accuracy"],
            "val_f1":    r["val"]["macro_f1"],
            "test_acc":  r["test"]["accuracy"],
            "test_f1":   r["test"]["macro_f1"],
        }
        for exp, r in all_results.items()
    }
    with open(RESULT_DIR / "LR_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("LOGISTIC REGRESSION SUMMARY")
    print("="*60)
    for exp, s in summary.items():
        print(f"\n{exp}")
        print(f"  Val  -> Acc: {s['val_acc']:.4f} | Macro-F1: {s['val_f1']:.4f}")
        print(f"  Test -> Acc: {s['test_acc']:.4f} | Macro-F1: {s['test_f1']:.4f}")

    print("\n[DONE] Logistic Regression experiments complete.")


if __name__ == "__main__":
    main()

