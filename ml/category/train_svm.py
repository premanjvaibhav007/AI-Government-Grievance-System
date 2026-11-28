"""
ml/category/train_svm.py
=========================
TF-IDF + Linear SVM baseline on all four experiments.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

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


def run_experiment(name, train_csv, val_csv, test_csv,
                   text_col, label_col, tfidf_kwargs, svm_kwargs):
    log.info("\n" + "="*60)
    log.info("SVM Experiment: %s", name)
    log.info("="*60)

    train = pd.read_csv(train_csv, encoding="utf-8")
    val   = pd.read_csv(val_csv,   encoding="utf-8")
    test  = pd.read_csv(test_csv,  encoding="utf-8")

    for sp, sdf in [("train", train), ("val", val), ("test", test)]:
        sdf.dropna(subset=[text_col, label_col], inplace=True)

    X_train_raw = train[text_col].astype(str).tolist()
    X_val_raw   = val[text_col].astype(str).tolist()
    X_test_raw  = test[text_col].astype(str).tolist()

    if label_col.endswith("_id"):
        y_train = train[label_col].values
        y_val   = val[label_col].values
        y_test  = test[label_col].values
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

    # ── TF-IDF ───────────────────────────────────────────────────────────────
    tfidf = TfidfVectorizer(**tfidf_kwargs)
    X_train = tfidf.fit_transform(X_train_raw)
    X_val   = tfidf.transform(X_val_raw)
    X_test  = tfidf.transform(X_test_raw)
    log.info("TF-IDF vocab: %d", len(tfidf.vocabulary_))

    # ── LinearSVC wrapped with calibration for probabilities ────────────────
    log.info("Training LinearSVC …")
    base_svm = LinearSVC(**svm_kwargs)
    clf = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    clf.fit(X_train, y_train)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    val_pred  = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    val_metrics  = compute_metrics(y_val,  val_pred,  label_names, split="val")
    test_metrics = compute_metrics(y_test, test_pred, label_names, split="test")

    save_metrics(val_metrics,  RESULT_DIR, prefix=f"{name}__SVM__val")
    save_metrics(test_metrics, RESULT_DIR, prefix=f"{name}__SVM__test")

    if label_names:
        plot_confusion_matrix(
            test_metrics["confusion_matrix"], label_names, RESULT_DIR,
            title=f"{name} SVM Confusion Matrix"
        )

    joblib.dump(tfidf, MODEL_DIR / f"{name}__SVM__tfidf.joblib")
    joblib.dump(clf,   MODEL_DIR / f"{name}__SVM__model.joblib")
    log.info("SVM model saved: %s", name)

    return {"val": val_metrics, "test": test_metrics}


def main():
    TFIDF = dict(max_features=50000, ngram_range=(1,2), min_df=2, max_df=0.95, sublinear_tf=True)
    TFIDF_BANGLA = dict(max_features=30000, ngram_range=(1,2), min_df=2, max_df=0.95,
                        sublinear_tf=True, analyzer="char_wb")
    SVM = dict(C=1.0, max_iter=2000, random_state=SEED)

    nyc  = ROOT / "data" / "processed" / "nyc311"
    bang = ROOT / "data" / "processed" / "banglapsg"

    all_results = {}
    all_results["nyc311_category"] = run_experiment(
        "nyc311__category", nyc/"train.csv", nyc/"val.csv", nyc/"test.csv",
        "complaint_text", "category_id", TFIDF, SVM)
    all_results["nyc311_urgency_proxy"] = run_experiment(
        "nyc311__urgency_proxy", nyc/"train.csv", nyc/"val.csv", nyc/"test.csv",
        "complaint_text", "urgency_id", TFIDF, dict(C=1.0, max_iter=2000, random_state=SEED))
    all_results["banglapsg_category"] = run_experiment(
        "banglapsg__category", bang/"train.csv", bang/"val.csv", bang/"test.csv",
        "grievance_text", "category_id", TFIDF_BANGLA, SVM)
    all_results["banglapsg_severity"] = run_experiment(
        "banglapsg__severity", bang/"train.csv", bang/"val.csv", bang/"test.csv",
        "grievance_text", "severity_id", TFIDF_BANGLA, SVM)

    summary = {
        exp: {
            "val_acc": r["val"]["accuracy"], "val_f1": r["val"]["macro_f1"],
            "test_acc": r["test"]["accuracy"], "test_f1": r["test"]["macro_f1"],
        }
        for exp, r in all_results.items()
    }
    with open(RESULT_DIR / "SVM_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSVM SUMMARY")
    for exp, s in summary.items():
        print(f"\n{exp}")
        print(f"  Val  -> Acc: {s['val_acc']:.4f} | Macro-F1: {s['val_f1']:.4f}")
        print(f"  Test -> Acc: {s['test_acc']:.4f} | Macro-F1: {s['test_f1']:.4f}")
    print("\n[DONE] SVM experiments complete.")


if __name__ == "__main__":
    main()

