"""
Phase 3B — Traditional ML Baselines
Trains, evaluates and saves:
  A. TF-IDF + Logistic Regression
  B. TF-IDF + Linear SVM (LinearSVC with CalibratedClassifierCV for probabilities)

Evaluated on:
  - NYC 311: agency_name classification (14 classes)
  - BanglaPSG: category classification (6 classes) + severity classification (3 classes)

Metrics: Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix
Outputs saved to: results/baselines/
"""

import os, json, time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = "results/baselines"
MODELS_DIR  = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def compute_metrics(y_true, y_pred, label_names=None):
    return {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "macro_precision":   float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":      float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1":          float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1":       float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix":  confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=label_names, zero_division=0)
    }

def build_lr_pipeline(max_features=50000, ngram_range=(1,2)):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b"
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=-1,
            random_state=42
        ))
    ])

def build_svm_pipeline(max_features=50000, ngram_range=(1,2)):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b"
        )),
        ("clf", CalibratedClassifierCV(
            LinearSVC(max_iter=3000, C=1.0, random_state=42),
            cv=3
        ))
    ])

def train_and_evaluate(
    train_df, val_df, test_df,
    text_col, label_col, label_names,
    experiment_name, dataset_name
):
    X_train = train_df[text_col].fillna("").astype(str).tolist()
    y_train = train_df[label_col].tolist()
    X_val   = val_df[text_col].fillna("").astype(str).tolist()
    y_val   = val_df[label_col].tolist()
    X_test  = test_df[text_col].fillna("").astype(str).tolist()
    y_test  = test_df[label_col].tolist()

    results = {}

    for model_name, pipeline_fn in [("lr", build_lr_pipeline), ("svm", build_svm_pipeline)]:
        full_name = f"{dataset_name}__{experiment_name}__{model_name}"
        print(f"\n  [{full_name}] Training ...", flush=True)
        pipe = pipeline_fn()
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - t0

        # Val metrics
        y_val_pred = pipe.predict(X_val)
        val_metrics = compute_metrics(y_val, y_val_pred, label_names)
        val_metrics["train_time_sec"] = round(train_time, 2)

        # Test metrics
        y_test_pred = pipe.predict(X_test)
        test_metrics = compute_metrics(y_test, y_test_pred, label_names)

        results[model_name] = {
            "val": val_metrics,
            "test": test_metrics
        }

        # Print summary
        print(f"    Val  — Acc: {val_metrics['accuracy']:.4f} | Macro-F1: {val_metrics['macro_f1']:.4f} | Macro-P: {val_metrics['macro_precision']:.4f} | Macro-R: {val_metrics['macro_recall']:.4f}")
        print(f"    Test — Acc: {test_metrics['accuracy']:.4f} | Macro-F1: {test_metrics['macro_f1']:.4f} | Macro-P: {test_metrics['macro_precision']:.4f} | Macro-R: {test_metrics['macro_recall']:.4f}")
        print(f"    Train time: {train_time:.2f}s")

        # Save pipeline
        model_path = f"{MODELS_DIR}/{full_name}.joblib"
        joblib.dump(pipe, model_path)

        # Save full classification report
        report_path = f"{RESULTS_DIR}/{full_name}_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"=== {full_name} ===\n\n")
            f.write("VALIDATION METRICS:\n")
            f.write(f"  Accuracy:        {val_metrics['accuracy']:.4f}\n")
            f.write(f"  Macro-Precision: {val_metrics['macro_precision']:.4f}\n")
            f.write(f"  Macro-Recall:    {val_metrics['macro_recall']:.4f}\n")
            f.write(f"  Macro-F1:        {val_metrics['macro_f1']:.4f}\n")
            f.write(f"  Weighted-F1:     {val_metrics['weighted_f1']:.4f}\n\n")
            f.write("VALIDATION CLASSIFICATION REPORT:\n")
            f.write(val_metrics["classification_report"])
            f.write("\n\nTEST METRICS:\n")
            f.write(f"  Accuracy:        {test_metrics['accuracy']:.4f}\n")
            f.write(f"  Macro-Precision: {test_metrics['macro_precision']:.4f}\n")
            f.write(f"  Macro-Recall:    {test_metrics['macro_recall']:.4f}\n")
            f.write(f"  Macro-F1:        {test_metrics['macro_f1']:.4f}\n")
            f.write(f"  Weighted-F1:     {test_metrics['weighted_f1']:.4f}\n\n")
            f.write("TEST CLASSIFICATION REPORT:\n")
            f.write(test_metrics["classification_report"])

    # Save JSON results
    json_path = f"{RESULTS_DIR}/{dataset_name}__{experiment_name}_results.json"
    with open(json_path, "w") as f:
        json.dump({
            "dataset": dataset_name,
            "experiment": experiment_name,
            "text_col": text_col,
            "label_col": label_col,
            "num_classes": len(set(label_names)) if label_names else "?",
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "results": results
        }, f, indent=2)

    return results

def run_all_baselines():
    all_results = {}

    # ── NYC 311 — Agency Routing ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: NYC 311 — Agency Routing Classification")
    print("=" * 60)
    nyc_train = pd.read_csv("data/processed/nyc311/train.csv")
    nyc_val   = pd.read_csv("data/processed/nyc311/val.csv")
    nyc_test  = pd.read_csv("data/processed/nyc311/test.csv")
    with open("data/processed/nyc311/agency_classes.json") as f:
        nyc_agencies = json.load(f)
    agency_names = [nyc_agencies[str(i)] for i in range(len(nyc_agencies))]

    res_nyc_agency = train_and_evaluate(
        nyc_train, nyc_val, nyc_test,
        text_col="complaint_text_clean",
        label_col="agency_id",
        label_names=agency_names,
        experiment_name="agency_routing",
        dataset_name="nyc311"
    )
    all_results["nyc311_agency_routing"] = res_nyc_agency

    # ── NYC 311 — Urgency Proxy ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: NYC 311 — Urgency Proxy Classification (3-class)")
    print("=" * 60)
    with open("data/processed/nyc311/urgency_classes.json") as f:
        nyc_urgency = json.load(f)
    urgency_names = [nyc_urgency[str(i)] for i in range(len(nyc_urgency))]

    res_nyc_urgency = train_and_evaluate(
        nyc_train, nyc_val, nyc_test,
        text_col="complaint_text_clean",
        label_col="urgency_id",
        label_names=urgency_names,
        experiment_name="urgency_proxy",
        dataset_name="nyc311"
    )
    all_results["nyc311_urgency_proxy"] = res_nyc_urgency

    # ── BanglaPSG — Category Classification ───────────────────────────────────
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: BanglaPSG — Category Classification (6-class)")
    print("=" * 60)
    b_train = pd.read_csv("data/processed/banglapsg/train.csv")
    b_val   = pd.read_csv("data/processed/banglapsg/val.csv")
    b_test  = pd.read_csv("data/processed/banglapsg/test.csv")
    with open("data/processed/banglapsg/category_classes.json", encoding="utf-8") as f:
        b_cats = json.load(f)
    with open("data/processed/banglapsg/severity_classes.json", encoding="utf-8") as f:
        b_sevs = json.load(f)
    cat_names = [b_cats[str(i)] for i in range(len(b_cats))]
    sev_names = [b_sevs[str(i)] for i in range(len(b_sevs))]

    res_b_cat = train_and_evaluate(
        b_train, b_val, b_test,
        text_col="grievance_text_clean",
        label_col="category_id",
        label_names=cat_names,
        experiment_name="category_classification",
        dataset_name="banglapsg"
    )
    all_results["banglapsg_category"] = res_b_cat

    # ── BanglaPSG — Severity Classification (Gold Standard) ───────────────────
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: BanglaPSG — Severity Classification (3-class, Human-Annotated)")
    print("=" * 60)
    res_b_sev = train_and_evaluate(
        b_train, b_val, b_test,
        text_col="grievance_text_clean",
        label_col="severity_id",
        label_names=sev_names,
        experiment_name="severity_classification",
        dataset_name="banglapsg"
    )
    all_results["banglapsg_severity"] = res_b_sev

    # ── Summary Report ─────────────────────────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("BASELINE SUMMARY (Test Set Results)")
    print("=" * 60)
    fmt = "{:<45} {:>8} {:>10}"
    print(fmt.format("Experiment", "Acc", "Macro-F1"))
    print("-" * 65)
    for exp, models in all_results.items():
        for mname, res in models.items():
            label = f"{exp} [{mname.upper()}]"
            acc = res["test"]["accuracy"]
            mf1 = res["test"]["macro_f1"]
            print(fmt.format(label, f"{acc:.4f}", f"{mf1:.4f}"))

    with open(f"{RESULTS_DIR}/baseline_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] All baseline results saved to: {RESULTS_DIR}/")

if __name__ == "__main__":
    run_all_baselines()

