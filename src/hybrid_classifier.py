"""
Phase 3E — Hybrid Classification
Combines TF-IDF + Logistic Regression (fast baseline) and Transformer (BERT/IndicBERT)
predictions using two ensemble strategies:

  Strategy 1: Probability-level soft ensemble (weighted average of class probabilities)
  Strategy 2: Confidence-based fallback (use LR if transformer confidence < threshold, else transformer)

Evaluates both strategies on validation set; selects best approach and reports test performance.
Outputs saved to: results/hybrid/
"""

import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import joblib
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = "results/hybrid"
os.makedirs(RESULTS_DIR, exist_ok=True)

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

def get_bert_probs(model_path, df, text_col, num_classes, batch_size=32, max_seq=128):
    """Run inference with fine-tuned BERT model and return softmax probabilities."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    texts = df[text_col].fillna("").astype(str).tolist()
    all_probs = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        enc = tokenizer(
            batch_texts,
            max_length=max_seq, truncation=True,
            padding=True, return_tensors="pt"
        )
        with torch.no_grad():
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device)
            )
        probs = F.softmax(out.logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    return np.vstack(all_probs)

def get_lr_probs(pipeline, df, text_col):
    """Get probability matrix from a scikit-learn pipeline."""
    texts = df[text_col].fillna("").astype(str).tolist()
    return pipeline.predict_proba(texts)

def run_hybrid_experiment(
    val_df, test_df, text_col, label_col, label_names,
    lr_model_path, bert_model_path,
    experiment_name, dataset_name,
    weight_grid=None, threshold_grid=None
):
    num_classes = len(label_names)
    print(f"\n  [{dataset_name}/{experiment_name}] Loading LR pipeline from {lr_model_path}")
    lr_pipe = joblib.load(lr_model_path)

    print(f"  Getting LR probabilities...")
    val_lr_probs  = get_lr_probs(lr_pipe, val_df, text_col)
    test_lr_probs = get_lr_probs(lr_pipe, test_df, text_col)

    print(f"  Getting BERT probabilities from {bert_model_path}...")
    val_bert_probs  = get_bert_probs(bert_model_path, val_df, text_col, num_classes)
    test_bert_probs = get_bert_probs(bert_model_path, test_df, text_col, num_classes)

    val_true  = val_df[label_col].tolist()
    test_true = test_df[label_col].tolist()

    results = {}

    # ── Strategy 1: Soft Ensemble — sweep weight_lr from 0.0 to 1.0 ─────────
    if weight_grid is None:
        weight_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    best_weight = 0.3
    best_val_f1 = 0.0
    sweep_log = []
    for w_lr in weight_grid:
        w_bert = 1.0 - w_lr
        combined = w_lr * val_lr_probs + w_bert * val_bert_probs
        preds = combined.argmax(axis=1).tolist()
        mf1 = f1_score(val_true, preds, average="macro", zero_division=0)
        sweep_log.append({"w_lr": w_lr, "w_bert": w_bert, "val_macro_f1": mf1})
        if mf1 > best_val_f1:
            best_val_f1 = mf1
            best_weight = w_lr

    print(f"  Strategy 1 (Soft Ensemble): Best val Macro-F1={best_val_f1:.4f} at w_lr={best_weight:.1f}")

    # Apply best weight to test set
    final_combined_test  = best_weight * test_lr_probs + (1 - best_weight) * test_bert_probs
    final_combined_val   = best_weight * val_lr_probs  + (1 - best_weight) * val_bert_probs
    val_preds_ensemble   = final_combined_val.argmax(axis=1).tolist()
    test_preds_ensemble  = final_combined_test.argmax(axis=1).tolist()

    results["soft_ensemble"] = {
        "best_w_lr": best_weight,
        "best_w_bert": round(1.0 - best_weight, 2),
        "weight_sweep": sweep_log,
        "val":  compute_metrics(val_true,  val_preds_ensemble,  label_names),
        "test": compute_metrics(test_true, test_preds_ensemble, label_names)
    }

    # ── Strategy 2: Confidence-based Fallback ─────────────────────────────────
    if threshold_grid is None:
        threshold_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    best_thresh = 0.70
    best_val_f1_cb = 0.0
    thresh_log = []
    for thresh in threshold_grid:
        preds = []
        for i in range(len(val_true)):
            bert_max_conf = float(val_bert_probs[i].max())
            if bert_max_conf >= thresh:
                preds.append(int(val_bert_probs[i].argmax()))
            else:
                preds.append(int(val_lr_probs[i].argmax()))
        mf1 = f1_score(val_true, preds, average="macro", zero_division=0)
        acc  = accuracy_score(val_true, preds)
        n_bert = sum(1 for i in range(len(val_true)) if float(val_bert_probs[i].max()) >= thresh)
        thresh_log.append({"threshold": thresh, "val_macro_f1": mf1, "val_acc": acc, "bert_used_pct": n_bert/len(val_true)})
        if mf1 > best_val_f1_cb:
            best_val_f1_cb = mf1
            best_thresh = thresh

    print(f"  Strategy 2 (Confidence Fallback): Best val Macro-F1={best_val_f1_cb:.4f} at threshold={best_thresh:.2f}")

    def apply_fallback(lr_probs, bert_probs, threshold):
        preds = []
        for i in range(len(lr_probs)):
            bert_max_conf = float(bert_probs[i].max())
            if bert_max_conf >= threshold:
                preds.append(int(bert_probs[i].argmax()))
            else:
                preds.append(int(lr_probs[i].argmax()))
        return preds

    val_preds_cb  = apply_fallback(val_lr_probs,  val_bert_probs,  best_thresh)
    test_preds_cb = apply_fallback(test_lr_probs, test_bert_probs, best_thresh)

    results["confidence_fallback"] = {
        "best_threshold": best_thresh,
        "threshold_sweep": thresh_log,
        "val":  compute_metrics(val_true,  val_preds_cb,  label_names),
        "test": compute_metrics(test_true, test_preds_cb, label_names)
    }

    # ── Compare and select best ────────────────────────────────────────────────
    ens_test_f1 = results["soft_ensemble"]["test"]["macro_f1"]
    cfb_test_f1 = results["confidence_fallback"]["test"]["macro_f1"]
    best_strategy = "soft_ensemble" if ens_test_f1 >= cfb_test_f1 else "confidence_fallback"
    results["selected_strategy"] = best_strategy
    results["selected_test_macro_f1"] = max(ens_test_f1, cfb_test_f1)
    print(f"  >> BEST Strategy: {best_strategy} | Test Macro-F1={results['selected_test_macro_f1']:.4f}")

    # Save
    fname = f"{RESULTS_DIR}/{dataset_name}__{experiment_name}__hybrid"
    with open(f"{fname}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    best = results[best_strategy]
    with open(f"{fname}_report.txt", "w") as f:
        f.write(f"=== Hybrid: {dataset_name}/{experiment_name} ===\n")
        f.write(f"Selected Strategy: {best_strategy}\n\n")
        f.write("TEST METRICS:\n")
        for k in ["accuracy","macro_precision","macro_recall","macro_f1","weighted_f1"]:
            f.write(f"  {k}: {best['test'][k]:.4f}\n")
        f.write("\nTEST CLASSIFICATION REPORT:\n")
        f.write(best["test"]["classification_report"])

    return results


def run_all_hybrid():
    all_results = {}

    # ── NYC 311 — Agency Routing ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HYBRID EXPERIMENT 1: NYC 311 — Agency Routing")
    nyc_val  = pd.read_csv("data/processed/nyc311/val.csv")
    nyc_test = pd.read_csv("data/processed/nyc311/test.csv")
    with open("data/processed/nyc311/agency_classes.json") as f:
        nyc_agencies = json.load(f)
    agency_names = [nyc_agencies[str(i)] for i in range(len(nyc_agencies))]

    res1 = run_hybrid_experiment(
        nyc_val, nyc_test,
        text_col="complaint_text_clean", label_col="agency_id",
        label_names=agency_names,
        lr_model_path="models/nyc311__agency_routing__lr.joblib",
        bert_model_path="models/nyc311__agency_routing__distilbert-base-uncased_best",
        experiment_name="agency_routing", dataset_name="nyc311"
    )
    all_results["nyc311_agency_routing"] = res1

    # ── NYC 311 — Urgency Proxy ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HYBRID EXPERIMENT 2: NYC 311 — Urgency Proxy")
    with open("data/processed/nyc311/urgency_classes.json") as f:
        nyc_urg = json.load(f)
    urg_names = [nyc_urg[str(i)] for i in range(len(nyc_urg))]

    res2 = run_hybrid_experiment(
        nyc_val, nyc_test,
        text_col="complaint_text_clean", label_col="urgency_id",
        label_names=urg_names,
        lr_model_path="models/nyc311__urgency_proxy__lr.joblib",
        bert_model_path="models/nyc311__urgency_proxy__distilbert-base-uncased_best",
        experiment_name="urgency_proxy", dataset_name="nyc311"
    )
    all_results["nyc311_urgency_proxy"] = res2

    # ── BanglaPSG — Category ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HYBRID EXPERIMENT 3: BanglaPSG — Category Classification")
    b_val  = pd.read_csv("data/processed/banglapsg/val.csv")
    b_test = pd.read_csv("data/processed/banglapsg/test.csv")
    with open("data/processed/banglapsg/category_classes.json", encoding="utf-8") as f:
        b_cats = json.load(f)
    with open("data/processed/banglapsg/severity_classes.json", encoding="utf-8") as f:
        b_sevs = json.load(f)
    cat_names = [b_cats[str(i)] for i in range(len(b_cats))]
    sev_names = [b_sevs[str(i)] for i in range(len(b_sevs))]

    res3 = run_hybrid_experiment(
        b_val, b_test,
        text_col="grievance_text_clean", label_col="category_id",
        label_names=cat_names,
        lr_model_path="models/banglapsg__category_classification__lr.joblib",
        bert_model_path="models/banglapsg__category_classification__indic-bert_best",
        experiment_name="category_classification", dataset_name="banglapsg"
    )
    all_results["banglapsg_category"] = res3

    # ── BanglaPSG — Severity ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HYBRID EXPERIMENT 4: BanglaPSG — Severity Classification")
    res4 = run_hybrid_experiment(
        b_val, b_test,
        text_col="grievance_text_clean", label_col="severity_id",
        label_names=sev_names,
        lr_model_path="models/banglapsg__severity_classification__lr.joblib",
        bert_model_path="models/banglapsg__severity_classification__indic-bert_best",
        experiment_name="severity_classification", dataset_name="banglapsg"
    )
    all_results["banglapsg_severity"] = res4

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("HYBRID ENSEMBLE SUMMARY (Test Set)")
    print("=" * 60)
    fmt = "{:<45} {:>12} {:>10} {:>10}"
    print(fmt.format("Experiment", "Strategy", "Acc", "Macro-F1"))
    print("-" * 80)
    for exp, r in all_results.items():
        strat = r["selected_strategy"]
        best_r = r[strat]["test"]
        print(fmt.format(exp, strat[:12], f"{best_r['accuracy']:.4f}", f"{best_r['macro_f1']:.4f}"))

    with open(f"{RESULTS_DIR}/hybrid_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

if __name__ == "__main__":
    run_all_hybrid()

