"""
Phase 3D — Transformer Fine-Tuning (BERT-based Classification)
Fine-tunes pre-trained transformer models on complaint classification tasks.

Models used:
  - NYC 311: distilbert-base-uncased (compact, fits 4GB VRAM at batch=16, seq=128)
  - BanglaPSG: ai4bharat/indic-bert (specifically trained on Bangla/Indic languages)

Strategy:
  - Full end-to-end fine-tuning (all transformer layers + classification head)
  - FP16 mixed precision (torch.cuda.amp)
  - Warmup linear schedule
  - Early stopping on validation Macro-F1

Outputs saved to: results/bert/
"""

import os, json, time, gc
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = "results/bert"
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

def fine_tune_bert(
    train_df, val_df, test_df,
    text_col, label_col, label_names,
    experiment_name, dataset_name,
    model_name="distilbert-base-uncased",
    max_seq=128, batch_size=16,
    epochs=4, lr=2e-5, warmup_ratio=0.1,
    accumulation_steps=2,
    patience=2
):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup
    )
    from torch.cuda.amp import GradScaler, autocast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(set(train_df[label_col].tolist()))
    short_name  = model_name.split("/")[-1]
    run_name    = f"{dataset_name}__{experiment_name}__{short_name}"
    print(f"\n  Fine-tuning: {model_name}")
    print(f"  Device: {device} | Classes: {num_classes} | Seq: {max_seq} | Batch: {batch_size}")

    # ─── Tokenizer ───────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class ComplaintDataset(Dataset):
        def __init__(self, df, text_col, label_col):
            self.texts  = df[text_col].fillna("").astype(str).tolist()
            self.labels = df[label_col].tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                max_length=max_seq,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            return {
                "input_ids":      enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels":         torch.tensor(self.labels[idx], dtype=torch.long)
            }

    train_ds = ComplaintDataset(train_df, text_col, label_col)
    val_ds   = ComplaintDataset(val_df,   text_col, label_col)
    test_ds  = ComplaintDataset(test_df,  text_col, label_col)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    # ─── Model ───────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_classes,
        ignore_mismatched_sizes=True
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(train_loader) // accumulation_steps) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_f1   = 0.0
    patience_left = patience
    best_model_path = f"{MODELS_DIR}/{run_name}_best"
    history = []

    def evaluate(loader):
        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for batch in loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with autocast(enabled=device.type=="cuda"):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                pred = out.logits.argmax(dim=-1).cpu().tolist()
                preds_all.extend(pred)
                labels_all.extend(batch["labels"].tolist())
        return preds_all, labels_all

    # ─── Training Loop ────────────────────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        optimizer.zero_grad()
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            with autocast(enabled=device.type=="cuda"):
                out  = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / accumulation_steps

            scaler.scale(loss).backward()

            if (step + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            total_loss    += out.loss.item() * len(labels)
            total_correct += (out.logits.argmax(dim=-1) == labels).sum().item()
            total_samples += len(labels)

        train_acc  = total_correct / total_samples
        train_loss = total_loss / total_samples

        val_preds, val_true = evaluate(val_loader)
        val_f1  = f1_score(val_true, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(val_true, val_preds)
        elapsed = time.time() - t0

        print(f"    Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f} | {elapsed:.0f}s")
        history.append({"epoch": epoch+1, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc, "val_macro_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"    [Early stopping at epoch {epoch+1}]")
                break

    # ─── Test Evaluation ─────────────────────────────────────────────────────
    print(f"  Loading best model from {best_model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(best_model_path, ignore_mismatched_sizes=True).to(device)
    model.eval()

    test_preds, test_true = evaluate(test_loader)
    val_metrics  = compute_metrics(val_true,  val_preds,  label_names)
    test_metrics = compute_metrics(test_true, test_preds, label_names)

    print(f"\n  *** Best Val  Macro-F1: {best_val_f1:.4f}")
    print(f"  *** Test Results: Acc={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f}")

    # Save results
    result = {"val": val_metrics, "test": test_metrics, "training_history": history}
    with open(f"{RESULTS_DIR}/{run_name}_results.json", "w") as f:
        json.dump(result, f, indent=2)

    with open(f"{RESULTS_DIR}/{run_name}_report.txt", "w") as f:
        f.write(f"=== {run_name} ===\n\n")
        f.write("VALIDATION METRICS:\n")
        for k in ["accuracy","macro_precision","macro_recall","macro_f1","weighted_f1"]:
            f.write(f"  {k}: {val_metrics[k]:.4f}\n")
        f.write("\nVALIDATION CLASSIFICATION REPORT:\n")
        f.write(val_metrics["classification_report"])
        f.write("\n\nTEST METRICS:\n")
        for k in ["accuracy","macro_precision","macro_recall","macro_f1","weighted_f1"]:
            f.write(f"  {k}: {test_metrics[k]:.4f}\n")
        f.write("\nTEST CLASSIFICATION REPORT:\n")
        f.write(test_metrics["classification_report"])

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, best_model_path


def run_all_bert():
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory//1024**2} MB")

    all_results = {}

    # ── NYC 311 — Agency Routing ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("BERT EXPERIMENT 1: NYC 311 — Agency Routing (14 classes) — distilbert-base-uncased")
    nyc_train = pd.read_csv("data/processed/nyc311/train.csv")
    nyc_val   = pd.read_csv("data/processed/nyc311/val.csv")
    nyc_test  = pd.read_csv("data/processed/nyc311/test.csv")
    with open("data/processed/nyc311/agency_classes.json") as f:
        nyc_agencies = json.load(f)
    agency_names = [nyc_agencies[str(i)] for i in range(len(nyc_agencies))]

    res1, _ = fine_tune_bert(
        nyc_train, nyc_val, nyc_test,
        text_col="complaint_text_clean", label_col="agency_id",
        label_names=agency_names,
        experiment_name="agency_routing", dataset_name="nyc311",
        model_name="distilbert-base-uncased",
        max_seq=128, batch_size=16, epochs=5, lr=2e-5, patience=2
    )
    all_results["nyc311_agency_routing_distilbert"] = res1

    # ── NYC 311 — Urgency ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("BERT EXPERIMENT 2: NYC 311 — Urgency Proxy (3 classes) — distilbert-base-uncased")
    with open("data/processed/nyc311/urgency_classes.json") as f:
        nyc_urgency = json.load(f)
    urg_names = [nyc_urgency[str(i)] for i in range(len(nyc_urgency))]

    res2, _ = fine_tune_bert(
        nyc_train, nyc_val, nyc_test,
        text_col="complaint_text_clean", label_col="urgency_id",
        label_names=urg_names,
        experiment_name="urgency_proxy", dataset_name="nyc311",
        model_name="distilbert-base-uncased",
        max_seq=128, batch_size=16, epochs=4, lr=2e-5, patience=2
    )
    all_results["nyc311_urgency_proxy_distilbert"] = res2

    # ── BanglaPSG — Category (IndicBERT) ────────────────────────────────────
    print("\n" + "=" * 60)
    print("BERT EXPERIMENT 3: BanglaPSG — Category (6 classes) — ai4bharat/indic-bert")
    b_train = pd.read_csv("data/processed/banglapsg/train.csv")
    b_val   = pd.read_csv("data/processed/banglapsg/val.csv")
    b_test  = pd.read_csv("data/processed/banglapsg/test.csv")
    with open("data/processed/banglapsg/category_classes.json", encoding="utf-8") as f:
        b_cats = json.load(f)
    with open("data/processed/banglapsg/severity_classes.json", encoding="utf-8") as f:
        b_sevs = json.load(f)
    cat_names = [b_cats[str(i)] for i in range(len(b_cats))]
    sev_names = [b_sevs[str(i)] for i in range(len(b_sevs))]

    res3, _ = fine_tune_bert(
        b_train, b_val, b_test,
        text_col="grievance_text_clean", label_col="category_id",
        label_names=cat_names,
        experiment_name="category_classification", dataset_name="banglapsg",
        model_name="ai4bharat/indic-bert",
        max_seq=128, batch_size=16, epochs=5, lr=3e-5, patience=2
    )
    all_results["banglapsg_category_indicbert"] = res3

    # ── BanglaPSG — Severity (IndicBERT) ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("BERT EXPERIMENT 4: BanglaPSG — Severity (3 classes, Human-Annotated) — ai4bharat/indic-bert")
    res4, _ = fine_tune_bert(
        b_train, b_val, b_test,
        text_col="grievance_text_clean", label_col="severity_id",
        label_names=sev_names,
        experiment_name="severity_classification", dataset_name="banglapsg",
        model_name="ai4bharat/indic-bert",
        max_seq=128, batch_size=16, epochs=5, lr=3e-5, patience=2
    )
    all_results["banglapsg_severity_indicbert"] = res4

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("BERT FINE-TUNING SUMMARY (Test Set)")
    print("=" * 60)
    fmt = "{:<55} {:>8} {:>10}"
    print(fmt.format("Experiment", "Acc", "Macro-F1"))
    print("-" * 75)
    for exp, r in all_results.items():
        print(fmt.format(exp, f"{r['test']['accuracy']:.4f}", f"{r['test']['macro_f1']:.4f}"))

    with open(f"{RESULTS_DIR}/bert_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] All BERT results saved to: {RESULTS_DIR}/")

if __name__ == "__main__":
    run_all_bert()

