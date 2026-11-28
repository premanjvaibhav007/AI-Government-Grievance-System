"""
ml/category/train_indicbert.py
================================
Transformer-based fine-tuning:
  1. NYC 311 (English)  -> distilbert-base-uncased
  2. BanglaPSG (Bangla) -> ai4bharat/indic-bert (supports 12 Indic languages incl. Bangla)

Features:
- PyTorch AMP (fp16) for RTX 3050 4GB VRAM
- Gradient accumulation steps = 2
- Batch size = 16, Max length = 128
- AdamW optimizer with linear warmup scheduler
- Early stopping on validation macro-F1
- Saves best checkpoint, tokenizer, label maps, and full evaluation metrics
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ml.evaluation.metrics import compute_metrics, save_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

MODEL_DIR  = ROOT / "ml" / "saved_models"
RESULT_DIR = ROOT / "results" / "bert"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GrievanceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_epoch(model, loader, optimizer, scheduler, scaler, grad_accum=2):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        if torch.cuda.is_available():
            with torch.amp.autocast("cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

        total_loss += loss.item() * grad_accum * len(labels)

    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    preds, trues, probs_list = [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            if torch.cuda.is_available():
                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            trues.extend(labels.cpu().tolist())
            probs_list.extend(probs.cpu().tolist())

    return np.array(trues), np.array(preds), np.array(probs_list)


def run_experiment(
    exp_name: str,
    model_name: str,
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    text_col: str,
    label_col: str,
    batch_size: int = 16,
    max_len: int = 128,
    epochs: int = 5,
    lr: float = 2e-5,
    patience: int = 2,
    grad_accum: int = 2
):
    log.info("\n" + "=" * 60)
    log.info("Transformer Experiment: %s (%s)", exp_name, model_name)
    log.info("=" * 60)

    train = pd.read_csv(train_csv, encoding="utf-8").dropna(subset=[text_col, label_col])
    val   = pd.read_csv(val_csv,   encoding="utf-8").dropna(subset=[text_col, label_col])
    test  = pd.read_csv(test_csv,  encoding="utf-8").dropna(subset=[text_col, label_col])

    y_train = train[label_col].values.astype(int)
    y_val   = val[label_col].values.astype(int)
    y_test  = test[label_col].values.astype(int)
    num_classes = int(y_train.max()) + 1

    # Load label names
    lmap_path = train_csv.parent / f"{label_col.replace('_id','')}_label_map.json"
    label_names = None
    if lmap_path.exists():
        with open(lmap_path, "r", encoding="utf-8") as f:
            lm = json.load(f)
        label_names = [lm[str(i)] for i in range(num_classes)]

    log.info("Loading Tokenizer: %s ...", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    log.info("Preparing datasets (max_len=%d) ...", max_len)
    train_ds = GrievanceDataset(train[text_col].astype(str), y_train, tokenizer, max_len)
    val_ds   = GrievanceDataset(val[text_col].astype(str),   y_val,   tokenizer, max_len)
    test_ds  = GrievanceDataset(test[text_col].astype(str),  y_test,  tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    log.info("Loading Sequence Classification Model: %s (classes=%d) ...", model_name, num_classes)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    config = AutoConfig.from_pretrained(model_name, num_labels=num_classes)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(train_loader) // grad_accum) * epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_val_f1 = -1.0
    best_model_dir = MODEL_DIR / f"{exp_name}__best"
    no_improve = 0

    log.info("Starting training: %d epochs on %s", epochs, DEVICE)
    for epoch in range(1, epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, scaler, grad_accum=grad_accum)
        y_true_v, y_pred_v, _ = evaluate(model, val_loader)

        from sklearn.metrics import accuracy_score, f1_score
        val_acc = accuracy_score(y_true_v, y_pred_v)
        val_f1  = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        elapsed = time.time() - t0

        log.info("Epoch %02d/%02d | Loss: %.4f | Val Acc: %.4f | Val Macro-F1: %.4f [%.1fs]",
                 epoch, epochs, train_loss, val_acc, val_f1, elapsed)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve = 0
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)
            log.info("--> Saved new best model checkpoint to %s", best_model_dir)
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping triggered at epoch %d", epoch)
                break

    # Load best checkpoint for final evaluation
    log.info("Reloading best checkpoint from %s for test set evaluation...", best_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(DEVICE)

    y_true_v, y_pred_v, val_probs  = evaluate(model, val_loader)
    y_true_t, y_pred_t, test_probs = evaluate(model, test_loader)

    val_metrics  = compute_metrics(y_true_v.tolist(), y_pred_v.tolist(), label_names, split="val")
    test_metrics = compute_metrics(y_true_t.tolist(), y_pred_t.tolist(), label_names, split="test")

    save_metrics(val_metrics,  RESULT_DIR, prefix=f"{exp_name}__BERT__val")
    save_metrics(test_metrics, RESULT_DIR, prefix=f"{exp_name}__BERT__test")

    if label_names:
        plot_confusion_matrix(test_metrics["confusion_matrix"], label_names, RESULT_DIR,
                              title=f"{exp_name} BERT Confusion Matrix")

    # Save predicted probabilities for hybrid ensemble
    np.save(MODEL_DIR / f"{exp_name}__bert_val_probs.npy", val_probs)
    np.save(MODEL_DIR / f"{exp_name}__bert_test_probs.npy", test_probs)

    return {"val": val_metrics, "test": test_metrics}


def main():
    nyc  = ROOT / "data" / "processed" / "nyc311"
    bang = ROOT / "data" / "processed" / "banglapsg"

    all_results = {}

    # 1. NYC 311 Category (distilbert-base-uncased)
    nyc_cat_test_file = RESULT_DIR / "nyc311__category__BERT__test_metrics.json"
    nyc_cat_val_file  = RESULT_DIR / "nyc311__category__BERT__val_metrics.json"
    if nyc_cat_test_file.exists() and nyc_cat_val_file.exists():
        log.info("NYC 311 Category transformer already trained. Loading saved metrics.")
        with open(nyc_cat_val_file) as f: v_m = json.load(f)
        with open(nyc_cat_test_file) as f: t_m = json.load(f)
        all_results["nyc311_category"] = {"val": v_m, "test": t_m}
    else:
        all_results["nyc311_category"] = run_experiment(
            exp_name="nyc311__category",
            model_name="distilbert-base-uncased",
            train_csv=nyc / "train.csv",
            val_csv=nyc / "val.csv",
            test_csv=nyc / "test.csv",
            text_col="complaint_text",
            label_col="category_id",
            batch_size=16,
            max_len=128,
            epochs=4,
            lr=2e-5,
            patience=2
        )

    # 2. NYC 311 Urgency Proxy (distilbert-base-uncased)
    nyc_urg_test_file = RESULT_DIR / "nyc311__urgency_proxy__BERT__test_metrics.json"
    nyc_urg_val_file  = RESULT_DIR / "nyc311__urgency_proxy__BERT__val_metrics.json"
    if nyc_urg_test_file.exists() and nyc_urg_val_file.exists():
        log.info("NYC 311 Urgency Proxy transformer already trained. Loading saved metrics.")
        with open(nyc_urg_val_file) as f: v_m = json.load(f)
        with open(nyc_urg_test_file) as f: t_m = json.load(f)
        all_results["nyc311_urgency_proxy"] = {"val": v_m, "test": t_m}
    else:
        all_results["nyc311_urgency_proxy"] = run_experiment(
            exp_name="nyc311__urgency_proxy",
            model_name="distilbert-base-uncased",
            train_csv=nyc / "train.csv",
            val_csv=nyc / "val.csv",
            test_csv=nyc / "test.csv",
            text_col="complaint_text",
            label_col="urgency_id",
            batch_size=16,
            max_len=64,
            epochs=3,
            lr=2e-5,
            patience=2
        )

    # 3. BanglaPSG Category (sagorsarker/bangla-bert-base)
    all_results["banglapsg_category"] = run_experiment(
        exp_name="banglapsg__category",
        model_name="sagorsarker/bangla-bert-base",
        train_csv=bang / "train.csv",
        val_csv=bang / "val.csv",
        test_csv=bang / "test.csv",
        text_col="grievance_text",
        label_col="category_id",
        batch_size=8,
        max_len=128,
        epochs=4,
        lr=2e-5,
        patience=2,
        grad_accum=4
    )

    # 4. BanglaPSG Severity (sagorsarker/bangla-bert-base)
    all_results["banglapsg_severity"] = run_experiment(
        exp_name="banglapsg__severity",
        model_name="sagorsarker/bangla-bert-base",
        train_csv=bang / "train.csv",
        val_csv=bang / "val.csv",
        test_csv=bang / "test.csv",
        text_col="grievance_text",
        label_col="severity_id",
        batch_size=8,
        max_len=128,
        epochs=4,
        lr=2e-5,
        patience=2,
        grad_accum=4
    )

    summary = {
        exp: {
            "val_acc": r["val"]["accuracy"], "val_f1": r["val"]["macro_f1"],
            "test_acc": r["test"]["accuracy"], "test_f1": r["test"]["macro_f1"],
        }
        for exp, r in all_results.items()
    }
    with open(RESULT_DIR / "BERT_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nBERT / TRANSFORMER SUMMARY")
    for exp, s in summary.items():
        print(f"\n{exp}")
        print(f"  Val  Acc={s['val_acc']:.4f}  F1={s['val_f1']:.4f}")
        print(f"  Test Acc={s['test_acc']:.4f}  F1={s['test_f1']:.4f}")
    print("\n[DONE] Transformer experiments complete.")


if __name__ == "__main__":
    main()
