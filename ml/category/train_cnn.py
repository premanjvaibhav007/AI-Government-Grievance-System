"""
ml/category/train_cnn.py
=========================
1D-CNN text classifier (multi-kernel) for all four experiments.
Architecture: Embedding → [Conv1D(k=3), Conv1D(k=4), Conv1D(k=5)] → MaxPool → Concat → Dropout → FC

Requirements: torch, numpy, pandas, scikit-learn
"""

import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ml.evaluation.metrics import compute_metrics, save_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MODEL_DIR  = ROOT / "ml" / "saved_models"
RESULT_DIR = ROOT / "results" / "cnn"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("Device: %s", DEVICE)


# ──────────────────────────────────────────────────────────────────────────────
# Vocabulary builder
# ──────────────────────────────────────────────────────────────────────────────
class Vocabulary:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 50000, min_freq: int = 2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}

    def build(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(str(text).lower().split())
        # Sort by frequency descending
        vocab = [w for w, c in counter.most_common(self.max_size - 2)
                 if c >= self.min_freq]
        for word in vocab:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx]  = word
        log.info("Vocabulary size: %d", len(self.word2idx))
        return self

    def encode(self, text: str, max_len: int) -> list:
        tokens = str(text).lower().split()[:max_len]
        ids    = [self.word2idx.get(t, 1) for t in tokens]
        # Pad or truncate
        ids = ids + [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocabulary, max_len: int):
        self.data   = [torch.tensor(vocab.encode(t, max_len), dtype=torch.long) for t in texts]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, kernel_sizes,
                 num_classes, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout  = nn.Dropout(dropout)
        self.fc       = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x).permute(0, 2, 1)   # (batch, embed_dim, seq_len)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))                   # (batch, num_filters, L)
            p = F.max_pool1d(c, c.size(2)).squeeze(2)  # (batch, num_filters)
            pooled.append(p)
        cat = torch.cat(pooled, dim=1)              # (batch, num_filters * n_kernels)
        out = self.dropout(cat)
        return self.fc(out)


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


def eval_epoch(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            logits = model(X)
            preds.extend(logits.argmax(1).cpu().tolist())
            trues.extend(y.tolist())
    return np.array(trues), np.array(preds)


def run_experiment(name, train_csv, val_csv, test_csv,
                   text_col, label_col,
                   max_vocab=50000, max_len=128, embed_dim=128,
                   num_filters=128, kernel_sizes=(3,4,5),
                   dropout=0.5, batch_size=64, epochs=15, lr=1e-3, patience=3):
    log.info("\n" + "="*60)
    log.info("CNN Experiment: %s", name)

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
        with open(lmap_path) as f:
            lm = json.load(f)
        label_names = [lm[str(i)] for i in range(num_classes)]

    # Build vocab on TRAIN only
    vocab = Vocabulary(max_size=max_vocab, min_freq=2)
    vocab.build(train[text_col].astype(str).tolist())

    train_ds = TextDataset(train[text_col].tolist(), y_train, vocab, max_len)
    val_ds   = TextDataset(val[text_col].tolist(),   y_val,   vocab, max_len)
    test_ds  = TextDataset(test[text_col].tolist(),  y_test,  vocab, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    model = MultiKernelCNN(
        vocab_size=len(vocab), embed_dim=embed_dim,
        num_filters=num_filters, kernel_sizes=kernel_sizes,
        num_classes=num_classes, dropout=dropout
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=1, factor=0.5)

    best_val_f1 = -1
    no_improve  = 0
    best_state  = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
        y_true_v, y_pred_v    = eval_epoch(model, val_loader)
        from sklearn.metrics import f1_score
        val_f1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        scheduler.step(val_f1)

        log.info("Epoch %02d/%02d | loss=%.4f acc=%.4f val_f1=%.4f [%.1fs]",
                 epoch, epochs, train_loss, train_acc, val_f1, time.time()-t0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve  = 0
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping at epoch %d", epoch)
                break

    # Restore best weights
    model.load_state_dict(best_state)

    # Final evaluation
    y_true_v, y_pred_v = eval_epoch(model, val_loader)
    y_true_t, y_pred_t = eval_epoch(model, test_loader)

    val_metrics  = compute_metrics(y_true_v.tolist(), y_pred_v.tolist(), label_names, "val")
    test_metrics = compute_metrics(y_true_t.tolist(), y_pred_t.tolist(), label_names, "test")

    save_metrics(val_metrics,  RESULT_DIR, prefix=f"{name}__CNN__val")
    save_metrics(test_metrics, RESULT_DIR, prefix=f"{name}__CNN__test")
    if label_names:
        plot_confusion_matrix(test_metrics["confusion_matrix"], label_names,
                              RESULT_DIR, title=f"{name} CNN Confusion Matrix")

    # Save model + vocab
    model_path = MODEL_DIR / f"{name}__CNN.pt"
    torch.save({
        "model_state": best_state,
        "vocab": vocab.word2idx,
        "config": {
            "vocab_size": len(vocab), "embed_dim": embed_dim,
            "num_filters": num_filters, "kernel_sizes": list(kernel_sizes),
            "num_classes": num_classes, "max_len": max_len, "dropout": dropout
        }
    }, model_path)
    log.info("CNN model saved → %s", model_path)

    return {"val": val_metrics, "test": test_metrics}


def main():
    nyc  = ROOT / "data" / "processed" / "nyc311"
    bang = ROOT / "data" / "processed" / "banglapsg"

    all_results = {}

    all_results["nyc311_category"] = run_experiment(
        "nyc311__category",
        nyc/"train.csv", nyc/"val.csv", nyc/"test.csv",
        "complaint_text", "category_id",
        max_vocab=50000, max_len=128, embed_dim=128,
        num_filters=128, kernel_sizes=(3,4,5),
    )
    all_results["nyc311_urgency_proxy"] = run_experiment(
        "nyc311__urgency_proxy",
        nyc/"train.csv", nyc/"val.csv", nyc/"test.csv",
        "complaint_text", "urgency_id",
        max_vocab=50000, max_len=64,
    )
    all_results["banglapsg_category"] = run_experiment(
        "banglapsg__category",
        bang/"train.csv", bang/"val.csv", bang/"test.csv",
        "grievance_text", "category_id",
        max_vocab=30000, max_len=128, embed_dim=64,
    )
    all_results["banglapsg_severity"] = run_experiment(
        "banglapsg__severity",
        bang/"train.csv", bang/"val.csv", bang/"test.csv",
        "grievance_text", "severity_id",
        max_vocab=30000, max_len=128, embed_dim=64,
    )

    summary = {
        exp: {
            "val_acc": r["val"]["accuracy"], "val_f1": r["val"]["macro_f1"],
            "test_acc": r["test"]["accuracy"], "test_f1": r["test"]["macro_f1"],
        }
        for exp, r in all_results.items()
    }
    with open(RESULT_DIR / "CNN_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nCNN SUMMARY")
    for exp, s in summary.items():
        print(f"\n{exp}")
        print(f"  Val  Acc={s['val_acc']:.4f}  F1={s['val_f1']:.4f}")
        print(f"  Test Acc={s['test_acc']:.4f}  F1={s['test_f1']:.4f}")
    print("\n[DONE] CNN experiments complete.")


if __name__ == "__main__":
    main()

