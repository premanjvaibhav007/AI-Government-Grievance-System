"""
Phase 3C — CNN Text Classifier
1D-CNN with character-compatible word embeddings for complaint classification.

Architecture:
  Embedding(vocab_size, 128) → Conv1D(filters=128, kernel=k for k in [3,4,5])
  → ReLU → GlobalMaxPool1D → Concat → Dropout(0.4) → Dense(num_classes)

Trained on:
  - NYC 311: agency_name classification (14 classes)
  - BanglaPSG: category (6 classes) and severity (3 classes)

Outputs saved to: results/cnn/
"""

import os, json, time, sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = "results/cnn"
MODELS_DIR  = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def compute_metrics_np(y_true, y_pred, n_classes):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, classification_report
    )
    return {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1":     float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0)
    }

def train_cnn(
    train_df, val_df, test_df,
    text_col, label_col, label_names,
    experiment_name, dataset_name,
    max_vocab=30000, max_seq=128,
    embed_dim=128, num_filters=128,
    epochs=8, batch_size=64, lr=1e-3
):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ─── Tokenizer ──────────────────────────────────────────────────────────
    from collections import Counter
    import re

    def tokenize(text):
        if not isinstance(text, str):
            return []
        return re.findall(r"(?u)\b\w+\b", text.lower())

    print(f"  Building vocabulary from training data...")
    all_tokens = []
    for t in train_df[text_col].fillna("").tolist():
        all_tokens.extend(tokenize(t))
    counter = Counter(all_tokens)
    vocab = ["<PAD>", "<UNK>"] + [w for w, c in counter.most_common(max_vocab - 2) if c >= 2]
    word2idx = {w: i for i, w in enumerate(vocab)}
    actual_vocab = len(vocab)
    print(f"  Vocabulary size: {actual_vocab:,}")

    def encode(text, max_len):
        tokens = tokenize(text)[:max_len]
        ids = [word2idx.get(t, 1) for t in tokens]
        ids += [0] * (max_len - len(ids))
        return ids

    num_classes = len(set(train_df[label_col].tolist()))

    # ─── Dataset ────────────────────────────────────────────────────────────
    class TextDataset(Dataset):
        def __init__(self, df, text_col, label_col, max_len):
            self.X = [encode(t, max_len) for t in df[text_col].fillna("").tolist()]
            self.y = df[label_col].tolist()
        def __len__(self):
            return len(self.y)
        def __getitem__(self, idx):
            return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.long)

    train_ds = TextDataset(train_df, text_col, label_col, max_seq)
    val_ds   = TextDataset(val_df,   text_col, label_col, max_seq)
    test_ds  = TextDataset(test_df,  text_col, label_col, max_seq)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    # ─── Model ──────────────────────────────────────────────────────────────
    class CNNTextClassifier(nn.Module):
        def __init__(self, vocab_size, embed_dim, num_filters, num_classes, kernel_sizes=(3, 4, 5), dropout=0.4):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv1d(embed_dim, num_filters, ks) for ks in kernel_sizes
            ])
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

        def forward(self, x):
            emb = self.embedding(x).permute(0, 2, 1)  # (B, E, L)
            pooled = []
            for conv in self.convs:
                c = torch.relu(conv(emb))              # (B, F, L-k+1)
                p = c.max(dim=2).values                # (B, F)
                pooled.append(p)
            cat = torch.cat(pooled, dim=1)             # (B, F*n_kernels)
            out = self.fc(self.dropout(cat))
            return out

    model = CNNTextClassifier(actual_vocab, embed_dim, num_filters, num_classes).to(device)
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1 = 0
    best_model_path = f"{MODELS_DIR}/{dataset_name}__{experiment_name}__cnn.pt"
    history = []

    # ─── Training Loop ───────────────────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        total_loss, total_correct, total_samples = 0, 0, 0
        t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total_samples += len(yb)

        train_acc = total_correct / total_samples
        train_loss = total_loss / total_samples

        # Validation
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
                val_true.extend(yb.tolist())

        from sklearn.metrics import f1_score
        val_f1  = f1_score(val_true, val_preds, average="macro", zero_division=0)
        val_acc = sum(p == t for p, t in zip(val_preds, val_true)) / len(val_true)
        scheduler.step(val_f1)
        epoch_time = time.time() - t0

        print(f"    Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f} | {epoch_time:.1f}s")
        history.append({"epoch": epoch+1, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc, "val_macro_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)

    # ─── Test Evaluation with best model ─────────────────────────────────────
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval()
    test_preds, test_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())
            test_true.extend(yb.tolist())

    val_metrics  = compute_metrics_np(val_true,  val_preds,  num_classes)
    test_metrics = compute_metrics_np(test_true, test_preds, num_classes)

    print(f"\n  *** Best Val  Macro-F1: {best_val_f1:.4f}")
    print(f"  *** Test Results: Acc={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | Macro-P={test_metrics['macro_precision']:.4f} | Macro-R={test_metrics['macro_recall']:.4f}")

    # Save word2idx for inference
    meta = {
        "word2idx": word2idx,
        "vocab_size": actual_vocab,
        "max_seq": max_seq,
        "embed_dim": embed_dim,
        "num_filters": num_filters,
        "num_classes": num_classes,
        "label_names": label_names
    }
    with open(f"{MODELS_DIR}/{dataset_name}__{experiment_name}__cnn_meta.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in meta.items() if k != "word2idx"}, f, indent=2)

    # Save detailed results
    result = {"val": val_metrics, "test": test_metrics, "training_history": history}
    with open(f"{RESULTS_DIR}/{dataset_name}__{experiment_name}__cnn_results.json", "w") as f:
        json.dump(result, f, indent=2)

    report_path = f"{RESULTS_DIR}/{dataset_name}__{experiment_name}__cnn_report.txt"
    with open(report_path, "w") as f:
        f.write(f"=== CNN: {dataset_name}/{experiment_name} ===\n\n")
        f.write(f"VALIDATION:\n  Acc={val_metrics['accuracy']:.4f} | Macro-F1={val_metrics['macro_f1']:.4f}\n")
        f.write(val_metrics["classification_report"])
        f.write(f"\n\nTEST:\n  Acc={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f}\n")
        f.write(test_metrics["classification_report"])

    return result


def run_all_cnn():
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    all_results = {}

    # NYC 311 — Agency
    print("\n" + "=" * 60)
    print("CNN EXPERIMENT 1: NYC 311 — Agency Routing (14 classes)")
    train = pd.read_csv("data/processed/nyc311/train.csv")
    val   = pd.read_csv("data/processed/nyc311/val.csv")
    test  = pd.read_csv("data/processed/nyc311/test.csv")
    with open("data/processed/nyc311/agency_classes.json") as f:
        agencies = json.load(f)
    names = [agencies[str(i)] for i in range(len(agencies))]

    res = train_cnn(train, val, test, "complaint_text_clean", "agency_id", names, "agency_routing", "nyc311")
    all_results["nyc311_agency_routing"] = res

    # NYC 311 — Urgency proxy
    print("\n" + "=" * 60)
    print("CNN EXPERIMENT 2: NYC 311 — Urgency Proxy (3 classes)")
    with open("data/processed/nyc311/urgency_classes.json") as f:
        urg = json.load(f)
    urg_names = [urg[str(i)] for i in range(len(urg))]
    res2 = train_cnn(train, val, test, "complaint_text_clean", "urgency_id", urg_names, "urgency_proxy", "nyc311", epochs=8)
    all_results["nyc311_urgency_proxy"] = res2

    # BanglaPSG — Category
    print("\n" + "=" * 60)
    print("CNN EXPERIMENT 3: BanglaPSG — Category (6 classes)")
    b_train = pd.read_csv("data/processed/banglapsg/train.csv")
    b_val   = pd.read_csv("data/processed/banglapsg/val.csv")
    b_test  = pd.read_csv("data/processed/banglapsg/test.csv")
    with open("data/processed/banglapsg/category_classes.json", encoding="utf-8") as f:
        cats = json.load(f)
    with open("data/processed/banglapsg/severity_classes.json", encoding="utf-8") as f:
        sevs = json.load(f)
    cat_names = [cats[str(i)] for i in range(len(cats))]
    sev_names = [sevs[str(i)] for i in range(len(sevs))]

    res3 = train_cnn(b_train, b_val, b_test, "grievance_text_clean", "category_id", cat_names, "category_classification", "banglapsg")
    all_results["banglapsg_category"] = res3

    # BanglaPSG — Severity
    print("\n" + "=" * 60)
    print("CNN EXPERIMENT 4: BanglaPSG — Severity (3 classes, Human-Annotated)")
    res4 = train_cnn(b_train, b_val, b_test, "grievance_text_clean", "severity_id", sev_names, "severity_classification", "banglapsg", epochs=8)
    all_results["banglapsg_severity"] = res4

    print("\n\n" + "=" * 60)
    print("CNN SUMMARY (Test Set)")
    print("=" * 60)
    fmt = "{:<45} {:>8} {:>10}"
    print(fmt.format("Experiment", "Acc", "Macro-F1"))
    print("-" * 65)
    for exp, r in all_results.items():
        print(fmt.format(exp + " [CNN]", f"{r['test']['accuracy']:.4f}", f"{r['test']['macro_f1']:.4f}"))

    with open(f"{RESULTS_DIR}/cnn_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

if __name__ == "__main__":
    run_all_cnn()

