"""
BanglaPSG Preprocessing Pipeline
===================================
Reads raw data/raw/banglapsg/BanglaPSG-Grievance-Dataset.xlsx
Produces:   data/processed/banglapsg/{train,val,test}.csv
            data/interim/banglapsg/cleaned.csv
            data/processed/banglapsg/{category,severity}_label_map.json

Rules
-----
- NEVER modifies data/raw/
- Bangla Unicode preserved (NFC normalization only)
- Severity labels are GOLD STANDARD (human-annotated)
- Stratified splits: 70/15/15
"""

import json
import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAW_EXCEL   = Path("data/raw/banglapsg/BanglaPSG-Grievance-Dataset.xlsx")
INTERIM_DIR = Path("data/interim/banglapsg")
OUT_DIR     = Path("data/processed/banglapsg")
for d in [INTERIM_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

# Severity ordered mapping — must stay consistent across all experiments
SEVERITY_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def normalize_bangla(text: str) -> str:
    """
    NFC-normalize Bangla Unicode, remove malformed characters,
    collapse whitespace. DO NOT remove stopwords or translate.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    # Remove zero-width characters and control chars (keep Bangla Unicode range U+0980–U+09FF)
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    log.info("Loading BanglaPSG dataset …")
    df = pd.read_excel(RAW_EXCEL)
    log.info("Raw shape: %s", df.shape)
    log.info("Columns: %s", list(df.columns))

    # ── 1. Rename columns for uniformity ─────────────────────────────────────
    df = df.rename(columns={
        "Grievance Text": "grievance_text",
        "Category":       "category",
        "Severity":       "severity"
    })

    # ── 2. Preserve original columns ─────────────────────────────────────────
    df["original_text"]     = df["grievance_text"]
    df["original_category"] = df["category"]
    df["original_severity"] = df["severity"]

    # ── 3. Drop null rows ─────────────────────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["grievance_text", "category", "severity"])
    log.info("After null drop: %d → %d rows", before, len(df))

    # ── 4. Remove duplicates (same text + category + severity) ───────────────
    before = len(df)
    df = df.drop_duplicates(subset=["grievance_text", "category", "severity"])
    log.info("After dedup: %d → %d rows", before, len(df))

    # ── 5. Normalize Bangla text ──────────────────────────────────────────────
    df["grievance_text"] = df["grievance_text"].apply(normalize_bangla)

    # ── 6. Drop rows with empty text after normalization ─────────────────────
    before = len(df)
    df = df[df["grievance_text"].str.len() > 5].copy()
    log.info("After empty-text drop: %d → %d rows", before, len(df))

    # ── 7. Validate severity labels ───────────────────────────────────────────
    valid_severities = set(SEVERITY_ORDER.keys())
    invalid_sev = df[~df["severity"].isin(valid_severities)]
    if len(invalid_sev) > 0:
        log.warning("Found %d rows with unexpected severity values: %s",
                    len(invalid_sev), invalid_sev["severity"].unique())
        df = df[df["severity"].isin(valid_severities)].copy()

    # ── 8. Label encoding ────────────────────────────────────────────────────
    le_category = LabelEncoder()
    df["category_id"] = le_category.fit_transform(df["category"])

    # Use ordered encoding for severity
    df["severity_id"] = df["severity"].map(SEVERITY_ORDER)

    # ── 9. Distribution report ────────────────────────────────────────────────
    log.info("\nCategory distribution:\n%s", df["category"].value_counts().to_string())
    log.info("\nSeverity distribution:\n%s", df["severity"].value_counts().to_string())

    # ── 10. Save interim ──────────────────────────────────────────────────────
    interim_cols = ["grievance_text", "category", "category_id",
                    "severity", "severity_id"]
    df[interim_cols].to_csv(INTERIM_DIR / "cleaned.csv", index=False, encoding="utf-8")
    log.info("Interim saved: %d rows", len(df))

    # ── 11. Stratified splits 70/15/15 on category ───────────────────────────
    y = df["category_id"].values

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(sss1.split(df, y))
    df_train = df.iloc[train_idx][interim_cols].copy()
    df_temp  = df.iloc[temp_idx][interim_cols].copy()
    y_temp   = y[temp_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(sss2.split(df_temp, y_temp))
    df_val  = df_temp.iloc[val_idx].copy()
    df_test = df_temp.iloc[test_idx].copy()

    log.info("Split sizes → train: %d | val: %d | test: %d",
             len(df_train), len(df_val), len(df_test))

    # ── 12. Save splits ───────────────────────────────────────────────────────
    df_train.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8")
    df_val.to_csv(OUT_DIR / "val.csv",     index=False, encoding="utf-8")
    df_test.to_csv(OUT_DIR / "test.csv",   index=False, encoding="utf-8")

    # ── 13. Save label maps ───────────────────────────────────────────────────
    category_map = {int(i): c for i, c in enumerate(le_category.classes_)}
    severity_map = {v: k for k, v in SEVERITY_ORDER.items()}

    with open(OUT_DIR / "category_label_map.json", "w", encoding="utf-8") as f:
        json.dump(category_map, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "severity_label_map.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in severity_map.items()}, f, indent=2)
    with open(OUT_DIR / "severity_gold_label_note.json", "w") as f:
        json.dump({
            "NOTE": (
                "BanglaPSG severity labels (Low/Medium/High) are human-annotated gold labels. "
                "They are suitable as ground truth for NLI urgency evaluation. "
                "Do NOT confuse these with NYC 311 proxy urgency labels."
            ),
            "label_order": SEVERITY_ORDER
        }, f, indent=2)

    log.info("✓ BanglaPSG preprocessing complete.")
    return {
        "total_rows": len(df),
        "train": len(df_train),
        "val": len(df_val),
        "test": len(df_test),
        "n_categories": len(le_category.classes_),
        "categories": list(le_category.classes_),
        "severity_distribution": df["severity"].value_counts().to_dict()
    }


if __name__ == "__main__":
    result = main()
    print("\nPreprocessing summary:", json.dumps(result, indent=2))

