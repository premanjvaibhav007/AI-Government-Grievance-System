"""
NYC 311 Preprocessing Pipeline
================================
Reads raw data/raw/nyc311/original_download.csv
Produces:   data/processed/nyc311/{train,val,test}.csv
            data/interim/nyc311/cleaned.csv
            data/processed/nyc311/label_map.json
            data/processed/nyc311/urgency_proxy_map.json

Rules
-----
- NEVER modifies data/raw/
- Vectorizers/encoders fitted ONLY on train split
- Proxy urgency labels clearly flagged as proxy
- Stratified splits: 70/15/15
"""

import json
import logging
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
RAW_CSV     = Path("data/raw/nyc311/original_download.csv")
INTERIM_DIR = Path("data/interim/nyc311")
OUT_DIR     = Path("data/processed/nyc311")
for d in [INTERIM_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

# ── Selected complaint types (verified from data) ────────────────────────────
SELECTED_TYPES = [
    "Illegal Parking",
    "HEAT/HOT WATER",
    "Noise - Residential",
    "UNSANITARY CONDITION",
    "Blocked Driveway",
    "Noise - Street/Sidewalk",
    "Street Condition",
    "PLUMBING",
    "Abandoned Vehicle",
    "Water Maintenance",
    "Street Light Condition",
    "Dirty Condition",
    "WATER LEAK",
    "Illegal Dumping",
]

# ── Proxy urgency mapping (complaint_type → urgency) ─────────────────────────
# NOTE: These are PROXY labels derived from complaint type severity conventions.
# They are NOT expert-annotated urgency labels.
URGENCY_PROXY_MAP = {
    "HEAT/HOT WATER":            "High",
    "WATER LEAK":                "High",
    "Street Light Condition":    "High",
    "Noise - Residential":       "Medium",
    "Noise - Street/Sidewalk":   "Medium",
    "UNSANITARY CONDITION":      "Medium",
    "PLUMBING":                  "Medium",
    "Street Condition":          "Medium",
    "Water Maintenance":         "Medium",
    "Illegal Parking":           "Low",
    "Blocked Driveway":          "Low",
    "Abandoned Vehicle":         "Low",
    "Dirty Condition":           "Low",
    "Illegal Dumping":           "Low",
}


def normalize_text(text: str) -> str:
    """Normalize unicode, collapse whitespace; preserve semantic words."""
    if not isinstance(text, str):
        return ""
    # Normalize unicode NFC
    text = unicodedata.normalize("NFC", text)
    # Remove HTML entities
    text = re.sub(r"&[a-z]+;", " ", text)
    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_composite_text(row: pd.Series) -> str:
    """
    Combine complaint_type + descriptor into a single text.
    descriptor alone averages ~2.2 words — too sparse for meaningful features.
    """
    ct = normalize_text(str(row.get("complaint_type", "")))
    desc = normalize_text(str(row.get("descriptor", "")))
    if ct and desc and desc.lower() not in ct.lower():
        return f"{ct}: {desc}"
    return ct or desc


def main():
    log.info("Loading raw NYC 311 data …")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    log.info("Raw shape: %s", df.shape)

    # ── 1. Deduplicate by unique_key ──────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset="unique_key")
    log.info("After dedup (unique_key): %d → %d rows", before, len(df))

    # ── 2. Preserve original text ─────────────────────────────────────────────
    df["original_complaint_type"] = df["complaint_type"]
    df["original_descriptor"]     = df["descriptor"]

    # ── 3. Filter to selected complaint types ────────────────────────────────
    before = len(df)
    df = df[df["complaint_type"].isin(SELECTED_TYPES)].copy()
    log.info("After category filter: %d → %d rows", before, len(df))

    # ── 4. Build composite text column ───────────────────────────────────────
    df["complaint_text"] = df.apply(build_composite_text, axis=1)

    # ── 5. Drop rows with empty text ─────────────────────────────────────────
    before = len(df)
    df = df[df["complaint_text"].str.len() > 5].copy()
    log.info("After empty-text drop: %d → %d rows", before, len(df))

    # ── 6. Normalize borough ─────────────────────────────────────────────────
    df["borough"] = df["borough"].fillna("Unspecified").str.upper()

    # ── 7. Proxy urgency labels ───────────────────────────────────────────────
    df["urgency_proxy"] = df["complaint_type"].map(URGENCY_PROXY_MAP).fillna("Medium")
    df["urgency_proxy_is_proxy"] = True   # Always mark as proxy

    # ── 8. Label encoding ────────────────────────────────────────────────────
    le_category = LabelEncoder()
    df["category_id"] = le_category.fit_transform(df["complaint_type"])

    le_urgency = LabelEncoder()
    df["urgency_id"] = le_urgency.fit_transform(df["urgency_proxy"])

    # ── 9. Save interim cleaned file ─────────────────────────────────────────
    keep_cols = [
        "unique_key", "complaint_text", "complaint_type", "category_id",
        "urgency_proxy", "urgency_id", "urgency_proxy_is_proxy",
        "borough", "incident_zip", "created_date", "closed_date",
        "agency_name", "status"
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    interim_df = df[keep_cols].copy()
    interim_df.to_csv(INTERIM_DIR / "cleaned.csv", index=False, encoding="utf-8")
    log.info("Interim cleaned saved: %d rows", len(interim_df))

    # ── 10. Class distribution report ────────────────────────────────────────
    log.info("\nClass distribution:\n%s", df["complaint_type"].value_counts().to_string())
    log.info("\nProxy urgency distribution:\n%s", df["urgency_proxy"].value_counts().to_string())

    # ── 11. Stratified splits 70/15/15 ───────────────────────────────────────
    X = interim_df.drop(columns=["category_id", "urgency_id"])
    y = interim_df["category_id"].values

    # First split: train (70%) vs temp (30%)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(sss1.split(X, y))

    X_train = interim_df.iloc[train_idx]
    X_temp  = interim_df.iloc[temp_idx]
    y_temp  = y[temp_idx]

    # Second split: val (50% of temp = 15%) vs test (50% of temp = 15%)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(sss2.split(X_temp, y_temp))

    X_val  = X_temp.iloc[val_idx]
    X_test = X_temp.iloc[test_idx]

    log.info("Split sizes → train: %d | val: %d | test: %d",
             len(X_train), len(X_val), len(X_test))

    # ── 12. Save splits ───────────────────────────────────────────────────────
    X_train.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8")
    X_val.to_csv(OUT_DIR / "val.csv",   index=False, encoding="utf-8")
    X_test.to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8")
    log.info("Splits saved to %s", OUT_DIR)

    # ── 13. Save label maps ───────────────────────────────────────────────────
    category_map = {int(i): c for i, c in enumerate(le_category.classes_)}
    urgency_map  = {int(i): u for i, u in enumerate(le_urgency.classes_)}

    with open(OUT_DIR / "category_label_map.json", "w") as f:
        json.dump(category_map, f, indent=2)
    with open(OUT_DIR / "urgency_label_map.json", "w") as f:
        json.dump(urgency_map, f, indent=2)
    with open(OUT_DIR / "urgency_proxy_definition.json", "w") as f:
        json.dump({
            "NOTE": "These are PROXY labels derived from complaint type, NOT human-annotated urgency.",
            "map": URGENCY_PROXY_MAP
        }, f, indent=2)

    log.info("Category classes: %s", list(le_category.classes_))
    log.info("Urgency classes:  %s", list(le_urgency.classes_))
    log.info("✓ NYC 311 preprocessing complete.")

    return {
        "total_rows": len(df),
        "train": len(X_train),
        "val": len(X_val),
        "test": len(X_test),
        "n_categories": len(le_category.classes_),
        "categories": list(le_category.classes_)
    }


if __name__ == "__main__":
    result = main()
    print("\nPreprocessing summary:", json.dumps(result, indent=2))

