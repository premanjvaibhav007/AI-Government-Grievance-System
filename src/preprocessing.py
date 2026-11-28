"""
Phase 3A — Data Preprocessing & Feature Engineering Pipeline
Processes both raw datasets into interim (cleaned) and processed (split) forms.

NYC 311:
  - Composite text: complaint_type + ': ' + descriptor
  - Target: agency_name (14 classes)
  - Urgency proxy via complaint keyword mapping + SLA duration

BanglaPSG:
  - Text: Grievance Text (raw Bangla)
  - Target category: Category (6 classes)
  - Severity target: Severity (3 classes) — genuine human annotations

NEVER modifies files in data/raw/
"""

import os
import re
import json
import unicodedata
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
NYC_RAW        = "data/raw/nyc311/original_download.csv"
BANGLA_RAW     = "data/raw/banglapsg/original_download.csv"
NYC_INTERIM    = "data/interim/nyc311"
BANGLA_INTERIM = "data/interim/banglapsg"
NYC_PROC       = "data/processed/nyc311"
BANGLA_PROC    = "data/processed/banglapsg"

# ─── NYC 311: Urgency proxy label map ─────────────────────────────────────────
# Based on NYC 311 complaint type semantic severity (domain-expertise mapping)
# This is a proxy heuristic ONLY — validated separately against NLI outputs
NYC_URGENCY_MAP = {
    # P1 — Critical / Safety Hazard
    "High": [
        "Gas Leak", "Electrical", "Electric", "Fire Escape", "Structural",
        "Collapse", "Cave-In", "Flooding", "Sewage", "Sewer",
        "Hazardous Material", "Asbestos", "Carbon Monoxide",
        "Lead", "Emergency", "911", "Boiler", "Elevator", "Dangerous",
        "Outbreak", "Disease", "Food Poisoning", "Rodent", "Mold",
        "Water Quality", "Contamination", "Illegal Dumping",
        "Dead Animal", "Street Flooding", "Fallen Tree"
    ],
    # P2 — Moderate Disruption
    "Medium": [
        "HEAT/HOT WATER", "PLUMBING", "WATER LEAK", "PAINT/PLASTER",
        "Noise", "Street Condition", "Pothole", "Street Light",
        "Traffic Signal", "Blocked Driveway", "Abandoned Vehicle",
        "Graffiti", "Homeless", "Illegal Parking",
        "UNSANITARY CONDITION", "Garbage", "Dirty Condition",
        "Encampment", "Littering", "DOOR/WINDOW", "APPLIANCE",
        "FLOORING/STAIRS", "Construction"
    ],
    # P3 — Routine / Low Priority
    "Low": [
        "GENERAL", "Request", "Complaint", "Inquiry", "Information",
        "Parking Meter", "Tax Lien", "Consumer Fraud",
        "Sidewalk", "Broken Muni Meter", "Overflowing"
    ]
}

def map_urgency_nyc(complaint_type: str) -> str:
    """Map NYC complaint_type to a proxy urgency label (High/Medium/Low)."""
    if not isinstance(complaint_type, str):
        return "Medium"
    ct = complaint_type.upper()
    for label, keywords in NYC_URGENCY_MAP.items():
        for kw in keywords:
            if kw.upper() in ct:
                return label
    return "Medium"  # Default: treat unknown types as Medium

# ─── Text Cleaning ─────────────────────────────────────────────────────────────
_PUNCT_RE = re.compile(r"[^\w\s\u0980-\u09FF]", re.UNICODE)

def clean_english(text: str) -> str:
    """Lowercase, remove excess whitespace — preserve alphanumeric civic terms."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

def clean_bangla(text: str) -> str:
    """
    Unicode normalization for Bangla text.
    Removes control characters and zero-width joiners/non-joiners
    that can cause tokenizer fragmentation, while preserving Bangla
    Unicode range U+0980–U+09FF and ASCII characters for mixed content.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    # Remove zero-width non-joiners (ZWNJ) and zero-width joiners (ZWJ)
    text = text.replace("\u200c", "").replace("\u200d", "")
    # Remove other control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─── Preprocessing: NYC 311 ────────────────────────────────────────────────────
def preprocess_nyc311():
    print("=" * 60)
    print("[NYC 311] Loading raw dataset...")
    df = pd.read_csv(NYC_RAW, low_memory=False)
    print(f"  Raw records: {len(df):,}")

    # 1. Drop rows missing both complaint_type and descriptor
    df = df.dropna(subset=["complaint_type"])

    # 2. Fill missing descriptor with empty string
    df["descriptor"] = df["descriptor"].fillna("")

    # 3. Build composite text feature
    df["complaint_text"] = (
        df["complaint_type"].astype(str).str.strip()
        + ": "
        + df["descriptor"].astype(str).str.strip()
    )
    df["complaint_text_clean"] = df["complaint_text"].apply(clean_english)

    # 4. Agency routing label (14 distinct, already clean)
    df["agency_label"] = df["agency_name"].astype(str).str.strip()

    # 5. Urgency proxy label from complaint_type keyword mapping
    df["urgency_proxy"] = df["complaint_type"].apply(map_urgency_nyc)

    # 6. Drop rows with extremely short cleaned text (< 5 chars)
    before = len(df)
    df = df[df["complaint_text_clean"].str.len() >= 5].reset_index(drop=True)
    print(f"  After minimal-text filter: {len(df):,} (dropped {before - len(df)})")

    # 7. Filter low-count agencies (< 5 samples) for stratified split compatibility
    valid_agencies = df["agency_label"].value_counts()
    valid_agencies = valid_agencies[valid_agencies >= 5].index.tolist()
    df = df[df["agency_label"].isin(valid_agencies)].reset_index(drop=True)

    # 8. Label encode targets
    le_agency = LabelEncoder()
    df["agency_id"] = le_agency.fit_transform(df["agency_label"])
    le_urgency = LabelEncoder()
    df["urgency_id"] = le_urgency.fit_transform(df["urgency_proxy"])

    # Save class mappings
    agency_classes = {int(i): c for i, c in enumerate(le_agency.classes_)}
    urgency_classes = {int(i): c for i, c in enumerate(le_urgency.classes_)}

    # 9. Select and save interim file
    interim_cols = [
        "unique_key", "created_date", "closed_date",
        "complaint_type", "descriptor", "complaint_text_clean",
        "agency_label", "agency_id", "urgency_proxy", "urgency_id",
        "borough", "status", "latitude", "longitude"
    ]
    df_interim = df[[c for c in interim_cols if c in df.columns]]
    os.makedirs(NYC_INTERIM, exist_ok=True)
    df_interim.to_csv(f"{NYC_INTERIM}/nyc311_cleaned.csv", index=False)
    print(f"  Interim saved: {NYC_INTERIM}/nyc311_cleaned.csv ({len(df_interim)} records)")

    # 10. Stratified train / val / test splits (70 / 15 / 15) on agency label
    os.makedirs(NYC_PROC, exist_ok=True)

    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(sss_outer.split(df_interim, df_interim["agency_id"]))

    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    temp_df = df_interim.iloc[temp_idx].reset_index(drop=True)
    val_idx, test_idx = next(sss_inner.split(temp_df, temp_df["agency_id"]))

    train_df = df_interim.iloc[train_idx].reset_index(drop=True)
    val_df   = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df  = temp_df.iloc[test_idx].reset_index(drop=True)

    train_df.to_csv(f"{NYC_PROC}/train.csv", index=False)
    val_df.to_csv(f"{NYC_PROC}/val.csv",   index=False)
    test_df.to_csv(f"{NYC_PROC}/test.csv",  index=False)

    # Save encoders
    with open(f"{NYC_PROC}/agency_classes.json", "w") as f:
        json.dump(agency_classes, f, indent=2)
    with open(f"{NYC_PROC}/urgency_classes.json", "w") as f:
        json.dump(urgency_classes, f, indent=2)

    print(f"  Train / Val / Test: {len(train_df)} / {len(val_df)} / {len(test_df)}")
    print(f"  Agency classes: {len(agency_classes)} | Urgency classes: {len(urgency_classes)}")
    print(f"  [NYC 311] Preprocessing COMPLETE.")
    return df_interim, train_df, val_df, test_df, agency_classes, urgency_classes

# ─── Preprocessing: BanglaPSG ─────────────────────────────────────────────────
def preprocess_banglapsg():
    print("\n" + "=" * 60)
    print("[BanglaPSG] Loading raw dataset...")
    df = pd.read_csv(BANGLA_RAW)
    print(f"  Raw records: {len(df):,}")

    # 1. Rename for clarity
    df = df.rename(columns={
        "No.":           "no",
        "Grievance Text": "grievance_text",
        "Category":       "category",
        "Severity":       "severity"
    })

    # 2. Drop any nulls (none expected from verification, but defensive)
    df = df.dropna(subset=["grievance_text", "category", "severity"])

    # 3. Clean text
    df["grievance_text_clean"] = df["grievance_text"].apply(clean_bangla)

    # 4. Drop extremely short texts (< 8 chars)
    before = len(df)
    df = df[df["grievance_text_clean"].str.len() >= 8].reset_index(drop=True)
    print(f"  After minimal-text filter: {len(df):,} (dropped {before - len(df)})")

    # 5. Label encoding
    le_cat = LabelEncoder()
    df["category_id"] = le_cat.fit_transform(df["category"])
    le_sev = LabelEncoder()
    df["severity_id"] = le_sev.fit_transform(df["severity"])

    cat_classes = {int(i): c for i, c in enumerate(le_cat.classes_)}
    sev_classes = {int(i): c for i, c in enumerate(le_sev.classes_)}

    # 6. Save interim
    os.makedirs(BANGLA_INTERIM, exist_ok=True)
    df.to_csv(f"{BANGLA_INTERIM}/banglapsg_cleaned.csv", index=False)
    print(f"  Interim saved: {BANGLA_INTERIM}/banglapsg_cleaned.csv ({len(df)} records)")

    # 7. Stratified splits 70 / 15 / 15 on category (harder target — more classes)
    os.makedirs(BANGLA_PROC, exist_ok=True)

    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(sss_outer.split(df, df["category_id"]))

    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    val_idx, test_idx = next(sss_inner.split(temp_df, temp_df["category_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df   = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df  = temp_df.iloc[test_idx].reset_index(drop=True)

    train_df.to_csv(f"{BANGLA_PROC}/train.csv", index=False)
    val_df.to_csv(f"{BANGLA_PROC}/val.csv",   index=False)
    test_df.to_csv(f"{BANGLA_PROC}/test.csv",  index=False)

    with open(f"{BANGLA_PROC}/category_classes.json", "w", encoding="utf-8") as f:
        json.dump(cat_classes, f, indent=2, ensure_ascii=False)
    with open(f"{BANGLA_PROC}/severity_classes.json", "w", encoding="utf-8") as f:
        json.dump(sev_classes, f, indent=2, ensure_ascii=False)

    print(f"  Train / Val / Test: {len(train_df)} / {len(val_df)} / {len(test_df)}")
    print(f"  Category classes: {len(cat_classes)} | Severity classes: {len(sev_classes)}")
    print(f"  Category distribution in train:\n{train_df['category'].value_counts().to_string()}")
    print(f"  Severity distribution in train:\n{train_df['severity'].value_counts().to_string()}")
    print(f"  [BanglaPSG] Preprocessing COMPLETE.")
    return df, train_df, val_df, test_df, cat_classes, sev_classes

if __name__ == "__main__":
    nyc_interim, nyc_train, nyc_val, nyc_test, nyc_agencies, nyc_urgency = preprocess_nyc311()
    bangla_interim, b_train, b_val, b_test, b_cats, b_sevs = preprocess_banglapsg()
    print("\n[SUCCESS] Both datasets preprocessed and split. Ready for model training.")

