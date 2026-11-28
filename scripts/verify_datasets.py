"""
Dataset Schema and Statistical Verification Script
Analyzes both raw datasets:
  - Primary: data/raw/nyc311/original_download.csv
  - Supplementary: data/raw/banglapsg/original_download.csv

Generates detailed verification reports in data/reports/dataset_verification/
covering:
  - Downloaded count & valid records
  - Schema, data types, null percentages
  - Exact duplicate counts
  - Class distributions (complaint types, agencies, severity levels)
  - Text length & language statistics
  - Dataset limitations & actionable recommendations for preprocessing
"""

import os
import json
import pandas as pd
import numpy as np

NYC_RAW = "data/raw/nyc311/original_download.csv"
BANGLA_RAW = "data/raw/banglapsg/original_download.csv"
REPORTS_DIR = "data/reports/dataset_verification"

def analyze_dataset(df: pd.DataFrame, dataset_name: str, text_col: str, label_cols: list) -> dict:
    total_records = len(df)
    duplicates = int(df.duplicated().sum())
    
    # Missing values
    missing_stats = {}
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        missing_stats[col] = {
            "null_count": null_count,
            "null_pct": round(null_count / total_records * 100, 2),
            "dtype": str(df[col].dtype)
        }

    # Text length metrics
    text_series = df[text_col].dropna().astype(str)
    char_lens = text_series.apply(len)
    word_lens = text_series.apply(lambda x: len(x.split()))
    
    valid_text_count = int((text_series.str.strip().str.len() > 0).sum())

    text_stats = {
        "valid_text_count": valid_text_count,
        "char_len_min": int(char_lens.min()) if len(char_lens) else 0,
        "char_len_max": int(char_lens.max()) if len(char_lens) else 0,
        "char_len_mean": round(float(char_lens.mean()), 2) if len(char_lens) else 0.0,
        "char_len_median": float(char_lens.median()) if len(char_lens) else 0.0,
        "word_len_min": int(word_lens.min()) if len(word_lens) else 0,
        "word_len_max": int(word_lens.max()) if len(word_lens) else 0,
        "word_len_mean": round(float(word_lens.mean()), 2) if len(word_lens) else 0.0,
        "word_len_median": float(word_lens.median()) if len(word_lens) else 0.0,
    }

    # Class distributions for specified label columns
    distributions = {}
    for col in label_cols:
        if col in df.columns:
            counts = df[col].value_counts(dropna=False).to_dict()
            # Convert non-string keys to string for JSON serialization
            distributions[col] = {str(k): int(v) for k, v in counts.items()}

    return {
        "dataset_name": dataset_name,
        "total_records": total_records,
        "duplicates": duplicates,
        "columns": list(df.columns),
        "column_stats": missing_stats,
        "text_column": text_col,
        "text_statistics": text_stats,
        "class_distributions": distributions
    }

def generate_markdown_report(info: dict, filename: str, extra_notes: str = ""):
    lines = [
        f"# Dataset Verification Report: {info['dataset_name']}",
        f"",
        f"## 1. Executive Summary",
        f"- **Total Records Downloaded**: {info['total_records']:,}",
        f"- **Valid Non-Empty Text Records**: {info['text_statistics']['valid_text_count']:,} ({info['text_statistics']['valid_text_count']/info['total_records']*100:.2f}%)",
        f"- **Exact Row Duplicates**: {info['duplicates']:,}",
        f"- **Total Columns**: {len(info['columns'])}",
        f"",
        f"## 2. Schema and Missing Value Analysis",
        f"| Column Name | Data Type | Missing Count | Missing % |",
        f"| :--- | :--- | :---: | :---: |"
    ]
    for col, st in info['column_stats'].items():
        lines.append(f"| `{col}` | {st['dtype']} | {st['null_count']:,} | {st['null_pct']:.2f}% |")

    lines.extend([
        f"",
        f"## 3. Text Characteristics (`{info['text_column']}`)",
        f"- **Character Length**: Mean = {info['text_statistics']['char_len_mean']}, Median = {info['text_statistics']['char_len_median']}, Min = {info['text_statistics']['char_len_min']}, Max = {info['text_statistics']['char_len_max']}",
        f"- **Word Count**: Mean = {info['text_statistics']['word_len_mean']}, Median = {info['text_statistics']['word_len_median']}, Min = {info['text_statistics']['word_len_min']}, Max = {info['text_statistics']['word_len_max']}",
        f"",
        f"## 4. Class Distribution & Labels",
    ])

    for col, dist in info['class_distributions'].items():
        lines.append(f"### Distribution for `{col}` (Total Distinct: {len(dist)})")
        lines.append(f"| Class / Category | Count | Percentage |")
        lines.append(f"| :--- | :---: | :---: |")
        # top 25 classes if many
        items = list(dist.items())[:25]
        for k, v in items:
            pct = v / info['total_records'] * 100
            lines.append(f"| `{k}` | {v:,} | {pct:.2f}% |")
        if len(dist) > 25:
            lines.append(f"| *... and {len(dist)-25} additional classes* | | |")
        lines.append("")

    if extra_notes:
        lines.extend([
            f"## 5. Dataset Observations & Limitations",
            extra_notes,
            f""
        ])

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Generated Markdown Report: {filename}")

def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 1. NYC 311 Analysis
    print("Analyzing NYC 311 Raw Dataset...")
    df_nyc = pd.read_csv(NYC_RAW, low_memory=False)
    # Composite text for NYC 311: descriptor or complaint_type + descriptor
    # For baseline text stats let's check 'descriptor'
    nyc_info = analyze_dataset(
        df=df_nyc,
        dataset_name="NYC 311 Service Requests (Primary Dataset)",
        text_col="descriptor",
        label_cols=["agency", "agency_name", "complaint_type", "borough", "status"]
    )
    
    nyc_notes = """
- **Supervised Targets**: 
  - Routing Target: `agency` (17 distinct agencies in sample) and `agency_name`.
  - Specific Category: `complaint_type` (77 distinct categories in sample).
- **Text Composition**: NYC 311 requests do not contain a single unstructured paragraph. Instead, they provide structured civic defect descriptors (`descriptor`), categorical problem types (`complaint_type`), location types, and administrative resolution details (`resolution_description`).
  - Recommendation: Create a concatenated feature `text = complaint_type + ': ' + descriptor` for text classification.
- **Urgency Ground Truth**: NYC 311 does NOT natively contain an explicit 'P1/P2/P3' or 'Low/Medium/High' urgency tag in the SODA feed. Agency routing is explicit, but severity requires mapping from complaint severity guidelines, SLA resolution urgency (time to close), and NLI zero-shot inference.
"""
    generate_markdown_report(
        nyc_info, 
        os.path.join(REPORTS_DIR, "nyc311_verification_report.md"),
        nyc_notes
    )
    with open(os.path.join(REPORTS_DIR, "nyc311_verification_report.json"), "w", encoding="utf-8") as f:
        json.dump(nyc_info, f, indent=2)

    # 2. BanglaPSG Analysis
    print("Analyzing BanglaPSG Raw Dataset...")
    df_bangla = pd.read_csv(BANGLA_RAW)
    bangla_info = analyze_dataset(
        df=df_bangla,
        dataset_name="BanglaPSG Civic Grievance Dataset (Supplementary Dataset)",
        text_col="Grievance Text",
        label_cols=["Category", "Severity"]
    )

    bangla_notes = """
- **Supervised Targets**: 
  - Domain Category: Exactly 6 public service categories (`Road & Transport`, `Electricity`, `Waste`, `Water`, `Healthcare`, `Food`).
  - Severity Level: Exactly 3 severity levels (`High`, `Medium`, `Low`), annotated by native Bangla speakers.
- **Natural Language**: Full Bangla Unicode text with genuine informal grammar, colloquial complaints, dialectal variations, and social media reporting styles.
- **Benchmarking Value**: Crucial benchmark control because it provides genuine human-annotated severity ground truth, allowing direct validation of NLI urgency predictions and cross-lingual zero-shot classification without synthetic proxies.
"""
    generate_markdown_report(
        bangla_info,
        os.path.join(REPORTS_DIR, "banglapsg_verification_report.md"),
        bangla_notes
    )
    with open(os.path.join(REPORTS_DIR, "banglapsg_verification_report.json"), "w", encoding="utf-8") as f:
        json.dump(bangla_info, f, indent=2)

    print("\n[SUCCESS] Completed verification reports for both datasets.")

if __name__ == "__main__":
    main()

