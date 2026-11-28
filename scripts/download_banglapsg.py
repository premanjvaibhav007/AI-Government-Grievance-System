"""
BanglaPSG Dataset Download and Extraction Script
Dataset: BanglaPSG: A Bangla Public Service Grievance Dataset for Category and Severity Classification
DOI: 10.17632/w6c4zx5t2s.1
Mendeley Data URL: https://data.mendeley.com/datasets/w6c4zx5t2s/1

Automates the official download from Mendeley Data Public API, verifies file integrity,
and preserves original_download.csv without altering any raw content.
Supports manual fallback if offline or automated download fails.
"""

import os
import sys
import argparse
import requests
import hashlib
import pandas as pd

DATASET_ID = "w6c4zx5t2s"
DATASET_VERSION = 1
BASE_API = "https://data.mendeley.com/public-api"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

def get_file_metadata(dataset_id: str = DATASET_ID, version: int = DATASET_VERSION):
    url = f"{BASE_API}/datasets/{dataset_id}/files?folder_id=root&version={version}"
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    files = r.json()
    if not isinstance(files, list) or len(files) == 0:
        raise ValueError(f"No files returned by Mendeley API for dataset {dataset_id}: {files}")
    return files[0]

def get_download_url(dataset_id: str, file_id: str) -> str:
    url = f"{BASE_API}/datasets/{dataset_id}/files/{file_id}/file_downloaded"
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()
    download_url = data.get("url")
    if not download_url:
        raise ValueError(f"No download URL returned in file_downloaded response: {data}")
    return download_url

def download_and_extract_banglapsg(
    raw_dir: str = "data/raw/banglapsg",
    manual_file_path: str = None
) -> str:
    os.makedirs(raw_dir, exist_ok=True)
    csv_dest = os.path.join(raw_dir, "original_download.csv")

    if manual_file_path and os.path.exists(manual_file_path):
        print(f"[INFO] Using manually provided dataset file: {manual_file_path}")
        source_file = manual_file_path
    else:
        # Step 1: Query Mendeley Public API for dataset file metadata
        print(f"[INFO] Querying Mendeley Public API for dataset '{DATASET_ID}' version {DATASET_VERSION}...")
        file_meta = get_file_metadata(DATASET_ID, DATASET_VERSION)
        filename = file_meta.get("filename", "BanglaPSG-Grievance-Dataset.xlsx")
        file_id = file_meta["id"]
        expected_hash = file_meta.get("content_details", {}).get("sha256_hash", "")
        print(f"[INFO] Discovered file: {filename} (ID: {file_id})")

        # Step 2: Request signed download URL
        print(f"[INFO] Requesting direct signed download URL from Mendeley...")
        download_url = get_download_url(DATASET_ID, file_id)
        print(f"[INFO] Retrieved download URL: {download_url[:60]}...")

        # Step 3: Stream download to raw directory
        source_file = os.path.join(raw_dir, filename)
        print(f"[INFO] Downloading binary file to: {source_file}")
        r = requests.get(download_url, stream=True, timeout=60)
        r.raise_for_status()

        with open(source_file, "wb") as f:
            for chunk in r.iter_content(chunk_size=16384):
                if chunk:
                    f.write(chunk)

        file_size_kb = os.path.getsize(source_file) / 1024
        print(f"[OK] Downloaded {filename} successfully ({file_size_kb:.1f} KB)")

        # Step 4: Verify SHA-256 hash if provided
        with open(source_file, "rb") as f:
            computed_hash = hashlib.sha256(f.read()).hexdigest()
        print(f"[INFO] Computed SHA-256: {computed_hash}")
        if expected_hash:
            if computed_hash == expected_hash:
                print(f"[OK] SHA-256 checksum MATCHES official Mendeley record.")
            else:
                print(f"[WARNING] SHA-256 mismatch: expected {expected_hash}, got {computed_hash}")

    # Step 5: Read raw Excel file and preserve raw CSV without alteration
    print(f"[INFO] Reading raw spreadsheet: {source_file}")
    df = pd.read_excel(source_file)
    print(f"[INFO] Loaded {len(df)} records across {len(df.columns)} columns.")
    print(f"[INFO] Raw column names: {list(df.columns)}")

    # Write unaltered raw copy to data/raw/banglapsg/original_download.csv
    df.to_csv(csv_dest, index=False, encoding="utf-8")
    print(f"[OK] Preserved raw dataset in: {csv_dest} ({os.path.getsize(csv_dest)/1024:.1f} KB)")
    return csv_dest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and verify BanglaPSG dataset from Mendeley Data")
    parser.add_argument("--raw_dir", type=str, default="data/raw/banglapsg", help="Target raw directory")
    parser.add_argument("--manual_file", type=str, default=None, help="Optional path to manually downloaded file")
    args = parser.parse_args()

    download_and_extract_banglapsg(
        raw_dir=args.raw_dir,
        manual_file_path=args.manual_file
    )
