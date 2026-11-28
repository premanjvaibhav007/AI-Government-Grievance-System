"""
NYC 311 Dataset Download Script
Endpoint: https://data.cityofnewyork.us/resource/erm2-nwe9.json
Downloads raw NYC 311 Service Requests using SODA API pagination and batching.
Preserves raw data strictly in data/raw/nyc311/original_download.csv
"""

import os
import sys
import argparse
import time
import requests
import pandas as pd
from typing import List, Dict, Any

API_ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"

SELECTED_FIELDS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "agency_name",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "incident_address",
    "city",
    "borough",
    "status",
    "resolution_description",
    "latitude",
    "longitude"
]

def download_nyc311(
    target_count: int = 20000,
    batch_size: int = 5000,
    output_path: str = "data/raw/nyc311/original_download.csv",
    app_token: str = None
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    headers = {
        "User-Agent": "AcademicResearch-NLP-ComplaintTriage/1.0"
    }
    if app_token:
        headers["X-App-Token"] = app_token

    select_clause = ",".join(SELECTED_FIELDS)
    records: List[Dict[str, Any]] = []
    offset = 0

    print(f"==================================================")
    print(f"Starting NYC 311 Download: Target {target_count} records")
    print(f"Batch size: {batch_size} | Fields: {len(SELECTED_FIELDS)}")
    print(f"Output Destination: {output_path}")
    print(f"==================================================")

    start_time = time.time()
    
    # We query records ordered by created_date desc to get the most recent valid service requests
    # with valid descriptor and complaint_type
    where_clause = "complaint_type IS NOT NULL AND descriptor IS NOT NULL"

    while len(records) < target_count:
        fetch_limit = min(batch_size, target_count - len(records))
        params = {
            "$select": select_clause,
            "$where": where_clause,
            "$order": "created_date DESC",
            "$limit": fetch_limit,
            "$offset": offset
        }

        retries = 3
        batch_data = None
        for attempt in range(retries):
            try:
                response = requests.get(API_ENDPOINT, params=params, headers=headers, timeout=45)
                if response.status_code == 200:
                    batch_data = response.json()
                    break
                else:
                    print(f"  [Attempt {attempt+1}] HTTP {response.status_code}: {response.text[:200]}")
                    time.sleep(2)
            except Exception as e:
                print(f"  [Attempt {attempt+1}] Connection error: {e}")
                time.sleep(3)

        if batch_data is None:
            raise RuntimeError(f"Failed to fetch batch at offset {offset} after {retries} attempts.")

        if not batch_data:
            print(f"No more records returned from API at offset {offset}.")
            break

        records.extend(batch_data)
        offset += len(batch_data)
        elapsed = time.time() - start_time
        print(f"Fetched {len(records)} / {target_count} records (offset={offset}, batch={len(batch_data)}) [{elapsed:.1f}s]")

        # Polite rate limit pause
        time.sleep(0.5)

    df = pd.DataFrame(records)
    
    # Ensure all selected fields exist in dataframe
    for col in SELECTED_FIELDS:
        if col not in df.columns:
            df[col] = None
    df = df[SELECTED_FIELDS]

    # Save RAW downloaded file without modifications
    df.to_csv(output_path, index=False, encoding="utf-8")
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Successfully saved {len(df)} raw records to: {output_path} ({file_size_mb:.2f} MB)")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download raw NYC 311 service requests")
    parser.add_argument("--sample_size", type=int, default=20000, help="Number of records to download (e.g. 20000 or 50000)")
    parser.add_argument("--batch_size", type=int, default=5000, help="Batch size per SODA request")
    parser.add_argument("--output", type=str, default="data/raw/nyc311/original_download.csv", help="Target CSV file path")
    parser.add_argument("--app_token", type=str, default=None, help="Optional Socrata App Token")
    args = parser.parse_args()

    download_nyc311(
        target_count=args.sample_size,
        batch_size=args.batch_size,
        output_path=args.output,
        app_token=args.app_token
    )

