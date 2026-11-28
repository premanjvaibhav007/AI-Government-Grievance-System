import requests
import json

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

file_id = "522e0332-43ad-4676-9380-4d13cdb99378"

urls = [
    f"https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files/{file_id}",
    f"https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files/{file_id}/file_downloaded",
    f"https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files/{file_id}?version=1",
    f"https://data.mendeley.com/datasets/w6c4zx5t2s/1/files/{file_id}",
]

for u in urls:
    r = requests.get(u, headers=headers, allow_redirects=False)
    print(f"{u} -> Status: {r.status_code}")
    if "Location" in r.headers:
        print("  Redirect Location:", r.headers["Location"])
    elif r.status_code == 200:
        print("  Body:", r.text[:300])

