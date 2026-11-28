import requests

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

for folder_id in ["", "root", "null", "undefined"]:
    u = f"https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files?folder_id={folder_id}&version=1&$limit=100"
    r = requests.get(u, headers=headers)
    print(f"folder_id={folder_id} -> {r.status_code}: {r.text[:300]}")

