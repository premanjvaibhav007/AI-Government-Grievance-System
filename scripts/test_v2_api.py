import requests

base_urls = [
    "https://data.mendeley.com/api/datasets-v2/datasets/w6c4zx5t2s/1",
    "https://data.mendeley.com/api/datasets-v2/datasets/w6c4zx5t2s/1/files",
    "https://data.mendeley.com/api/datasets-v2/w6c4zx5t2s/1/files",
    "https://data.mendeley.com/api/datasets-v2/w6c4zx5t2s/1",
    "https://data.mendeley.com/datasets/w6c4zx5t2s/1/files"
]

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*"
}

for u in base_urls:
    try:
        r = requests.get(u, headers=headers, timeout=15)
        print(f"{u} -> {r.status_code}")
        if r.status_code == 200:
            print("Response:", r.text[:500])
    except Exception as e:
        print(f"Error {u}: {e}")

