import requests
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

# In bundle.js, we saw:
# `https://${l}${s.publicApiBaseUrl}/datasets/${t}/files?folder_id=${i}&version=${n}&$start=${c}&$limit=1000`
# Let's test with and without folder_id:
urls = [
    "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files?version=1",
    "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/1/files",
    "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files",
    "https://data.mendeley.com/datasets/w6c4zx5t2s/1",
]

for u in urls:
    r = requests.get(u, headers=headers)
    print(u, "->", r.status_code)
    if r.status_code == 200:
        print("Content:", r.text[:300])

