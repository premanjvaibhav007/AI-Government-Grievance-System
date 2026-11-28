import requests

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

url = "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files?version=1&$limit=100"
r = requests.get(url, headers=headers)
print("Files endpoint status:", r.status_code)
if r.status_code == 200:
    data = r.json()
    print("Files response type:", type(data))
    if isinstance(data, list):
        print("Count:", len(data))
        for f in data:
            print("File:", f.get("filename"), f.get("id"), f.get("size"), f.get("download_url"))
    elif isinstance(data, dict):
        print("Keys:", data.keys())
        print("Files:", data.get("files", data.get("results")))
else:
    print("Body:", r.text[:300])

# Also test zip endpoint
zip_url = "https://data.mendeley.com/api/datasets-v2/datasets/w6c4zx5t2s/zip?version=1"
rz = requests.get(zip_url, headers={"User-Agent": headers["User-Agent"]})
print("Zip endpoint status:", rz.status_code)
if rz.status_code == 200:
    print("Zip content-type:", rz.headers.get("content-type"))
    print("Zip length:", len(rz.content))

