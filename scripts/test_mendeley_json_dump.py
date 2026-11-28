import requests

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/vnd.mendeley-public-dataset.1+json"
}

url = "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/files?version=1&$limit=100"
r = requests.get(url, headers=headers)
print("Files response:", r.json())

zip_url = "https://data.mendeley.com/api/datasets-v2/datasets/w6c4zx5t2s/zip?version=1"
rz = requests.get(zip_url, headers=headers)
print("Zip response:", rz.json())

