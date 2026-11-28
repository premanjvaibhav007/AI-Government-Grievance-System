import requests
import re
import json

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0"
}
r = requests.get(url, headers=headers, timeout=20)

for line in r.text.splitlines():
    if "window.__" in line or "data-state" in line or "INITIAL_STATE" in line or "w6c4zx5t2s" in line:
        print("MATCH LINE:", line[:200])

# Search for download / file links
urls = re.findall(r'https?://[^\s"\'<>]+', r.text)
for u in urls:
    if any(k in u.lower() for k in ["download", "file", "zip", "csv", "mendeley", "s3"]):
        print("URL:", u)
