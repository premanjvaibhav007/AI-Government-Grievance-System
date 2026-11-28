import requests
import re

url = "https://data.mendeley.com/datasets/bundle.js?8814bfd8bfcb6231e2b5"
r = requests.get(url, timeout=20)
print("Bundle size:", len(r.text))

# Search for api paths in bundle
paths = re.findall(r'[\'"`](/api/[^\'"`]+|/public-files/[^\'"`]+|https?://[^\'"`]+api[^\'"`]*)[\'"`]', r.text)
print("Unique paths with api:", set(paths[:30]))

# Search for "files" endpoint
file_endpoints = re.findall(r'[\'"`][^\'"`]*files[^\'"`]*[\'"`]', r.text)
candidates = [f for f in set(file_endpoints) if len(f) < 80 and "/" in f]
print("File endpoint candidates:", candidates[:20])

