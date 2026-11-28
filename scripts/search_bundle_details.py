import requests
import re

url = "https://data.mendeley.com/datasets/bundle.js?8814bfd8bfcb6231e2b5"
r = requests.get(url, timeout=20)

for m in re.finditer(r'files/:fileId', r.text):
    start = max(0, m.start() - 200)
    end = min(len(r.text), m.end() + 200)
    print("Match files/:fileId:", r.text[start:end])

for m in re.finditer(r'api/datasets', r.text):
    start = max(0, m.start() - 100)
    end = min(len(r.text), m.end() + 100)
    print("Match api/datasets:", r.text[start:end])

