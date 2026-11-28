import requests
import re
import json

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
r = requests.get(url, headers=headers, timeout=20)
scripts = re.findall(r'<script[^>]*>(.*?)</script>', r.text, re.DOTALL)
for i, s in enumerate(scripts):
    if "http://schema.org/" in s:
        try:
            data = json.loads(s)
            print("SCHEMA JSON:")
            print(json.dumps(data, indent=2))
        except Exception as e:
            print("Raw text:", s)
