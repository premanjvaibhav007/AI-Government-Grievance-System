import requests
import re

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
}
r = requests.get(url, headers=headers, timeout=20)
print("Status:", r.status_code)

# Find all occurrences of file extensions or json-like structures
matches = re.findall(r'(\{[^{}]*w6c4zx5t2s[^{}]*\})', r.text)
print("Matches with w6c4zx5t2s:", len(matches))
for m in matches[:5]:
    print(m)

# Find all JSON structures inside script tags
scripts = re.findall(r'<script[^>]*>(.*?)</script>', r.text, re.DOTALL)
for i, s in enumerate(scripts):
    if "application/ld+json" in s or "schema.org" in s or "distribution" in s or "contentUrl" in s:
        print(f"Schema.org script found in script {i}:", s[:500])
