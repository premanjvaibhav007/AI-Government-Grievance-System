import requests
import re
import json

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
}
r = requests.get(url, headers=headers, timeout=20)
print("Page length:", len(r.text))

# Search for direct download links or zip / csv / json
matches = re.findall(r'href=[\'"]([^\'"]*(?:download|files|api)[^\'"]*)[\'"]', r.text, re.IGNORECASE)
print("Href matches:", set(matches[:20]))

# Search for file objects or JSON data embedded in the page
scripts = re.findall(r'<script[^>]*>(.*?)</script>', r.text, re.DOTALL)
print(f"Total script tags: {len(scripts)}")
for i, s in enumerate(scripts):
    if "files" in s or "download" in s or "data.mendeley.com" in s:
        # Check if it contains JSON
        m = re.findall(r'\{[^{}]*"name"[^{}]*"download_url"[^{}]*\}', s)
        if m:
            print(f"Found file pattern in script {i}: {m[:3]}")
        # Search for any file names like .csv, .xlsx, .zip, .json
        file_matches = re.findall(r'[\'"][^\'"]+\.(?:csv|xlsx|zip|json|tar|gz)[\'"]', s, re.IGNORECASE)
        if file_matches:
            print(f"Script {i} file extensions:", set(file_matches[:10]))
