import requests
import re
import json

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
r = requests.get(url, headers=headers)

# Find all uuids in the page
uuids = re.findall(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', r.text, re.IGNORECASE)
print("UUIDs in HTML:", set(uuids))

# Let's check for any api calls made in JS files
js_urls = re.findall(r'src=["\']([^"\']+\.js[^"\']*)["\']', r.text)
print("JS URLs:", js_urls)

