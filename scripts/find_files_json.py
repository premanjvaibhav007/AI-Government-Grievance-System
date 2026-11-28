import requests
import re
import json

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
r = requests.get(url, headers=headers)

# Find where "files" or "BanglaPSG" appears in the JSON block
for m in re.finditer(r'\{"id":"w6c4zx5t2s', r.text):
    start = m.start()
    # Find matching brace
    print("Found dataset JSON at pos:", start)
    chunk = r.text[start:start+10000]
    # Let's see if files are listed
    files_idx = chunk.find('"files"')
    if files_idx != -1:
        print("FILES CHUNK:", chunk[files_idx:files_idx+1000])
    else:
        print("Chunk preview:", chunk[:300])

# Search for "BanglaPSG-Grievance-Dataset" anywhere
match = re.search(r'BanglaPSG-Grievance-Dataset[^\'"]*', r.text)
if match:
    idx = match.start()
    print("MATCH BanglaPSG:", r.text[max(0, idx-200):min(len(r.text), idx+200)])
else:
    print("BanglaPSG-Grievance-Dataset string not found directly in HTML text")

