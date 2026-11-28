import requests
import re

url = "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
r = requests.get(url, headers=headers)

uuids = ['7377952c-6404-4428-bbfc-77242cfc301e', 'd2d4b836-fdce-4f54-81e1-6a70090c0e08', '01d9c749-3c4d-4431-9df3-620b2dcfe144', 'bf49d013-8123-3337-b2b7-0ad8a3dfc6c0', '07f961a8-9ba6-498c-a6ba-2626633af5d7', 'ba7c3ec7-e372-4fd9-8f5b-ae3c08b85815']

for u in uuids:
    idx = r.text.find(u)
    if idx != -1:
        start = max(0, idx - 150)
        end = min(len(r.text), idx + 150)
        print(f"=== UUID: {u} ===")
        print(r.text[start:end])

