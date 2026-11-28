import requests
import json

url = "https://api.data.mendeley.com/datasets/w6c4zx5t2s"
headers = {
    "User-Agent": "AcademicResearch-NLP-ComplaintTriage/1.0"
}

r = requests.get(url, headers=headers, timeout=20)
print("Status:", r.status_code)
if r.status_code == 200:
    data = r.json()
    print("Dataset Title:", data.get("name"))
    print("Files in dataset:")
    for f in data.get("files", []):
        print(f" - ID: {f.get('id')} | Name: {f.get('name')} | Size: {f.get('size')} | Download: {f.get('download_url')}")
else:
    print("Response:", r.text)
