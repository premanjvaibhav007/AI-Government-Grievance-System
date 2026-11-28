import requests
import json

urls_to_test = [
    "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/1",
    "https://data.mendeley.com/public-api/datasets/w6c4zx5t2s/1/files",
    "https://data.mendeley.com/datasets/w6c4zx5t2s/1"
]

headers = {
    "User-Agent": "AcademicResearch-NLP-ComplaintTriage/1.0"
}

for u in urls_to_test:
    try:
        r = requests.get(u, headers=headers, timeout=15)
        print(f"URL: {u} -> Status: {r.status_code}")
        if r.status_code == 200:
            content_type = r.headers.get("content-type", "")
            print(f"Content-Type: {content_type}")
            if "json" in content_type:
                data = r.json()
                print("Keys:", list(data.keys()) if isinstance(data, dict) else len(data))
                if isinstance(data, dict) and "files" in data:
                    print("Files:", [(f.get("name"), f.get("download_url"), f.get("size")) for f in data["files"]])
                elif isinstance(data, list):
                    print("List items:", len(data))
                    if data and isinstance(data[0], dict):
                        print("Sample item:", data[0])
    except Exception as e:
        print(f"Error {u}: {e}")
