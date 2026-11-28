import requests

url = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
params = {
    "$limit": 5
}
headers = {
    "User-Agent": "AcademicResearch-NLP-ComplaintTriage/1.0"
}
response = requests.get(url, params=params, headers=headers, timeout=15)
print("Status:", response.status_code)
if response.status_code == 200:
    data = response.json()
    print("Fetched records:", len(data))
    if data:
        print("Columns:", list(data[0].keys()))
        print("Sample:", data[0])
else:
    print("Response text:", response.text)
