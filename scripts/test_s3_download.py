import requests

url = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/f3fa9116-6ca0-498b-8d7d-23289e374401"
r = requests.get(url, stream=True)
print("S3 direct status:", r.status_code)
print("Content-Type:", r.headers.get("content-type"))
print("Content-Length:", r.headers.get("content-length"))

