import os
import urllib.request
import zipfile
import pandas as pd

os.makedirs("data", exist_ok=True)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
zip_path = "data/smsspamcollection.zip"

print("Downloading dataset...")
urllib.request.urlretrieve(url, zip_path)

print("Extracting...")
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall("data")

print("Formatting...")
# The dataset is tab-separated with columns: label, text
df = pd.read_csv("data/SMSSpamCollection", sep='\t', header=None, names=["label", "text"])

# The labels in SMSSpamCollection are "ham" and "spam". We'll just save it as emails.csv
df.to_csv("data/emails.csv", index=False)
print("Saved data/emails.csv successfully. Shape:", df.shape)
