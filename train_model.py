import pandas as pd
import pickle
import nltk
import re
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

print("=== Resume Screening Model Training ===")

nltk.download('stopwords')

def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

print("Current Working Directory:")
print(os.getcwd())

# Load dataset
try:
    df = pd.read_csv("resume_dataset.csv")
    print("Dataset Loaded Successfully")
except Exception as e:
    print("Error loading CSV:", e)
    exit()

df["Resume"] = df["Resume"].astype(str).apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Resume"])
y = df["Category"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

try:
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print("model.pkl and vectorizer.pkl CREATED ✅")
except Exception as e:
    print("Error saving files:", e)
