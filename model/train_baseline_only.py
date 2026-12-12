"""Train only the TF-IDF + Logistic Regression baseline and save it for the API.

The full mBERT weights are 2 GB, so the deployed API uses this baseline model.
"""
import os
import pickle
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.preprocess import clean_text, custom_tokenizer  # noqa: E402

df = pd.read_csv("data/mental_health_hinglish.csv")
df["clean"] = df["text"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

vectorizer = TfidfVectorizer(tokenizer=custom_tokenizer, max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
model.fit(X_train_vec, y_train)

preds = model.predict(X_test_vec)
print("Baseline Accuracy:", round(accuracy_score(y_test, preds), 4))
print(classification_report(y_test, preds))

os.makedirs("backend", exist_ok=True)
path = "backend"
with open(os.path.join(path, "baseline_model.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(path, "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("Saved backend/baseline_model.pkl and backend/tfidf_vectorizer.pkl")
print("Sizes:", [os.path.getsize(os.path.join(path, n)) for n in ("baseline_model.pkl", "tfidf_vectorizer.pkl")])
