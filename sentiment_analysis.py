from pathlib import Path
import re
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "reviews.csv").dropna(subset=["review", "sentiment"])
df["sentiment"] = df["sentiment"].str.lower().str.strip()
df = df[df["sentiment"].isin(["positive", "negative"])].copy()
df["review"] = df["review"].astype(str).str.lower().str.replace(r"[^a-z0-9\\s]", " ", regex=True).str.replace(r"\\s+", " ", regex=True).str.strip()
df = df[df["review"].ne("")]
if df["sentiment"].value_counts().min() < 2:
    raise ValueError("Need at least two reviews per sentiment.")
X_train, X_test, y_train, y_test = train_test_split(df["review"], df["sentiment"], test_size=0.25, random_state=42, stratify=df["sentiment"])
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("=" * 50)
print("AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
print("=" * 50)
print("Dataset size:", len(df))
print("Training size:", len(X_train), "| Testing size:", len(X_test))
print(f"Accuracy: {accuracy_score(y_test, pred):.2%}")
print(f"Positive-class F1-score: {f1_score(y_test, pred, pos_label='positive'):.4f}")
print(classification_report(y_test, pred, zero_division=0))
joblib.dump(model, BASE / "sentiment_model.joblib")
ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=["negative", "positive"])
plt.title("Sentiment Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig(BASE / "confusion_matrix.png", dpi=150)
plt.close()
print("Saved model and confusion_matrix.png")
while True:
    review = input("Enter a new review (or type exit): ").strip()
    if review.lower() == "exit":
        break
    if not review:
        continue
    cleaned = re.sub(r"[^a-z0-9\\s]", " ", review.lower())
    print("Predicted sentiment:", model.predict([cleaned])[0].upper())
