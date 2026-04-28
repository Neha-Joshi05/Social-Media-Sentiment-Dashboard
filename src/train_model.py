import os, sys, json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_dataframe

DATA_PATH   = "data/social_media_data.csv"
MODEL_PATH  = "models/sentiment_model.pkl"
VEC_PATH    = "models/vectorizer.pkl"
REPORT_PATH = "outputs/training_report.json"

def train():
    # 1. Load data
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows")

    # 2. Preprocess
    df = preprocess_dataframe(df)

    # 3. Split
    X = df["cleaned_text"]
    y = df["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 4. TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # 5. Train model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    # 6. Evaluate
    y_pred   = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    cm       = confusion_matrix(y_test, y_pred, labels=["positive", "negative", "neutral"])

    print(f"\nAccuracy : {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(cm)

    # 7. Save model and vectorizer
    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model,      MODEL_PATH)
    joblib.dump(vectorizer, VEC_PATH)

    # 8. Save report for dashboard
    report = {
        "accuracy": round(accuracy * 100, 2),
        "confusion_matrix": cm.tolist(),
        "labels": ["positive", "negative", "neutral"],
        "report": classification_report(y_test, y_pred, output_dict=True)
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nModel saved     -> {MODEL_PATH}")
    print(f"Vectorizer saved -> {VEC_PATH}")
    print(f"Report saved     -> {REPORT_PATH}")

if __name__ == "__main__":
    train()