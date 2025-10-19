import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def clean_text(text):
    text = re.sub(r"http\S+|www\S+", '', text)  # remove links
    text = re.sub(r"[^A-Za-z ]", '', text)      # keep only letters
    return text.lower()

def preprocess(csv_path="spam.csv", artifacts_dir="artifacts"):
    if not os.path.exists(artifacts_dir):
        os.makedirs(artifacts_dir)

    # Load dataset
    data = pd.read_csv(csv_path)
    data['text'] = data['text'].apply(clean_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], data['label'], test_size=0.2, random_state=42
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Save artifacts
    joblib.dump(vectorizer, os.path.join(artifacts_dir, "vectorizer.pkl"))
    joblib.dump(X_train_tfidf, os.path.join(artifacts_dir, "X_train_tfidf.pkl"))
    joblib.dump(X_test_tfidf, os.path.join(artifacts_dir, "X_test_tfidf.pkl"))
    joblib.dump(y_train, os.path.join(artifacts_dir, "y_train.pkl"))
    joblib.dump(y_test, os.path.join(artifacts_dir, "y_test.pkl"))

    print(" Preprocessing done!")