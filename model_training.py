import joblib
from sklearn.naive_bayes import MultinomialNB
import os

def train(artifacts_dir="artifacts"):
    # Load preprocessed data
    X_train = joblib.load(os.path.join(artifacts_dir, "X_train_tfidf.pkl"))
    y_train = joblib.load(os.path.join(artifacts_dir, "y_train.pkl"))

    # Training model
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, os.path.join(artifacts_dir, "spam_model.pkl"))
    print(" Model trained!")