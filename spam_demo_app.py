# spam_demo_app.py
import streamlit as st
import joblib
import os

ARTIFACTS_DIR = "artifacts"

st.title("SpamShield - AI Email Filter (Demo)")
st.write("Enter your email message below and check if it's spam or not.")

# Load saved model and vectorizer from artifacts
try:
    model_path = os.path.join(ARTIFACTS_DIR, "spam_model.pkl")
    vectorizer_path = os.path.join(ARTIFACTS_DIR, "vectorizer.pkl")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
except FileNotFoundError:
    st.error("Please run main.py first to create model and vectorizer files.")
    st.stop()

# Input box
email_text = st.text_area("Type your email text here:")

# When button clicked
if st.button("Check for Spam"):
    if email_text.strip() == "":
        st.warning("Please type some text first!")
    else:
        features = vectorizer.transform([email_text])
        prediction = model.predict(features)[0]
        if prediction == "spam":
            st.error("This looks like SPAM!")
        else:
            st.success("This seems like a genuine message!")
