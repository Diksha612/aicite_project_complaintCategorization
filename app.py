import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Page title
st.title("AI-Based Complaint Classification System")

st.write("Enter a complaint below and the AI model will predict its category.")

# Load dataset
data = pd.read_csv("complaints_dataset.csv")

X = data["complaint"]
y = data["category"]

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_tfidf = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_tfidf, y)

# User input
user_input = st.text_area("Enter your complaint here:")

if st.button("Predict Category"):
    if user_input.strip() == "":
        st.warning("Please enter a complaint.")
    else:
        user_input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(user_input_tfidf)
        st.success(f"Predicted Category: {prediction[0]}")
