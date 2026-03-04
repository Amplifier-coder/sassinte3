import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample dataset (replace later with real dataset)
data = {
    "resume_text": [
        "Experienced in Python machine learning and data analysis",
        "Skilled in React, JavaScript and frontend development",
        "Recruitment and HR management experience",
        "SEO marketing and digital campaigns",
        "Java backend and Spring Boot development"
    ],
    "category": [
        "Data Scientist",
        "Web Developer",
        "HR",
        "Marketing",
        "Software Developer"
    ]
}

df = pd.DataFrame(data)

X = df["resume_text"]
y = df["category"]

# Vectorize text
vectorizer = TfidfVectorizer(stop_words="english")
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vectorized, y)

# Save files
joblib.dump(model, "resume_classifier.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and vectorizer saved successfully!")