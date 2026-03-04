from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

# Load model
model = joblib.load("resume_classifier.pkl")
vectorizer = joblib.load("vectorizer.pkl")

class ResumeInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Resume AI API is running"}

@app.post("/predict")
def predict(data: ResumeInput):
    text_vectorized = vectorizer.transform([data.text])
    prediction = model.predict(text_vectorized)
    return {"predicted_category": prediction[0]}