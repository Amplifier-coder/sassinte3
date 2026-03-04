from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
API_KEY = "AIzaSyCmSLs4Eu7WcH8R9ZVAtQmIGUuTxTTMza0"

model = joblib.load("resume_classifier.pkl")
vectorizer = joblib.load("vectorizer.pkl")

class ResumeInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Resume AI API is running"}

@app.post("/predict")
def predict(data: ResumeInput, x_api_key: str = Header(None)):
    
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    text_vectorized = vectorizer.transform([data.text])
    prediction = model.predict(text_vectorized)
    
    return {"predicted_category": prediction[0]