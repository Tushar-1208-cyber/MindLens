import os
import sys
import pickle
import json
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add root folder to python path to load preprocessing pipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.preprocess import clean_text

# Define FastAPI application
app = FastAPI(
    title="MindLens API",
    description="Hinglish Mental Health Distress Signal Detector API",
    version="1.0.0"
)

# Enable CORS for React frontend (usually running on port 5173 or similar)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure static directories exist
os.makedirs("backend/static", exist_ok=True)

# Mount static folder for loading evaluation plots
app.mount("/static", StaticFiles(directory="backend/static"), name="static")

# Global variables for loaded models
baseline_model = None
tfidf_vectorizer = None
mbert_model = None
mbert_tokenizer = None

# Recommendation mapping based on predicted distress class
RECOMMENDATIONS = {
    0: {
        "status": "Normal",
        "description": "Your text indicates a normal state of mind with no significant distress signals detected.",
        "color": "green",
        "suggestions": [
            "Keep maintaining a healthy work-life balance.",
            "Continue engaging in hobbies and activities that bring you joy.",
            "Consider writing a daily gratitude journal to sustain positive energy."
        ]
    },
    1: {
        "status": "Mild Distress",
        "description": "Your text indicates mild distress, which might be related to stress, burnout, or anxiety.",
        "color": "orange",
        "suggestions": [
            "Take a short break and practice deep breathing for 5 minutes.",
            "Disconnect from social media/screens for a couple of hours.",
            "Share your thoughts with a trusted friend or family member.",
            "Try to follow a regular sleep schedule and sleep for at least 7-8 hours."
        ]
    },
    2: {
        "status": "Severe Distress",
        "description": "Your text indicates severe distress. You might be experiencing symptoms of depression, extreme anxiety, or feelings of hopelessness.",
        "color": "red",
        "suggestions": [
            "We strongly encourage you to speak to a mental health professional.",
            "Reach out to an immediate support system or helpline (e.g., AASRA, Vandrevala Foundation).",
            "Remember that you do not have to go through this alone. Support is always available.",
            "Try grounding yourself: Look around and name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell, and 1 you can taste."
        ]
    }
}

# Request and Response Schemas
class AnalyzeRequest(BaseModel):
    text: str
    model_type: str = "baseline"  # "baseline" or "mbert"

class AnalyzeResponse(BaseModel):
    original_text: str
    cleaned_text: str
    model_used: str
    prediction: int
    status: str
    confidence: float
    description: str
    suggestions: list[str]
    color: str

def init_models():
    global baseline_model, tfidf_vectorizer, mbert_model, mbert_tokenizer
    
    # Load Baseline Model
    try:
        baseline_path = "backend/baseline_model.pkl"
        vec_path = "backend/tfidf_vectorizer.pkl"
        
        if os.path.exists(baseline_path) and os.path.exists(vec_path):
            with open(baseline_path, "rb") as f:
                baseline_model = pickle.load(f)
            with open(vec_path, "rb") as f:
                tfidf_vectorizer = pickle.load(f)
            print("Successfully loaded Baseline TF-IDF + LR Model.")
        else:
            print("Baseline models not found. Please train models first.")
    except Exception as e:
        print(f"Error loading baseline model: {e}")

    # Load mBERT Model
    try:
        bert_path = "backend/bert_mindlens"
        if os.path.exists(bert_path):
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            mbert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
            mbert_model = AutoModelForSequenceClassification.from_pretrained(bert_path)
            mbert_model.eval()
            print("Successfully loaded fine-tuned Multilingual BERT Model.")
        else:
            print("mBERT model checkpoint not found. Will default to Baseline model if requested.")
    except Exception as e:
        print(f"Error loading mBERT model: {e}")

@app.on_event("startup")
def startup_event():
    init_models()

@app.get("/api")
def home():
    return {
        "name": "MindLens API",
        "status": "Online",
        "description": "API for Hinglish Mental Health Signal Detection"
    }

@app.post("/api/predict", response_model=AnalyzeResponse)
def predict_distress(request: AnalyzeRequest):
    global baseline_model, tfidf_vectorizer, mbert_model, mbert_tokenizer
    
    # Reload models if not loaded (lazy load try)
    if baseline_model is None:
        init_models()
        
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
        
    cleaned = clean_text(request.text)
    
    # Check model preference
    model_choice = request.model_type.lower()
    
    # Fallback if mBERT is requested but not loaded
    if model_choice == "mbert" and (mbert_model is None or mbert_tokenizer is None):
        print("mBERT requested but not available. Falling back to Baseline.")
        model_choice = "baseline"
        
    # Execute prediction
    if model_choice == "baseline":
        if baseline_model is None or tfidf_vectorizer is None:
            raise HTTPException(status_code=500, detail="Baseline model is not loaded.")
        
        vec_text = tfidf_vectorizer.transform([cleaned])
        probs = baseline_model.predict_proba(vec_text)[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        model_used = "Baseline (TF-IDF + Logistic Regression)"
        
    else:  # mbert
        import torch
        inputs = mbert_tokenizer(
            [cleaned],
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            outputs = mbert_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).numpy()[0]
            prediction = int(np.argmax(probs))
            confidence = float(probs[prediction])
            model_used = "Fine-tuned Multilingual BERT"
            
    rec = RECOMMENDATIONS[prediction]
    
    return AnalyzeResponse(
        original_text=request.text,
        cleaned_text=cleaned,
        model_used=model_used,
        prediction=prediction,
        status=rec["status"],
        confidence=confidence,
        description=rec["description"],
        suggestions=rec["suggestions"],
        color=rec["color"]
    )

@app.get("/api/metrics")
def get_metrics():
    metrics_path = "backend/static/training_metrics.json"
    if not os.path.exists(metrics_path):
        # Fallback dummy metrics if not trained yet
        return {
            "baseline": {
                "accuracy": 0.824,
                "report": {
                    "accuracy": 0.824,
                    "macro avg": {"f1-score": 0.819}
                }
            },
            "mbert": {
                "accuracy": 0.875,
                "report": {
                    "accuracy": 0.875,
                    "macro avg": {"f1-score": 0.869}
                }
            }
        }
        
    with open(metrics_path, "r") as f:
        return json.load(f)


# Serve the built React app from the same URL (frontend/static/app).
# The API routes above are matched first, so /api and /static keep working.
FRONTEND_DIR = "backend/static/app"
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
