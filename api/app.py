"""
FastAPI Application for Sugarcane Maturity Prediction
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import pickle
import os

app = FastAPI(
    title="Sugarcane Maturity Prediction API",
    description="API for predicting sugarcane maturity status",
    version="1.0.0"
)

# Enable CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model (will be created after training)
MODEL_PATH = "models/saved/maturity_model.pkl"

# Cache for loaded model
_model_cache = None
_feature_columns_cache = None

def load_model():
    """Load and cache the model"""
    global _model_cache, _feature_columns_cache
    
    if _model_cache is not None:
        return _model_cache, _feature_columns_cache
    
    if not os.path.exists(MODEL_PATH):
        return None, None
    
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        
        # Extract model from dictionary (if saved as dict) or use directly
        if isinstance(model_data, dict):
            _model_cache = model_data['model']
            _feature_columns_cache = model_data.get('feature_columns', [])
        else:
            _model_cache = model_data
            _feature_columns_cache = []
        
        return _model_cache, _feature_columns_cache
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

class PredictionRequest(BaseModel):
    """Request model for maturity prediction"""
    brix: float
    pol: Optional[float] = None
    moisture: Optional[float] = None
    age_days: Optional[int] = None
    height_cm: Optional[float] = None
    diameter_cm: Optional[float] = None
    ndvi: Optional[float] = None
    temperature: Optional[float] = None
    rainfall: Optional[float] = None

class PredictionResponse(BaseModel):
    """Response model for maturity prediction"""
    maturity_status: str
    confidence: float
    message: str
    recommendation: str

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Sugarcane Maturity Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    model, _ = load_model()
    model_exists = os.path.exists(MODEL_PATH)
    model_loaded = model is not None
    return {
        "status": "healthy" if model_loaded else "model_not_loaded",
        "model_file_exists": model_exists,
        "model_loaded": model_loaded
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_maturity(request: PredictionRequest):
    """
    Predict sugarcane maturity status
    
    Required: brix
    Optional: pol, moisture, age_days, height_cm, diameter_cm, ndvi, temperature, rainfall
    """
    try:
        # Load model (cached)
        model, feature_columns = load_model()
        
        # If model not available, use rule-based prediction
        if model is None:
            return simple_prediction(request)
        
        # Prepare features
        features = prepare_features(request)
        
        # Make prediction
        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0] if hasattr(model, 'predict_proba') else None
        
        # Get confidence
        confidence = max(probabilities) if probabilities is not None else 0.8
        
        # Generate response
        status_messages = {
            'immature': 'Sugarcane is still immature. Wait for better sugar content.',
            'nearing': 'Sugarcane is nearing maturity. Monitor closely.',
            'mature': 'Sugarcane is ready for harvest! Optimal sugar content achieved.'
        }
        
        recommendations = {
            'immature': 'Wait 2-4 weeks before checking again.',
            'nearing': 'Check again in 1-2 weeks. Prepare for harvest.',
            'mature': 'Harvest within 1 week for best results.'
        }
        
        return PredictionResponse(
            maturity_status=prediction,
            confidence=round(confidence * 100, 2),
            message=status_messages.get(prediction, 'Status determined'),
            recommendation=recommendations.get(prediction, 'Continue monitoring')
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def simple_prediction(request: PredictionRequest) -> PredictionResponse:
    """
    Simple rule-based prediction when model is not available
    Based on research thresholds
    """
    brix = request.brix
    
    if brix < 16:
        status = 'immature'
        confidence = 0.85
    elif brix < 20:
        status = 'nearing'
        confidence = 0.80
    else:
        status = 'mature'
        confidence = 0.85
    
    status_messages = {
        'immature': 'Sugarcane is still immature. Wait for better sugar content.',
        'nearing': 'Sugarcane is nearing maturity. Monitor closely.',
        'mature': 'Sugarcane is ready for harvest! Optimal sugar content achieved.'
    }
    
    recommendations = {
        'immature': 'Wait 2-4 weeks before checking again.',
        'nearing': 'Check again in 1-2 weeks. Prepare for harvest.',
        'mature': 'Harvest within 1 week for best results.'
    }
    
    return PredictionResponse(
        maturity_status=status,
        confidence=confidence * 100,
        message=status_messages[status],
        recommendation=recommendations[status]
    )

def prepare_features(request: PredictionRequest) -> list:
    """Prepare feature vector from request"""
    # Default values if not provided
    pol = request.pol if request.pol else request.brix * 0.85
    moisture = request.moisture if request.moisture else 70.0
    age_days = request.age_days if request.age_days else 240
    height_cm = request.height_cm if request.height_cm else 275.0
    diameter_cm = request.diameter_cm if request.diameter_cm else 3.0
    ndvi = request.ndvi if request.ndvi else 0.70
    temperature = request.temperature if request.temperature else 32.0
    rainfall = request.rainfall if request.rainfall else 2.0
    
    return [
        request.brix,
        pol,
        moisture,
        age_days,
        height_cm,
        diameter_cm,
        ndvi,
        temperature,
        rainfall
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


