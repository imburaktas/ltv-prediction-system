"""
LTV Prediction API
==================
FastAPI endpoint for real-time LTV predictions
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import numpy as np
import pandas as pd

# Initialize FastAPI
app = FastAPI(
    title="LTV Prediction API",
    description="Real-time Lifetime Value prediction for mobile game users",
    version="1.0.0"
)

# Load models
try:
    model = joblib.load('../models/ltv_model.pkl')
    le_source = joblib.load('../models/le_source.pkl')
    le_platform = joblib.load('../models/le_platform.pkl')
except:
    model = None
    le_source = None
    le_platform = None

# Request/Response models
class UserInput(BaseModel):
    source: str = "organic"
    platform: str = "android"
    days_since_install: int = 7
    version_major: int = 2
    
    class Config:
        json_schema_extra = {
            "example": {
                "source": "Facebook Ads",
                "platform": "ios",
                "days_since_install": 7,
                "version_major": 2
            }
        }

class PredictionResponse(BaseModel):
    predicted_ltv: float
    predicted_segment: str
    confidence: str
    input_data: dict

class BatchInput(BaseModel):
    users: list[UserInput]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

# Endpoints
@app.get("/", response_model=dict)
def root():
    """API root endpoint"""
    return {
        "message": "LTV Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check API health and model status"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        version="1.0.0"
    )

@app.post("/predict", response_model=PredictionResponse)
def predict_ltv(user: UserInput):
    """
    Predict LTV for a single user
    
    Parameters:
    - source: Acquisition source (Facebook Ads, Google Ads, TikTok Ads, organic)
    - platform: Device platform (android, ios)
    - days_since_install: Days since app installation
    - version_major: Major app version number
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Encode inputs
    try:
        source_encoded = le_source.transform([user.source])[0]
    except:
        source_encoded = 0  # Default for unknown source
    
    try:
        platform_encoded = le_platform.transform([user.platform])[0]
    except:
        platform_encoded = 0  # Default for unknown platform
    
    # Prepare features
    features = np.array([[
        source_encoded,
        platform_encoded,
        user.days_since_install,
        user.version_major
    ]])
    
    # Predict
    predicted_ltv = float(max(0, model.predict(features)[0]))
    
    # Determine segment
    if predicted_ltv >= 5.75:
        segment = "Whale"
    elif predicted_ltv >= 4.0:
        segment = "Dolphin"
    elif predicted_ltv >= 3.0:
        segment = "Minnow"
    elif predicted_ltv > 0:
        segment = "Small Fish"
    else:
        segment = "Free"
    
    return PredictionResponse(
        predicted_ltv=round(predicted_ltv, 2),
        predicted_segment=segment,
        confidence="low",  # Due to model R² of 0.016
        input_data={
            "source": user.source,
            "platform": user.platform,
            "days_since_install": user.days_since_install,
            "version_major": user.version_major
        }
    )

@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(batch: BatchInput):
    """
    Predict LTV for multiple users
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    results = []
    for user in batch.users:
        result = predict_ltv(user)
        results.append(result)
    
    return results

@app.get("/segments", response_model=dict)
def get_segment_info():
    """Get information about player segments"""
    return {
        "segments": {
            "Whale": {
                "ltv_range": "$5.75+",
                "description": "Highest value players, heavy spenders",
                "recommended_strategy": "VIP treatment, exclusive offers"
            },
            "Dolphin": {
                "ltv_range": "$4.00 - $5.74",
                "description": "Regular spenders with growth potential",
                "recommended_strategy": "Upsell bundles, engagement rewards"
            },
            "Minnow": {
                "ltv_range": "$3.00 - $3.99",
                "description": "Occasional spenders",
                "recommended_strategy": "First-time buyer offers, limited deals"
            },
            "Small Fish": {
                "ltv_range": "$0.01 - $2.99",
                "description": "Minimal spenders",
                "recommended_strategy": "Starter packs, ad monetization"
            },
            "Free": {
                "ltv_range": "$0",
                "description": "Non-paying users",
                "recommended_strategy": "Ad monetization, conversion campaigns"
            }
        }
    }

@app.get("/channels", response_model=dict)
def get_channel_metrics():
    """Get UA channel performance metrics"""
    try:
        ua_metrics = pd.read_csv('../data/ua_metrics.csv')
        return {
            "channels": ua_metrics.to_dict(orient='records'),
            "recommendation": "TikTok Ads shows best LTV/CAC ratio (0.157)"
        }
    except:
        return {"error": "UA metrics not available"}

# Run with: uvicorn api:app --reload --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
