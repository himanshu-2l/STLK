"""
FastAPI Application for Sugarcane Maturity Prediction
"""

import sys
import os

# Add project root to Python path so imports work
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime, date
import pandas as pd
import pickle
import json

# Import weather and location services
try:
    from api.weather_service import (
        get_weather_data, calculate_gdd, get_rainfall_summary,
        get_temperature_summary, get_gdd_for_location, get_wet_days
    )
    from api.location_service import (
        get_agro_climatic_zone, get_zone_characteristics,
        get_maturity_adjustment_days
    )
except ImportError:
    # Fallback if services not available
    def get_weather_data(*args, **kwargs):
        return {'temperature': 30.0, 'humidity': 65.0, 'rainfall_1h': 0.0}
    def calculate_gdd(*args, **kwargs):
        return 0.0
    def get_rainfall_summary(*args, **kwargs):
        return {}
    def get_temperature_summary(*args, **kwargs):
        return {}
    def get_gdd_for_location(*args, **kwargs):
        return 0.0
    def get_wet_days(*args, **kwargs):
        return 0
    def get_agro_climatic_zone(*args, **kwargs):
        return 'default'
    def get_zone_characteristics(*args, **kwargs):
        return {'avg_temp': 30.0, 'rainfall': 1000, 'maturity_adjustment': 0}
    def get_maturity_adjustment_days(*args, **kwargs):
        return 0
import base64

# Import image processing functions
try:
    from api.image_processing import analyze_stalk_color, process_image_base64, analyze_canopy_photo
except ImportError:
    # Fallback: import directly from file
    import importlib.util
    image_processing_path = os.path.join(os.path.dirname(__file__), 'image_processing.py')
    spec = importlib.util.spec_from_file_location("image_processing", image_processing_path)
    image_processing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(image_processing)
    analyze_stalk_color = image_processing.analyze_stalk_color
    process_image_base64 = image_processing.process_image_base64
    analyze_canopy_photo = getattr(image_processing, 'analyze_canopy_photo', lambda x: {'error': 'Not implemented'})

app = FastAPI(
    title="Sugarcane Maturity Prediction API",
    description="API for predicting sugarcane maturity status with purity feature, input validation, smart defaults, and comprehensive agronomy features",
    version="3.0.0"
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

# Cache for variety profiles
_variety_profiles_cache = None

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

def load_variety_profiles():
    """Load variety-specific maturity profiles"""
    global _variety_profiles_cache
    
    if _variety_profiles_cache is not None:
        return _variety_profiles_cache
    
    variety_profiles_path = os.path.join(os.path.dirname(__file__), 'variety_profiles.json')
    
    if not os.path.exists(variety_profiles_path):
        print(f"Warning: Variety profiles file not found at {variety_profiles_path}")
        return {}
    
    try:
        with open(variety_profiles_path, 'r', encoding='utf-8') as f:
            _variety_profiles_cache = json.load(f)
        return _variety_profiles_cache
    except Exception as e:
        print(f"Error loading variety profiles: {e}")
        return {}

def get_variety_maturity_window(variety: Optional[str] = None) -> dict:
    """Get maturity window for a specific variety"""
    if not variety:
        profiles = load_variety_profiles()
        return profiles.get('default', {
            'maturity_days_min': 345,
            'maturity_days_max': 360
        })
    
    profiles = load_variety_profiles()
    variety_data = profiles.get('varieties', {}).get(variety)
    
    if variety_data:
        return {
            'maturity_days_min': variety_data.get('maturity_days_min', 345),
            'maturity_days_max': variety_data.get('maturity_days_max', 360),
            'maturity_months_min': variety_data.get('maturity_months_min', 11.5),
            'maturity_months_max': variety_data.get('maturity_months_max', 12.0),
            'description': variety_data.get('description', '')
        }
    
    # Return default if variety not found
    return profiles.get('default', {
        'maturity_days_min': 345,
        'maturity_days_max': 360
    })

def calculate_age_from_planting(planting_date: str, current_date: Optional[date] = None) -> int:
    """Calculate age in days from planting date"""
    try:
        planting = datetime.strptime(planting_date, '%Y-%m-%d').date()
        if current_date is None:
            current_date = date.today()
        
        if planting > current_date:
            raise ValueError("Planting date cannot be in the future")
        
        age_days = (current_date - planting).days
        return max(0, age_days)
    except ValueError as e:
        raise ValueError(f"Invalid date format or date: {e}")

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
    latitude: Optional[float] = None  # For location-aware defaults
    longitude: Optional[float] = None  # For location-aware defaults
    stalk_color_score: Optional[float] = None  # From image analysis
    image_base64: Optional[str] = None  # Base64 encoded image
    # Core agronomy features (Phase 1)
    variety: Optional[str] = None  # e.g., "Co 86032", "Co 21006"
    planting_date: Optional[str] = None  # ISO format: "YYYY-MM-DD"
    planting_season: Optional[str] = None  # "autumn", "spring", "suru", "adsali", "other"
    spacing_cm: Optional[float] = None  # Row spacing: 90, 120, etc.
    is_ratoon: Optional[bool] = None  # 0=plant crop, 1=ratoon
    # Crop morphology features (Phase 2)
    stalk_thickness: Optional[str] = None  # "thin", "medium", "thick" or float (cm)
    stalk_thickness_cm: Optional[float] = None  # Actual diameter in cm
    stalk_height_category: Optional[str] = None  # "below_chest", "chest", "above_head"
    internode_condition: Optional[str] = None  # "green_watery", "firm_juicy", "over_dry"
    leaf_dry_percent: Optional[float] = None  # 0-100, % of lower leaves dry
    canopy_color: Optional[str] = None  # "dark_lush_green", "dull_green", "yellowish"
    # Management features (Phase 3)
    irrigation_status: Optional[str] = None  # "normal", "heavy", "water_stress"
    nitrogen_applied_after_6mo: Optional[bool] = None
    has_lodging: Optional[bool] = None
    has_pest_disease: Optional[bool] = None
    pest_disease_type: Optional[str] = None  # "early_shoot_borer", "internode_borer", "smut", "red_rot", "yld", "none"
    # Weather features (Phase 4) - optional overrides
    gdd: Optional[float] = None  # Growing Degree Days
    rainfall_30d: Optional[float] = None
    rainfall_60d: Optional[float] = None
    rainfall_90d: Optional[float] = None
    avg_temp_30d: Optional[float] = None
    relative_humidity: Optional[float] = None
    wet_days_30d: Optional[int] = None

class PredictionResponse(BaseModel):
    """Response model for maturity prediction"""
    maturity_status: str
    confidence: float
    message: str
    recommendation: str
    days_to_optimum_harvest: Optional[int] = None  # Days until optimum harvest
    harvest_recommendation: Optional[str] = None  # "not_yet", "near_maturity", "optimum_now", "over_mature_urgent"
    confidence_breakdown: Optional[Dict[str, float]] = None  # Per-class probabilities
    feature_contributions: Optional[Dict[str, float]] = None  # Feature importance (if available)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Sugarcane Maturity Prediction API",
        "version": "3.0.0",
        "features": ["purity", "input_validation", "smart_defaults", "variety_profiles", "agronomy_features"],
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "analyze-image": "/analyze-image",
            "analyze-image-base64": "/analyze-image-base64"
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

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Analyze stalk color from uploaded image"""
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Analyze stalk color
        result = analyze_stalk_color(image_bytes)
        
        return {
            "stalk_color_score": result['stalk_color_score'],
            "stalk_color_category": result['stalk_color_category'],
            "rgb_values": result.get('rgb_values', {}),
            "greenness": result.get('greenness', 0.0),
            "hue": result.get('hue', 0.0)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")

@app.post("/analyze-canopy")
async def analyze_canopy_photo_endpoint(file: UploadFile = File(...)):
    """Analyze canopy photo for green/yellow ratio, density, and leaf dryness"""
    try:
        image_bytes = await file.read()
        result = analyze_canopy_photo(image_bytes)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Canopy analysis error: {str(e)}")

@app.post("/analyze-lcc")
async def analyze_lcc(lcc_score: int):
    """
    Process Leaf Color Chart (LCC) selection
    
    Args:
        lcc_score: LCC value from 1-6 scale
    
    Returns:
        Normalized LCC score (0-1)
    """
    if not (1 <= lcc_score <= 6):
        raise HTTPException(status_code=400, detail="LCC score must be between 1 and 6")
    
    # Convert 1-6 scale to 0-1 scale
    normalized_score = (lcc_score - 1) / 5.0
    
    return {
        "lcc_score": lcc_score,
        "normalized_score": round(normalized_score, 3),
        "interpretation": {
            1: "Very lush green - vegetative stage",
            2: "Lush green - early growth",
            3: "Normal green - mid growth",
            4: "Slightly dull green - nearing maturity",
            5: "Dull green - mature",
            6: "Yellowish - over-mature/stress"
        }.get(lcc_score, "Unknown")
    }

@app.post("/analyze-image-base64")
async def analyze_image_base64(request: dict):
    """Analyze stalk color from base64 encoded image and extract all features"""
    try:
        image_base64 = request.get('image_base64', '')
        if not image_base64:
            raise HTTPException(status_code=400, detail="image_base64 is required")
        
        # Process image to get stalk color
        result = process_image_base64(image_base64)
        
        # Extract additional image features for ML model
        import numpy as np
        from PIL import Image
        import io
        from colorsys import rgb_to_hsv
        
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize for faster processing
        image.thumbnail((800, 800), Image.Resampling.LANCZOS)
        img_array = np.array(image)
        
        # Extract center region (where stalk is likely)
        h, w = img_array.shape[:2]
        center_h_start = h // 4
        center_h_end = 3 * h // 4
        center_w_start = w // 4
        center_w_end = 3 * w // 4
        
        center_region = img_array[center_h_start:center_h_end, center_w_start:center_w_end]
        
        # Calculate RGB
        avg_r = np.mean(center_region[:, :, 0])
        avg_g = np.mean(center_region[:, :, 1])
        avg_b = np.mean(center_region[:, :, 2])
        
        # Calculate HSV
        hsv = rgb_to_hsv(avg_r/255, avg_g/255, avg_b/255)
        
        # Calculate greenness
        greenness = avg_g / (avg_r + avg_g + avg_b + 1e-6)
        
        return {
            "stalk_color_score": result['stalk_color_score'],
            "stalk_color_category": result['stalk_color_category'],
            "rgb_values": {
                "r": int(avg_r),
                "g": int(avg_g),
                "b": int(avg_b)
            },
            "hsv_values": {
                "h": round(hsv[0], 3),
                "s": round(hsv[1], 3),
                "v": round(hsv[2], 3)
            },
            "greenness": round(greenness, 3),
            "hue": round(hsv[0], 3),
            # Additional features for ML model
            "image_r": int(avg_r),
            "image_g": int(avg_g),
            "image_b": int(avg_b),
            "image_h": round(hsv[0], 3),
            "image_s": round(hsv[1], 3),
            "image_v": round(hsv[2], 3),
            "image_greenness": round(greenness, 3)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")

@app.post("/fetch-weather")
async def fetch_weather(lat: float, lon: float, days: int = 30):
    """
    Pre-fetch weather data for a location
    
    Returns weather summary including GDD, rainfall, temperature
    """
    try:
        weather_data = get_weather_data(lat, lon, days)
        gdd = get_gdd_for_location(lat, lon, days)
        rainfall_summary = get_rainfall_summary(lat, lon, [30, 60, 90])
        temp_summary = get_temperature_summary(lat, lon, [30])
        wet_days = get_wet_days(lat, lon, 30)
        zone = get_agro_climatic_zone(lat, lon)
        zone_chars = get_zone_characteristics(lat, lon)
        
        return {
            "latitude": lat,
            "longitude": lon,
            "agro_climatic_zone": zone,
            "zone_characteristics": zone_chars,
            "current_weather": {
                "temperature": weather_data.get('temperature', 30.0),
                "humidity": weather_data.get('humidity', 65.0),
                "rainfall_1h": weather_data.get('rainfall_1h', 0.0),
                "pressure": weather_data.get('pressure', 1013.0)
            },
            "gdd": gdd,
            "rainfall_summary": rainfall_summary,
            "temperature_summary": temp_summary,
            "wet_days_30d": wet_days
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Weather fetch error: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_maturity(request: PredictionRequest):
    """
    Predict sugarcane maturity status
    
    Required: brix
    Optional: pol, moisture, age_days, height_cm, diameter_cm, ndvi, temperature, rainfall, latitude, longitude
    """
    try:
        # Validate input data
        validation_errors = validate_prediction_request(request)
        if validation_errors:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Invalid input data",
                    "errors": validation_errors
                }
            )
        
        # Load model (cached)
        model, feature_columns = load_model()
        
        # Process image if provided
        stalk_color_score = request.stalk_color_score
        if request.image_base64 and not stalk_color_score:
            try:
                image_result = process_image_base64(request.image_base64)
                stalk_color_score = image_result['stalk_color_score']
            except Exception as e:
                print(f"Image processing error: {e}")
        
        # Update request with stalk color score if available
        if stalk_color_score:
            request.stalk_color_score = stalk_color_score
        
        # If model not available, use rule-based prediction
        if model is None:
            return simple_prediction(request)
        
        # Prepare features
        features = prepare_features(request, feature_columns)
        
        # Make prediction
        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0] if hasattr(model, 'predict_proba') else None
        
        # Get confidence
        confidence = max(probabilities) if probabilities is not None else 0.8
        
        # Calculate confidence breakdown
        confidence_breakdown = None
        if probabilities is not None and hasattr(model, 'classes_'):
            classes = model.classes_
            confidence_breakdown = {str(classes[i]): float(probabilities[i]) for i in range(len(classes))}
        
        # Calculate days to optimum harvest
        days_to_harvest = None
        harvest_recommendation = None
        
        # Estimate days to harvest based on maturity status and variety
        if request.variety:
            variety_window = get_variety_maturity_window(request.variety)
            maturity_days_avg = (variety_window['maturity_days_min'] + variety_window['maturity_days_max']) / 2
        else:
            maturity_days_avg = 345  # Default
        
        current_age = final_age_days if final_age_days else (request.age_days if request.age_days else 240)
        
        if prediction == 'immature':
            days_to_harvest = max(0, int(maturity_days_avg - current_age))
            harvest_recommendation = 'not_yet'
        elif prediction == 'nearing':
            days_to_harvest = max(0, int(maturity_days_avg - current_age))
            if days_to_harvest <= 7:
                harvest_recommendation = 'optimum_now'
            else:
                harvest_recommendation = 'near_maturity'
        else:  # mature
            days_to_harvest = 0
            if current_age > maturity_days_avg + 30:
                harvest_recommendation = 'over_mature_urgent'
            else:
                harvest_recommendation = 'optimum_now'
        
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
            recommendation=recommendations.get(prediction, 'Continue monitoring'),
            days_to_optimum_harvest=days_to_harvest,
            harvest_recommendation=harvest_recommendation,
            confidence_breakdown=confidence_breakdown,
            feature_contributions=None  # Can be added if model supports feature importance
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

def get_season(date: Optional[datetime] = None) -> str:
    """Get current season based on date"""
    if date is None:
        date = datetime.now()
    
    month = date.month
    if month in [12, 1, 2]:
        return 'winter'
    elif month in [3, 4, 5]:
        return 'summer'
    elif month in [6, 7, 8, 9]:
        return 'monsoon'
    else:
        return 'post_monsoon'

def get_smart_defaults(brix: float, latitude: Optional[float] = None, 
                       longitude: Optional[float] = None) -> dict:
    """Get season and location-aware default values"""
    season = get_season()
    
    # Season-based defaults (based on Indian sugarcane growing regions)
    season_defaults = {
        'winter': {
            'temperature': 25.0,
            'rainfall': 0.5,
            'moisture': 65.0
        },
        'summer': {
            'temperature': 35.0,
            'rainfall': 1.0,
            'moisture': 68.0
        },
        'monsoon': {
            'temperature': 30.0,
            'rainfall': 8.0,
            'moisture': 75.0
        },
        'post_monsoon': {
            'temperature': 28.0,
            'rainfall': 2.0,
            'moisture': 70.0
        }
    }
    
    defaults = season_defaults.get(season, season_defaults['summer'])
    
    # Calculate pol from brix if not provided
    defaults['pol'] = brix * 0.85
    
    # Age defaults (can be adjusted based on region if latitude/longitude provided)
    defaults['age_days'] = 240  # Average maturity period
    
    # Physical defaults (less season-dependent)
    defaults['height_cm'] = 275.0
    defaults['diameter_cm'] = 3.0
    defaults['ndvi'] = 0.70
    
    return defaults

def validate_prediction_request(request: PredictionRequest) -> List[str]:
    """Validate input data and return list of errors"""
    errors = []
    
    # Brix validation
    if not (10 <= request.brix <= 30):
        errors.append(f"Brix value {request.brix}% is outside valid range (10-30%)")
    
    # Pol validation
    if request.pol is not None:
        if not (8 <= request.pol <= 28):
            errors.append(f"Pol value {request.pol}% is outside valid range (8-28%)")
        if request.pol > request.brix:
            errors.append(f"Pol ({request.pol}%) cannot be greater than Brix ({request.brix}%)")
    
    # Moisture validation
    if request.moisture is not None:
        if not (50 <= request.moisture <= 85):
            errors.append(f"Moisture {request.moisture}% is outside valid range (50-85%)")
    
    # Age validation
    if request.age_days is not None:
        if not (100 <= request.age_days <= 400):
            errors.append(f"Age {request.age_days} days is outside valid range (100-400 days)")
    
    # Height validation
    if request.height_cm is not None:
        if not (150 <= request.height_cm <= 400):
            errors.append(f"Height {request.height_cm}cm is outside valid range (150-400cm)")
    
    # Diameter validation
    if request.diameter_cm is not None:
        if not (2.0 <= request.diameter_cm <= 5.0):
            errors.append(f"Diameter {request.diameter_cm}cm is outside valid range (2-5cm)")
    
    # NDVI validation
    if request.ndvi is not None:
        if not (0.0 <= request.ndvi <= 1.0):
            errors.append(f"NDVI {request.ndvi} is outside valid range (0-1)")
    
    # Temperature validation
    if request.temperature is not None:
        if not (15 <= request.temperature <= 45):
            errors.append(f"Temperature {request.temperature}°C is outside valid range (15-45°C)")
    
    # Rainfall validation
    if request.rainfall is not None:
        if request.rainfall < 0 or request.rainfall > 50:
            errors.append(f"Rainfall {request.rainfall}mm is outside valid range (0-50mm)")
    
    # Latitude/Longitude validation (if provided)
    if request.latitude is not None:
        if not (-90 <= request.latitude <= 90):
            errors.append(f"Latitude {request.latitude} is outside valid range (-90 to 90)")
    
    if request.longitude is not None:
        if not (-180 <= request.longitude <= 180):
            errors.append(f"Longitude {request.longitude} is outside valid range (-180 to 180)")
    
    # Planting date validation
    if request.planting_date is not None:
        try:
            planting = datetime.strptime(request.planting_date, '%Y-%m-%d').date()
            if planting > date.today():
                errors.append("Planting date cannot be in the future")
            age_from_planting = (date.today() - planting).days
            if age_from_planting < 0 or age_from_planting > 500:
                errors.append(f"Age from planting date ({age_from_planting} days) is outside valid range (0-500 days)")
        except ValueError:
            errors.append(f"Invalid planting_date format: {request.planting_date}. Expected YYYY-MM-DD")
    
    # Planting season validation
    if request.planting_season is not None:
        valid_seasons = ['autumn', 'spring', 'suru', 'adsali', 'other']
        if request.planting_season.lower() not in valid_seasons:
            errors.append(f"Invalid planting_season: {request.planting_season}. Must be one of: {valid_seasons}")
    
    # Spacing validation
    if request.spacing_cm is not None:
        if not (60 <= request.spacing_cm <= 150):
            errors.append(f"Spacing {request.spacing_cm}cm is outside valid range (60-150cm)")
    
    # Morphology feature validation (Phase 2)
    if request.stalk_thickness is not None:
        valid_thickness = ['thin', 'medium', 'thick']
        if request.stalk_thickness.lower() not in valid_thickness:
            errors.append(f"Invalid stalk_thickness: {request.stalk_thickness}. Must be one of: {valid_thickness}")
    
    if request.stalk_thickness_cm is not None:
        if not (2.0 <= request.stalk_thickness_cm <= 5.0):
            errors.append(f"Stalk thickness {request.stalk_thickness_cm}cm is outside valid range (2-5cm)")
    
    if request.stalk_height_category is not None:
        valid_heights = ['below_chest', 'chest', 'above_head']
        if request.stalk_height_category.lower() not in valid_heights:
            errors.append(f"Invalid stalk_height_category: {request.stalk_height_category}. Must be one of: {valid_heights}")
    
    if request.internode_condition is not None:
        valid_internode = ['green_watery', 'firm_juicy', 'over_dry']
        if request.internode_condition.lower() not in valid_internode:
            errors.append(f"Invalid internode_condition: {request.internode_condition}. Must be one of: {valid_internode}")
    
    if request.leaf_dry_percent is not None:
        if not (0 <= request.leaf_dry_percent <= 100):
            errors.append(f"Leaf dry percent {request.leaf_dry_percent}% is outside valid range (0-100%)")
    
    if request.canopy_color is not None:
        valid_canopy = ['dark_lush_green', 'dull_green', 'yellowish']
        if request.canopy_color.lower() not in valid_canopy:
            errors.append(f"Invalid canopy_color: {request.canopy_color}. Must be one of: {valid_canopy}")
    
    # Management feature validation (Phase 3)
    if request.irrigation_status is not None:
        valid_irrigation = ['normal', 'heavy', 'water_stress']
        if request.irrigation_status.lower() not in valid_irrigation:
            errors.append(f"Invalid irrigation_status: {request.irrigation_status}. Must be one of: {valid_irrigation}")
    
    if request.pest_disease_type is not None:
        valid_pests = ['early_shoot_borer', 'internode_borer', 'smut', 'red_rot', 'yld', 'none']
        if request.pest_disease_type.lower() not in valid_pests:
            errors.append(f"Invalid pest_disease_type: {request.pest_disease_type}. Must be one of: {valid_pests}")
    
    return errors

def calculate_purity(brix: float, pol: Optional[float] = None) -> float:
    """Calculate purity: (pol/brix) * 100"""
    if pol is None:
        pol = brix * 0.85  # Default pol calculation
    
    if brix > 0:
        purity = (pol / brix) * 100
        # Clamp purity to realistic range (70-100%)
        return max(70.0, min(100.0, purity))
    return 85.0  # Default purity if brix is 0

def prepare_features(request: PredictionRequest, feature_columns: Optional[List[str]] = None) -> list:
    """Prepare feature vector from request with smart defaults and purity"""
    # Calculate age_days from planting_date if provided, otherwise use provided age_days
    calculated_age_days = None
    if request.planting_date:
        try:
            calculated_age_days = calculate_age_from_planting(request.planting_date)
        except ValueError:
            pass  # Will use default if calculation fails
    
    # Use calculated age if available, otherwise use provided age_days
    final_age_days = calculated_age_days if calculated_age_days is not None else request.age_days
    
    # Get smart defaults based on season
    defaults = get_smart_defaults(
        request.brix,
        request.latitude,
        request.longitude
    )
    
    # Use provided values or smart defaults
    pol = request.pol if request.pol is not None else defaults['pol']
    moisture = request.moisture if request.moisture is not None else defaults['moisture']
    age_days = final_age_days if final_age_days is not None else defaults['age_days']
    height_cm = request.height_cm if request.height_cm is not None else defaults['height_cm']
    diameter_cm = request.diameter_cm if request.diameter_cm is not None else defaults['diameter_cm']
    ndvi = request.ndvi if request.ndvi is not None else defaults['ndvi']
    temperature = request.temperature if request.temperature is not None else defaults['temperature']
    rainfall = request.rainfall if request.rainfall is not None else defaults['rainfall']
    
    # Core agronomy features with defaults
    spacing_cm = request.spacing_cm if request.spacing_cm is not None else 90.0  # Default spacing
    is_ratoon = 1.0 if request.is_ratoon else 0.0  # Default to plant crop (0)
    
    # Encode variety (simple label encoding - will be improved with saved encoders)
    variety_encoded = 0.0  # Default for unknown/no variety
    if request.variety:
        # Simple hash-based encoding (will be replaced with proper encoder from model)
        variety_hash = hash(request.variety.lower()) % 1000
        variety_encoded = float(variety_hash) / 1000.0  # Normalize to 0-1
    
    # Encode planting season (one-hot encoding as numeric)
    season_autumn = 1.0 if request.planting_season == 'autumn' else 0.0
    season_spring = 1.0 if request.planting_season == 'spring' else 0.0
    season_suru = 1.0 if request.planting_season == 'suru' else 0.0
    season_adsali = 1.0 if request.planting_season == 'adsali' else 0.0
    season_other = 1.0 if request.planting_season == 'other' else 0.0
    
    # Crop morphology features (Phase 2) - encode categorical to numeric
    # Stalk thickness: thin=0.3, medium=0.6, thick=0.9, or use actual cm value
    if request.stalk_thickness_cm is not None:
        stalk_thickness_encoded = min(1.0, max(0.0, request.stalk_thickness_cm / 5.0))  # Normalize to 0-1 (max 5cm)
    elif request.stalk_thickness:
        thickness_map = {'thin': 0.3, 'medium': 0.6, 'thick': 0.9}
        stalk_thickness_encoded = thickness_map.get(request.stalk_thickness.lower(), 0.6)
    else:
        stalk_thickness_encoded = diameter_cm / 5.0 if diameter_cm else 0.6  # Use diameter as proxy
    
    # Stalk height category: below_chest=0.3, chest=0.6, above_head=0.9
    if request.stalk_height_category:
        height_map = {'below_chest': 0.3, 'chest': 0.6, 'above_head': 0.9}
        stalk_height_encoded = height_map.get(request.stalk_height_category.lower(), 0.6)
    else:
        stalk_height_encoded = min(1.0, max(0.0, height_cm / 400.0))  # Use height as proxy
    
    # Internode condition: green_watery=0.2, firm_juicy=0.6, over_dry=0.9
    if request.internode_condition:
        internode_map = {'green_watery': 0.2, 'firm_juicy': 0.6, 'over_dry': 0.9}
        internode_encoded = internode_map.get(request.internode_condition.lower(), 0.6)
    else:
        internode_encoded = 0.6  # Default
    
    # Leaf dry percent (0-100) -> normalize to 0-1
    leaf_dry_encoded = request.leaf_dry_percent / 100.0 if request.leaf_dry_percent is not None else 0.3
    
    # Canopy color: dark_lush_green=0.2, dull_green=0.6, yellowish=0.9
    if request.canopy_color:
        canopy_map = {'dark_lush_green': 0.2, 'dull_green': 0.6, 'yellowish': 0.9}
        canopy_color_encoded = canopy_map.get(request.canopy_color.lower(), 0.6)
    else:
        canopy_color_encoded = 0.6  # Default
    
    # Management features (Phase 3) - encode to numeric
    # Irrigation status: normal=0.5, heavy=0.8, water_stress=0.2
    if request.irrigation_status:
        irrigation_map = {'normal': 0.5, 'heavy': 0.8, 'water_stress': 0.2}
        irrigation_encoded = irrigation_map.get(request.irrigation_status.lower(), 0.5)
    else:
        irrigation_encoded = 0.5  # Default
    
    # Nitrogen applied after 6 months: 1.0 if yes, 0.0 if no
    nitrogen_encoded = 1.0 if request.nitrogen_applied_after_6mo else 0.0
    
    # Lodging: 1.0 if yes, 0.0 if no
    lodging_encoded = 1.0 if request.has_lodging else 0.0
    
    # Pest/disease: 1.0 if yes, 0.0 if no
    pest_encoded = 1.0 if request.has_pest_disease else 0.0
    
    # Pest type encoding (one-hot)
    pest_early_shoot_borer = 1.0 if request.pest_disease_type == 'early_shoot_borer' else 0.0
    pest_internode_borer = 1.0 if request.pest_disease_type == 'internode_borer' else 0.0
    pest_smut = 1.0 if request.pest_disease_type == 'smut' else 0.0
    pest_red_rot = 1.0 if request.pest_disease_type == 'red_rot' else 0.0
    pest_yld = 1.0 if request.pest_disease_type == 'yld' else 0.0
    
    # Calculate purity
    purity = calculate_purity(request.brix, pol)
    
    # Get stalk color score (from image or provided)
    stalk_color_score = request.stalk_color_score if request.stalk_color_score is not None else 0.5
    
    # Extract image features if image was uploaded
    image_r = 200  # Defaults
    image_g = 200
    image_b = 100
    image_h = 0.17
    image_s = 0.5
    image_v = 0.78
    image_greenness = 0.4
    
    if request.image_base64:
        try:
            # Get image features from the analyze endpoint result
            # (We already processed it, so extract features here)
            import base64
            import numpy as np
            from PIL import Image
            import io
            from colorsys import rgb_to_hsv
            
            image_bytes = base64.b64decode(request.image_base64)
            image = Image.open(io.BytesIO(image_bytes))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            image.thumbnail((800, 800), Image.Resampling.LANCZOS)
            img_array = np.array(image)
            
            h, w = img_array.shape[:2]
            center_region = img_array[h//4:3*h//4, w//4:3*w//4]
            
            avg_r = np.mean(center_region[:, :, 0])
            avg_g = np.mean(center_region[:, :, 1])
            avg_b = np.mean(center_region[:, :, 2])
            
            hsv = rgb_to_hsv(avg_r/255, avg_g/255, avg_b/255)
            greenness = avg_g / (avg_r + avg_g + avg_b + 1e-6)
            
            image_r = int(avg_r)
            image_g = int(avg_g)
            image_b = int(avg_b)
            image_h = round(hsv[0], 3)
            image_s = round(hsv[1], 3)
            image_v = round(hsv[2], 3)
            image_greenness = round(greenness, 3)
        except Exception as e:
            print(f"Error extracting image features: {e}")
    
    # Build feature dictionary
    feature_dict = {
        'brix': request.brix,
        'pol': pol,
        'purity': purity,
        'moisture': moisture,
        'age_days': age_days,
        'height_cm': height_cm,
        'diameter_cm': diameter_cm,
        'ndvi': ndvi,
        'temperature': temperature,
        'rainfall': rainfall,
        'stalk_color_score': stalk_color_score,  # Stalk color feature
        # Core agronomy features (Phase 1)
        'variety_encoded': variety_encoded,
        'spacing_cm': spacing_cm,
        'is_ratoon': is_ratoon,
        'season_autumn': season_autumn,
        'season_spring': season_spring,
        'season_suru': season_suru,
        'season_adsali': season_adsali,
        'season_other': season_other,
        # Crop morphology features (Phase 2)
        'stalk_thickness_encoded': stalk_thickness_encoded,
        'stalk_height_encoded': stalk_height_encoded,
        'internode_encoded': internode_encoded,
        'leaf_dry_encoded': leaf_dry_encoded,
        'canopy_color_encoded': canopy_color_encoded,
        # Management features (Phase 3)
        'irrigation_encoded': irrigation_encoded,
        'nitrogen_encoded': nitrogen_encoded,
        'lodging_encoded': lodging_encoded,
        'pest_encoded': pest_encoded,
        'pest_early_shoot_borer': pest_early_shoot_borer,
        'pest_internode_borer': pest_internode_borer,
        'pest_smut': pest_smut,
        'pest_red_rot': pest_red_rot,
        'pest_yld': pest_yld,
        # Weather features (Phase 4)
        'gdd': weather_gdd,
        'rainfall_30d': weather_rainfall_30d,
        'rainfall_60d': weather_rainfall_60d,
        'rainfall_90d': weather_rainfall_90d,
        'avg_temp_30d': weather_avg_temp_30d,
        'relative_humidity': weather_rh,
        'wet_days_30d': float(weather_wet_days),
        # Image features (if model expects them)
        'image_r': image_r,
        'image_g': image_g,
        'image_b': image_b,
        'image_h': image_h,
        'image_s': image_s,
        'image_v': image_v,
        'image_greenness': image_greenness
    }
    
    # If model has feature_columns, use them to order features
    # Otherwise, use default order (with purity)
    if feature_columns:
        # Check if model expects purity
        if 'purity' in feature_columns:
            # Model expects purity - return in model's expected order
            return [feature_dict.get(col, 0.0) for col in feature_columns]
        else:
            # Old model without purity - return without purity
            # Map old feature order: brix, pol, moisture, age_days, height_cm, diameter_cm, ndvi, temperature, rainfall
            old_order = ['brix', 'pol', 'moisture', 'age_days', 'height_cm', 'diameter_cm', 'ndvi', 'temperature', 'rainfall']
            return [feature_dict.get(col, 0.0) for col in old_order if col in feature_columns]
    else:
        # No feature columns info - use new order with purity
        return [
        request.brix,
        pol,
            purity,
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


