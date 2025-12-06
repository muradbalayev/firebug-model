# api.py - FastAPI backend for ML Fire Detection
# Run with: python -m uvicorn api:app --reload --port 8000

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
from PIL import Image, ImageDraw
import io
import base64
import httpx

# ================== KONFİQURASİYA ==================

# Model paths - update these to your actual paths
MODEL_PATH = r"C:\Users\user\Desktop\Firebug\FirePredictionML\fire_ignition_xgb_model.joblib"
DATA_PATH = r"C:\Users\user\Desktop\Firebug\FirePredictionML\azer_forest_sensors_20k_regions.csv"
BEST_THRESHOLD = 0.7

# Roboflow config
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
ROBOFLOW_API_KEY = "5Sq722ScxVQ3H1LPVVuc"
ROBOFLOW_MODEL_ID = "wildfire-yh86l/1"

# ================== APP SETUP ==================

app = FastAPI(
    title="FireBug ML API",
    description="Fire detection and risk prediction API",
    version="1.0.0"
)

# CORS - allow frontend to access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== GLOBAL STATE ==================

# Load ML model at startup
model = None
dataset = None
current_row_idx = 0

@app.on_event("startup")
async def load_models():
    global model, dataset
    
    # Load XGBoost model (optional - will work without it)
    try:
        import joblib
        model = joblib.load(MODEL_PATH)
        print(f"✅ ML Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ ML Model not found (will use demo mode): {e}")
        model = None
    
    # Load dataset for simulation (optional)
    try:
        import pandas as pd
        dataset = pd.read_csv(DATA_PATH)
        print(f"✅ Dataset loaded: {len(dataset)} rows")
    except Exception as e:
        print(f"⚠️ Dataset not found (will use demo mode): {e}")
        dataset = None
    
    print("✅ Roboflow API ready (using HTTP calls)")

# ================== MODELS ==================

class SensorData(BaseModel):
    temp_c: float
    humidity_pct: float
    wind_speed_ms: float
    wind_dir_deg: float
    solar_rad_wm2: float = 0
    rain_last_24h_mm: float = 0
    vpd_kpa: float = 0
    co_ppm: float = 0
    co2_ppm: float = 400
    tvoc_ppb: float = 0
    h2_idx: float = 0
    ethanol_idx: float = 0
    hydrocarbon_idx: float = 0
    lat: float = 40.0
    lon: float = 47.0

class PredictionResult(BaseModel):
    risk_percent: float
    is_alert: bool
    threshold: float
    sensor_data: dict

class DetectionResult(BaseModel):
    fire_detected: bool
    detections: List[dict]
    detection_count: int
    image_with_boxes: Optional[str] = None  # Base64 encoded

# ================== ENDPOINTS ==================

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "FireBug ML API",
        "endpoints": {
            "sensor_prediction": "/predict/sensor",
            "image_detection": "/predict/image",
            "simulate_sensor": "/simulate/sensor",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "dataset_loaded": dataset is not None,
        "roboflow_ready": True  # Always ready via HTTP
    }

# ================== SENSOR PREDICTION ==================

@app.post("/predict/sensor", response_model=PredictionResult)
async def predict_from_sensor(data: SensorData):
    """
    Sensor datasından yanğın riski proqnozu
    """
    import random
    
    if model is None:
        # Demo mode - calculate risk based on sensor values
        # Higher temp, lower humidity, higher wind = higher risk
        temp_factor = min(1.0, max(0, (data.temp_c - 20) / 30))  # 20-50°C
        humidity_factor = min(1.0, max(0, (60 - data.humidity_pct) / 50))  # 10-60%
        wind_factor = min(1.0, max(0, data.wind_speed_ms / 15))  # 0-15 m/s
        
        risk = (temp_factor * 0.4 + humidity_factor * 0.35 + wind_factor * 0.25)
        risk = risk * 0.8 + random.uniform(0, 0.2)  # Add some randomness
        
        return PredictionResult(
            risk_percent=round(risk * 100, 2),
            is_alert=risk >= BEST_THRESHOLD,
            threshold=BEST_THRESHOLD,
            sensor_data=data.model_dump()
        )
    
    try:
        import pandas as pd
        feature_cols = [
            "temp_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg",
            "solar_rad_wm2", "rain_last_24h_mm", "vpd_kpa",
            "co_ppm", "co2_ppm", "tvoc_ppb",
            "h2_idx", "ethanol_idx", "hydrocarbon_idx",
            "lat", "lon"
        ]
        
        x = pd.DataFrame([data.model_dump()])[feature_cols]
        prob = model.predict_proba(x)[0, 1]
        
        return PredictionResult(
            risk_percent=round(float(prob) * 100, 2),
            is_alert=prob >= BEST_THRESHOLD,
            threshold=BEST_THRESHOLD,
            sensor_data=data.model_dump()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ================== SENSOR SIMULATION ==================

@app.get("/simulate/sensor")
async def simulate_sensor_reading():
    """
    Dataset-dən növbəti sensor oxunuşunu simulyasiya edir
    Real-time monitoring üçün hər 20 saniyədə çağırılmalıdır
    """
    global current_row_idx
    
    if dataset is None or len(dataset) == 0:
        # Demo data
        import random
        demo_data = {
            "temp_c": round(random.uniform(25, 45), 1),
            "humidity_pct": round(random.uniform(15, 60), 1),
            "wind_speed_ms": round(random.uniform(0, 15), 1),
            "wind_dir_deg": round(random.uniform(0, 360), 0),
            "co2_ppm": round(random.uniform(400, 1000), 0),
            "lat": 40.0 + random.uniform(-0.5, 0.5),
            "lon": 47.0 + random.uniform(-0.5, 0.5),
            "region": "Demo Region",
            "datetime": pd.Timestamp.now().isoformat()
        }
        
        # Calculate risk
        risk = random.uniform(0.3, 0.95)
        
        return {
            "sensor_data": demo_data,
            "risk_percent": round(risk * 100, 2),
            "is_alert": risk >= BEST_THRESHOLD,
            "row_index": -1,
            "is_demo": True
        }
    
    try:
        # Get next row
        idx = current_row_idx % len(dataset)
        row = dataset.iloc[idx].to_dict()
        current_row_idx += 1
        
        # Add defaults
        row.setdefault("region", "Unknown")
        row.setdefault("datetime", pd.Timestamp.now().isoformat())
        
        # Predict if model available
        if model is not None:
            feature_cols = [
                "temp_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg",
                "solar_rad_wm2", "rain_last_24h_mm", "vpd_kpa",
                "co_ppm", "co2_ppm", "tvoc_ppb",
                "h2_idx", "ethanol_idx", "hydrocarbon_idx",
                "lat", "lon"
            ]
            x = pd.DataFrame([row])[feature_cols]
            prob = float(model.predict_proba(x)[0, 1])
        else:
            import random
            prob = random.uniform(0.3, 0.9)
        
        return {
            "sensor_data": {
                "temp_c": row.get("temp_c", 0),
                "humidity_pct": row.get("humidity_pct", 0),
                "wind_speed_ms": row.get("wind_speed_ms", 0),
                "wind_dir_deg": row.get("wind_dir_deg", 0),
                "co2_ppm": row.get("co2_ppm", 400),
                "lat": row.get("lat", 40.0),
                "lon": row.get("lon", 47.0),
                "region": row.get("region", "Unknown"),
                "datetime": row.get("datetime")
            },
            "risk_percent": round(prob * 100, 2),
            "is_alert": prob >= BEST_THRESHOLD,
            "row_index": idx,
            "is_demo": False
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ================== IMAGE DETECTION ==================

async def call_roboflow_api(image_base64: str):
    """
    Roboflow API-ni HTTP ilə çağır
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{ROBOFLOW_API_URL}/{ROBOFLOW_MODEL_ID}",
                params={"api_key": ROBOFLOW_API_KEY},
                json={"image": image_base64},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"Roboflow API error: {response.status_code} - {response.text}")
                return None
    except Exception as e:
        print(f"Roboflow API call failed: {e}")
        return None

@app.post("/predict/image")
async def predict_from_image(file: UploadFile = File(...)):
    """
    Şəkildən yanğın detection (Roboflow)
    """
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Call Roboflow API
        result = await call_roboflow_api(img_base64)
        
        if result is None:
            # Demo mode fallback
            return create_demo_detection(image)
        
        predictions = result.get("predictions", [])
        
        # Draw bounding boxes
        img_with_boxes = draw_detections(image, predictions)
        
        # Convert to base64
        buffered = io.BytesIO()
        img_with_boxes.save(buffered, format="PNG")
        img_base64_result = base64.b64encode(buffered.getvalue()).decode()
        
        return {
            "fire_detected": len(predictions) > 0,
            "detection_count": len(predictions),
            "detections": predictions,
            "image_with_boxes": f"data:image/png;base64,{img_base64_result}",
            "is_demo": False
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/image/base64")
async def predict_from_base64(data: dict):
    """
    Base64 encoded şəkildən yanğın detection
    """
    try:
        # Decode base64
        image_data = data.get("image", "")
        if "base64," in image_data:
            image_data = image_data.split("base64,")[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Call Roboflow API
        result = await call_roboflow_api(image_data)
        
        if result is None:
            # Demo mode fallback
            return create_demo_detection(image)
        
        predictions = result.get("predictions", [])
        
        # Draw bounding boxes
        img_with_boxes = draw_detections(image, predictions)
        
        # Convert to base64
        buffered = io.BytesIO()
        img_with_boxes.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        return {
            "fire_detected": len(predictions) > 0,
            "detection_count": len(predictions),
            "detections": predictions,
            "image_with_boxes": f"data:image/png;base64,{img_base64}",
            "is_demo": False
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def create_demo_detection(image: Image.Image):
    """Demo detection result"""
    import random
    
    w, h = image.size
    # Create fake detection
    det_x = random.randint(w//4, 3*w//4)
    det_y = random.randint(h//4, 3*h//4)
    det_w = random.randint(50, 150)
    det_h = random.randint(50, 150)
    
    predictions = [{
        "class": "fire",
        "confidence": round(random.uniform(0.75, 0.95), 2),
        "x": det_x,
        "y": det_y,
        "width": det_w,
        "height": det_h
    }]
    
    # Draw on image
    img_with_boxes = draw_detections(image, predictions)
    
    buffered = io.BytesIO()
    img_with_boxes.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode()
    
    return {
        "fire_detected": True,
        "detection_count": 1,
        "detections": predictions,
        "image_with_boxes": f"data:image/png;base64,{img_base64}",
        "is_demo": True
    }

# ================== HELPER FUNCTIONS ==================

def draw_detections(pil_image: Image.Image, predictions: list) -> Image.Image:
    """
    Şəklin üzərində bounding box çəkir
    """
    from PIL import ImageDraw, ImageFont
    
    img = pil_image.copy()
    draw = ImageDraw.Draw(img)
    
    for det in predictions:
        x = det.get("x", 0)
        y = det.get("y", 0)
        w = det.get("width", 0)
        h = det.get("height", 0)
        cls = det.get("class", "fire")
        conf = det.get("confidence", 0)
        
        # Roboflow koordinatları mərkəz + width/height
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        
        # Draw rectangle
        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=4)
        
        # Draw label
        label = f"{cls} {conf:.0%}"
        draw.rectangle([(x1, y1 - 25), (x1 + len(label) * 10, y1)], fill="red")
        draw.text((x1 + 5, y1 - 22), label, fill="white")
    
    return img

# ================== RUN ==================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
