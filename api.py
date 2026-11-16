from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Crop and Fertilizer API")

# CORS lets the React page (on another port) talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

crop_model = joblib.load("models/crop_model.pkl")
fert_model = joblib.load("models/fertilizer_model.pkl")

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float


class FertilizerInput(BaseModel):
    temperature: float
    humidity: float
    moisture: float
    nitrogen: float
    potassium: float
    phosphorous: float
    soil_type: str
    crop_type: str


@app.get("/")
def home():
    return {"message": "Crop and Fertilizer API is running"}


@app.get("/options")
def options():
    return {
        "soil_types": ["Sandy", "Loamy", "Black", "Red", "Clayey"],
        "crop_types": ["Barley", "Cotton", "Ground Nuts", "Maize", "Millets",
                       "Oil seeds", "Paddy", "Pulses", "Sugarcane", "Tobacco", "Wheat"],
    }


@app.post("/predict-crop")
def predict_crop(data: CropInput):
    row = pd.DataFrame([data.model_dump()])[CROP_FEATURES]
    probs = crop_model.predict_proba(row)[0]
    ranked = sorted(zip(crop_model.classes_, probs), key=lambda x: x[1], reverse=True)[:3]
    return {
        "crop": ranked[0][0],
        "top3": [{"name": n, "probability": round(float(p) * 100, 1)} for n, p in ranked],
    }


@app.post("/predict-fertilizer")
def predict_fertilizer(data: FertilizerInput):
    row = pd.DataFrame([{
        "Temparature": data.temperature,
        "Humidity": data.humidity,
        "Moisture": data.moisture,
        "Nitrogen": data.nitrogen,
        "Potassium": data.potassium,
        "Phosphorous": data.phosphorous,
        "Soil Type": data.soil_type,
        "Crop Type": data.crop_type,
    }])
    probs = fert_model.predict_proba(row)[0]
    ranked = sorted(zip(fert_model.classes_, probs), key=lambda x: x[1], reverse=True)[:3]
    return {
        "fertilizer": ranked[0][0],
        "top3": [{"name": n, "probability": round(float(p) * 100, 1)} for n, p in ranked],
    }
