from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib

model = joblib.load("Nyc.pkl")
app = FastAPI()

class NycData(BaseModel):
    latitude: float = Field(..., ge=-90, le=90, description="Latitude coordinate")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude coordinate")
    price: float = Field(..., gt=0, description="Price per night, must be positive")
    minimum_nights: int = Field(..., ge=1, le=365, description="Minimum nights required for booking")
    number_of_reviews: int = Field(..., ge=0, description="Total number of reviews")
    reviews_per_month: float = Field(..., ge=0, description="Average reviews per month")
    calculated_host_listings_count: int = Field(..., ge=0, description="Number of listings by this host")
    availability_365: int = Field(..., ge=0, le=365, description="Days available out of 365")
    neighbourhood_group: str = Field(..., min_length=1, description="Borough or neighbourhood group")
    neighbourhood: str = Field(..., min_length=1, description="Specific neighbourhood name")
class PredictionModel(BaseModel):
    room_type: str

@app.get("/")
def hello():
    return "Hello"
@app.post("/predict", response_model = PredictionModel)
def  NycPrection(data: NycData):
    input_row = pd.DataFrame([{
        "neighbourhood_group": data.neighbourhood_group,
        "neighbourhood": data.neighbourhood,
        "latitude": data.latitude,
        "longitude": data.longitude,
        "price": data.price,
        "minimum_nights": data.minimum_nights,
        "number_of_review": data.number_of_reviews,
        "reviews_per_month": data.reviews_per_month,
        "calculated_host_listings_count": data.calculated_host_listings_count,
        "availability": data.availability_365
        
    }])

    y_pred = model.predict(input_row)[0]
    return PredictionModel(room_type = y_pred)