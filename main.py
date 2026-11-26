from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib

model = joblib.load("Nyc.pkl")
app = FastAPI(title="NYC House Type Prediction API")

# FIX 1: allow the browser frontend to call this API (CORS).
# Without this, fetch() from index.html is blocked by the browser.
# In production, replace ["*"] with your real frontend origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.post("/predict", response_model=PredictionModel)
def nyc_prediction(data: NycData):
    # FIX 2: column names must match the training data EXACTLY.
    #   "number_of_review" -> "number_of_reviews"
    #   "availability"     -> "availability_365"
    # The ColumnTransformer selects columns by name, so a mismatch raises an error.
    input_row = pd.DataFrame([{
        "neighbourhood_group": data.neighbourhood_group,
        "neighbourhood": data.neighbourhood,
        "latitude": data.latitude,
        "longitude": data.longitude,
        "price": data.price,
        "minimum_nights": data.minimum_nights,
        "number_of_reviews": data.number_of_reviews,
        "reviews_per_month": data.reviews_per_month,
        "calculated_host_listings_count": data.calculated_host_listings_count,
        "availability_365": data.availability_365,
    }])

    # FIX 3 (improvement): return a clean JSON error instead of a raw 500 crash.
    try:
        y_pred = model.predict(input_row)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return PredictionModel(room_type=str(y_pred))
