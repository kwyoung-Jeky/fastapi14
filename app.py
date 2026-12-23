from fastapi import FastAPI
import joblib

from pydantic import BaseModel
from typing import Literal
import pandas as pd

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(CORSMiddleware,
                   allow_origins=["http://127.0.0.1:5000"],
                   allow_methods=["*"],
                   allow_headers=["*"])

filename ="C:\workspace\opencv14\model\Galton_pipeline.joblib"

model = joblib.load(filename)

class HeightRequest(BaseModel):
    father: float
    mother: float
    gender: Literal["male","female"]

@app.get("/")
def root() :
    return {"message" : "FastAPI is running"}

@app.post("/predict")
def predict_height(data: HeightRequest) -> dict:
       
    X= pd.DataFrame([{
        "father" : data.father / 2.54,
        "mother" : data.mother / 2.54,
        "gender" : data.gender
    }])
    
    y_pred = model.predict(X)
    
    return { "predicted_height" : round(float(y_pred[0])* 2.54, 2)}