from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
import mlflow
import os
import logging
from typing import List
import pandas as pd
from dotenv import load_dotenv
from src.api.request import MlflowHandler
from src.api.schemas import SBAResponse, PredictionResponse
from fastapi_cache import FastAPICache
from fastapi_cache.backends.inmemory import InMemoryBackend
from fastapi_cache.decorator import cache

load_dotenv()

log_format= '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(format=log_format, level=logging.INFO)

app= FastAPI(
    title='SBA National Data Credit Risk Classification',
    description= 'ML Inference API for SBA National data classification',
    version='1.0.0'
)    

@app.on_event('startup')
async def on_startup():
    FastAPICache.init(InMemoryBackend(), prefix='credit-risk-cache')

def get_handler():
    return MlflowHandler()

@app.get('/health')
@cache(expire=60)
async def health(handler: MlflowHandler= Depends(get_handler)):
    result= handler.check_mlflow_health()
    return {"status": result}

@app.post('/predict')
@cache(expire=60)
def predict(req: SBAResponse, handler: MlflowHandler= Depends(get_handler)):
    model= handler.load_production_model()

    df= pd.DataFrame([req.model_dump()])

    y_pred= model.predict(df)[0]

    return {'prediction': int(y_pred)}

@app.get("/")
async def root():
    return {
        "message": "SBA national credit risk classifier",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }


