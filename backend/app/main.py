"""
FastAPI Main Application — E-GraphSAGE IoT IDS Backend

Provides APIs for:
- Training the E-GraphSAGE model
- Running predictions
- Getting graph data for visualization
- Generating explanations via E-Explainer
- Viewing dataset info and metrics
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from app.config import CORS_ORIGINS, HOST, PORT
from app.routes.train import router as train_router
from app.routes.predict import router as predict_router
from app.routes.graph import router as graph_router
from app.routes.explain import router as explain_router
from app.routes.datasets import router as datasets_router

                    
app = FastAPI(
    title="E-GraphSAGE IoT IDS",
    description="Explainable AI Dashboard for IoT Intrusion Detection using Graph Neural Networks",
    version="1.0.0",
)

                 
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

                 
app.include_router(train_router, prefix="/api", tags=["Training"])
app.include_router(predict_router, prefix="/api", tags=["Prediction"])
app.include_router(graph_router, prefix="/api", tags=["Graph"])
app.include_router(explain_router, prefix="/api", tags=["Explainability"])
app.include_router(datasets_router, prefix="/api", tags=["Datasets"])


                                         
app.state.models = {}                                      
app.state.graphs = {}                                   
app.state.metadata = {}                               
app.state.metrics = {}                                          
app.state.training_status = {}                                   


@app.get("/")
async def root():
    return {
        "name": "E-GraphSAGE IoT IDS API",
        "version": "1.0.0",
        "description": "Explainable AI for IoT Intrusion Detection",
        "endpoints": {
            "docs": "/docs",
            "train": "/api/train-model",
            "benchmark": "/api/benchmark-paper",
            "predict": "/api/predict",
            "graph": "/api/get-graph",
            "explain": "/api/explain",
            "datasets": "/api/datasets",
        }
    }


@app.get("/api/health")
async def health_check():
    loaded_models = list(app.state.models.keys())
    return {
        "status": "healthy",
        "loaded_models": loaded_models,
        "num_models": len(loaded_models),
    }


if __name__ == "__main__":
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True)
