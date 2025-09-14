"""
FastAPI backend for CNN sentiment analysis.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import json
import io
import sys
import os
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from models.inference import SentimentPredictor
    from data.processor import load_and_process_data, ProcessingConfig
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class TextRequest(BaseModel):
    text: str

class BatchTextRequest(BaseModel):
    texts: List[str]

class PredictionResponse(BaseModel):
    text: str
    predicted_sentiment: str
    confidence: float
    probability_distribution: Dict[str, float]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_count: int
    sentiment_summary: Dict[str, int]

class AnalysisResponse(BaseModel):
    total_texts: int
    sentiment_counts: Dict[str, int]
    sentiment_percentages: Dict[str, float]
    average_confidence: float

# Initialize FastAPI app
app = FastAPI(
    title="CNN Sentiment Analysis API",
    description="API for social media sentiment analysis using CNN",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instances
predictors = {}

@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    try:
        # Try to load default model
        model_path = "models/best_cnn_model.pth"
        if os.path.exists(model_path):
            predictor = SentimentPredictor()
            predictor.load_model(model_path)
            predictors["default"] = predictor
            logger.info("✅ Default model loaded successfully")
        else:
            logger.warning("⚠️ No default model found. Train a model first.")
    except Exception as e:
        logger.error(f"⚠️ Warning: Could not load default model: {e}")

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "CNN Sentiment Analysis API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "predict_single": "/predict",
            "predict_batch": "/predict/batch",
            "analyze_file": "/analyze/file",
            "model_info": "/model/info",
            "health": "/health",
            "docs": "/docs"
        },
        "models_loaded": list(predictors.keys())
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    model_status = "loaded" if "default" in predictors else "not_loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "available_models": list(predictors.keys()),
        "timestamp": pd.Timestamp.now().isoformat()
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: TextRequest, model_name: str = "default"):
    """Predict sentiment for a single text."""
    if model_name not in predictors:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    try:
        predictor = predictors[model_name]
        result = predictor.predict_single(request.text)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchTextRequest, model_name: str = "default"):
    """Predict sentiment for multiple texts."""
    if model_name not in predictors:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    if len(request.texts) > 1000:
        raise HTTPException(status_code=400, detail="Maximum 1000 texts allowed per request")
    
    try:
        predictor = predictors[model_name]
        results = predictor.predict_batch(request.texts)
        
        predictions = [PredictionResponse(**result) for result in results]
        
        sentiment_counts = {}
        for pred in predictions:
            sentiment = pred.predicted_sentiment
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            sentiment_summary=sentiment_counts
        )
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/analyze/file")
async def analyze_file(file: UploadFile = File(...), 
                      text_column: str = "text",
                      model_name: str = "default"):
    """Analyze sentiment in uploaded CSV/JSON file."""
    if model_name not in predictors:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    try:
        content = await file.read()
        
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.json'):
            data = json.loads(content.decode('utf-8'))
            df = pd.DataFrame(data)
        else:
            raise HTTPException(status_code=400, detail="Only CSV and JSON files are supported")
        
        if text_column not in df.columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Column '{text_column}' not found. Available columns: {list(df.columns)}"
            )
        
        if len(df) > 5000:
            raise HTTPException(status_code=400, detail="Maximum 5000 rows allowed")
        
        predictor = predictors[model_name]
        texts = df[text_column].astype(str).tolist()
        results = predictor.predict_batch(texts)
        
        sentiments = [r['predicted_sentiment'] for r in results]
        confidences = [r['confidence'] for r in results]
        
        sentiment_counts = {}
        for sentiment in sentiments:
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        sentiment_percentages = {
            sentiment: (count / len(sentiments)) * 100 
            for sentiment, count in sentiment_counts.items()
        }
        
        analysis = AnalysisResponse(
            total_texts=len(texts),
            sentiment_counts=sentiment_counts,
            sentiment_percentages=sentiment_percentages,
            average_confidence=sum(confidences) / len(confidences)
        )
        
        result_df = df.copy()
        result_df['predicted_sentiment'] = sentiments
        result_df['confidence'] = confidences
        
        return {
            "file_info": {
                "filename": file.filename,
                "total_rows": len(df),
                "text_column": text_column
            },
            "analysis": analysis,
            "sample_predictions": result_df.head(10).to_dict('records'),
            "message": "Analysis completed successfully"
        }
    except Exception as e:
        logger.error(f"File analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"File analysis failed: {str(e)}")

@app.get("/model/info")
async def model_info(model_name: str = "default"):
    """Get information about loaded model."""
    if model_name not in predictors:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    try:
        predictor = predictors[model_name]
        info = predictor.get_model_info()
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@app.get("/models/available")
async def list_models():
    """List available models."""
    return {
        "loaded_models": list(predictors.keys()),
        "model_details": {
            name: predictors[name].get_model_info() 
            for name in predictors.keys()
        }
    }

if __name__ == "__main__":
    import uvicorn
    # Remove reload=True to avoid the warning
    uvicorn.run(app, host="0.0.0.0", port=8000)
