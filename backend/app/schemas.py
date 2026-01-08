"""
Pydantic schemas for request/response validation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class PredictRequest(BaseModel):
    """Request schema for single name prediction."""
    name: str = Field(..., min_length=1, max_length=100, description="Baby name to classify")
    
    class Config:
        json_schema_extra = {
            "example": {
                "name": "Emily"
            }
        }


class PredictBatchRequest(BaseModel):
    """Request schema for batch prediction."""
    names: List[str] = Field(..., min_items=1, max_items=100, description="List of baby names to classify")
    
    class Config:
        json_schema_extra = {
            "example": {
                "names": ["Emily", "John", "Sophia", "Michael"]
            }
        }


class PredictionResult(BaseModel):
    """Schema for a single prediction result."""
    name: str = Field(..., description="Input baby name")
    label: str = Field(..., description="Predicted gender: Boy or Girl")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    p_girl: float = Field(..., ge=0.0, le=1.0, description="Probability of being a girl name")
    p_boy: float = Field(..., ge=0.0, le=1.0, description="Probability of being a boy name")
    score_girl: float = Field(..., description="Log score for girl classification")
    score_boy: float = Field(..., description="Log score for boy classification")
    
    class Config:
        json_schema_extra = {
            "example": {
                "name": "Emily",
                "label": "Girl",
                "confidence": 0.95,
                "p_girl": 0.95,
                "p_boy": 0.05,
                "score_girl": -5.23,
                "score_boy": -8.91
            }
        }


class PredictResponse(BaseModel):
    """Response schema for single prediction."""
    result: PredictionResult
    
    class Config:
        json_schema_extra = {
            "example": {
                "result": {
                    "name": "Emily",
                    "label": "Girl",
                    "confidence": 0.95,
                    "p_girl": 0.95,
                    "p_boy": 0.05,
                    "score_girl": -5.23,
                    "score_boy": -8.91
                }
            }
        }


class PredictBatchResponse(BaseModel):
    """Response schema for batch prediction."""
    results: List[PredictionResult] = Field(..., description="List of predictions")
    count: int = Field(..., description="Number of predictions made")
    
    class Config:
        json_schema_extra = {
            "example": {
                "results": [
                    {
                        "name": "Emily",
                        "label": "Girl",
                        "confidence": 0.95,
                        "p_girl": 0.95,
                        "p_boy": 0.05,
                        "score_girl": -5.23,
                        "score_boy": -8.91
                    }
                ],
                "count": 1
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded and ready")
    model_info: Optional[dict] = Field(None, description="Model metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "model_info": {
                    "d": 128,
                    "FIX": 3,
                    "training_size": 5000
                }
            }
        }


class TrainRequest(BaseModel):
    """Request schema for training the model."""
    girl_names: List[str] = Field(..., min_items=1, description="List of girl names for training")
    boy_names: List[str] = Field(..., min_items=1, description="List of boy names for training")
    d: int = Field(128, ge=32, le=512, description="Feature vector dimension")
    FIX: int = Field(3, ge=1, le=10, description="Number of prefix/suffix chunks")
    
    class Config:
        json_schema_extra = {
            "example": {
                "girl_names": ["Emily", "Sophia", "Emma"],
                "boy_names": ["John", "Michael", "David"],
                "d": 128,
                "FIX": 3
            }
        }


class TrainResponse(BaseModel):
    """Response schema for training."""
    status: str = Field(..., description="Training status")
    message: str = Field(..., description="Training result message")
    model_info: dict = Field(..., description="Trained model metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Model trained successfully",
                "model_info": {
                    "girl_name_count": 2500,
                    "boy_name_count": 2500,
                    "d": 128,
                    "FIX": 3,
                    "p_boy": 0.5,
                    "p_girl": 0.5
                }
            }
        }
