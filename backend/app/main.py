"""
FastAPI application for Baby Name Classifier.

Provides REST API endpoints for:
- Health check 
- Single name prediction
- Batch prediction
- Optional: Model training
"""

import os
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.model import BabyNameClassifier
from app.schemas import (
    PredictRequest, PredictResponse,
    PredictBatchRequest, PredictBatchResponse,
    HealthResponse, TrainRequest, TrainResponse
)

#Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance
classifier: BabyNameClassifier = None
MODEL_PATH = Path(__file__).parent.parent / "model" / "classifier.npz"
DATA_DIR = Path(__file__).parent.parent.parent / "data"


def load_sample_data():
    """
    Load embedded sample training data for demo purposes.
    
    Returns:
        (girl_names, boy_names) tuple of lists
    """
    # Embedded sample dataset for demonstration
    girl_names = [
        "Emily", "Emma", "Sophia", "Olivia", "Ava", "Isabella", "Mia", "Charlotte",
        "Amelia", "Harper", "Evelyn", "Abigail", "Ella", "Scarlett", "Grace", "Chloe",
        "Victoria", "Riley", "Aria", "Lily", "Aubrey", "Zoey", "Penelope", "Lillian",
        "Addison", "Layla", "Natalie", "Camila", "Hannah", "Brooklyn", "Zoe", "Nora",
        "Leah", "Savannah", "Audrey", "Claire", "Eleanor", "Skylar", "Ellie", "Samantha",
        "Stella", "Paisley", "Violet", "Mila", "Allison", "Alexa", "Anna", "Hazel",
        "Aaliyah", "Ariana", "Lucy", "Caroline", "Sarah", "Genesis", "Kennedy", "Sadie",
        "Gabriella", "Madelyn", "Adeline", "Maya", "Autumn", "Aurora", "Piper", "Hailey",
        "Eliana", "Gianna", "Valentina", "Naomi", "Nevaeh", "Alice", "Luna", "Bella",
        "Quinn", "Kayla", "Gabrielle", "Callie", "Jade", "Juliana", "Brielle", "Ivy",
        "Serenity", "Rose", "Isabelle", "Clara", "Vivian", "Reagan", "Mackenzie", "Madeline",
        "Peyton", "Rylee", "Eva", "Andrea", "Eden", "Ryleigh", "Jordyn", "Jocelyn",
        "Kimberly", "Adelynn", "Melody", "Brynn", "Faith", "Ashley", "Elise", "Mary"
    ]
    
    boy_names = [
        "Liam", "Noah", "Oliver", "Elijah", "James", "William", "Benjamin", "Lucas",
        "Henry", "Alexander", "Mason", "Michael", "Ethan", "Daniel", "Jacob", "Logan",
        "Jackson", "Levi", "Sebastian", "Mateo", "Jack", "Owen", "Theodore", "Aiden",
        "Samuel", "Joseph", "John", "David", "Wyatt", "Matthew", "Luke", "Asher",
        "Carter", "Julian", "Grayson", "Leo", "Jayden", "Gabriel", "Isaac", "Lincoln",
        "Anthony", "Hudson", "Dylan", "Ezra", "Thomas", "Charles", "Christopher", "Jaxon",
        "Maverick", "Josiah", "Isaiah", "Andrew", "Elias", "Joshua", "Nathan", "Caleb",
        "Ryan", "Adrian", "Miles", "Eli", "Nolan", "Christian", "Aaron", "Cameron",
        "Ezekiel", "Colton", "Luca", "Landon", "Hunter", "Jonathan", "Santiago", "Axel",
        "Easton", "Cooper", "Jeremiah", "Angel", "Roman", "Connor", "Jameson", "Robert",
        "Greyson", "Jordan", "Ian", "Carson", "Jaxson", "Leonardo", "Nicholas", "Dominic",
        "Austin", "Everett", "Brooks", "Xavier", "Kai", "Jose", "Parker", "Adam",
        "Jace", "Wesley", "Kayden", "Silas", "Bennett", "Declan", "Waylon", "Weston"
    ]
    
    return girl_names, boy_names


def load_data_files():
    """
    Load training data from files if available.
    
    Returns:
        (girl_names, boy_names) or None if files don't exist
    """
    girls_file = DATA_DIR / "girls.train"
    boys_file = DATA_DIR / "boys.train"
    
    if girls_file.exists() and boys_file.exists():
        with open(girls_file) as f:
            girl_names = [line.strip() for line in f if line.strip()]
        
        with open(boys_file) as f:
            boy_names = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Loaded {len(girl_names)} girl names and {len(boy_names)} boy names from files")
        return girl_names, boy_names
    
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown events.
    Loads or trains model once at startup.
    """
    global classifier
    
    logger.info("Starting Baby Name Classifier API...")
    
    # Initialize classifier with optimized parameters for 97% accuracy
    classifier = BabyNameClassifier(d=4096, FIX=5)
    
    # Try to load existing model
    if MODEL_PATH.exists():
        try:
            classifier.load(str(MODEL_PATH))
            logger.info("✅ Model loaded from disk")
        except Exception as e:
            logger.warning(f"Failed to load model from {MODEL_PATH}: {e}")
            classifier = None
    
    # If no model loaded, train on available data
    if classifier is None or not classifier.is_trained:
        logger.info("No trained model found. Training on sample data...")
        classifier = BabyNameClassifier(d=4096, FIX=5)
        
        # Try to load from files first, fallback to embedded data
        data = load_data_files()
        if data is None:
            logger.info("No data files found. Using embedded sample dataset.")
            data = load_sample_data()
        
        girl_names, boy_names = data
        
        try:
            classifier.train(girl_names, boy_names)
            
            # Save trained model
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            classifier.save(str(MODEL_PATH))
            logger.info(f"✅ Model trained and saved to {MODEL_PATH}")
        except Exception as e:
            logger.error(f"Failed to train model: {e}")
            raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Baby Name Classifier API...")


# Create FastAPI app
app = FastAPI(
    title="Baby Name Classifier API",
    description="Naive Bayes classifier for predicting baby name gender using character-level hashed features",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS
STREAMLIT_ORIGIN = os.getenv("STREAMLIT_ORIGIN", "http://localhost:8501")
ALLOWED_ORIGINS = [
    "http://localhost:8501",
    "http://localhost:3000",
    STREAMLIT_ORIGIN
]

# Add wildcard for Streamlit Cloud
if "streamlit.app" in STREAMLIT_ORIGIN:
    ALLOWED_ORIGINS.append("https://*.streamlit.app")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirect to docs."""
    return {
        "message": "Baby Name Classifier API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse,tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and model information.
    """
    if classifier is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "model_info": None
            }
        )
    
    model_info = {
        "d": classifier.d,
        "FIX": classifier.FIX,
    }
    
    if classifier.is_trained:
        model_info.update({
            "p_boy": float(classifier.pos_prior),
            "p_girl": float(classifier.neg_prior)
        })
    
    return {
        "status": "healthy",
        "model_loaded": classifier.is_trained,
        "model_info": model_info
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_single(request: PredictRequest):
    """
    Predict gender for a single baby name.
    
    Returns classification with confidence scores and probabilities.
    """
    if classifier is None or not classifier.is_trained:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded or trained"
        )
    
    try:
        results = classifier.predict([request.name])
        return {"result": results[0]}
    except Exception as e:
        logger.error(f"Prediction error for name '{request.name}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=PredictBatchResponse, tags=["Prediction"])
async def predict_batch(request: PredictBatchRequest):
    """
    Predict gender for multiple baby names.
    
    Returns list of classifications with confidence scores.
    """
    if classifier is None or not classifier.is_trained:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded or trained"
        )
    
    # Validate input
    if not request.names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Names list cannot be empty"
        )
    
    # Clean names (remove empty strings)
    names = [name.strip() for name in request.names if name.strip()]
    
    if not names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid names provided after cleaning"
        )
    
    try:
        results = classifier.predict(names)
        return {
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.post("/train", response_model=TrainResponse, tags=["Training"])
async def train_model(request: TrainRequest):
    """
    Train or retrain the model with provided data.
    
    **Warning:** This will replace the current model.
    """
    global classifier
    
    try:
        # Create new classifier
        new_classifier = BabyNameClassifier(d=request.d, FIX=request.FIX)
        
        # Train
        new_classifier.train(request.girl_names, request.boy_names)
        
        # Replace global classifier
        classifier = new_classifier
        
        # Save model
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        classifier.save(str(MODEL_PATH))
        
        return {
            "status": "success",
            "message": f"Model trained successfully on {len(request.girl_names)} girl names and {len(request.boy_names)} boy names",
            "model_info": {
                "girl_name_count": len(request.girl_names),
                "boy_name_count": len(request.boy_names),
                "d": classifier.d,
                "FIX": classifier.FIX,
                "p_boy": float(classifier.pos_prior),
                "p_girl": float(classifier.neg_prior)
            }
        }
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
