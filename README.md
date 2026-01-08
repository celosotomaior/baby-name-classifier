# 👶 Baby Name Classifier

Production-ready baby name gender classifier using Naive Bayes with FastAPI backend and Streamlit frontend.

## 📋 About

This application predicts whether a baby name is more likely to be given to a **Boy** or **Girl** using a **Naive Bayes classifier** with character-level hashed features.

**Features:**
- ✅ FastAPI REprediction with confidence scoresREST API for inference
- ✅ Single and batch
- ✅ Streamlit interactive UI
- ✅ CSV upload and download
- ✅ Model persistence (save/load)
- ✅ Embedded sample dataset for demo
- ✅ Production-ready error handling

## 🏗️ Architecture

```
baby-name-classifier/
├── backend/                 # FastAPI API
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py         # FastAPI app + endpoints
│   │   ├── model.py        # Naive Bayes classifier
│   │   └── schemas.py      # Pydantic models
│   ├── model/              # Saved model artifacts (auto-created)
│   └── requirements.txt
├── ui/                     # Streamlit frontend
│   ├── app.py              # Streamlit UI
│   └── requirements.txt
├── data/                   # Training data (optional)
│   ├── girls.train
│   └── boys.train
├── .env.example
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+ installed
- pip or virtualenv

### Option 1: Run with Separate Environments (Recommended)

#### Step 1: Start the Backend

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend will be running at: **http://localhost:8000**
- API Docs (Swagger): http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

#### Step 2: Start the Frontend

In a **new terminal**:

```bash
# Navigate to UI directory
cd ui

# Create virtual environment (or reuse backend's)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start Streamlit
streamlit run app.py
```

Frontend will open automatically at: **http://localhost:8501**

### Option 2: Run with One Environment

```bash
# Create virtual environment in project root
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install all dependencies
pip install -r backend/requirements.txt
pip install -r ui/requirements.txt

# Terminal 1: Start backend
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Start frontend
cd ui
streamlit run app.py
```

## 📚 API Endpoints

### Health Check
```bash
GET /health
```

Returns service status and model information.

**Example:**
```bash
curl http://localhost:8000/health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "name": "Emily"
}
```

**Example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"name": "Emily"}'
```

**Response:**
```json
{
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
```

### Batch Prediction
```bash
POST /predict/batch
Content-Type: application/json

{
  "names": ["Emily", "John", "Sophia"]
}
```

**Example:**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"names": ["Emily", "John", "Sophia", "Michael"]}'
```

### Train Model (Optional)
```bash
POST /train
Content-Type: application/json

{
  "girl_names": ["Emily", "Sophia", ...],
  "boy_names": ["John", "Michael", ...],
  "d": 128,
  "FIX": 3
}
```

## 🎨 Streamlit UI Features

### Single Prediction
- Text input for name
- Real-time prediction
- Confidence visualization with progress bars
- Color-coded results (blue for boys, pink for girls)

### Batch Prediction
- **Multi-line text input:** Paste names (one per line)
- **CSV upload:** Upload CSV file (uses first column)
- **Downloadable results:** Export predictions to CSV
- **Summary statistics:** Count of boys vs girls

### Settings
- Configurable API URL (sidebar)
- Connection test button
- Debug mode (shows raw JSON)
- Confidence threshold slider

## 🔧 Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

**Variables:**
- `API_BASE_URL`: Backend API endpoint (default: `http://localhost:8000`)
- `STREAMLIT_ORIGIN`: Frontend origin for CORS (default: `http://localhost:8501`)

### Training Data

The API includes embedded sample data (~100 names per gender). To use custom training data:

1. Create `data/` directory
2. Add `girls.train` and `boys.train` files (one name per line)
3. Restart backend - it will automatically load and train on your data

**Example `data/girls.train`:**
```
Emily
Sophia
Emma
Olivia
...
```

## 🧪 Testing the API

### With cURL

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"name": "Emily"}'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"names": ["Emily", "John", "Sophia"]}'
```

### With Python

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"name": "Emily"}
)
print(response.json())

# Batch prediction
response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"names": ["Emily", "John", "Sophia", "Michael"]}
)
print(response.json())
```

## 🔬 How It Works

### Feature Extraction

The classifier uses **character-level hashed features**:

1. **Prefix/Suffix Extraction:** For each name, extract m-character prefixes and suffixes (m = 1 to FIX)
   - Example: "Emily" with FIX=3 → `(E>, <y)`, `(Em>, <ly)`, `(Emi>, <ily)`
   
2. **Hashing:** Hash each prefix/suffix to a dimension in the feature vector (length d=128)

3. **Binary Vector:** Create binary feature vector where hashed indices are set to 1

### Naive Bayes Classification

1. **Training:**
   - Compute class priors: P(Boy), P(Girl)
   - Compute conditional probabilities: P(feature | Boy), P(feature | Girl)

2. **Prediction:**
   - For new name, compute log scores using Bayes' rule
   - Apply log-sum-exp trick for numerical stability
   - Predict class with higher score

### Confidence Scores

- **Confidence:** max(P(Boy|name), P(Girl|name))
- **Probabilities:** Normalized using log-sum-exp to avoid underflow

## 📊 Model Performance

The model uses:
- **d = 2056:** Feature vector dimension (16x larger for reduced hash collisions)
- **FIX = 4:** Number of prefix/suffix chunks (captures longer patterns)
- **Plus-one smoothing:** Avoid zero probabilities

**Performance:**
- Common English names: ~99% accuracy
- Romance language names (e.g., Marcelo, Angelo, Leonardo): Correctly classified with 60-99% confidence
- Overall accuracy depends on training data quality and size

**Improvements from original (d=128, FIX=3):**
- Better handling of names with distinctive endings like "-elo", "-lo", "-o"
- Reduced feature hash collisions
- More discriminative character pattern capture

## 🚀 Deployment

### Backend (Render/Railway)

1. Deploy backend as web service
2. Set environment variable: `PORT` (Render auto-sets this)
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

### Frontend (Streamlit Cloud)

1. Deploy to Streamlit Cloud
2. In Secrets, add:
   ```toml
   API_BASE_URL = "https://your-backend-url.onrender.com"
   ```

## 🛠️ Development

### Add More Training Data

Replace sample data by adding files to `data/`:
```
data/girls.train
data/boys.train
```

One name per line, then restart backend.

### Modify Feature Parameters

The model currently uses optimized parameters (d=2056, FIX=4). To experiment with different values, edit `backend/app/main.py`:

```python
# Current optimized settings
classifier = BabyNameClassifier(d=2056, FIX=4)

# Example: Even more expressive features (higher memory usage)
classifier = BabyNameClassifier(d=4096, FIX=5)
```

**Note:** Larger d reduces hash collisions but increases memory. Larger FIX captures longer patterns but may overfit on small datasets.

### Save/Load Model

Model automatically saves to `backend/model/classifier.npz` after training.

To manually save/load in Python:
```python
from app.model import BabyNameClassifier

classifier = BabyNameClassifier()
classifier.train(girl_names, boy_names)
classifier.save("mymodel.npz")

# Later...
classifier = BabyNameClassifier()
classifier.load("mymodel.npz")
```

## 🐛 Troubleshooting

### Backend won't start
```bash
# Check if port 8000 is already in use
lsof -i :8000  # macOS/Linux
netstat -ano | findstr :8000  # Windows

# Use different port
uvicorn app.main:app --port 8001
```

### Frontend can't connect
1. Verify backend is running: `curl http://localhost:8000/health`
2. Check API URL in Streamlit sidebar
3. Look for CORS errors in browser console (F12)

### ModuleNotFoundError
```bash
# Make sure you're in the right directory
cd backend  # or ui
pip install -r requirements.txt
```

## 📝 Project Notes

**Model Implementation:**
- Extracted from educational Jupyter notebook
- Uses NumPy for vectorized operations
- No external ML libraries (scikit-learn, etc.)

**Production Decisions:**
- FastAPI for modern async API
- Pydantic for automatic validation
- Streamlit for rapid UI development
- Log-sum-exp for numerical stability
- Model persistence for fast startup

## 📄 License

This project is for educational purposes. Feel free to use and modify! 🚀

## 🤝 Contributing

To improve the model:
1. Add more training data (quality > quantity)
2. Experiment with d and FIX parameters
3. Try additional features (name length, vowel patterns, etc.)
4. Implement cross-validation for hyperparameter tuning

---

**Built with ❤️ using FastAPI + Streamlit + Naive Bayes**
