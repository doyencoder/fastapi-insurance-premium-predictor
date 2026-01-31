# ML Model with FastAPI

## Overview
- FastAPI backend exposes `/predict`, loading a trained RandomForest pipeline via [backend/model_artifacts/predict.py](backend/model_artifacts/predict.py) to return an insurance premium category.
- Streamlit frontend collects inputs (age, weight, height, income, smoker, city, occupation) and calls the API.
- Backend response includes `predicted_category`, `confidence`, and per-class probabilities; the UI currently shows only the category.

## Folder Structure
```
ML Model with FastAPI/
├─ backend/
│  ├─ main.py                   # FastAPI app and inference endpoint
│  ├─ config/
│  │  └─ city_tier.py           # Tier lookup for cities
│  ├─ model_artifacts/
│  │  ├─ model.pkl              # Trained pipeline
│  │  └─ predict.py             # Model loading + inference helper
│  ├─ schemas/
│  │  └─ __init__.py            # Pydantic model for request payload
│  └─ requirements.txt          # Backend deps (FastAPI, sklearn, etc.)
├─ frontend/
│  ├─ frontend.py               # Streamlit UI
│  └─ requirements.txt          # Frontend deps (Streamlit, requests)
├─ model training/
│  ├─ notebook.ipynb            # Model exploration/training
│  └─ data/
│     └─ insurance.csv          # Training data
└─ README.md
```

## Tech Stack
- Python 3.10+
- FastAPI, Uvicorn
- scikit-learn, pandas, numpy
- Streamlit, requests
- Pydantic (validation)

## Model & Pipeline
- Model: `RandomForestClassifier` trained on engineered features.
- Feature engineering (notebook + mirrored in API):
  - BMI = weight / (height^2)
  - Age group: young, adult, middle_aged, senior
  - Lifestyle risk: low / medium / high (smoker flag + BMI thresholds)
  - City tier: 1, 2, or 3 (hardcoded lists)
- Pipeline steps:
  - ColumnTransformer: OneHotEncode categorical (`age_group`, `lifestyle_risk`, `occupation`, `city_tier`); passthrough numeric (`bmi`, `income_lpa`).
  - Estimator: RandomForestClassifier(random_state=42).
  - Serialized to backend/model_artifacts/model.pkl after train/test split evaluation.

### Inference Flow (diagram)
```
User Input
  -> Pydantic validation
  -> Derived features (bmi, age_group, lifestyle_risk, city_tier)
  -> DataFrame
  -> Pipeline (OHE cat + passthrough num -> RandomForest)
  -> Prediction + probabilities
  -> FastAPI JSON response
  -> Streamlit UI display
```

## Setup
1) Create and activate venv (from repo root):
```
python -m venv venv
venv\Scripts\activate
```
2) Install backend deps:
```
pip install -r backend/requirements.txt
```
3) Install frontend deps (same or separate venv):
```
pip install -r frontend/requirements.txt
```

## Running
- Start API (from repo root):
```
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
  - Loads model from backend/model_artifacts/model.pkl via [backend/model_artifacts/predict.py](backend/model_artifacts/predict.py).

- Start Streamlit UI (new terminal, venv active):
```
streamlit run frontend/frontend.py
```
  - Ensure API_URL in frontend/frontend.py points to the backend (default http://127.0.0.1:8000/predict).

## API
- POST `/predict`
  - Body: JSON with age, weight, height, income_lpa, smoker, city, occupation.
  - Response: `{ "response": { "predicted_category": str, "confidence": float | null, "class_probabilities": {class: prob} | null } }`

## Notes
- If you retrain, overwrite `backend/model_artifacts/model.pkl` and keep feature engineering in sync with the API code.
- Keep backend and frontend requirements separate to avoid unnecessary packages in each environment.