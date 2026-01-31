from fastapi import FastAPI
from fastapi.responses import JSONResponse
from schemas import UserInput
from model_artifacts.predict import MODEL_VERSION, load_model, run_inference

app = FastAPI()
model = load_model()


@app.get("/")
def home():
    """Health Insurance Premium Prediction API Home Endpoint."""
    return JSONResponse(
        status_code=200,
        content={
            "message": "Welcome to the Health Insurance Premium Prediction API. Use the /predict endpoint to get predictions.",
        },
    )


@app.get("/health")
def health_check():
    """Health Check Endpoint."""
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "message": "The Health Insurance Premium Prediction API is running smoothly.",
            "version": MODEL_VERSION,
        },
    )


@app.post("/predict")
def predict_premium(data: UserInput):
    """Run model inference and return class, confidence, and per-class probabilities."""
    payload = data.model_dump()
    prediction = run_inference(model, payload)

    return JSONResponse(status_code=200, content={"response": prediction})
