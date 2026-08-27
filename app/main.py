from fastapi import FastAPI

app = FastAPI(
    title="ML API",
    description="Machine Learning Prediction API",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "ML API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }