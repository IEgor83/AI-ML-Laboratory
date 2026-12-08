
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from text_processing.sentiment_analysis import SentimentAnalyzer


app = FastAPI(
    title="Sentiment Analysis API",
    description="API for sentiment analysis using DistilBERT",
    version="1.0.0"
)

# Load the model once when the API starts
analyzer = SentimentAnalyzer()


class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text for sentiment analysis"
    )


@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API",
        "model": "DistilBERT",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": analyzer.model is not None
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        result = analyzer.analyze(request.text)
        return result
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
