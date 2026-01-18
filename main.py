# imports
import joblib
from fastapi import FastAPI
from routers import product_review_llm, iris, advertising, pytorch_sentiment
from database import create_db_and_tables
from dotenv import load_dotenv

load_dotenv()

# FastAPI app and routes
app = FastAPI(title="ML and LLM Application")

create_db_and_tables()

app.include_router(product_review_llm.router, prefix="/product-review", tags=["Product Review LLM"])
app.include_router(iris.router, prefix="/iris", tags=["Iris Prediction"])
app.include_router(advertising.router, prefix="/advertising", tags=["Advertising Prediction"])  
app.include_router(pytorch_sentiment.router, prefix="/pytorch-sentiment", tags=["PyTorch Sentiment Analysis"])


# Endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the ML and LLM Application"}

@app.get("/health")
def health_check():
    return {"status": "ok"}





