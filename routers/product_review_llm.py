import json
from fastapi.routing import APIRouter
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from models import ProductReview, AnalyzedReview, ProductReviewRate
from typing import List
from datetime import datetime
from sqlmodel import Session
from fastapi import Depends
from database import get_db
from dotenv import load_dotenv

load_dotenv()

router = APIRouter()

# Initialize the model first
model = init_chat_model(
    model="gemini-2.5-flash-lite", 
    model_provider="google_genai", 
    max_tokens=500
)

# Create agent with explicit ToolStrategy
agent = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(schema=ProductReview),
    system_prompt="Analyze product reviews and extract structured data."
)

def save_review_analysis(
    user_info: str,
    review: str,
    product: str,
    rate: int = None,
    sentiment: str = None,
    key_points: List[str] = None,
    db: Session = Depends(get_db)
) -> ProductReviewRate:
    """
    Save product review analysis to database.
    
    Args:
        user_info: User information or identifier
        review: The original review text
        product: Product name or identifier  
        rate: Rating 1-5
        sentiment: Positive or negative sentiment
        key_points: List of key points from the review
        
    Returns:
        ProductReviewRate: The saved database record
    """
    
    # Convert key_points list to JSON string
    key_points_json = json.dumps(key_points) if key_points else None
    
    # Create the record
    review_record = ProductReviewRate(
        user_info=user_info,
        review=review,
        product=product,
        rate=rate,
        sentiment=sentiment,
        key_points=key_points_json,
        created_at=datetime.utcnow()
    )
    
    # Save to database
    with db as session:
        session.add(review_record)
        session.commit()
        session.refresh(review_record)
    
    return review_record

@router.post("/llm/chat")
def chat(request: AnalyzedReview, db: Session = Depends(get_db)):
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": f"Analyze this review: '{request.review}'"
        }]
    })

    review_record = save_review_analysis(
            user_info=request.user,
            review=request.review,
            product=request.product,
            rate=result['structured_response'].rating,
            sentiment=result['structured_response'].sentiment,
            key_points=result['structured_response'].key_points,
            db=db)
            

    return review_record