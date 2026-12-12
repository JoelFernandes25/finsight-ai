from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)

class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: str