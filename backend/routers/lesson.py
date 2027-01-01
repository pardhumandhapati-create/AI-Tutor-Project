
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.gemini_service import generate_lesson
from backend.schemas import LessonOutput
from typing import Literal

# Create API router
router = APIRouter(
    prefix="/api/lessons",
    tags=["AI Lesson Generator"]
)


# Define student request
class LessonRequest(BaseModel):

    topic: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Topic the student wants to learn"
    )

    student_level: Literal[
        "Beginner",
        "Intermediate",
        "Advanced"
    ] = Field(
        default="Beginner",
        description="Student's learning level"
    )


# Generate lesson endpoint
@router.post("/generate", response_model=LessonOutput)
def create_lesson(request: LessonRequest):

    try:
        result = generate_lesson(
            topic=request.topic,
            student_level=request.student_level
        )

        return result

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )