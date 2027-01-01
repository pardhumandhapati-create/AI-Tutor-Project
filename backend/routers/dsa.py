
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.dsa_rag_service import answer_dsa_question


# -----------------------------------------
# 1. CREATE ROUTER
# -----------------------------------------

router = APIRouter(
    prefix="/dsa",
    tags=["DSA RAG"]
)


# -----------------------------------------
# 2. REQUEST MODEL
# -----------------------------------------

class DSAQuestionRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


# -----------------------------------------
# 3. SOURCE RESPONSE MODEL
# -----------------------------------------

class DSASource(BaseModel):

    record_id: str
    category: str
    topic: str
    content_type: str
    similarity: float


# -----------------------------------------
# 4. RESPONSE MODEL
# -----------------------------------------

class DSAAnswerResponse(BaseModel):

    question: str
    answer: str
    sources: list[DSASource]


# -----------------------------------------
# 5. DSA QUESTION ENDPOINT
# -----------------------------------------

@router.post(
    "/ask",
    response_model=DSAAnswerResponse
)
def ask_dsa_question(request: DSAQuestionRequest):

    try:

        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid DSA question."
            )

        result = answer_dsa_question(
            question=question,
            top_k=request.top_k
        )

        return result

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"DSA answer generation failed: {str(e)}"
        )