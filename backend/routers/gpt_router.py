from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.services.gpt_service import generate_response

router = APIRouter(
    prefix="/gpt",
    tags=["GPT Text Generation"]
)

# Request structure
class GPTRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        
        max_length=2000,
        description="Student's input prompt"
    )

# Response structure
class GPTResponse(BaseModel):
    prompt: str
    response: str

# Generate text using trained GPT
@router.post("/generate", response_model=GPTResponse)
def generate_text(request: GPTRequest):
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty."
        )
    try:
        answer = generate_response(prompt)
        return GPTResponse(
            prompt=prompt,
            response=answer
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"GPT generation failed: {str(e)}"
        )