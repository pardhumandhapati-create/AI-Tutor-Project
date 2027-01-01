
from fastapi import ( APIRouter,UploadFile, File,Form,HTTPException)
from backend.services.viva_service import (
    generate_viva_question,
    evaluate_viva
)
from backend.schemas import VivaQuestionOutput, VivaEvaluationOutput


# Create router
router = APIRouter(
    prefix="/api/viva",
    tags=["Audio Viva Evaluation"]
)

# Maximum audio size: 20 MB
MAX_AUDIO_SIZE = 20 * 1024 * 1024

# Supported audio formats
ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/ogg",
    "audio/webm"
}

# ENDPOINT 1: GENERATE VIVA QUESTION
@router.post(
    "/question",
    response_model=VivaQuestionOutput
)
def create_viva_question(
    subject: str = Form(...),
    topic: str = Form(...),
    student_level: str = Form(...)
):
    try:
        result = generate_viva_question(
            subject=subject,
            topic=topic,
            student_level=student_level
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Question generation failed: {str(e)}"
        )

# ENDPOINT 2: EVALUATE STUDENT AUDIO
@router.post(
    "/evaluate",
    response_model=VivaEvaluationOutput
)
async def evaluate_student_viva(
    audio: UploadFile = File(...),
    question: str = Form(...),
    student_level: str = Form(...),
    expected_learning_points: str = Form(...)
):

    # Step 1: Validate audio format
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format"
        )
    # Step 2: Read uploaded audio
    audio_bytes = await audio.read(
        MAX_AUDIO_SIZE + 1
    )
    # Step 3: Validate audio size
    if len(audio_bytes) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Audio file must not exceed 20 MB"
        )
    # Step 4: Check empty audio
    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio file is empty"
        )
    # Step 5: Send audio for evaluation
    try:
        result = evaluate_viva(
            audio_bytes=audio_bytes,
            mime_type=audio.content_type,
            question=question,
            student_level=student_level,
            expected_learning_points=expected_learning_points
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Viva evaluation failed: {str(e)}"
        )
    finally:
        await audio.close()