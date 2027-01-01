from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from backend.services.image_service import generate_image_explanation
from backend.schemas import ImageExplanationOutput

# Create router
router = APIRouter(
    prefix="/api/images",
    tags=["Image Explanation"]
)

# Maximum image size: 5 MB
MAX_IMAGE_SIZE = 5 * 1024 * 1024

# Supported image formats
ALLOWED_IMAGE_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
]


@router.post(
    "/explain",
    response_model=ImageExplanationOutput
)
async def explain_image(
    image: UploadFile = File(...),
    student_level: str = Form(...),
    question: str = Form("Explain this image")
):

    # Step 1: Validate image format
    if image.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are allowed"
        )

    # Step 2: Read uploaded image
    image_bytes = await image.read(MAX_IMAGE_SIZE + 1)

    # Step 3: Validate image size
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB"
        )

    # Step 4: Check empty upload
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    # Step 5: Call image service
    try:
        result = generate_image_explanation(
            image_bytes=image_bytes,
            mime_type=image.content_type,
            student_level=student_level,
            question=question
        )

        return result

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Image explanation failed: {str(e)}"
        )