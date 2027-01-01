from fastapi import ( APIRouter,UploadFile,File,Form,HTTPException)
from backend.services.video_quiz_service import generate_video_quiz
from backend.schemas import VideoQuizOutput

router = APIRouter(
    prefix="/api/video-quiz",
    tags=["Video Quiz Generator"]
)

MAX_VIDEO_SIZE = 100 * 1024 * 1024

ALLOWED_VIDEO_TYPES = {
    "video/mp4",
    "video/mpeg",
    "video/quicktime",
    "video/x-msvideo",
    "video/webm",
}


@router.post(
    "/generate",
    response_model=VideoQuizOutput
)
async def generate_quiz_from_video(
    video: UploadFile = File(...),
    subject: str = Form(...),
    topic: str = Form(...),
    student_level: str = Form(...)
):
    if video.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format"
        )

    video_bytes = await video.read(MAX_VIDEO_SIZE + 1)

    if len(video_bytes) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Video size must not exceed 100 MB"
        )

    if not video_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video is empty"
        )

    try:
        result = generate_video_quiz(
            video_bytes=video_bytes,
            mime_type=video.content_type,
            subject=subject,
            topic=topic,
            student_level=student_level
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Video quiz generation failed: {str(e)}"
        )
    finally:
        await video.close()