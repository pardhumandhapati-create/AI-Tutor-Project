
from pathlib import Path
import tempfile
import time

from google.genai import types

from backend.services.gemini_service import get_client
from backend.config import settings
from backend.schemas import VideoQuizOutput


# -------------------------------------------------
# PROMPT FILE LOCATION
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_QUIZ_PROMPT_FILE = (
    BASE_DIR / "prompts" / "video_quiz_prompt.txt"
)


# -------------------------------------------------
# LOAD VIDEO QUIZ PROMPT
# -------------------------------------------------

def load_video_quiz_prompt():

    with open(
        VIDEO_QUIZ_PROMPT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


# -------------------------------------------------
# GENERATE QUIZ FROM VIDEO
# -------------------------------------------------

def generate_video_quiz(
    video_bytes: bytes,
    mime_type: str,
    subject: str,
    topic: str,
    student_level: str
):

    uploaded_file = None
    client = get_client()

    try:

        # Step 1: Load the prompt
        prompt = load_video_quiz_prompt()

        # Step 2: Replace prompt placeholders
        final_prompt = prompt.format(
            subject=subject,
            topic=topic,
            student_level=student_level
        )

        # Step 3: Save uploaded video temporarily
        suffix = ".mp4"

        if mime_type == "video/quicktime":
            suffix = ".mov"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_file.write(video_bytes)
            temp_video_path = temp_file.name

        try:

            # Step 4: Upload video to Gemini Files API
            uploaded_file = client.files.upload(
                file=temp_video_path,
                config=types.UploadFileConfig(
                    mime_type=mime_type,
                    display_name="AI Tutor Quiz Video"
                )
            )

        finally:

            # Delete local temporary file
            Path(temp_video_path).unlink(missing_ok=True)

        # Step 5: Wait for Gemini video processing
        while uploaded_file.state.name == "PROCESSING":

            time.sleep(2)

            uploaded_file = client.files.get(
                name=uploaded_file.name
            )

        # Step 6: Check processing status
        if uploaded_file.state.name == "FAILED":

            raise RuntimeError(
                "Gemini could not process the uploaded video."
            )

        # Step 7: Generate quiz using Gemini
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[
                final_prompt,
                uploaded_file
            ],
            config=types.GenerateContentConfig(
                temperature=0.4,
                response_mime_type="application/json",
                response_schema=VideoQuizOutput
            )
        )

        # Step 8: Validate and return structured response
        if response.parsed is not None:
            return response.parsed

        return VideoQuizOutput.model_validate_json(
            response.text
        )

    finally:

        # Step 9: Delete uploaded Gemini file
        if uploaded_file is not None:

            try:
                client.files.delete(
                    name=uploaded_file.name
                )

            except Exception:
                pass