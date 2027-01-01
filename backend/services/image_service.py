from pathlib import Path

from google.genai import types

from backend.services.gemini_service import get_client
from backend.config import settings
from backend.schemas import ImageExplanationOutput


# Locate the image prompt file
PROMPT_FILE = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "image_prompt.txt"
)

# Read the image explanation prompt
def load_image_prompt():

    with open(PROMPT_FILE, "r", encoding="utf-8") as file:
        return file.read()


# Generate an explanation from an uploaded image
def generate_image_explanation(
    image_bytes: bytes,
    mime_type: str,
    student_level: str,
    question: str
):

    gemini_client = get_client()

    # Load the prompt
    prompt = load_image_prompt()

    # Replace placeholders
    final_prompt = prompt.format(
        student_level=student_level,
        question=question
    )

    # Convert uploaded image into Gemini-compatible format
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type
    )

    # Send prompt and image to Gemini
    response = gemini_client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=[final_prompt, image_part],
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=ImageExplanationOutput
        )
    )

    # Validate and return structured response
    if response.parsed is not None:
        return response.parsed

    return ImageExplanationOutput.model_validate_json(
        response.text
    )