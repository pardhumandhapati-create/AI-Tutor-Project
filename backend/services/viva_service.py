from pathlib import Path
from google.genai import types
from backend.services.gemini_service import get_client
from backend.config import settings
from backend.schemas import ( VivaQuestionOutput,VivaEvaluationOutput)

 
# PROMPT FILE LOCATIONS
BASE_DIR = Path(__file__).resolve().parent.parent

QUESTION_PROMPT_FILE = (
    BASE_DIR / "prompts" / "viva_question_prompt.txt"
)

EVALUATION_PROMPT_FILE = (
    BASE_DIR / "prompts" / "viva_prompt.txt"
)

# LOAD QUESTION GENERATION PROMPT

def load_viva_question_prompt():
    with open(
        QUESTION_PROMPT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()

# LOAD AUDIO EVALUATION PROMPT
def load_viva_prompt():
    with open(
        EVALUATION_PROMPT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()

# GENERATE A VIVA QUESTION
def generate_viva_question(
    subject: str,
    topic: str,
    student_level: str
):
    client = get_client()

    # Step 1: Load question generation prompt
    prompt = load_viva_question_prompt()

    # Step 2: Replace placeholders
    final_prompt = prompt.format(
        subject=subject,
        topic=topic,
        student_level=student_level
    )

    # Step 3: Send prompt to Gemini
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            response_mime_type="application/json",
            response_schema=VivaQuestionOutput
        )
    )

    # Step 4: Validate and return response
    if response.parsed is not None:
        return response.parsed

    return VivaQuestionOutput.model_validate_json(
        response.text
    )

# EVALUATE STUDENT AUDIO ANSWER
def evaluate_viva(
    audio_bytes: bytes,
    mime_type: str,
    question: str,
    student_level: str,
    expected_learning_points: str
):
    client = get_client()

    # Step 1: Load evaluation prompt
    prompt = load_viva_prompt()

    # Step 2: Replace placeholders
    final_prompt = prompt.format(
        question=question,
        student_level=student_level,
        expected_learning_points=expected_learning_points
    )

    # Step 3: Convert audio into Gemini-compatible format
    audio_part = types.Part.from_bytes(
        data=audio_bytes,
        mime_type=mime_type
    )

    # Step 4: Send prompt and audio to Gemini
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=[
            final_prompt,
            audio_part
        ],
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=VivaEvaluationOutput
        )
    )

    # Step 5: Validate and return response
    if response.parsed is not None:
        return response.parsed

    return VivaEvaluationOutput.model_validate_json(
        response.text
    )