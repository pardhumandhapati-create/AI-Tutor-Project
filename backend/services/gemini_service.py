
from pathlib import Path
from google import genai
from google.genai import types
from backend.config import settings
from backend.schemas import LessonOutput

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not settings.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Please set it in backend/.env."
            )
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


# Locate the lesson prompt file
PROMPT_FILE = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "lesson_prompt.txt"
)


# Read the prompt
def load_lesson_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as file:
        return file.read()


# Generate a lesson using Gemini
def generate_lesson(topic: str, student_level: str):
    client = get_client()

    # Load prompt
    prompt = load_lesson_prompt()

    # Replace placeholders
    final_prompt = prompt.format(
        topic=topic,
        student_level=student_level
    )

    # Call Gemini API
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=LessonOutput
        )
    )

    # Validate and return the structured response
    if response.parsed is not None:
        return response.parsed

    return LessonOutput.model_validate_json(response.text)


# Locate the DSA RAG prompt file
DSA_RAG_PROMPT_FILE = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "dsa_rag_prompt.txt"
)


# Load the DSA RAG prompt
def load_dsa_rag_prompt():
    with open(DSA_RAG_PROMPT_FILE, "r", encoding="utf-8") as file:
        return file.read()


# Generate an answer using retrieved DSA knowledge
def generate_dsa_answer(question: str, retrieved_context: str):
    client = get_client()

    # Load the DSA RAG prompt
    prompt = load_dsa_rag_prompt()

    # Insert student question and retrieved knowledge
    final_prompt = prompt.format(
        question=question,
        context=retrieved_context
    )

    # Call Gemini API
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3
        )
    )

    # Return generated answer
    if response.text:
        return response.text.strip()

    return "Sorry, I could not generate an answer. Please try again."


# Generate an answer using retrieved PDF knowledge
def generate_pdf_answer(question: str, retrieved_context: str):
    client = get_client()

    prompt = f"""
Answer the question using only the PDF context below.

If the answer is not available in the context, clearly say that the PDF
does not contain the answer.

PDF CONTEXT:
{retrieved_context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3
        )
    )

    if response.text:
        return response.text.strip()

    return "Sorry, I could not generate an answer. Please try again."