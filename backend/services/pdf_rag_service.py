import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
    
from pdf_rag.pdf_processor import (
    extract_text_from_pdf,
    split_into_chunks
)

from pdf_rag.vector_store import (
    store_chunks,
    search_chunks
)

from backend.services.gemini_service import generate_pdf_answer


def process_pdf(pdf_bytes, file_id, filename):
    """
    Process an uploaded PDF and store its chunks in ChromaDB.
    """

    pages = extract_text_from_pdf(pdf_bytes)

    chunks = split_into_chunks(pages)

    if not chunks:
        raise ValueError(
            "No extractable text found in this PDF."
        )

    total_chunks = store_chunks(
        chunks,
        file_id,
        filename
    )

    return {
        "filename": filename,
        "total_pages": len(pages),
        "total_chunks": total_chunks
    }


def answer_pdf_question(question, top_k=3):
    """
    Retrieve relevant chunks and generate an answer using Gemini.
    """

    retrieved_chunks = search_chunks(question, top_k)

    if not retrieved_chunks:
        return {
            "answer": "No relevant PDF content found.",
            "sources": []
        }

    context = ""

    for chunk in retrieved_chunks:
        metadata = chunk["metadata"]

        context += (
            f"\nSource: {metadata['filename']}, "
            f"Page: {metadata['page_number']}\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
    Answer the question using only the provided PDF context.

    If the answer is not available in the context,
    clearly say that the PDF does not contain the answer.

    PDF CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    answer = generate_pdf_answer(question, context)
    sources = []

    for chunk in retrieved_chunks:
        metadata = chunk["metadata"]

        sources.append({
            "filename": metadata["filename"],
            "page_number": metadata["page_number"],
            "distance": chunk["distance"]
        })

    return {
        "answer": answer,
        "sources": sources
    }