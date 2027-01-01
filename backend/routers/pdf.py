
from fastapi import APIRouter, UploadFile, File, HTTPException
from pymongo import MongoClient
from gridfs import GridFS

from backend.services.pdf_rag_service import (
    process_pdf,
    answer_pdf_question
)

from backend.services.pdf_storage_service import (
    upload_pdf_file,
    list_uploaded_pdfs
)


router = APIRouter(prefix="/pdf", tags=["PDF Tutor"])


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed.")

    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(400, "Empty PDF file.")

    if len(pdf_bytes) > 10 * 1024 * 1024:
        raise HTTPException(400, "PDF size must be below 10 MB.")

    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid PDF file.")

    try:
        upload_result = upload_pdf_file(
            pdf_bytes,
            file.filename
        )

        if upload_result["duplicate"]:
            raise HTTPException(
                409,
                "This PDF has already been uploaded."
            )

        result = process_pdf(
            pdf_bytes,
            upload_result["file_id"],
            file.filename
        )

        return {
            "message": "PDF uploaded and processed successfully.",
            "file_id": upload_result["file_id"],
            **result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(500, str(error))


@router.get("/documents")
def get_pdf_documents():

    return {
        "documents": list_uploaded_pdfs()
    }


@router.post("/ask")
def ask_pdf_question(question: str):

    if not question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    try:
        return answer_pdf_question(question)

    except Exception as error:
        raise HTTPException(500, str(error))