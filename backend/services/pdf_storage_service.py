
import hashlib

from gridfs import GridFS
from pymongo import MongoClient

# MongoDB configuration
MONGODB_URL = "mongodb://localhost:27017"
DATABASE_NAME = "ai_tutor"

# Connect to MongoDB
client = MongoClient(
    MONGODB_URL,
    serverSelectionTimeoutMS=5000
)

db = client[DATABASE_NAME]

# Existing GridFS bucket
fs = GridFS(db, collection="pdf_files")


def upload_pdf_file(file_content, filename):

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are allowed.")

    if not file_content:
        raise ValueError("PDF file is empty.")

    # Generate SHA-256 fingerprint
    file_hash = hashlib.sha256(file_content).hexdigest()

    # Check whether identical content already exists
    existing_pdf = db["pdf_files.files"].find_one({
        "metadata.sha256": file_hash
    })

    if existing_pdf:

        return {
            "duplicate": True,
            "file_id": str(existing_pdf["_id"]),
            "filename": existing_pdf["filename"],
            "sha256": file_hash,
            "message": "This PDF has already been uploaded."
        }

    # Store new PDF with its hash in GridFS metadata
    file_id = fs.put(
        file_content,
        filename=filename,
        contentType="application/pdf",
        metadata={
            "sha256": file_hash
        }
    )

    return {
        "duplicate": False,
        "file_id": str(file_id),
        "filename": filename,
        "sha256": file_hash,
        "message": "PDF uploaded successfully."
    }


def list_uploaded_pdfs():

    pdf_list = []

    for pdf in fs.find():

        metadata = pdf.metadata or {}

        pdf_list.append({
            "file_id": str(pdf._id),
            "filename": pdf.filename,
            "size": pdf.length,
            "upload_date": pdf.upload_date.isoformat(),
            "sha256": metadata.get("sha256")
        })

    return pdf_list