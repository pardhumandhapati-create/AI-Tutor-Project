
from pymongo import MongoClient
from gridfs import GridFS

from pdf_rag.pdf_processor import (
    extract_text_from_pdf,
    split_into_chunks
)

from pdf_rag.vector_store import store_chunks


# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")

db = client["ai_tutor"]

fs = GridFS(db, collection="pdf_files")


# Find the existing DSA PDF
pdf_cursor = fs.find({
    "filename": "DSA_Sample_Study_Notes.pdf"
}).sort("uploadDate", -1)

pdf = next(pdf_cursor, None)


if pdf is None:

    print("DSA PDF not found in MongoDB.")

else:

    print("Found PDF:", pdf.filename)

    # Read PDF
    pdf_bytes = pdf.read()

    # Extract text
    pages = extract_text_from_pdf(pdf_bytes)

    # Create chunks
    chunks = split_into_chunks(pages)

    # Store embeddings in ChromaDB
    total = store_chunks(
        chunks,
        str(pdf._id),
        pdf.filename
    )

    print("\nPDF indexing completed!")
    print("Filename:", pdf.filename)
    print("Pages:", len(pages))
    print("Chunks indexed:", total)


client.close()