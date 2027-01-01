
from pymongo import MongoClient
from gridfs import GridFS
import pymupdf

from pdf_rag.pdf_processor import (
    extract_text_from_pdf,
    split_into_chunks
)

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")
db = client["ai_tutor"]

# Access uploaded PDFs in GridFS
fs = GridFS(db, collection="pdf_files")

# Get the most recently uploaded PDF
pdf = fs.find_one(sort=[("uploadDate", -1)])

if pdf is None:
    print("No PDF found in MongoDB GridFS.")

else:
    print("PDF:", pdf.filename)

    # Read PDF content
    pdf_bytes = pdf.read()
    print("PDF size:", len(pdf_bytes), "bytes")

    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    print("Actual PDF pages:", len(document))

    for i, page in enumerate(document, start=1):
            text = page.get_text("text")
            print(f"Page {i}: {len(text)} characters extracted")

    document.close()

    # Extract text
    pages = extract_text_from_pdf(pdf_bytes)

    print("\nTotal pages extracted:", len(pages))

    # Split text into chunks
    chunks = split_into_chunks(pages)

    print("Total chunks created:", len(chunks))

    # Display first chunk
    if chunks:
        print("\nFirst chunk:")
        print("Page:", chunks[0]["page_number"])
        print("Chunk:", chunks[0]["chunk_index"])
        print("Text:", chunks[0]["text"][:500])

client.close()