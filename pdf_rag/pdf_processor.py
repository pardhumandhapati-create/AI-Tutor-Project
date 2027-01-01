
import pymupdf

def extract_text_from_pdf(pdf_bytes):
    """
    Extract text from each page of a PDF.
    Returns a list containing page numbers and page text.
    """

    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()

        if text:
            pages.append({
                "page_number": page_number,
                "text": text
            })

    document.close()

    return pages


def split_into_chunks(pages, chunk_size=200, overlap=40):
    """
    Split page text into chunks using word count.
    Each chunk retains its original page number.
    """

    chunks = []

    for page in pages:
        words = page["text"].split()

        start = 0
        chunk_index = 0

        while start < len(words):
            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "text": chunk_text
            })

            chunk_index += 1
            start += chunk_size - overlap

    return chunks