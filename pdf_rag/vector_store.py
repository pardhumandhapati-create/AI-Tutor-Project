
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Paths and configuration
PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"

COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Load embedding model
model = SentenceTransformer(EMBEDDING_MODEL)


# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(chunks, file_id, filename):
    """
    Generate embeddings and store PDF chunks in ChromaDB.
    """

    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(texts).tolist()

    ids = [
        f"{file_id}_{chunk['page_number']}_{chunk['chunk_index']}"
        for chunk in chunks
    ]

    metadatas = [
        {
            "file_id": file_id,
            "filename": filename,
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def search_chunks(question, top_k=3):
    """
    Retrieve the most relevant PDF chunks for a question.
    """

    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count())
    )

    retrieved_chunks = []

    if results["documents"] and results["documents"][0]:

        for i in range(len(results["documents"][0])):

            retrieved_chunks.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

    return retrieved_chunks