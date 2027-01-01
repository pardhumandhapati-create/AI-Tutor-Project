
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from backend.services.gemini_service import generate_dsa_answer


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_DIR = (
    PROJECT_ROOT
    / "dsa_rag"
    / "chroma_db"
)


# -----------------------------------------
# 2. LOAD EMBEDDING MODEL
# -----------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading DSA embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("DSA embedding model loaded successfully.")


# -----------------------------------------
# 3. CONNECT TO CHROMADB
# -----------------------------------------

client = chromadb.PersistentClient(
    path=str(DATABASE_DIR)
)

collection = client.get_collection(
    name="dsa_knowledge_base"
)

print("Connected to DSA knowledge base.")
print("Total DSA records:", collection.count())


# -----------------------------------------
# 4. RETRIEVE RELEVANT DSA DOCUMENTS
# -----------------------------------------

def retrieve_dsa_documents(question: str, top_k: int = 5):

    # Convert question into embedding
    query_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    # Extract retrieved records
    for index in range(len(results["ids"][0])):

        record_id = results["ids"][0][index]
        metadata = results["metadatas"][0][index]
        document = results["documents"][0][index]
        distance = results["distances"][0][index]

        similarity = 1 - distance

        retrieved_documents.append({
            "record_id": record_id,
            "category": metadata["category"],
            "topic": metadata["topic"],
            "content_type": metadata["content_type"],
            "difficulty": metadata["difficulty"],
            "similarity": round(similarity, 4),
            "document": document
        })

    return retrieved_documents


# -----------------------------------------
# 5. GENERATE DSA ANSWER USING GEMINI
# -----------------------------------------

def answer_dsa_question(question: str, top_k: int = 5):

    # Retrieve relevant DSA records
    retrieved_documents = retrieve_dsa_documents(
        question=question,
        top_k=top_k
    )

    if not retrieved_documents:
        return {
            "question": question,
            "answer": "No relevant DSA information was found in the knowledge base.",
            "sources": []
        }

    # Prepare retrieved records as context
    context_parts = []

    for item in retrieved_documents:

        context = f"""
Record ID: {item["record_id"]}
Category: {item["category"]}
Topic: {item["topic"]}
Content Type: {item["content_type"]}
Difficulty: {item["difficulty"]}
Similarity: {item["similarity"]}

Content:
{item["document"]}
"""

        context_parts.append(context)

    retrieved_context = "\n\n".join(context_parts)

    # Generate answer using Gemini
    answer = generate_dsa_answer(
        question=question,
        retrieved_context=retrieved_context
    )

    # Return answer and source information
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "record_id": item["record_id"],
                "category": item["category"],
                "topic": item["topic"],
                "content_type": item["content_type"],
                "similarity": item["similarity"]
            }
            for item in retrieved_documents
        ]
    }