import json
from pathlib import Path
import numpy as np
import chromadb
from mongodb_connection import db, client
# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dsa_rag" / "data"
EMBEDDINGS_FILE = (
    DATA_DIR / "dsa_embeddings_mongodb.npy"
)
METADATA_FILE = (
    DATA_DIR / "dsa_metadata_mongodb.jsonl"
)
CHROMA_DB_PATH = (
    PROJECT_ROOT / "dsa_rag" / "chroma_db"
)
# -----------------------------------------
# 2. LOAD EMBEDDINGS
# -----------------------------------------
print("\nLOADING MONGODB-BASED EMBEDDINGS")
print("=" * 50)
embeddings = np.load(EMBEDDINGS_FILE)
print("Embedding shape:", embeddings.shape)
# -----------------------------------------
# 3. LOAD METADATA
# -----------------------------------------
documents = []
with open(
    METADATA_FILE,
    "r",
    encoding="utf-8"
) as file:
    for line in file:
        if line.strip():
            documents.append(json.loads(line))
print("Metadata documents:", len(documents))
# -----------------------------------------
# 4. EXTRACT CHROMADB DATA
# -----------------------------------------
record_ids = [
    document["record_id"]
    for document in documents
]
searchable_texts = [
    document["searchable_text"]
    for document in documents
]
metadatas = []
for document in documents:
    metadatas.append({
        "category": document["category"],
        "topic": document["topic"],
        "subtopic": document["subtopic"],
        "difficulty": document["difficulty"],
        "content_type": document["content_type"],
        "title": document["title"]
    })
# -----------------------------------------
# 5. CONNECT TO CHROMADB
# -----------------------------------------
print("\nConnecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_PATH)
)
collection = chroma_client.get_or_create_collection(
    name="dsa_knowledge_base_mongodb",
    metadata={"hnsw:space": "cosine"}
)
# -----------------------------------------
# 6. STORE EMBEDDINGS
# -----------------------------------------
print("\nStoring embeddings in ChromaDB...")
collection.upsert(
    ids=record_ids,
    embeddings=embeddings.tolist(),
    documents=searchable_texts,
    metadatas=metadatas
)
# -----------------------------------------
# 7. VERIFY RESULTS
# -----------------------------------------
print("\n" + "=" * 50)
print("MONGODB-BASED CHROMADB BUILD COMPLETED")
print("=" * 50)
print("Collection:", collection.name)
print(
    "Total stored vectors:",
    collection.count()
)
print("\nFirst stored record:")
result = collection.get(
    ids=["DSA0001"],
    include=["documents", "metadatas"]
)
print("Record ID:", result["ids"][0])
print("Topic:", result["metadatas"][0]["topic"])
print("Category:", result["metadatas"][0]["category"])
print("\nVector database built successfully.")
client.close()
