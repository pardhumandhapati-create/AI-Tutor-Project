
import json
from pathlib import Path

import numpy as np
import chromadb


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dsa_rag" / "data"

EMBEDDINGS_FILE = DATA_DIR / "dsa_embeddings.npy"

METADATA_FILE = DATA_DIR / "dsa_metadata.jsonl"

DATABASE_DIR = PROJECT_ROOT / "dsa_rag" / "chroma_db"


# -----------------------------------------
# 2. LOAD EMBEDDINGS
# -----------------------------------------

embeddings = np.load(EMBEDDINGS_FILE)

print("Embeddings loaded:", embeddings.shape)


# -----------------------------------------
# 3. LOAD DOCUMENT METADATA
# -----------------------------------------

documents = []

with open(METADATA_FILE, "r", encoding="utf-8") as file:

    for line in file:

        if line.strip():
            documents.append(json.loads(line))


print("Metadata records loaded:", len(documents))


# -----------------------------------------
# 4. INITIALIZE CHROMADB
# -----------------------------------------

client = chromadb.PersistentClient(
    path=str(DATABASE_DIR)
)

# Create or retrieve collection
collection = client.get_or_create_collection(
    name="dsa_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)


# -----------------------------------------
# 5. PREPARE DATABASE DATA
# -----------------------------------------

ids = [
    document["record_id"]
    for document in documents
]

texts = [
    document["searchable_text"]
    for document in documents
]

metadatas = []

for document in documents:

    metadata = {
        "category": str(document["category"]),
        "topic": str(document["topic"]),
        "subtopic": str(document["subtopic"]),
        "difficulty": str(document["difficulty"]),
        "content_type": str(document["content_type"]),
        "title": str(document["title"])
    }

    metadatas.append(metadata)


# -----------------------------------------
# 6. INSERT RECORDS INTO CHROMADB
# -----------------------------------------

# Upsert allows safe re-running without
# creating duplicate record IDs.

collection.upsert(
    ids=ids,
    embeddings=embeddings.tolist(),
    documents=texts,
    metadatas=metadatas
)


# -----------------------------------------
# 7. VERIFY DATABASE
# -----------------------------------------

print("\n" + "=" * 50)

print("DSA VECTOR DATABASE CREATED")

print("=" * 50)

print("Collection name:", collection.name)

print("Total stored records:", collection.count())

print("Database location:", DATABASE_DIR)


# -----------------------------------------
# 8. DISPLAY ONE SAMPLE RECORD
# -----------------------------------------

sample = collection.get(
    ids=["DSA0001"],
    include=["documents", "metadatas"]
)

print("\nSample record:")

print("ID:", sample["ids"][0])

print("Metadata:", sample["metadatas"][0])

print("Document preview:")
print(sample["documents"][0][:300])

print("\nVector database creation completed.")