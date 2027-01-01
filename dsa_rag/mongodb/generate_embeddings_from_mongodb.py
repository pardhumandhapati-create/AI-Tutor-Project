import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from mongodb_connection import (
    db,
    client
)
# -----------------------------------------
# 1. PROJECT PATHS AND COLLECTION
# -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "dsa_rag" / "data"
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)
EMBEDDINGS_FILE = (
    OUTPUT_DIR / "dsa_embeddings_mongodb.npy"
)
METADATA_FILE = (
    OUTPUT_DIR / "dsa_metadata_mongodb.jsonl"
)
# MongoDB prepared documents collection
retrieval_collection = db["dsa_retrieval_documents"]
# -----------------------------------------
# 2. LOAD PREPARED DOCUMENTS FROM MONGODB
# -----------------------------------------
print("\nLOADING PREPARED DOCUMENTS FROM MONGODB")
print("=" * 50)
documents = list(
    retrieval_collection.find(
        {},
        {"_id": 0}
    ).sort("record_id", 1)
)
print("Total documents loaded:", len(documents))
if not documents:
    raise ValueError(
        "No prepared documents found in MongoDB."
    )
# Verify searchable text availability
for document in documents:
    if not document.get("searchable_text"):
        raise ValueError(
            f"Missing searchable_text in "
            f"{document.get('record_id')}"
        )
# -----------------------------------------
# 3. LOAD PRETRAINED EMBEDDING MODEL
# -----------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)
print("Embedding model loaded successfully.")
# -----------------------------------------
# 4. EXTRACT TEXT FROM DOCUMENTS
# -----------------------------------------
texts = [
    document["searchable_text"]
    for document in documents
]
# -----------------------------------------
# 5. GENERATE EMBEDDINGS
# -----------------------------------------
print("\nGenerating embeddings...")
embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)
# -----------------------------------------
# 6. SAVE EMBEDDINGS
# -----------------------------------------
np.save(
    EMBEDDINGS_FILE,
    embeddings
)
# -----------------------------------------
# 7. SAVE METADATA BACKUP
# -----------------------------------------
with open(
    METADATA_FILE,
    "w",
    encoding="utf-8"
) as file:
    for document in documents:
        file.write(
            json.dumps(
                document,
                ensure_ascii=False
            ) + "\n"
        )
# -----------------------------------------
# 8. DISPLAY RESULTS
# -----------------------------------------
print("\n" + "=" * 50)
print("MONGODB-BASED DSA EMBEDDING GENERATION")
print("=" * 50)
print("Source: MongoDB")
print("Collection: dsa_retrieval_documents")
print("Total documents:", len(documents))
print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])
print("\nEmbeddings saved at:")
print(EMBEDDINGS_FILE)
print("\nMetadata saved at:")
print(METADATA_FILE)
print("\nFirst embedding preview:")
print(embeddings[0][:10])
print("\nAll embeddings generated successfully.")
client.close()
