
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    PROJECT_ROOT
    / "dsa_rag"
    / "data"
    / "dsa_retrieval_documents.jsonl"
)
OUTPUT_DIR = PROJECT_ROOT / "dsa_rag" / "data"
EMBEDDINGS_FILE = OUTPUT_DIR / "dsa_embeddings.npy"
METADATA_FILE = OUTPUT_DIR / "dsa_metadata.jsonl"

# -----------------------------------------
# 2. LOAD PREPARED DOCUMENTS
# -----------------------------------------
documents = []
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            documents.append(json.loads(line))

print("Total documents loaded:", len(documents))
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
np.save(EMBEDDINGS_FILE, embeddings)

# -----------------------------------------
# 7. SAVE METADATA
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
print("DSA EMBEDDING GENERATION COMPLETED")
print("=" * 50)
print("Total documents:", len(documents))
print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])
print("Embeddings saved at:", EMBEDDINGS_FILE)
print("Metadata saved at:", METADATA_FILE)
print("\nFirst embedding preview:")
print(embeddings[0][:10])
print("\nAll embeddings generated successfully.")