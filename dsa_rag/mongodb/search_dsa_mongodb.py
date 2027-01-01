from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from mongodb_connection import client
# -----------------------------------------
# 1. PROJECT CONFIGURATION
# -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DB_PATH = (
    PROJECT_ROOT / "dsa_rag" / "chroma_db"
)
COLLECTION_NAME = "dsa_knowledge_base_mongodb"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
# -----------------------------------------
# 2. LOAD EMBEDDING MODEL
# -----------------------------------------
print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)
print("Embedding model loaded successfully.")
# -----------------------------------------
# 3. CONNECT TO CHROMADB
# -----------------------------------------
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_PATH)
)
collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)
print("\nChromaDB collection:", COLLECTION_NAME)
print("Total stored documents:", collection.count())
# -----------------------------------------
# 4. SEARCH FUNCTION
# -----------------------------------------
def search_dsa(question):
    print("\n" + "=" * 60)
    print("STUDENT QUESTION:", question)
    print("=" * 60)
    # Convert question into an embedding
    query_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(TOP_K, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )
    # Display retrieved documents
    for index in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]
        similarity = 1 - distance
        print("\nRetrieved Document:", index + 1)
        print("-" * 40)
        print("Record ID:", results["ids"][0][index])
        print("Category:", metadata["category"])
        print("Topic:", metadata["topic"])
        print("Content Type:", metadata["content_type"])
        print("Difficulty:", metadata["difficulty"])
        print(
            "Similarity Score:",
            round(similarity, 4)
        )
        print("\nDocument Preview:")
        print(
            results["documents"][0][index][:700]
        )
# -----------------------------------------
# 5. INTERACTIVE SEARCH
# -----------------------------------------
if __name__ == "__main__":
    try:
        print("\nMONGODB-BASED DSA SEMANTIC SEARCH")
        print("=" * 60)
        print("Enter a DSA question.")
        print("Type 'exit' to stop.")
        while True:
            question = input("\nYour question: ").strip()
            if question.lower() == "exit":
                break
            if not question:
                print("Please enter a question.")
                continue
            search_dsa(question)
    finally:
        client.close()
