
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_DIR = (
    PROJECT_ROOT
    / "dsa_rag"
    / "chroma_db"
)


# -----------------------------------------
# 2. LOAD EMBEDDING MODEL
# -----------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully.")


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
print("Total records:", collection.count())


# -----------------------------------------
# 4. SEMANTIC SEARCH FUNCTION
# -----------------------------------------

def search_dsa(query, top_k=5):

    # Convert student question into embedding
    query_embedding = model.encode(
        query,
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

    print("\n" + "=" * 60)
    print("STUDENT QUESTION:", query)
    print("=" * 60)

    # Display retrieved records
    for index in range(len(results["ids"][0])):

        record_id = results["ids"][0][index]

        metadata = results["metadatas"][0][index]

        document = results["documents"][0][index]

        distance = results["distances"][0][index]

        similarity = 1 - distance

        print(f"\nRESULT {index + 1}")
        print("-" * 50)

        print("Record ID:", record_id)
        print("Category:", metadata["category"])
        print("Topic:", metadata["topic"])
        print("Content Type:", metadata["content_type"])
        print("Difficulty:", metadata["difficulty"])

        print("Similarity:", round(similarity, 4))

        print("\nRetrieved Content:")
        print(document[:700])

    return results


# -----------------------------------------
# 5. INTERACTIVE QUESTION INPUT
# -----------------------------------------

if __name__ == "__main__":

    print("\nDSA SEMANTIC SEARCH")

    while True:

        question = input(
            "\nEnter your DSA question (type exit to stop): "
        ).strip()

        if question.lower() == "exit":
            print("Search ended.")
            break

        if not question:
            print("Please enter a question.")
            continue

        search_dsa(
            query=question,
            top_k=5
        )