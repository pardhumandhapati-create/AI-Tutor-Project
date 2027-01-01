import json
from pathlib import Path
from pymongo import ReplaceOne
from mongodb_connection import db, dsa_collection, client
# -----------------------------------------
# 1. PROJECT PATHS AND COLLECTIONS
# -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = (
    PROJECT_ROOT
    / "dsa_rag"
    / "data"
    / "dsa_retrieval_documents_mongodb.jsonl"
)
# MongoDB collection for prepared documents
retrieval_collection = db["dsa_retrieval_documents"]
# -----------------------------------------
# 2. HELPER FUNCTION
# -----------------------------------------
def is_applicable(value):
    if not value:
        return False
    value = str(value).strip()
    if value.lower() in [
        "not applicable",
        "not applicable for a definition",
        "not applicable (algorithm/pseudocode)"
    ]:
        return False
    return True
# -----------------------------------------
# 3. READ RECORDS FROM MONGODB
# -----------------------------------------
def prepare_documents():
    print("\nREADING DSA RECORDS FROM MONGODB")
    print("=" * 45)
    documents = []
    records = dsa_collection.find(
        {},
        {"_id": 0}
    ).sort("record_id", 1)
    for record in records:
        # Build searchable content
        parts = [
            f"Category: {record.get('category', '')}",
            f"Topic: {record.get('topic', '')}",
            f"Subtopic: {record.get('subtopic', '')}",
            f"Difficulty: {record.get('difficulty', '')}",
            f"Content Type: {record.get('content_type', '')}",
            f"Title: {record.get('title', '')}",
            f"Explanation: {record.get('content', '')}"
        ]
        # Include Python code if available
        if is_applicable(record.get("python_code")):
            parts.append(
                "Python Code:\n" + record["python_code"]
            )
        # Include expected output if available
        if is_applicable(record.get("expected_output")):
            parts.append(
                "Expected Output:\n" + record["expected_output"]
            )
        # Include complexity information
        if is_applicable(record.get("time_complexity")):
            parts.append(
                "Time Complexity: " + record["time_complexity"]
            )
        if is_applicable(record.get("space_complexity")):
            parts.append(
                "Space Complexity: " + record["space_complexity"]
            )
        searchable_text = "\n".join(parts)
        # Keep original information as metadata
        document = {
            "record_id": record["record_id"],
            "category": record["category"],
            "topic": record["topic"],
            "subtopic": record.get("subtopic", ""),
            "difficulty": record.get("difficulty", ""),
            "content_type": record["content_type"],
            "title": record["title"],
            "searchable_text": searchable_text
        }
        documents.append(document)
    return documents
# -----------------------------------------
# 4. SAVE PREPARED DOCUMENTS TO MONGODB
# -----------------------------------------
def save_documents_to_mongodb(documents):
    operations = []
    for document in documents:
        operations.append(
            ReplaceOne(
                {"record_id": document["record_id"]},
                document,
                upsert=True
            )
        )
    if operations:
        result = retrieval_collection.bulk_write(
            operations,
            ordered=False
        )
        # Remove any old records not present in the source
        record_ids = [
            document["record_id"]
            for document in documents
        ]
        retrieval_collection.delete_many(
            {"record_id": {"$nin": record_ids}}
        )
        print("\nMONGODB SAVE RESULTS")
        print("Matched:", result.matched_count)
        print("Modified:", result.modified_count)
        print("Inserted:", result.upserted_count)
    print(
        "Total prepared documents in MongoDB:",
        retrieval_collection.count_documents({})
    )
# -----------------------------------------
# 5. SAVE JSONL BACKUP
# -----------------------------------------
def save_jsonl_backup(documents):
    with open(
        OUTPUT_FILE,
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
    print("\nJSONL backup saved:")
    print(OUTPUT_FILE)
# -----------------------------------------
# 6. DISPLAY RESULTS
# -----------------------------------------
def display_results(documents):
    print("\nDSA RETRIEVAL DOCUMENT PREPARATION")
    print("=" * 45)
    print("Original records:", len(documents))
    print("Prepared documents:", len(documents))
    print("\nFirst document preview:")
    if documents:
        print(
            json.dumps(
                documents[0],
                indent=4,
                ensure_ascii=False
            )
        )
# -----------------------------------------
# 7. MAIN EXECUTION
# -----------------------------------------
if __name__ == "__main__":
    try:
        documents = prepare_documents()
        save_documents_to_mongodb(documents)
        save_jsonl_backup(documents)
        display_results(documents)
        print("\nPreparation completed successfully.")
    except Exception as error:
        print("\nPreparation failed:", error)
    finally:
        client.close()
