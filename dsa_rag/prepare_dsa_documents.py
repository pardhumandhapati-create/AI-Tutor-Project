
import json
from pathlib import Path
# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = (
    PROJECT_ROOT
    / "Project_archive"
    / "dataset"
    / "processed"
    / "AI_Tutor_DSA_Corpus_v1_CLEAN.jsonl"
)
OUTPUT_FILE = (
    PROJECT_ROOT
    / "dsa_rag"
    / "data"
    / "dsa_retrieval_documents.jsonl"
)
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
# 3. READ AND PREPARE RECORDS
# -----------------------------------------

documents = []
with open(SOURCE_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue
        record = json.loads(line)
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
# -----------------------------------------
# 4. SAVE RETRIEVAL DOCUMENTS
# -----------------------------------------
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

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
# -----------------------------------------
# 5. DISPLAY RESULTS
# -----------------------------------------
print("\nDSA RETRIEVAL DOCUMENT PREPARATION")
print("=" * 45)
print("Original records:", len(documents))
print("Prepared documents:", len(documents))
print("\nOutput file:")
print(OUTPUT_FILE)
print("\nFirst document preview:")
print(
    json.dumps(
        documents[0],
        indent=4,
        ensure_ascii=False
    )
)

print("\nPreparation completed successfully.")