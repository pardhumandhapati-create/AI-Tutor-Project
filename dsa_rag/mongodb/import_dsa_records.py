import json
from pathlib import Path
from mongodb_connection import dsa_collection, client
# Locate the original DSA dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_FILE = (
    PROJECT_ROOT
    / "project_archive"
    / "dataset"
    / "processed"
    / "AI_Tutor_DSA_Corpus_v1_CLEAN.jsonl"
)
def import_dsa_records():
    print("=" * 50)
    print("IMPORTING DSA RECORDS INTO MONGODB")
    print("=" * 50)
    records = []
    # Read JSONL dataset
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records.append(record)
    print("Records read from JSONL:", len(records))
    # Insert records into MongoDB
    if records:
        result = dsa_collection.insert_many(records)
        print("Records inserted:", len(result.inserted_ids))
    print(
        "Total records in MongoDB:",
        dsa_collection.count_documents({})
    )
    print("\nFirst record stored in MongoDB:")
    first_record = dsa_collection.find_one(
        {"record_id": "DSA0001"},
        {"_id": 0}
    )
    print(json.dumps(
        first_record,
        indent=4,
        ensure_ascii=False
    ))
if __name__ == "__main__":
    try:
        import_dsa_records()
    except Exception as error:
        print("Import failed:", error)
    finally:
        client.close()
