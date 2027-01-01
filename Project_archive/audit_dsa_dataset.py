
import json
from pathlib import Path
from collections import Counter

# Dataset location
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "AI_Tutor_DSA_Corpus_v1_CLEAN.jsonl"
)

records = []

# Read JSONL file
with open(DATASET_FILE, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        try:
            record = json.loads(line)
            records.append(record)

        except json.JSONDecodeError as error:
            print(f"Invalid JSON at line {line_number}: {error}")


print("\n========== DSA DATASET AUDIT ==========")

print("Total records:", len(records))

# Category distribution
category_counts = Counter(
    record.get("category", "Unknown")
    for record in records
)

print("\nCATEGORY DISTRIBUTION")

for category, count in category_counts.items():
    print(category, ":", count)


# Content type distribution
content_type_counts = Counter(
    record.get("content_type", "Unknown")
    for record in records
)

print("\nCONTENT TYPE DISTRIBUTION")

for content_type, count in content_type_counts.items():
    print(content_type, ":", count)


# Difficulty distribution
difficulty_counts = Counter(
    record.get("difficulty", "Unknown")
    for record in records
)

print("\nDIFFICULTY DISTRIBUTION")

for difficulty, count in difficulty_counts.items():
    print(difficulty, ":", count)


# Missing important fields
required_fields = [
    "record_id",
    "category",
    "topic",
    "content_type",
    "title",
    "content"
]

print("\nMISSING FIELD ANALYSIS")

for field in required_fields:

    missing = sum(
        1 for record in records
        if not record.get(field)
    )

    print(field, ":", missing)


print("\n========== AUDIT COMPLETED ==========")
