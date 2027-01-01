
import json
import re
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "DSA_student_submissions_consolidated_DRAFT.jsonl"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_FILE = OUTPUT_DIR / "structurally_valid_records.jsonl"
REVIEW_FILE = OUTPUT_DIR / "records_needing_review.jsonl"
REPORT_FILE = OUTPUT_DIR / "validation_report.txt"

# --------------------------------------------------
# 2. Define required fields
# --------------------------------------------------

REQUIRED_FIELDS = [
    "category",
    "topic",
    "difficulty",
    "content_type",
    "title",
    "content"
]

# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------

def normalize_text(value):
    """Normalize text for duplicate comparison."""

    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)

    return value


def create_fingerprint(record):
    """Create a fingerprint using title and content."""

    text = (
        normalize_text(record.get("title", ""))
        + "|"
        + normalize_text(record.get("content", ""))
    )

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------
# 4. Read JSONL file
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

records = []
invalid_json = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        try:
            record = json.loads(line)

            if not isinstance(record, dict):
                invalid_json.append(
                    f"Line {line_number}: Record is not a JSON object"
                )
                continue

            record["_source_line"] = line_number
            records.append(record)

        except json.JSONDecodeError as error:

            invalid_json.append(
                f"Line {line_number}: {error}"
            )


# --------------------------------------------------
# 5. Check required fields
# --------------------------------------------------

review_reasons = defaultdict(list)
fingerprints = defaultdict(list)

for index, record in enumerate(records):

    for field in REQUIRED_FIELDS:

        value = record.get(field)

        if value is None or not str(value).strip():

            review_reasons[index].append(
                f"Missing required field: {field}"
            )

    # Preserve any earlier extraction flags
    existing_flags = record.get("review_flags", "")

    if existing_flags and str(existing_flags).strip():
        review_reasons[index].append(
            f"Previous extraction flag: {existing_flags}"
        )

    # Check possible duplicate
    fingerprint = create_fingerprint(record)

    if fingerprint != create_fingerprint({}):
        fingerprints[fingerprint].append(index)


# --------------------------------------------------
# 6. Flag duplicate records
# --------------------------------------------------

for fingerprint, indexes in fingerprints.items():

    if len(indexes) > 1:

        for index in indexes:

            review_reasons[index].append(
                "Possible exact duplicate: "
                + ", ".join(
                    str(i + 1) for i in indexes
                )
            )


# --------------------------------------------------
# 7. Separate records
# --------------------------------------------------

valid_records = []
records_for_review = []

for index, record in enumerate(records):

    reasons = review_reasons.get(index, [])

    # Remove temporary field
    record.pop("_source_line", None)

    if reasons:

        record["review_flags"] = " | ".join(reasons)
        records_for_review.append(record)

    else:

        record["review_flags"] = ""
        valid_records.append(record)


# --------------------------------------------------
# 8. Save structurally valid records
# --------------------------------------------------

with open(CLEAN_FILE, "w", encoding="utf-8") as file:

    for record in valid_records:

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 9. Save records requiring review
# --------------------------------------------------

with open(REVIEW_FILE, "w", encoding="utf-8") as file:

    for record in records_for_review:

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 10. Generate validation report
# --------------------------------------------------

category_counts = Counter(
    record.get("category", "Unknown")
    for record in records
)

content_type_counts = Counter(
    record.get("content_type", "Unknown")
    for record in records
)

report = []

report.append("DSA DATASET STRUCTURAL VALIDATION REPORT")
report.append("=" * 50)

report.append(f"Total records read: {len(records)}")
report.append(f"Structurally valid candidates: {len(valid_records)}")
report.append(f"Records requiring review: {len(records_for_review)}")
report.append(f"Invalid JSON lines: {len(invalid_json)}")

report.append("\nCATEGORY-WISE DISTRIBUTION")
report.append("-" * 30)

for category, count in category_counts.items():
    report.append(f"{category}: {count}")

report.append("\nCONTENT-TYPE DISTRIBUTION")
report.append("-" * 30)

for content_type, count in content_type_counts.items():
    report.append(f"{content_type}: {count}")

report.append("\nINVALID JSON DETAILS")
report.append("-" * 30)

report.extend(invalid_json if invalid_json else ["None"])

report.append("\nOUTPUT FILES")
report.append("-" * 30)
report.append(str(CLEAN_FILE))
report.append(str(REVIEW_FILE))

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("\n".join(report))


# --------------------------------------------------
# 11. Display results
# --------------------------------------------------

print("\nDATASET VALIDATION COMPLETED")
print("=" * 40)

print(f"Total records: {len(records)}")
print(f"Valid candidates: {len(valid_records)}")
print(f"Need review: {len(records_for_review)}")
print(f"Invalid JSON lines: {len(invalid_json)}")

print("\nFiles generated:")

print(CLEAN_FILE)
print(REVIEW_FILE)
print(REPORT_FILE)
