import json
import random
from collections import Counter
from pathlib import Path

# Run this script from the model_training folder.
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "AI_Tutor_DSA_Corpus_v1_CLEAN.jsonl"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "splits"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


def read_jsonl(file_path):
    records = []
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error
    return records


def write_jsonl(file_path, records):
    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def distribution(records, field_name):
    counts = Counter(
        str(record.get(field_name, "MISSING") or "MISSING")
        for record in records
    )
    return counts


def main():
    if not INPUT_FILE.exists():
        print("\nERROR: The clean corpus file was not found.")
        print(f"Expected location:\n{INPUT_FILE}")
        print("\nCheck the filename and folder, then run the script again.")
        return

    records = read_jsonl(INPUT_FILE)

    if len(records) < 3:
        print("ERROR: At least 3 records are required for splitting.")
        return

    # Reproducible shuffle: the same input and seed produce the same split.
    random.Random(RANDOM_SEED).shuffle(records)

    total = len(records)
    train_count = int(total * TRAIN_RATIO)
    validation_count = int(total * VALIDATION_RATIO)
    # Assign any rounding remainder to the test set.
    test_count = total - train_count - validation_count

    train_records = records[:train_count]
    validation_records = records[
        train_count:train_count + validation_count
    ]
    test_records = records[train_count + validation_count:]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(OUTPUT_DIR / "train.jsonl", train_records)
    write_jsonl(OUTPUT_DIR / "validation.jsonl", validation_records)
    write_jsonl(OUTPUT_DIR / "test.jsonl", test_records)

    report_lines = [
        "AI Tutor DSA Corpus - Dataset Split Report",
        "==========================================",
        f"Input file: {INPUT_FILE.name}",
        f"Random seed: {RANDOM_SEED}",
        "Split ratios: 80% training / 10% validation / 10% test",
        "",
        f"Total records: {total}",
        f"Training records: {len(train_records)}",
        f"Validation records: {len(validation_records)}",
        f"Test records: {len(test_records)}",
        "",
        "Category distribution:",
    ]

    for category, count in sorted(distribution(records, "category").items()):
        report_lines.append(f"  {category}: {count}")

    report_lines.extend(["", "Content-type distribution:"])
    for content_type, count in sorted(
        distribution(records, "content_type").items()
    ):
        report_lines.append(f"  {content_type}: {count}")

    report_lines.extend([
        "",
        "Important note:",
        "This is an initial reproducible record-level random split.",
        "Related or near-duplicate records may appear in different splits.",
        "Review topic-level leakage before treating test results as a final",
        "measure of generalization.",
    ])

    report_path = OUTPUT_DIR / "split_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nDATASET SPLIT COMPLETED")
    print("-----------------------")
    print(f"Total records     : {total}")
    print(f"Training records  : {len(train_records)}")
    print(f"Validation records: {len(validation_records)}")
    print(f"Test records      : {len(test_records)}")
    print(f"\nFiles saved in:\n{OUTPUT_DIR}")
    print("\nCreated files:")
    print("  train.jsonl")
    print("  validation.jsonl")
    print("  test.jsonl")
    print("  split_report.txt")
    print("\nPlease check split_report.txt and share the record counts.")


if __name__ == "__main__":
    main()
