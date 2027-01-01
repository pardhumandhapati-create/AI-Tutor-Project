import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "dataset" / "processed" / "splits"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "text_corpus"

# Fields are added only when they contain useful non-empty values.
TEXT_FIELDS = [
    ("category", "Category"),
    ("topic", "Topic"),
    ("subtopic", "Subtopic"),
    ("difficulty", "Difficulty"),
    ("content_type", "Content type"),
    ("title", "Title"),
    ("content", "Explanation / Content"),
    ("python_code", "Python code"),
    ("expected_output", "Expected output"),
    ("time_complexity", "Time complexity"),
    ("space_complexity", "Space complexity"),
]


def value_to_text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value).strip()


def make_training_text(record):
    sections = []

    for field_name, label in TEXT_FIELDS:
        value = value_to_text(record.get(field_name))
        if value and value.lower() not in {"n/a", "na", "none", "null"}:
            sections.append(f"{label}: {value}")

    return "\n\n".join(sections).strip()


def main():
    expected_files = ["train.jsonl", "validation.jsonl", "test.jsonl"]

    for filename in expected_files:
        input_path = SPLIT_DIR / filename
        if not input_path.exists():
            print(f"ERROR: Missing split file: {input_path}")
            print("Run split_dataset.py first.")
            return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for filename in expected_files:
        input_path = SPLIT_DIR / filename
        output_path = OUTPUT_DIR / filename

        total = 0
        written = 0
        empty = 0

        with input_path.open("r", encoding="utf-8") as source, \
             output_path.open("w", encoding="utf-8") as destination:

            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in {filename}, line {line_number}: {error}"
                    ) from error

                total += 1
                text = make_training_text(record)

                if not text:
                    empty += 1
                    continue

                destination.write(
                    json.dumps({"text": text}, ensure_ascii=False) + "\n"
                )
                written += 1

        summary.append(
            f"{filename}: source records={total}, text records={written}, "
            f"empty records skipped={empty}"
        )

    report = [
        "AI Tutor DSA - Text Corpus Preparation Report",
        "==============================================",
        "",
        *summary,
        "",
        f"Output folder: {OUTPUT_DIR}",
        "",
        "Each output JSONL record contains one field named 'text'.",
        "The original split files have not been modified.",
    ]

    (OUTPUT_DIR / "text_corpus_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nTEXT CORPUS PREPARATION COMPLETED")
    print("--------------------------------")
    for line in summary:
        print(line)
    print(f"\nOutput folder:\n{OUTPUT_DIR}")
    print("\nPlease share the contents of text_corpus_report.txt.")


if __name__ == "__main__":
    main()
