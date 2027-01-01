
import json
from pathlib import Path

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "dataset" / "raw" / "tinystories"

OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "tinystories"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = ["train", "validation", "test"]


# --------------------------------------------------
# 2. Prepare one dataset split
# --------------------------------------------------

def prepare_file(split_name):

    input_file = RAW_DIR / f"{split_name}.jsonl"
    output_file = OUTPUT_DIR / f"{split_name}.jsonl"

    total_records = 0
    valid_records = 0
    skipped_records = 0

    print(f"\nPreparing {split_name} dataset...")

    with open(input_file, "r", encoding="utf-8") as source, \
         open(output_file, "w", encoding="utf-8") as destination:

        for line in source:

            total_records += 1

            record = json.loads(line)

            story = record["text"].strip()

            if not story:
                skipped_records += 1
                continue

            cleaned_record = {
                "text": story
            }

            destination.write(
                json.dumps(cleaned_record, ensure_ascii=False) + "\n"
            )

            valid_records += 1

    print(f"Input records   : {total_records}")
    print(f"Prepared records: {valid_records}")
    print(f"Skipped records : {skipped_records}")
    print(f"Output file     : {output_file}")


# --------------------------------------------------
# 3. Prepare all three splits
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TINY STORIES DATA PREPARATION")
    print("=" * 55)

    for split in FILES:
        prepare_file(split)

    print("\n" + "=" * 55)
    print("PREPARATION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()