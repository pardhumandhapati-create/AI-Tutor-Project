"""
Prepare fixed-length next-token prediction examples for a small GPT model.

Run from the model_training folder:
    python prepare_lm_dataset.py

Reads:
    dataset/processed/encoded/train_encoded.jsonl
    dataset/processed/encoded/validation_encoded.jsonl
    dataset/processed/encoded/test_encoded.jsonl

Writes:
    dataset/processed/lm_ready/train_lm.jsonl
    dataset/processed/lm_ready/validation_lm.jsonl
    dataset/processed/lm_ready/test_lm.jsonl
    dataset/processed/lm_ready/lm_dataset_report.txt

Each example contains:
    input_ids: 1024 tokens presented to the model
    targets:   next-token labels, shifted by one position
               -100 means ignore this target when calculating loss

Records are concatenated in their existing split order. Their BOS/EOS markers
remain in the stream. The final partial block is padded with PAD ID 0.
"""

import json
from pathlib import Path
from math import ceil

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "dataset" / "processed" / "encoded"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "lm_ready"

SPLITS = ("train", "validation", "test")
BLOCK_SIZE = 1024
PAD_ID = 0
IGNORE_INDEX = -100


def load_token_stream(path: Path):
    token_stream = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc

            input_ids = record.get("input_ids")
            if not isinstance(input_ids, list) or len(input_ids) < 2:
                raise ValueError(
                    f"Invalid input_ids in {path.name}, line {line_number}"
                )

            if not all(isinstance(token_id, int) for token_id in input_ids):
                raise ValueError(
                    f"Non-integer token ID in {path.name}, line {line_number}"
                )

            token_stream.extend(input_ids)

    return token_stream


def make_blocks(token_stream):
    """
    For each block:
      x = stream[start : start + BLOCK_SIZE]
      y = stream[start + 1 : start + BLOCK_SIZE + 1]

    Thus y is shifted one token to the right of x.
    """
    examples = []
    usable_positions = max(0, len(token_stream) - 1)
    number_of_blocks = ceil(usable_positions / BLOCK_SIZE)

    for block_index in range(number_of_blocks):
        start = block_index * BLOCK_SIZE

        x = token_stream[start : start + BLOCK_SIZE]
        y = token_stream[start + 1 : start + BLOCK_SIZE + 1]

        valid_targets = len(y)

        if len(x) < BLOCK_SIZE:
            x.extend([PAD_ID] * (BLOCK_SIZE - len(x)))

        if len(y) < BLOCK_SIZE:
            y.extend([IGNORE_INDEX] * (BLOCK_SIZE - len(y)))

        if len(x) != BLOCK_SIZE or len(y) != BLOCK_SIZE:
            raise RuntimeError("Block creation produced an incorrect length.")

        examples.append({
            "block_index": block_index,
            "input_ids": x,
            "targets": y,
            "valid_target_count": valid_targets,
        })

    return examples


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = [
        "GPT NEXT-TOKEN DATASET PREPARATION REPORT",
        "=" * 65,
        f"Block size: {BLOCK_SIZE}",
        f"Padding token ID: {PAD_ID}",
        f"Ignored target label: {IGNORE_INDEX}",
        "Target construction: targets are input token stream shifted by one.",
        "Records are concatenated within each split; BOS/EOS markers retained.",
        "",
    ]

    total_records = 0
    total_stream_tokens = 0
    total_blocks = 0
    total_valid_targets = 0

    for split in SPLITS:
        input_path = INPUT_DIR / f"{split}_encoded.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(f"Encoded input file not found: {input_path}")

        token_stream = load_token_stream(input_path)
        examples = make_blocks(token_stream)

        output_path = OUTPUT_DIR / f"{split}_lm.jsonl"
        with output_path.open("w", encoding="utf-8") as output_file:
            for example in examples:
                output_file.write(
                    json.dumps(example, ensure_ascii=False) + "\n"
                )

        valid_targets = sum(item["valid_target_count"] for item in examples)

        with input_path.open("r", encoding="utf-8") as file:
            record_count = sum(1 for line in file if line.strip())

        report.extend([
            f"{split.upper()} SPLIT",
            "-" * 45,
            f"Source records: {record_count}",
            f"Tokens in concatenated stream: {len(token_stream)}",
            f"Next-token blocks created: {len(examples)}",
            f"Valid next-token targets: {valid_targets}",
            f"Block size: {BLOCK_SIZE}",
            f"Output file: {output_path.relative_to(BASE_DIR)}",
            "",
        ])

        total_records += record_count
        total_stream_tokens += len(token_stream)
        total_blocks += len(examples)
        total_valid_targets += valid_targets

    report.extend([
        "OVERALL SUMMARY",
        "-" * 45,
        f"Source records: {total_records}",
        f"Tokens across all split streams: {total_stream_tokens}",
        f"Total blocks: {total_blocks}",
        f"Total valid next-token targets: {total_valid_targets}",
        "",
        "IMPORTANT NOTES",
        "-" * 45,
        "- Training blocks are created only from the training split.",
        "- Validation and test blocks remain separate.",
        "- No validation or test tokens are added to training data.",
        "- The last incomplete block is padded with PAD ID 0.",
        "- Target positions added as padding use -100 and must be ignored",
        "  by the training loss (for PyTorch CrossEntropyLoss, ignore_index=-100).",
        "- Input and target arrays each have exactly BLOCK_SIZE elements.",
        "- This prepares examples; it does not train the GPT model.",
    ])

    report_path = OUTPUT_DIR / "lm_dataset_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))
    print(f"\nPreparation completed. Report saved to: {report_path}")


if __name__ == "__main__":
    main()
