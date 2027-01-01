"""
Analyze encoded DSA sequence lengths to help choose a GPT block size.

Run from the model_training folder:
    python analyze_sequence_lengths.py

Reads:
    dataset/processed/encoded/train_encoded.jsonl
    dataset/processed/encoded/validation_encoded.jsonl
    dataset/processed/encoded/test_encoded.jsonl

Writes:
    dataset/processed/encoded/sequence_length_analysis.txt
"""

import json
from pathlib import Path
from math import ceil

BASE_DIR = Path(__file__).resolve().parent
ENCODED_DIR = BASE_DIR / "dataset" / "processed" / "encoded"
SPLITS = ("train", "validation", "test")
THRESHOLDS = (128, 256, 512, 1024)


def percentile(sorted_values, percentile_value):
    """Nearest-rank percentile; returns an observed sequence length."""
    if not sorted_values:
        return 0
    rank = max(1, ceil((percentile_value / 100) * len(sorted_values)))
    return sorted_values[rank - 1]


def load_lengths(path):
    lengths = []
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

            ids = record.get("input_ids")
            if not isinstance(ids, list) or not ids:
                raise ValueError(
                    f"Missing/empty input_ids in {path.name}, line {line_number}"
                )

            lengths.append(len(ids))

    return lengths


def summarize(name, lengths):
    values = sorted(lengths)
    count = len(values)
    total = sum(values)
    average = total / count if count else 0

    lines = [
        f"{name.upper()} SPLIT",
        "-" * 45,
        f"Records: {count}",
        f"Total tokens: {total}",
        f"Average length: {average:.2f}",
        f"Minimum length: {values[0] if values else 0}",
        f"Maximum length: {values[-1] if values else 0}",
        f"50th percentile (median): {percentile(values, 50)}",
        f"75th percentile: {percentile(values, 75)}",
        f"90th percentile: {percentile(values, 90)}",
        f"95th percentile: {percentile(values, 95)}",
        "",
        "Records that fit within each block size:",
    ]

    for threshold in THRESHOLDS:
        fit = sum(length <= threshold for length in values)
        percentage = (fit / count * 100) if count else 0
        lines.append(
            f"  {threshold:4d}: {fit:3d}/{count} records ({percentage:.1f}%)"
        )

    lines.append("")
    return lines


def main():
    all_lengths = {}
    report = [
        "DSA ENCODED SEQUENCE LENGTH ANALYSIS",
        "=" * 60,
        "Lengths include BOS and EOS tokens.",
        "This report helps choose a model block size.",
        "",
    ]

    for split in SPLITS:
        path = ENCODED_DIR / f"{split}_encoded.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Encoded file not found: {path}")

        lengths = load_lengths(path)
        all_lengths[split] = lengths
        report.extend(summarize(split, lengths))

    combined = (
        all_lengths["train"]
        + all_lengths["validation"]
        + all_lengths["test"]
    )
    report.extend(summarize("all splits combined", combined))

    report.extend([
        "INTERPRETATION",
        "-" * 45,
        "- A block size is the maximum token context processed at once.",
        "- A record longer than the chosen block size needs a deliberate",
        "  chunking or packing strategy; do not silently discard its tail.",
        "- Validation and test data are for evaluation, not model training.",
        "- This report does not choose the block size automatically.",
    ])

    output_path = ENCODED_DIR / "sequence_length_analysis.txt"
    output_path.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nAnalysis saved to: {output_path}")


if __name__ == "__main__":
    main()
