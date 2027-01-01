"""
Encode the prepared DSA text corpus using the custom-trained BPE tokenizer.

Run from the model_training folder:
    python encode_dsa_dataset.py

Inputs:
    tokenizer/dsa_bpe_v1/tokenizer.json
    dataset/processed/text_corpus/train.jsonl
    dataset/processed/text_corpus/validation.jsonl
    dataset/processed/text_corpus/test.jsonl

Outputs:
    dataset/processed/encoded/train_encoded.jsonl
    dataset/processed/encoded/validation_encoded.jsonl
    dataset/processed/encoded/test_encoded.jsonl
    dataset/processed/encoded/encoding_report.txt

BOS and EOS are added explicitly. No padding or truncation is performed.
"""

import json
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer


BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "dsa_bpe_v1" / "tokenizer.json"
INPUT_DIR = BASE_DIR / "dataset" / "processed" / "text_corpus"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "encoded"

SPLITS = ("train", "validation", "test")


def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
    return records


def main():
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

    for split in SPLITS:
        input_path = INPUT_DIR / f"{split}.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if bos_id is None or eos_id is None:
        raise ValueError(
            "The tokenizer must contain [BOS] and [EOS] special tokens."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_lines = [
        "DSA DATASET ENCODING REPORT",
        "=" * 60,
        f"Tokenizer: {TOKENIZER_PATH.relative_to(BASE_DIR)}",
        f"BOS token ID: {bos_id}",
        f"EOS token ID: {eos_id}",
        "Token count includes BOS and EOS.",
        "Padding: No",
        "Truncation: No",
        "",
    ]

    overall_records = 0
    overall_tokens = 0

    for split in SPLITS:
        input_path = INPUT_DIR / f"{split}.jsonl"
        output_path = OUTPUT_DIR / f"{split}_encoded.jsonl"

        records = read_jsonl(input_path)
        lengths = []
        token_total = 0

        with output_path.open("w", encoding="utf-8") as output_file:
            for index, record in enumerate(records, start=1):
                text = record.get("text")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Missing or empty 'text' in {input_path.name}, "
                        f"record {index}."
                    )

                encoding = tokenizer.encode(text)
                input_ids = [bos_id] + encoding.ids + [eos_id]

                encoded_record = {
                    "record_index": index,
                    "text": text,
                    "input_ids": input_ids,
                    "token_count": len(input_ids),
                }

                output_file.write(
                    json.dumps(encoded_record, ensure_ascii=False) + "\n"
                )

                lengths.append(len(input_ids))
                token_total += len(input_ids)

        count = len(records)
        average_length = mean(lengths) if lengths else 0
        max_length = max(lengths) if lengths else 0
        min_length = min(lengths) if lengths else 0

        report_lines.extend([
            f"{split.upper()} SPLIT",
            "-" * 40,
            f"Records encoded: {count}",
            f"Total tokens (including BOS/EOS): {token_total}",
            f"Average tokens per record: {average_length:.2f}",
            f"Minimum tokens per record: {min_length}",
            f"Maximum tokens per record: {max_length}",
            f"Output file: {output_path.relative_to(BASE_DIR)}",
            "",
        ])

        overall_records += count
        overall_tokens += token_total

    report_lines.extend([
        "OVERALL SUMMARY",
        "-" * 40,
        f"Total records encoded: {overall_records}",
        f"Total tokens (including BOS/EOS): {overall_tokens}",
        "",
        "NOTE:",
        "- Original text-corpus files were not modified.",
        "- No records were padded or truncated.",
        "- Review maximum sequence length before choosing the model block size.",
        "- Encoding converts text to token IDs; it does not train the GPT model.",
    ])

    report_path = OUTPUT_DIR / "encoding_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))
    print(f"\nEncoding completed successfully. Report saved to: {report_path}")


if __name__ == "__main__":
    main()
