import json
from pathlib import Path
from tokenizers import Tokenizer
# 1. DEFINE PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_FILE = (
    BASE_DIR / "tokenizer" / "tinystories_bpe_v1" / "tokenizer.json"
)
INPUT_DIR = (
    BASE_DIR / "dataset" / "processed" / "tinystories"
)
OUTPUT_DIR = (
    BASE_DIR / "dataset" / "processed" / "tinystories_encoded"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# 2. LOAD TOKENIZER
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
# 3. ENCODE ONE DATASET SPLIT
def encode_file(split_name):
    input_file = INPUT_DIR / f"{split_name}.jsonl"
    output_file = OUTPUT_DIR / f"{split_name}.jsonl"
    total_stories = 0
    total_tokens = 0
    min_tokens = float("inf")
    max_tokens = 0
    print(f"\nEncoding {split_name} dataset...")
    with open(input_file, "r", encoding="utf-8") as source, \
         open(output_file, "w", encoding="utf-8") as destination:
        for line in source:
            record = json.loads(line)
            story = record["text"].strip()
            if not story:
                continue
            # Convert story text into token IDs
            encoded = tokenizer.encode(story)
            # Add beginning and ending markers
            token_ids = (
                [BOS_ID] + encoded.ids + [EOS_ID]
            )
            # Save numerical representation
            output_record = {
                "input_ids": token_ids,
                "token_count": len(token_ids)
            }
            destination.write(
                json.dumps(output_record) + "\n"
            )
            total_stories += 1
            total_tokens += len(token_ids)
            min_tokens = min(min_tokens, len(token_ids))
            max_tokens = max(max_tokens, len(token_ids))
    average_tokens = (
        total_tokens / total_stories
        if total_stories else 0
    )
    print("Stories encoded :", total_stories)
    print("Total tokens    :", total_tokens)
    print("Average tokens  :", round(average_tokens, 2))
    print("Minimum tokens  :", min_tokens)
    print("Maximum tokens  :", max_tokens)
    print("Output file     :", output_file)
# 4. ENCODE ALL THREE SPLITS
def main():
    print("=" * 60)
    print("TINY STORIES TOKENIZATION")
    print("=" * 60)
    print("BOS token ID:", BOS_ID)
    print("EOS token ID:", EOS_ID)
    for split in ["train", "validation", "test"]:
        encode_file(split)
    print("\n" + "=" * 60)
    print("TOKENIZATION COMPLETED")
    print("=" * 60)
if __name__ == "__main__":
    main()