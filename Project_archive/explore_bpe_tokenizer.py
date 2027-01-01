from pathlib import Path
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_DIR = BASE_DIR / "tokenizer" / "dsa_bpe_v1"

TOKENIZER_JSON = TOKENIZER_DIR / "tokenizer.json"
VOCAB_FILE = TOKENIZER_DIR / "vocab.json"
MERGES_FILE = TOKENIZER_DIR / "merges.txt"
OUTPUT_REPORT = TOKENIZER_DIR / "tokenizer_exploration_report.txt"


def show_file_preview(path, limit=30):
    print(f"\n{path.name} — first {limit} lines")
    print("-" * 55)

    if not path.exists():
        print("File not found.")
        return []

    with path.open("r", encoding="utf-8") as file:
        lines = []
        for _ in range(limit):
            line = file.readline()
            if not line:
                break
            lines.append(line.rstrip("\n"))

    for index, line in enumerate(lines, start=1):
        print(f"{index:02d}. {line}")

    return lines


def main():
    if not TOKENIZER_JSON.exists():
        print("ERROR: tokenizer.json was not found:")
        print(TOKENIZER_JSON)
        print("Please confirm BPE training completed successfully.")
        return

    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    vocab = tokenizer.get_vocab()
    vocab_by_id = sorted(vocab.items(), key=lambda item: item[1])

    report_lines = [
        "AI Tutor DSA - BPE Tokenizer Exploration",
        "========================================",
        f"Tokenizer folder: {TOKENIZER_DIR}",
        f"Vocabulary size: {tokenizer.get_vocab_size()}",
        "",
        "FIRST 30 VOCABULARY ENTRIES (ordered by token ID)",
    ]

    print("\nVOCABULARY")
    print("==========")
    for token, token_id in vocab_by_id[:30]:
        line = f"ID {token_id:4d} : {token!r}"
        print(line)
        report_lines.append(line)

    if VOCAB_FILE.exists():
        vocab_preview = show_file_preview(VOCAB_FILE, 30)
        report_lines.extend(["", "VOCAB.JSON PREVIEW", *vocab_preview])
    else:
        print("\nNote: vocab.json was not found; vocabulary was read from tokenizer.json.")

    if MERGES_FILE.exists():
        merge_preview = show_file_preview(MERGES_FILE, 30)
        report_lines.extend(["", "MERGES.TXT PREVIEW", *merge_preview])
    else:
        print("\nNote: merges.txt was not found; merge details may be stored in tokenizer.json.")

    examples = [
        "array",
        "linked list",
        "binary search",
        "A stack follows the LIFO principle.",
        "Time complexity of binary search is O(log n).",
    ]

    report_lines.extend(["", "TOKENIZATION EXAMPLES"])
    print("\nTOKENIZATION EXAMPLES")
    print("=====================")

    for sample in examples:
        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(encoded.ids)

        print(f"\nInput      : {sample}")
        print(f"Tokens     : {encoded.tokens}")
        print(f"Token IDs  : {encoded.ids}")
        print(f"Token count: {len(encoded.ids)}")
        print(f"Decoded    : {decoded}")

        report_lines.extend([
            "",
            f"Input: {sample}",
            f"Tokens: {encoded.tokens}",
            f"Token IDs: {encoded.ids}",
            f"Token count: {len(encoded.ids)}",
            f"Decoded: {decoded}",
        ])

    OUTPUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nEXPLORATION COMPLETED")
    print("---------------------")
    print(f"Report saved to:\n{OUTPUT_REPORT}")
    print("\nShare the report or terminal output so we can interpret the learned merges.")


if __name__ == "__main__":
    main()
