import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


# --------------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "tinystories"
    / "train.jsonl"
)

OUTPUT_DIR = (
    BASE_DIR
    / "tokenizer"
    / "tinystories_bpe_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TOKENIZER CONFIGURATION
# --------------------------------------------------

VOCAB_SIZE = 8000
MIN_FREQUENCY = 2

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]"
]

# --------------------------------------------------
# 3. READ STORIES FROM JSONL
# --------------------------------------------------

def story_iterator():

    with open(TRAIN_FILE, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            story = record["text"].strip()

            if story:
                yield story


# --------------------------------------------------
# 4. CREATE BPE TOKENIZER
# --------------------------------------------------

print("=" * 60)
print("TINY STORIES BPE TOKENIZER TRAINING")
print("=" * 60)

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_FILE}"
    )

tokenizer = Tokenizer(
    models.BPE(unk_token="[UNK]")
)

# Byte-level pre-tokenization
tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

# Byte-level decoding
tokenizer.decoder = ByteLevelDecoder()


# --------------------------------------------------
# 5. DEFINE BPE TRAINER
# --------------------------------------------------

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=MIN_FREQUENCY,
    special_tokens=SPECIAL_TOKENS,
    show_progress=True
)


# --------------------------------------------------
# 6. TRAIN USING TRAINING DATA ONLY
# --------------------------------------------------

print("\nTraining tokenizer...")
print("Training file:", TRAIN_FILE)
print("Target vocabulary size:", VOCAB_SIZE)

tokenizer.train_from_iterator(
    story_iterator(),
    trainer=trainer
)


# --------------------------------------------------
# 7. SAVE TOKENIZER
# --------------------------------------------------

tokenizer_json = OUTPUT_DIR / "tokenizer.json"

tokenizer.save(str(tokenizer_json))

# Save separate BPE vocabulary and merge files
tokenizer.model.save(str(OUTPUT_DIR))

# --------------------------------------------------
# 8. DISPLAY SPECIAL TOKEN IDS
# --------------------------------------------------

print("\nSPECIAL TOKEN IDS")
print("-" * 40)

for token in SPECIAL_TOKENS:

    token_id = tokenizer.token_to_id(token)

    print(f"{token:10} : {token_id}")


# --------------------------------------------------
# 9. TEST TOKENIZATION
# --------------------------------------------------

sample_text = (
    "Once upon a time, a little girl "
    "loved to play in the garden."
)

encoded = tokenizer.encode(sample_text)

decoded = tokenizer.decode(encoded.ids)

print("\nTOKENIZATION TEST")
print("-" * 40)

print("Original text:")
print(sample_text)

print("\nTokens:")
print(encoded.tokens)

print("\nToken IDs:")
print(encoded.ids)

print("\nNumber of tokens:")
print(len(encoded.ids))

print("\nDecoded text:")
print(decoded)

print("\nExact reconstruction:")
print(decoded == sample_text)


# --------------------------------------------------
# 10. GENERATE TRAINING REPORT
# --------------------------------------------------

actual_vocab_size = tokenizer.get_vocab_size()

report = f"""
TINY STORIES BPE TOKENIZER TRAINING REPORT

Training dataset:
{TRAIN_FILE}

Output directory:
{OUTPUT_DIR}

Algorithm:
Byte-Level BPE

Target vocabulary size:
{VOCAB_SIZE}

Actual vocabulary size:
{actual_vocab_size}

Minimum token frequency:
{MIN_FREQUENCY}

Special tokens:
{SPECIAL_TOKENS}

Tokenizer trained using:
Training split only

Validation split used:
No

Test split used:
No

Sample token count:
{len(encoded.ids)}

Exact reconstruction:
{decoded == sample_text}
"""

report_file = OUTPUT_DIR / "tokenizer_training_report.txt"

with open(report_file, "w", encoding="utf-8") as file:
    file.write(report)

print("\n" + "=" * 60)
print("TOKENIZER TRAINING COMPLETED")
print("=" * 60)

print("Tokenizer saved at:", OUTPUT_DIR)
print("Actual vocabulary size:", actual_vocab_size)
print("Report saved at:", report_file)