import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_TRAINING_DIR = PROJECT_ROOT / "model_training"
sys.path.insert(0, str(MODEL_TRAINING_DIR))
from model.gpt import GPT, BLOCK_SIZE

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TOKENIZER_FILE = (
    MODEL_TRAINING_DIR
    / "tokenizer"
    / "tinystories_bpe_v1"
    / "tokenizer.json"
)

CHECKPOINT_FILE = (
    MODEL_TRAINING_DIR
    / "checkpoints"
    / "gpt_checkpoint.pth"
)

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.9

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
if BOS_ID is None or EOS_ID is None:
    raise ValueError("BOS or EOS token not found.")

model = None


def _load_model():
    global model
    if model is None:
        if not CHECKPOINT_FILE.is_file():
            raise FileNotFoundError(
                f"GPT checkpoint not found at {CHECKPOINT_FILE}. "
                "Train the GPT model before requesting generation."
            )

        model = GPT(
            num_layers=4,
            num_heads=4,
            dropout=0.0
        ).to(DEVICE)

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=DEVICE,
            weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        print("AI Tutor GPT model loaded successfully.")
        print("Device:", DEVICE)

    return model

def generate_response(prompt: str):
    current_model = _load_model()

    encoded = tokenizer.encode(prompt)
    input_ids = [BOS_ID] + encoded.ids
    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated_ids = input_ids.copy()
    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            model_input = input_tensor[:, -BLOCK_SIZE:]
            logits = current_model(model_input)
            next_token_logits = logits[:, -1, :]
            next_token_logits = next_token_logits / TEMPERATURE
            # Top-K filtering
            k = min(TOP_K, next_token_logits.size(-1))
            top_values, _ = torch.topk(
                next_token_logits,
                k=k
            )
            threshold = top_values[:, -1].unsqueeze(-1)
            next_token_logits = next_token_logits.masked_fill(
                next_token_logits < threshold,
                float("-inf")
            )
            # Top-P filtering
            sorted_logits, sorted_indices = torch.sort(
                next_token_logits,
                descending=True
            )
            sorted_probs = torch.softmax(
                sorted_logits,
                dim=-1
            )
            cumulative_probs = torch.cumsum(
                sorted_probs,
                dim=-1
            )
            sorted_indices_to_remove = cumulative_probs > TOP_P
            sorted_indices_to_remove[..., 1:] = (
                sorted_indices_to_remove[..., :-1].clone()
            )
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(
                next_token_logits,
                dtype=torch.bool
            )
            indices_to_remove.scatter_(
                1,
                sorted_indices,
                sorted_indices_to_remove
            )
            next_token_logits = next_token_logits.masked_fill(
                indices_to_remove,
                float("-inf")
            )
            # Convert logits into probabilities
            probabilities = torch.softmax(
                next_token_logits,
                dim=-1
            )
            # Select next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )
            next_token_id = next_token.item()
            if next_token_id == EOS_ID:
                break
            generated_ids.append(next_token_id)
            input_tensor = torch.cat(
                [input_tensor, next_token],
                dim=1
            )
    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )
    return response.strip()