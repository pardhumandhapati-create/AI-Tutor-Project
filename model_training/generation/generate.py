import sys
from pathlib import Path

# -----------------------------------------
# 1. PROJECT PATH CONFIGURATION
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# -----------------------------------------
# 2. IMPORT REQUIRED LIBRARIES
# -----------------------------------------

import torch
from tokenizers import Tokenizer

from model.gpt import GPT, BLOCK_SIZE


# -----------------------------------------
# 3. CONFIGURATION
# -----------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TOKENIZER_FILE = (
    PROJECT_ROOT
    / "tokenizer"
    / "tinystories_bpe_v1"
    / "tokenizer.json"
)

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "checkpoints"
    / "gpt_checkpoint.pth"
)

# MAX_NEW_TOK ENS = 200
# TEMPERATURE = 0.8
# TOP_K = 50 
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = None
TOP_P = 0.9

# -----------------------------------------
# 4. LOAD TOKENIZER
# -----------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")

if BOS_ID is None or EOS_ID is None:
    raise ValueError("BOS or EOS token not found in tokenizer.")

print("Tokenizer loaded successfully.")
print("BOS ID:", BOS_ID)
print("EOS ID:", EOS_ID)


# -----------------------------------------
# 5. LOAD TRAINED GPT MODEL
# -----------------------------------------

model = GPT(
    num_layers=4,
    num_heads=4,
    dropout=0.0
)

model = model.to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("\nTrained GPT model loaded successfully.")
print("Training epoch:", checkpoint["epoch"])
print("Device:", DEVICE)


# -----------------------------------------
# 6. TEXT GENERATION FUNCTION
# -----------------------------------------

def generate_text(
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K,
    top_p=TOP_P
):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Convert starting prompt into token IDs
    encoded = tokenizer.encode(prompt)

    prompt_ids = encoded.ids

    # Add beginning-of-story token
    input_ids = [BOS_ID] + prompt_ids

    # Convert token IDs into a PyTorch tensor
    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    print("\nGenerating story...\n")

    # ---------------------------------
    # Autoregressive generation
    # ---------------------------------

    with torch.no_grad():

        for step in range(max_new_tokens):

            # Keep only the most recent BLOCK_SIZE tokens
            model_input = input_tensor[:, -BLOCK_SIZE:]

            # Get predictions from GPT
            logits = model(model_input)

            # Get logits for the last position
            next_token_logits = logits[:, -1, :]

            # Apply temperature
            next_token_logits = next_token_logits / temperature

            # Apply Top-K filtering
            if top_k is not None:
                k = min(top_k, next_token_logits.size(-1))
                top_values, _ = torch.topk(
                    next_token_logits,
                    k=k
                )
                threshold = top_values[:, -1].unsqueeze(-1)
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < threshold,
                    float("-inf")
                )

            # Apply Top-P (nucleus) filtering
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_token_logits,
                    descending=True
                )

                cumulative_probs = torch.cumsum(
                    torch.softmax(sorted_logits, dim=-1),
                    dim=-1
                )

                # Identify tokens to remove based on cumulative probability
                sorted_indices_to_remove = cumulative_probs > top_p

                # Shift the mask to the right to keep at least one token
                sorted_indices_to_remove[..., 1:] = (
                    sorted_indices_to_remove[..., :-1].clone()
                )
                sorted_indices_to_remove[..., 0] = 0

                # Create a mask for the original logits
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1,
                    index=sorted_indices,
                    src=sorted_indices_to_remove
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

            # Randomly select the next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_token_id = next_token.item()

            # Stop if EOS token is generated
            if next_token_id == EOS_ID:
                print("End of story token generated.")
                break

            # Append new token to input sequence
            input_tensor = torch.cat(
                [input_tensor, next_token],
                dim=1
            )

    # ---------------------------------
    # 7. DECODE GENERATED TOKENS
    # ---------------------------------

    generated_ids = input_tensor[0].tolist()

    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return generated_text


# -----------------------------------------
# 8. RUN TEXT GENERATION
# -----------------------------------------

if __name__ == "__main__":

    prompt = "Once upon a time"

    story = generate_text(
        prompt=prompt,
        max_new_tokens=200,
        temperature=0.8,
        top_k=50,
        top_p=0.95
    )

    print("\n" + "=" * 60)
    print("GENERATED STORY")
    print("=" * 60)

    print(story)

    print("\n" + "=" * 60)
