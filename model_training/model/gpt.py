import torch
import torch.nn as nn

# Import embedding component from our existing GPT model file
from model.gpt_model import (
    GPTEmbedding,
    VOCAB_SIZE,
    BLOCK_SIZE,
    EMBED_DIM
)

# Import Transformer Block
from model.transformer_block import TransformerBlock


class GPT(nn.Module):

    def __init__(
        self,
        num_layers=4,
        num_heads=4,
        dropout=0.0
    ):

        super().__init__()

        # Token Embedding + Positional Embedding
        self.embedding = GPTEmbedding()

        # Create multiple Transformer Blocks
        self.transformer_blocks = nn.ModuleList([

            TransformerBlock(
                EMBED_DIM,
                num_heads,
                dropout
            )

            for _ in range(num_layers)

        ])

        # Final Layer Normalization
        self.final_norm = nn.LayerNorm(EMBED_DIM)

        # Output layer converts 128 dimensions into 8000 vocabulary scores
        self.lm_head = nn.Linear(
            EMBED_DIM,
            VOCAB_SIZE
        )

    def forward(self, input_ids):

        # Read batch size and sequence length
        batch_size, seq_length = input_ids.shape

        # Check whether sequence length exceeds the model's block size
        if seq_length > BLOCK_SIZE:
            raise ValueError(
                "Input sequence exceeds BLOCK_SIZE"
            )

        # Step 1: Convert token IDs into embeddings
        x = self.embedding(input_ids)

        # Step 2: Pass embeddings through Transformer Blocks
        for block in self.transformer_blocks:

            x = block(x)

        # Step 3: Apply final Layer Normalization
        x = self.final_norm(x)

        # Step 4: Generate vocabulary logits
        logits = self.lm_head(x)

        return logits


# Testing the complete GPT Model

if __name__ == "__main__":

    # Model configuration
    NUM_LAYERS = 4
    NUM_HEADS = 4

    BATCH_SIZE = 1
    SEQ_LENGTH = 5

    # Create sample token IDs
    input_ids = torch.tensor([
        [2, 278, 292, 111, 249]
    ])

    # Create GPT model
    model = GPT(
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS
    )

    # Forward propagation
    logits = model(input_ids)

    # Display input and output shapes
    print("Input shape :", input_ids.shape)
    print("Logits shape:", logits.shape)

    # Display model configuration
    print("Vocabulary size:", VOCAB_SIZE)
    print("Embedding dimension:", EMBED_DIM)
    print("Number of Transformer blocks:", NUM_LAYERS)
    print("Number of attention heads:", NUM_HEADS)

    # Count trainable parameters
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

    print("GPT model test completed!")