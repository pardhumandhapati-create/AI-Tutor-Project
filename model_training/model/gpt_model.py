import torch
import torch.nn as nn

# MODEL CONFIGURATION
VOCAB_SIZE = 8000
BLOCK_SIZE = 512
EMBED_DIM = 128

# GPT EMBEDDING LAYER
class GPTEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embedding table
        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM
        )
        # Positional embedding table
        self.position_embedding = nn.Embedding(
            BLOCK_SIZE,
            EMBED_DIM
        )
    def forward(self, input_ids):
        # Shape: (batch_size, sequence_length)
        _, seq_length = input_ids.shape
        # Convert token IDs into vectors
        token_vectors = self.token_embedding(input_ids)
        # Generate position indices
        positions = torch.arange(
            seq_length,
            device=input_ids.device
        )
        # Convert positions into vectors
        position_vectors = self.position_embedding(positions)
        # Add token and positional embeddings
        embeddings = token_vectors + position_vectors
        return embeddings

# TEST EMBEDDING LAYER

if __name__ == "__main__":
    print("=" * 55)
    print("GPT EMBEDDING LAYER TEST")
    print("=" * 55)
    # Create embedding layer
    model = GPTEmbedding()
    # Sample input token IDs
    input_ids = torch.tensor([
        [2, 278, 292, 111, 249]
    ])
    print("\nInput token IDs:")
    print(input_ids)
    print("\nInput shape:")
    print(input_ids.shape)
    # Generate embeddings
    output = model(input_ids)
    print("\nToken embedding + positional embedding:")
    print(output)
    print("\nOutput shape:")
    print(output.shape)
    print("\nExpected shape:")
    print("(1, 5, 128)")
    print("\nTotal trainable parameters:")
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    print(parameters)
    print("\nEmbedding test completed!")