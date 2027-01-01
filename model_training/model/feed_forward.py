import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(
            # First linear layer: 128 to 512
            nn.Linear(embed_dim, 4 * embed_dim),
            # GELU activation function
            nn.GELU(),
            # Second linear layer: 512 to 128
              nn.Linear(4 * embed_dim, embed_dim),
            # Dropout for regularization
            nn.Dropout(dropout)
        )
    def forward(self, x):
        # Pass input through the FFN network
        output = self.network(x)
        return output

# Testing the Feed Forward Network
if __name__ == "__main__":
    EMBED_DIM = 128
    BATCH_SIZE = 1
    SEQ_LENGTH = 5
    # Sample input embeddings
    x = torch.randn(
        BATCH_SIZE,
        SEQ_LENGTH,
        EMBED_DIM
    )
    # Create FFN model
    model = FeedForward(EMBED_DIM)
    # Forward pass
    output = model(x)
    print("Input shape :", x.shape)
    print("Output shape:", output.shape)
    print("Feed Forward Network test completed!")