import torch
import torch.nn as nn
# Import our previously created attention and FFN components
from model.multi_head_attention import CausalMultiHeadSelfAttention
from model.feed_forward import FeedForward

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        # First Layer Normalization
        self.ln1 = nn.LayerNorm(embed_dim)
        # Causal Multi-Head Self-Attention
        self.attention = CausalMultiHeadSelfAttention(
            embed_dim,
            num_heads,
            dropout
        )
        # Second Layer Normalization
        self.ln2 = nn.LayerNorm(embed_dim)
        # Feed Forward Network
        self.feed_forward = FeedForward(
            embed_dim,
            dropout
        )
    def forward(self, x):
        # First residual connection:
        # Normalize input, apply attention and add original input
        x = x + self.attention(self.ln1(x))
        # Second residual connection:
        # Normalize the result, apply FFN and add previous representation
        x = x + self.feed_forward(self.ln2(x))
        return x

# Testing the Transformer Block
if __name__ == "__main__":

    EMBED_DIM = 128
    NUM_HEADS = 4

    BATCH_SIZE = 1
    SEQ_LENGTH = 5

    # Create sample input embeddings
    x = torch.randn(
        BATCH_SIZE,
        SEQ_LENGTH,
        EMBED_DIM
    )

    # Create Transformer Block
    model = TransformerBlock(
        EMBED_DIM,
        NUM_HEADS
    )

    # Forward propagation
    output = model(x)

    # Display input and output shapes
    print("Input shape :", x.shape)
    print("Output shape:", output.shape)

    print("Transformer Block test completed!")