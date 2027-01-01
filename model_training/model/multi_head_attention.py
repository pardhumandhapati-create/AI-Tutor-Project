import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMultiHeadSelfAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)

        self.output = nn.Linear(embed_dim, embed_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        # Step 1: Generate Q, K and V
        qkv = self.qkv(x)

        # Step 2: Divide into Q, K, V and multiple heads
        qkv = qkv.reshape(
            batch_size,
            seq_length,
            3,
            self.num_heads,
            self.head_dim
        )

        # Step 3: Rearrange dimensions
        qkv = qkv.permute(2, 0, 3, 1, 4)

        # Step 4: Extract Query, Key and Value
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # Step 5: Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Step 6: Scale the attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 7: Create causal mask
        causal_mask = torch.tril(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            )
        )

        # Step 8: Block future token positions
        scores = scores.masked_fill(
            ~causal_mask,
            float("-inf")
        )

        # Step 9: Apply softmax
        attention_weights = F.softmax(scores, dim=-1)

        attention_weights = self.attention_dropout(attention_weights)

        # Step 10: Multiply attention weights with V
        context = torch.matmul(attention_weights, V)

        # Step 11: Combine all attention heads
        context = context.transpose(1, 2).contiguous()

        context = context.reshape(
            batch_size,
            seq_length,
            self.embed_dim
        )

        # Step 12: Final output projection
        output = self.output(context)

        output = self.output_dropout(output)

        return output


# Testing the Multi-Head Self-Attention

if __name__ == "__main__":

    EMBED_DIM = 128
    NUM_HEADS = 4

    BATCH_SIZE = 1
    SEQ_LENGTH = 5

    # Sample input embeddings
    x = torch.randn(
        BATCH_SIZE,
        SEQ_LENGTH,
        EMBED_DIM
    )

    # Create attention model
    model = CausalMultiHeadSelfAttention(
        EMBED_DIM,
        NUM_HEADS
    )

    # Forward pass
    output = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", output.shape)

    print("Head dimension:", model.head_dim)

    print("Causal multi-head attention test completed!")