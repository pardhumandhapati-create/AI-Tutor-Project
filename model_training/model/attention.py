import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# --------------------------------------------------
# 1. SELF-ATTENTION
# --------------------------------------------------

class SelfAttention(nn.Module):

    def __init__(self, embed_dim: int):

        super().__init__()

        self.embed_dim = embed_dim

        # Generate Query, Key and Value vectors
        self.query = nn.Linear(embed_dim, embed_dim)

        self.key = nn.Linear(embed_dim, embed_dim)

        self.value = nn.Linear(embed_dim, embed_dim)

        # Final output projection
        self.output = nn.Linear(embed_dim, embed_dim)


    # --------------------------------------------------
    # 2. FORWARD PASS
    # --------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Input shape: (batch_size, sequence_length, embed_dim)

        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        scores = torch.matmul(query, key.transpose(-2, -1))

        # Scale attention scores
        scores = scores / math.sqrt(self.embed_dim)

        # Convert scores into attention weights
        attention_weights = F.softmax(scores, dim=-1)

        context = torch.matmul(attention_weights, value)

        output = self.output(context)

        return output


# --------------------------------------------------
# 3. TEST SELF-ATTENTION
# --------------------------------------------------

if __name__ == "__main__":

    # Our existing embedding dimension
    EMBED_DIM = 128

                    
    x = torch.randn(1, 5, EMBED_DIM)

    # Create attention model
    model = SelfAttention(EMBED_DIM)

     
    output = model(x)

    print("Input shape :", x.shape)

    print("Output shape:", output.shape)

    print("\n Attention output:")
    print(output)

    print("\nSelf-attention test completed!")