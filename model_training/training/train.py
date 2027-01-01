import sys
from pathlib import Path

# Get the model_training project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project directory to Python search path
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.optim import AdamW

from model.gpt import GPT
from training.dataset_loader import get_dataloaders


# -------------------------------
# 1. Training configuration
# -------------------------------

BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 0.0003

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)


# -------------------------------
# 2. Load datasets
# -------------------------------

train_loader, validation_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)


# -------------------------------
# 3. Create GPT model
# -------------------------------

model = GPT(
    num_layers=4,
    num_heads=4,
    dropout=0.0
)

model = model.to(DEVICE)

print("\nGPT model created.")
print("Total parameters:", sum(p.numel() for p in model.parameters()))


# -------------------------------
# 4. Define loss and optimizer
# -------------------------------

# Ignore padded target positions (-100)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

# AdamW updates model weights
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------------------
# 5. Validation function
# -------------------------------

def evaluate(model, data_loader):

    model.eval()

    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():

        for inputs, targets in data_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(inputs)

            # (Batch, Sequence, Vocabulary)
            # becomes (Batch * Sequence, Vocabulary)
            logits = logits.reshape(-1, logits.size(-1))

            # Flatten targets
            targets = targets.reshape(-1)

            loss = criterion(logits, targets)

            total_loss += loss.item()
            total_batches += 1

    model.train()

    return total_loss / total_batches


# -------------------------------
# 6. Training loop
# -------------------------------

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    print(f"\nStarting Epoch {epoch + 1}/{EPOCHS}")

    for batch_index, (inputs, targets) in enumerate(train_loader):

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(inputs)

        # Reshape logits and targets
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)

        # Calculate prediction error
        loss = criterion(logits, targets)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item()

        # Display progress every 100 batches
        if (batch_index + 1) % 100 == 0:

            average_loss = total_loss / (batch_index + 1)

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Batch [{batch_index + 1}/{len(train_loader)}] "
                f"Loss: {average_loss:.4f}"
            )

    # Calculate average training loss
    train_loss = total_loss / len(train_loader)

    # Calculate validation loss
    validation_loss = evaluate(model, validation_loader)

    print("\nEpoch completed.")
    print(f"Training Loss:   {train_loss:.4f}")
    print(f"Validation Loss: {validation_loss:.4f}")


    # -------------------------------
    # 7. Save checkpoint
    # -------------------------------

    checkpoint_path = PROJECT_ROOT / "checkpoints" / "gpt_checkpoint.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss
        },
        checkpoint_path
    )

    print("Checkpoint saved:", checkpoint_path)


print("\nGPT TRAINING COMPLETED!")
