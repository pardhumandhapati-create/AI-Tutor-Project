
import json
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

# Find the model_training folder
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset folder
DATA_DIR = BASE_DIR / "dataset" / "processed" / "tinystories_encoded"

BLOCK_SIZE = 512
PAD_ID = 0

class TinyStoriesDataset(Dataset):

    def __init__(self, file_path):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.file_path}")

        # Store the starting byte position of every JSONL record.
        # This avoids loading the entire dataset into RAM.
        self.offsets = []

        with open(self.file_path, "rb") as file:
            while True:
                position = file.tell()
                line = file.readline()

                if not line:
                    break

                self.offsets.append(position)

        self.file = None
        self.file_pid = None

        print(f"Loaded {len(self.offsets)} records from {self.file_path.name}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):

        # Open or reuse the file handle for the current process
        current_pid = os.getpid()

        if self.file is None or self.file_pid != current_pid:
            self.file = open(self.file_path, "rb")
            self.file_pid = current_pid

        # Read the required JSONL record
        self.file.seek(self.offsets[index])
        line = self.file.readline()

        record = json.loads(line.decode("utf-8"))

        token_ids = record["input_ids"]

        if len(token_ids) == 0:
            raise ValueError(f"Empty input sequence at record {index}")

        # Keep one 512-token training window per story. Longer stories are
        # truncated and shorter stories are padded without entering the loss.
        token_ids = token_ids[:BLOCK_SIZE]

        input_ids = token_ids
        target_ids = token_ids[1:] + [PAD_ID]

        padding_length = BLOCK_SIZE - len(input_ids)
        if padding_length > 0:
            input_ids = input_ids + [PAD_ID] * padding_length
            target_ids = target_ids + [-100] * padding_length

        x = torch.tensor(input_ids, dtype=torch.long)
        y = torch.tensor(target_ids, dtype=torch.long)

        return x, y


def get_dataloaders(batch_size=4):

    train_dataset = TinyStoriesDataset(DATA_DIR / "train.jsonl")

    validation_dataset = TinyStoriesDataset(DATA_DIR / "validation.jsonl")

    test_dataset = TinyStoriesDataset(DATA_DIR / "test.jsonl")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    return train_loader, validation_loader, test_loader


# Test the dataset loader
if __name__ == "__main__":

    train_loader, validation_loader, test_loader = get_dataloaders()

    # Read one batch
    inputs, targets = next(iter(train_loader))

    print("\nDATASET LOADER TEST")
    print("-------------------")

    print("Input batch shape:", inputs.shape)
    print("Target batch shape:", targets.shape)

    print("\nFirst input sequence:")
    print(inputs[0][:10])

    print("\nFirst target sequence:")
    print(targets[0][:10])

    print("\nNumber of training batches:", len(train_loader))
    print("Number of validation batches:", len(validation_loader))
    print("Number of test batches:", len(test_loader))