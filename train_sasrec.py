from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from mind_baselines import (
    TRAIN_BEHAVIORS,
    build_item_mapping,
    build_sasrec_train_examples,
    SASRec,
    SASRecTrainDataset,
    sasrec_loss,
)


MODEL_PATH = "sasrec_mind_small_r.pt"


# Train SASRec model on MIND training interactions
def train_sasrec(
    max_len: int = 20,
    hidden_units: int = 64,
    num_heads: int = 2,
    num_blocks: int = 1,
    dropout_rate: float = 0.2,
    batch_size: int = 128,
    epochs: int = 5,
    lr: float = 1e-3,
    num_neg: int = 20,
    device: str = "cpu",
):
    print("Building item mapping from train...")
    news2idx, idx2news = build_item_mapping(TRAIN_BEHAVIORS)
    num_items = len(news2idx)
    print(f"Number of items in mapping: {num_items}")

    print("Building ORIGINAL-STYLE SASRec train examples...")
    examples = build_sasrec_train_examples(TRAIN_BEHAVIORS, news2idx, max_len=max_len)
    #examples = examples[:200000]
    print(f"Number of training examples: {len(examples)}")

    dataset = SASRecTrainDataset(
        examples=examples,
        num_items=num_items,
        max_len=max_len,
        num_neg=num_neg,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SASRec(
        num_items=num_items,
        max_len=max_len,
        hidden_units=hidden_units,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout_rate=dropout_rate,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad()
            loss = sasrec_loss(model, batch, device)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if step % 200 == 0:
                print(f"Epoch {epoch} | Step {step} | Loss {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}/{epochs} completed | Average loss: {avg_loss:.4f}")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "news2idx": news2idx,
        "idx2news": idx2news,
        "config": {
            "max_len": max_len,
            "hidden_units": hidden_units,
            "num_heads": num_heads,
            "num_blocks": num_blocks,
            "dropout_rate": dropout_rate,
            "num_items": num_items,
        },
    }

    torch.save(checkpoint, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_sasrec(
    max_len=50,
    hidden_units=128,
    num_heads=4,
    num_blocks=2,
    dropout_rate=0.2,
    batch_size=256,
    epochs=10,
    lr=1e-3,
    num_neg=50,
    device=device,
)