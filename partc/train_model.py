import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# YOUR TOKENIZER AND MODEL from PART A AND PART B RESPECTIVELY
# If you wish to change their code, please do so in their respective files under parta/ and partb/ directories.
from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel

# You can also create additional files in this directory and import them here if needed.
# For example, the line below import a dummy function from utils.py file.
from .utils import dummy_function  # Replace with actual utility functions as needed

# You can structure your code as you see fit as long as the CLI works as specified.
# Finally, treat this as your FINAL MODEL TRAINING SCRIPT. Do not perform hyperparameter tuning here.
# You can create separate scripts for hyperparameter tuning if needed.


# ============================================================================
# Auto-grader requirement 1: Seed function
# ============================================================================
def set_seeds_for_training(seed=42):
    """Set random seeds for reproducibility across PyTorch, NumPy, and Python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_bpc(total_loss_nats, total_chars):
    """
    Compute Bits Per Character.
    total_loss_nats: sum of cross-entropy loss (in nats) across all tokens
    total_chars: total number of characters in the original text
    """
    if total_chars == 0:
        return float('inf')
    return total_loss_nats / (total_chars * math.log(2))

# ============================================================================
# Auto-grader requirement 4: Loss function
# ============================================================================
def compute_loss_for_language_modeling(logits, labels, pad_id=0):
    """
    Compute cross-entropy loss for language modeling, ignoring padding tokens.

    Args:
        logits: (batch_size, seq_len, vocab_size) — model output
        labels: (batch_size, seq_len) — target token IDs
        pad_id: token ID used for padding (ignored in loss)

    Returns:
        Scalar loss tensor
    """
    # Reshape for cross_entropy: (batch * seq_len, vocab_size) and (batch * seq_len)
    vocab_size = logits.size(-1)
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)

    loss = nn.functional.cross_entropy(logits_flat, labels_flat, ignore_index=pad_id)
    return loss


# ============================================================================
# Dataset: Tokenized text for language modeling
# ============================================================================
class TextDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_seq_len=256):
        self.samples = []
        self.char_counts = []  # NEW: store char count per line

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Start with <bos> so the first real token is also predicted
                ids = [tokenizer.token_to_id["<bos>"]] + tokenizer.encode(line)
                if len(ids) < 2:
                    continue
                ids = ids[:max_seq_len + 1]
                self.samples.append(torch.tensor(ids, dtype=torch.long))
                self.char_counts.append(len(line))  # NEW

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        input_ids = tokens[:-1]
        labels = tokens[1:]
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "num_chars": self.char_counts[idx],  # NEW
        }

    def __len__(self):
        return len(self.samples)

def lm_collate_fn(batch):
    PAD_ID = 0
    input_ids_list = [item["input_ids"] for item in batch]
    labels_list = [item["labels"] for item in batch]
    attention_mask_list = [item["attention_mask"] for item in batch]
    num_chars = sum(item["num_chars"] for item in batch)  # NEW

    return {
        "input_ids": torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=PAD_ID),
        "labels": torch.nn.utils.rnn.pad_sequence(labels_list, batch_first=True, padding_value=PAD_ID),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0),
        "num_chars": num_chars,  # NEW
    }

# ============================================================================
# Validation: compute perplexity
# ============================================================================
@torch.no_grad()
def evaluate(model, dataloader, accelerator_device, pad_id=0):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_chars = 0  # NEW

    for batch in dataloader:
        input_ids = batch["input_ids"].to(accelerator_device)
        labels = batch["labels"].to(accelerator_device)
        attention_mask = batch["attention_mask"].to(accelerator_device)
        total_chars += batch["num_chars"]  # NEW

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        vocab_size = logits.size(-1)
        loss = nn.functional.cross_entropy(
            logits.view(-1, vocab_size),
            labels.view(-1),
            ignore_index=pad_id,
            reduction='sum'
        )
        num_tokens = (labels != pad_id).sum().item()
        total_loss += loss.item()
        total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float('inf')
    bpc = compute_bpc(total_loss, total_chars)  # NEW

    model.train()
    return perplexity, avg_loss, bpc  # NEW: returns bpc too

# ============================================================================
# Main training function
# ============================================================================
def main(args):
    # ---- Setup ----
    set_seeds_for_training(42)

    # Auto-grader requirement 2: device variable name
    accelerator_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {accelerator_device}")

    # ---- Load tokenizer ----
    tokenizer = BPETokenizer(vocab_size=1000)
    tokenizer.load(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id.get("<pad>", 0)
    print(f"Loaded tokenizer with vocab size: {vocab_size}")

    # ---- Hyperparameters ----
    max_seq_len = 512
    batch_size = 64
    learning_rate = 3e-4
    num_epochs = 20
    d_model = 256
    n_heads = 8
    n_layers = 6
    d_ff = 4 * d_model
    warmup_steps = 500
    grad_clip = 1.0
    dropout = 0.2
    weight_decay = 0.1
    patience = 5

    # ---- Create datasets ----
    print("Loading training data...")
    train_dataset = TextDataset(args.train_path, tokenizer, max_seq_len)
    print(f"Training samples: {len(train_dataset)}")

    print("Loading validation data...")
    valid_dataset = TextDataset(args.valid_path, tokenizer, max_seq_len)
    print(f"Validation samples: {len(valid_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lm_collate_fn,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lm_collate_fn,
        num_workers=2,
        pin_memory=True,
    )

    # ---- Create model ----
    config = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "max_seq_len": max_seq_len,
        "d_ff": d_ff,
        "mode": "standard",
        "dropout": dropout
    }
    model = LanguageModel(config)
    model.to(accelerator_device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # ---- Optimizer and scheduler ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Linear warmup then cosine decay
    total_steps = len(train_loader) * num_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- Training loop ----
    print(f"\nStarting training for {num_epochs} epochs...")
    print(f"Total steps: {total_steps}")

    # NEW:
    best_val_perplexity = float('inf')
    best_val_bpc = float('inf')
    global_step = 0

    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(accelerator_device)
            labels = batch["labels"].to(accelerator_device)
            attention_mask = batch["attention_mask"].to(accelerator_device)

            # Initiating forward pass for batch training.
            logits = model(input_ids=input_ids, attention_mask=attention_mask)

            loss = compute_loss_for_language_modeling(logits, labels, pad_id=pad_id)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            scheduler.step()

            num_tokens = (labels != pad_id).sum().item()
            epoch_loss += loss.item() * num_tokens
            epoch_tokens += num_tokens
            global_step += 1

            # Log every 100 steps
            if (batch_idx + 1) % 100 == 0:
                avg_loss = epoch_loss / epoch_tokens
                current_lr = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch + 1}/{num_epochs} | Step {batch_idx + 1}/{len(train_loader)} | "
                      f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

        # ---- End of epoch: validate ----
        train_avg_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else float('inf')
        train_ppl = math.exp(train_avg_loss) if train_avg_loss < 20 else float('inf')

        # NEW:
        val_ppl, val_loss, val_bpc = evaluate(model, valid_loader, accelerator_device, pad_id)

        print(f"\nEpoch {epoch + 1}/{num_epochs} Summary:")
        print(f"  Train Loss: {train_avg_loss:.4f} | Train PPL: {train_ppl:.2f}")
        print(f"  Valid Loss: {val_loss:.4f} | Valid PPL: {val_ppl:.2f} | Valid BPC: {val_bpc:.4f}")
        print(f"  Best Valid BPC: {best_val_bpc:.4f}")

        # Save best model only
        # NEW:
        if val_bpc < best_val_bpc:
            best_val_bpc = val_bpc
            best_val_perplexity = val_ppl
            os.makedirs(args.output_model_path, exist_ok=True)
            save_path = os.path.join(args.output_model_path, "best_model.pt")
            epochs_without_improvement = 0
            torch.save({
                "config": config,
                "model_state_dict": model.state_dict(),
                "perplexity": val_ppl,
                "bpc": val_bpc,
            }, save_path)
            print(f"  ** New best model saved! BPC: {val_bpc:.4f} PPL: {val_ppl:.2f} **")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement}/{patience} epochs")

        if epochs_without_improvement >= patience:
             print(f"Early stopping! No improvement for {patience} epochs.")
             break

        print()

    print(f"Training complete! Best validation perplexity: {best_val_perplexity:.2f}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train a model on the given dataset.')
    parser.add_argument('--train_path', type=str, required=True, help='Path to the train dataset')
    parser.add_argument('--valid_path', type=str, required=True, help='Path to the valid dataset')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer')
    parser.add_argument('--output_model_path', type=str, default='checkpoints', help='Directory to save checkpoints')

    args = parser.parse_args()
    main(args)

