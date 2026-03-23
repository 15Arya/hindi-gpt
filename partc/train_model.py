import os
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel
from .utils import dummy_function


def set_seeds_for_training(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_bpc(total_loss_nats, total_chars):
    if total_chars == 0:
        return float('inf')
    return total_loss_nats / (total_chars * math.log(2))


def compute_loss_for_language_modeling(logits, labels, pad_id=0):
    vocab_size = logits.size(-1)
    loss = nn.functional.cross_entropy(
        logits.view(-1, vocab_size),
        labels.view(-1),
        ignore_index=pad_id,
    )
    return loss


class TextDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_seq_len=256):
        self.samples = []
        self.char_counts = []

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ids = tokenizer.encode(line)
                if len(ids) < 2:
                    continue
                ids = ids[:max_seq_len + 1]
                self.samples.append(torch.tensor(ids, dtype=torch.long))
                truncated_text = tokenizer.decode(ids)
                self.char_counts.append(len(truncated_text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        input_ids = tokens[:-1]
        labels = tokens[1:]
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "num_chars": self.char_counts[idx],
        }


def lm_collate_fn(batch):
    PAD_ID = 0
    input_ids_list = [item["input_ids"] for item in batch]
    labels_list = [item["labels"] for item in batch]
    attention_mask_list = [item["attention_mask"] for item in batch]
    num_chars = sum(item["num_chars"] for item in batch)

    return {
        "input_ids": torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=PAD_ID),
        "labels": torch.nn.utils.rnn.pad_sequence(labels_list, batch_first=True, padding_value=PAD_ID),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0),
        "num_chars": num_chars,
    }


@torch.no_grad()
def evaluate(model, dataloader, accelerator_device, pad_id=0):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_chars = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(accelerator_device)
        labels = batch["labels"].to(accelerator_device)
        attention_mask = batch["attention_mask"].to(accelerator_device)
        total_chars += batch["num_chars"]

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
    bpc = compute_bpc(total_loss, total_chars)

    model.train()
    return perplexity, avg_loss, bpc


def main(args):
    set_seeds_for_training(42)

    accelerator_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {accelerator_device}")

    tokenizer = BPETokenizer(vocab_size=2000)
    tokenizer.load(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id.get("<pad>", 0)
    print(f"Loaded tokenizer with vocab size: {vocab_size}")

    # ---- Hyperparameters ----
    max_seq_len = 512
    batch_size = 32
    learning_rate = 5e-4
    num_epochs = 50
    d_model = 384
    n_heads = 6
    n_layers = 8
    d_ff = 4 * d_model
    dropout = 0.15
    warmup_steps = 300
    grad_clip = 1.0
    weight_decay = 0.1
    patience = 5
    max_training_hours = 5.0
    max_training_seconds = max_training_hours * 3600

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
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lm_collate_fn,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    config = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "max_seq_len": max_seq_len,
        "d_ff": d_ff,
        "mode": "standard",
        "dropout": dropout,
        "use_swiglu": True,
    }
    model = LanguageModel(config)

    # Weight tying: share embedding and output weights (done here, not in model)
    model.lm_head.weight = model.token_embedding.weight

    model.to(accelerator_device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Dropout: {dropout}, Weight decay: {weight_decay}, SwiGLU: True")

    # Separate weight decay groups
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'bias' in name or 'gamma' in name or 'beta' in name or 'embedding' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=learning_rate, betas=(0.9, 0.95))

    total_steps = len(train_loader) * num_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"\nStarting training for up to {num_epochs} epochs (max {max_training_hours}h, patience={patience})...")
    print(f"Total steps: {total_steps}")

    best_val_bpc = float('inf')
    best_val_perplexity = float('inf')
    epochs_without_improvement = 0
    global_step = 0
    start_time = time.time()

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            num_tokens = (labels != pad_id).sum().item()
            epoch_loss += loss.item() * num_tokens
            epoch_tokens += num_tokens
            global_step += 1

            if (batch_idx + 1) % 100 == 0:
                avg_loss = epoch_loss / epoch_tokens
                current_lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - start_time
                print(f"  Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Time: {elapsed/3600:.2f}h")

        # Validate
        train_avg_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else float('inf')
        train_ppl = math.exp(train_avg_loss) if train_avg_loss < 20 else float('inf')
        val_ppl, val_loss, val_bpc = evaluate(model, valid_loader, accelerator_device, pad_id)

        elapsed = time.time() - start_time
        print(f"\nEpoch {epoch+1}/{num_epochs} Summary ({elapsed/3600:.2f}h elapsed):")
        print(f"  Train Loss: {train_avg_loss:.4f} | Train PPL: {train_ppl:.2f}")
        print(f"  Valid Loss: {val_loss:.4f} | Valid PPL: {val_ppl:.2f} | Valid BPC: {val_bpc:.4f}")
        print(f"  Best Valid BPC: {best_val_bpc:.4f}")

        if val_bpc < best_val_bpc:
            best_val_bpc = val_bpc
            best_val_perplexity = val_ppl
            epochs_without_improvement = 0
            os.makedirs(args.output_model_path, exist_ok=True)
            save_path = os.path.join(args.output_model_path, "best_model.pt")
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

        print()

        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"Early stopping! No improvement for {patience} epochs.")
            break

        # Time-based stopping
        remaining = max_training_seconds - elapsed
        avg_epoch_time = elapsed / (epoch + 1)
        if remaining < avg_epoch_time:
            print(f"Time limit: not enough time for another epoch. Stopping.")
            break

    total_time = time.time() - start_time
    print(f"Training complete in {total_time/3600:.2f}h! Best BPC: {best_val_bpc:.4f} PPL: {best_val_perplexity:.2f}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train a model on the given dataset.')
    parser.add_argument('--train_path', type=str, required=True, help='Path to the train dataset')
    parser.add_argument('--valid_path', type=str, required=True, help='Path to the valid dataset')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer')
    parser.add_argument('--output_model_path', type=str, default='checkpoints', help='Directory to save checkpoints')

    args = parser.parse_args()
    main(args)