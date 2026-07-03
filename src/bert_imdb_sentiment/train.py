"""Fine-tune BERT on the reviews: the training loop plus saving the model and tokenizer."""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import torch  # tensors, autograd, and mixed-precision helpers
from torch.optim import AdamW  # the optimizer used to fine-tune BERT (Adam with weight decay)

from .config import Config  # all paths + hyperparameters for the run
from .data import load_tokenizer, make_dataloaders, make_datasets  # text -> batched tensors
from .model import build_model  # constructs the BERT classifier
from .preprocessing import add_cleaned_column, load_reviews  # load the CSV and clean the text
from .utils import get_device, set_seed  # reproducibility + CPU/GPU selection


def train(cfg: Config):
    """Fine-tune the model described by `cfg`, save it to `cfg.model_path`, and return it."""
    set_seed(cfg.seed)          # make the run reproducible
    device = get_device()       # CUDA if available, else CPU
    print(f"device: {device}")

    # --- data: CSV -> cleaned text -> tokenized train/test tensors -> DataLoaders ---
    df = load_reviews(cfg.data_path, cfg.n_reviews)
    df = add_cleaned_column(df, clean=cfg.clean)
    tokenizer = load_tokenizer(cfg.model_name)
    train_ds, test_ds = make_datasets(df, tokenizer, cfg.max_len, cfg.test_size, cfg.seed)
    train_loader, _ = make_dataloaders(train_ds, test_ds, cfg.batch_size)  # only the train split here

    # --- model + optimizer ---
    model = build_model(cfg.model_name, cfg.num_labels, device)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate)

    # Mixed precision only helps (and only works) on CUDA; it halves activation memory on small GPUs.
    use_amp = cfg.use_fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)  # scales the loss to avoid fp16 underflow

    model.train()  # put the model in training mode (enables dropout, etc.)
    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            # Move this batch onto the same device as the model.
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()  # clear gradients from the previous step (they accumulate by default)
            # autocast runs the forward pass in fp16 when use_amp is on; a no-op otherwise.
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss  # BERT returns the classification loss when labels are passed
            scaler.scale(loss).backward()  # backprop (loss scaled up first when using fp16)
            scaler.step(optimizer)         # optimizer step (unscales gradients first)
            scaler.update()                # adjust the scale factor for next step
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)  # mean loss across batches this epoch
        print(f"epoch {epoch + 1}/{cfg.epochs}  avg loss: {avg_loss:.4f}")

    # --- save the fine-tuned model and its tokenizer together so evaluate/predict can reload them ---
    cfg.model_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.model_path)
    tokenizer.save_pretrained(cfg.model_path)
    print(f"saved model to {cfg.model_path}")
    return model
