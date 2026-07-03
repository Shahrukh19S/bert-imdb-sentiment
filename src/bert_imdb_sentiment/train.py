"""Fine-tune BERT with early stopping, then save the best model and its tokenizer.

Early stopping trains up to `max_epochs` but watches the validation loss after each epoch: it keeps
the weights from the best epoch and stops once the loss has not improved for `patience` epochs. This
is the PyTorch equivalent of Keras's EarlyStopping + ModelCheckpoint callbacks, and it removes the
need to guess a fixed epoch count.
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import copy  # deep-copy the best model weights so later epochs cannot overwrite them

import torch  # tensors, autograd, and mixed-precision helpers
from torch.optim import AdamW  # the optimizer used to fine-tune BERT (Adam with weight decay)

from .config import Config  # all paths + hyperparameters for the run
from .data import load_tokenizer, make_loader, make_splits  # text -> batched train/val/test tensors
from .model import build_model  # constructs the BERT classifier
from .preprocessing import add_cleaned_column, load_reviews  # load the CSV and clean the text
from .utils import get_device, set_seed  # reproducibility + CPU/GPU selection


@torch.no_grad()  # no gradients while measuring validation loss
def _validation_loss(model, val_loader, device: torch.device) -> float:
    """Return the mean loss over the validation set (lower is better)."""
    model.eval()  # evaluation mode (disables dropout) for a stable measurement
    total = 0.0
    for input_ids, attention_mask, labels in val_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        total += outputs.loss.item()
    return total / max(len(val_loader), 1)  # guard against an empty loader


def train(cfg: Config):
    """Fine-tune the model described by `cfg` with early stopping, save it, and return it."""
    set_seed(cfg.seed)      # make the run reproducible
    device = get_device()   # CUDA if available, else CPU
    print(f"device: {device}")

    # --- data: CSV -> cleaned text -> tokenized train/val/test tensors ---
    df = load_reviews(cfg.data_path, cfg.n_reviews, cfg.offset)
    df = add_cleaned_column(df, clean=cfg.clean)
    tokenizer = load_tokenizer(cfg.model_name)
    train_ds, val_ds, test_ds = make_splits(df, tokenizer, cfg.max_len, cfg.test_size, cfg.val_size, cfg.seed)
    train_loader = make_loader(train_ds, cfg.batch_size, shuffle=True)   # shuffle the training data
    val_loader = make_loader(val_ds, cfg.batch_size, shuffle=False)      # fixed order for validation
    print(f"splits -> train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

    # --- model + optimizer ---
    model = build_model(cfg.model_name, cfg.num_labels, device)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate)

    # Mixed precision only helps (and only works) on CUDA; it halves activation memory on small GPUs.
    use_amp = cfg.use_fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)  # scales the loss to avoid fp16 underflow

    # --- early-stopping bookkeeping ---
    best_val = float("inf")   # best (lowest) validation loss seen so far
    best_state = None         # a copy of the weights that produced best_val
    epochs_no_improve = 0     # consecutive epochs without improvement

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()  # training mode (enables dropout, etc.)
        epoch_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            # move this batch onto the same device as the model
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()  # clear gradients from the previous step (they accumulate by default)
            # autocast runs the forward pass in fp16 when use_amp is on; a no-op otherwise
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss  # BERT returns the classification loss when labels are passed
            scaler.scale(loss).backward()  # backprop (loss scaled up first when using fp16)
            scaler.step(optimizer)         # optimizer step (unscales gradients first)
            scaler.update()                # adjust the scale factor for next step
            epoch_loss += loss.item()

        train_loss = epoch_loss / len(train_loader)          # mean training loss this epoch
        val_loss = _validation_loss(model, val_loader, device)  # mean validation loss this epoch
        print(f"epoch {epoch}/{cfg.max_epochs}  train loss: {train_loss:.4f}  val loss: {val_loss:.4f}")

        # Keep the best-on-validation weights (ModelCheckpoint), and stop when they go stale.
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())  # snapshot the winning weights
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                print(f"early stopping: no validation improvement for {cfg.patience} epoch(s)")
                break

    # Restore the best weights before saving (EarlyStopping restore_best_weights behavior).
    if best_state is not None:
        model.load_state_dict(best_state)
    cfg.model_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.model_path)
    tokenizer.save_pretrained(cfg.model_path)
    print(f"saved best model (val loss {best_val:.4f}) to {cfg.model_path}")
    return model
