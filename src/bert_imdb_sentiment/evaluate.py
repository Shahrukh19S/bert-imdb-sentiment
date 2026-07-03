"""Evaluate a fine-tuned model on the held-out test split and report standard metrics."""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import torch  # run the forward pass and disable gradients during evaluation
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # classifier metrics

from .config import Config  # run settings (must match the ones used for training)
from .data import load_tokenizer, make_dataloaders, make_datasets  # rebuild the same test split
from .model import load_model  # load the saved fine-tuned model
from .preprocessing import add_cleaned_column, load_reviews  # load + clean the reviews
from .utils import get_device, set_seed  # reproducibility + device selection


@torch.no_grad()  # no gradients needed for evaluation: saves memory and time
def evaluate(cfg: Config) -> dict[str, float]:
    """Evaluate the saved model on the test split and return accuracy/precision/recall/F1.

    The split is regenerated with the same seed and settings as training, so the test rows here
    are exactly the ones the model did not see during training.
    """
    set_seed(cfg.seed)
    device = get_device()

    # Rebuild the identical train/test split, then keep only the test loader.
    df = load_reviews(cfg.data_path, cfg.n_reviews)
    df = add_cleaned_column(df, clean=cfg.clean)
    tokenizer = load_tokenizer(str(cfg.model_path))  # use the tokenizer saved alongside the model
    train_ds, test_ds = make_datasets(df, tokenizer, cfg.max_len, cfg.test_size, cfg.seed)
    _, test_loader = make_dataloaders(train_ds, test_ds, cfg.batch_size)

    model = load_model(cfg.model_path, device)
    model.eval()  # evaluation mode (disables dropout)

    preds: list[int] = []
    trues: list[int] = []
    for input_ids, attention_mask, labels in test_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits = model(input_ids, attention_mask=attention_mask).logits  # raw class scores
        batch_preds = logits.argmax(dim=1)  # pick the highest-scoring class per review
        preds.extend(batch_preds.cpu().tolist())  # move to CPU before converting to a Python list
        trues.extend(labels.tolist())

    # zero_division=0 keeps precision/recall defined even if a class is never predicted.
    metrics = {
        "accuracy": accuracy_score(trues, preds),
        "precision": precision_score(trues, preds, zero_division=0),
        "recall": recall_score(trues, preds, zero_division=0),
        "f1": f1_score(trues, preds, zero_division=0),
    }
    for name, value in metrics.items():
        print(f"{name:>9}: {value:.4f}")
    return metrics
