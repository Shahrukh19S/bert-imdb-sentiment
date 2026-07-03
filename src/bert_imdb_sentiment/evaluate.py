"""Evaluate a fine-tuned model and report standard classification metrics.

Two modes:
    default   - reconstruct the same train/val/test split as training and score the held-out test set
    eval_all  - score every loaded review (used with an offset to score truly unseen data)
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import torch  # run the forward pass and disable gradients during evaluation
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # classifier metrics

from .config import Config  # run settings (must match the ones used for training)
from .data import load_tokenizer, make_full_dataset, make_loader, make_splits  # rebuild the eval set
from .model import load_model  # load the saved fine-tuned model
from .preprocessing import add_cleaned_column, load_reviews  # load + clean the reviews
from .utils import get_device, set_seed  # reproducibility + device selection


@torch.no_grad()  # no gradients needed for evaluation: saves memory and time
def evaluate(cfg: Config) -> dict[str, float]:
    """Evaluate the saved model and return accuracy / precision / recall / F1.

    By default the model is scored on the test split held out during training (same seed rebuilds the
    exact same split). With cfg.eval_all set, it is scored on the entire loaded slice instead, which
    combined with cfg.offset lets us measure performance on reviews the model never trained on.
    """
    set_seed(cfg.seed)
    device = get_device()

    df = load_reviews(cfg.data_path, cfg.n_reviews, cfg.offset)
    df = add_cleaned_column(df, clean=cfg.clean)
    tokenizer = load_tokenizer(str(cfg.model_path))  # use the tokenizer saved alongside the model

    if cfg.eval_all:
        eval_ds = make_full_dataset(df, tokenizer, cfg.max_len)  # score every loaded review
        print(f"evaluating on all {len(eval_ds)} loaded reviews (offset {cfg.offset})")
    else:
        # rebuild the identical split and keep only the test set
        _, _, test_ds = make_splits(df, tokenizer, cfg.max_len, cfg.test_size, cfg.val_size, cfg.seed)
        eval_ds = test_ds
        print(f"evaluating on the held-out test split ({len(eval_ds)} reviews)")

    loader = make_loader(eval_ds, cfg.batch_size, shuffle=False)
    model = load_model(cfg.model_path, device)
    model.eval()  # evaluation mode (disables dropout)

    preds: list[int] = []
    trues: list[int] = []
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits = model(input_ids, attention_mask=attention_mask).logits  # raw class scores
        preds.extend(logits.argmax(dim=1).cpu().tolist())  # highest-scoring class per review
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
