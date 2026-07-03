"""Build a fresh BERT classifier or load a previously fine-tuned one."""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

from pathlib import Path  # for typing the saved-model path

import torch  # only for the torch.device type used in signatures
from transformers import BertForSequenceClassification  # BERT with a sequence-classification head


def build_model(model_name: str, num_labels: int, device: torch.device) -> BertForSequenceClassification:
    """Load a pre-trained BERT and attach a fresh classification head, moved onto `device`.

    The base weights come from the pre-trained checkpoint; the small classification head on top
    is randomly initialized and is what fine-tuning trains.
    """
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    return model.to(device)  # move all parameters to CPU or GPU before training/inference


def load_model(model_path: str | Path, device: torch.device) -> BertForSequenceClassification:
    """Load a fine-tuned model previously written with `save_pretrained`, moved onto `device`."""
    model = BertForSequenceClassification.from_pretrained(str(model_path))
    return model.to(device)
