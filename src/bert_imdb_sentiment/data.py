"""Turn cleaned review text into the tensors BERT consumes, and build DataLoaders.

BERT expects three parallel tensors per example:
    input_ids       - each token mapped to its vocabulary id
    attention_mask  - 1 for real tokens, 0 for padding (so padding is ignored by attention)
    labels          - the integer sentiment (0 negative / 1 positive)
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import torch  # builds the label tensor and holds the tokenized inputs
from sklearn.model_selection import train_test_split  # stratified split into train/test sets
from torch.utils.data import DataLoader, TensorDataset  # batch/iterate tensors while training
from transformers import BertTokenizer  # converts raw text into BERT's WordPiece token ids

from .preprocessing import LABEL_MAP  # shared sentiment-string -> integer mapping


def load_tokenizer(model_name: str) -> BertTokenizer:
    """Load the WordPiece tokenizer that matches the pre-trained model checkpoint."""
    # Set clean_up_tokenization_spaces at load time (its default is changing across versions);
    # doing it here silences a transformers FutureWarning without affecting behavior.
    return BertTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True)


def encode(texts, tokenizer: BertTokenizer, max_len: int):
    """Tokenize an iterable of texts into padded/truncated input_ids + attention_mask tensors."""
    encoded = tokenizer(
        list(texts),
        padding=True,          # pad shorter sequences so the batch is a rectangular tensor
        truncation=True,       # cut sequences longer than max_len
        max_length=max_len,
        return_tensors="pt",   # return PyTorch tensors
    )
    return encoded["input_ids"], encoded["attention_mask"]


def labels_to_tensor(sentiments) -> torch.Tensor:
    """Map an iterable of sentiment strings to a LongTensor of integer labels."""
    # look up each string ("positive"/"negative") in LABEL_MAP; long dtype is required by the loss
    return torch.tensor([LABEL_MAP[s] for s in sentiments], dtype=torch.long)


def make_datasets(df, tokenizer: BertTokenizer, max_len: int, test_size: float, seed: int):
    """Encode reviews and split into train/test TensorDatasets, stratified by label.

    Expects `df` to have a `cleaned_review` column (from preprocessing.add_cleaned_column)
    and a `sentiment` column of label strings.
    """
    input_ids, attention_mask = encode(df["cleaned_review"], tokenizer, max_len)
    labels = labels_to_tensor(df["sentiment"])

    # Stratify so both splits keep the original positive/negative balance.
    (
        train_ids, test_ids,
        train_mask, test_mask,
        train_labels, test_labels,
    ) = train_test_split(
        input_ids, attention_mask, labels,
        test_size=test_size, random_state=seed, stratify=labels,
    )
    train_ds = TensorDataset(train_ids, train_mask, train_labels)
    test_ds = TensorDataset(test_ids, test_mask, test_labels)
    return train_ds, test_ds


def make_dataloaders(train_ds: TensorDataset, test_ds: TensorDataset, batch_size: int):
    """Wrap datasets in DataLoaders; shuffle the training data, keep test order fixed."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
