"""Turn cleaned review text into the tensors BERT consumes, and build train/val/test datasets.

BERT expects three parallel tensors per example:
    input_ids       - each token mapped to its vocabulary id
    attention_mask  - 1 for real tokens, 0 for padding (so padding is ignored by attention)
    labels          - the integer sentiment (0 negative / 1 positive)
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import torch  # builds the label tensor and holds the tokenized inputs
from sklearn.model_selection import train_test_split  # stratified splitting into train/val/test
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


def make_full_dataset(df, tokenizer: BertTokenizer, max_len: int) -> TensorDataset:
    """Encode every row of `df` into a single TensorDataset (no split).

    Used to score the model on an entire labeled slice, e.g. reviews it never trained on.
    Expects `cleaned_review` and `sentiment` columns.
    """
    input_ids, attention_mask = encode(df["cleaned_review"], tokenizer, max_len)
    labels = labels_to_tensor(df["sentiment"])
    return TensorDataset(input_ids, attention_mask, labels)


def make_splits(df, tokenizer: BertTokenizer, max_len: int, test_size: float, val_size: float, seed: int):
    """Encode reviews and split into stratified train / validation / test TensorDatasets.

    The test set is carved out first and is never used during training; validation is what early
    stopping watches. Splitting is deterministic given the same `df` and `seed`, so training and a
    later evaluation reconstruct exactly the same test set.
    """
    input_ids, attention_mask = encode(df["cleaned_review"], tokenizer, max_len)
    labels = labels_to_tensor(df["sentiment"])

    # 1) carve off the test set (stratified so it keeps the positive/negative balance)
    (ids_rest, ids_test, mask_rest, mask_test, y_rest, y_test) = train_test_split(
        input_ids, attention_mask, labels, test_size=test_size, random_state=seed, stratify=labels,
    )
    # 2) split the remainder into train and validation (also stratified)
    (ids_train, ids_val, mask_train, mask_val, y_train, y_val) = train_test_split(
        ids_rest, mask_rest, y_rest, test_size=val_size, random_state=seed, stratify=y_rest,
    )
    train_ds = TensorDataset(ids_train, mask_train, y_train)
    val_ds = TensorDataset(ids_val, mask_val, y_val)
    test_ds = TensorDataset(ids_test, mask_test, y_test)
    return train_ds, val_ds, test_ds


def make_loader(dataset: TensorDataset, batch_size: int, shuffle: bool) -> DataLoader:
    """Wrap a dataset in a DataLoader (shuffle only the training split)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
