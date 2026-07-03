# BERT IMDB Sentiment

Fine-tune a pre-trained BERT model to classify IMDB movie reviews as **positive** or **negative**, using PyTorch and Hugging Face Transformers.

This project walks through the full deep-learning workflow end to end: clean the review text, tokenize it into the format BERT expects, fine-tune `bert-base-uncased` for binary classification with early stopping, and evaluate the result on both a held-out test split and reviews the model never saw. It is packaged as a small, installable Python package with a command-line interface, not a single script.

## Results

Fine-tuned on 1,500 reviews on a local CUDA GPU (~4 GB VRAM). Early stopping selected the best epoch by validation loss (it stopped after 5 epochs and kept the epoch-3 weights).

| Evaluation | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Held-out test split (300 reviews) | 0.8300 | 0.8312 | 0.8366 | 0.8339 |
| Truly-unseen reviews (300, never trained on) | 0.8600 | 0.8158 | 0.8986 | 0.8552 |

These are the real numbers from the run, reported as-is. Two honest caveats: reviews are truncated to 256 tokens to fit a 4 GB card (longer context can help), and training used 1,500 reviews. Both scale up on a larger GPU by changing a couple of config values.

## What it demonstrates

- 🔹 Fine-tuning a transformer (`bert-base-uncased`) for a downstream binary-classification task.
- 🔹 Turning raw text into BERT inputs: `input_ids` and `attention_mask` via `BertTokenizer`.
- 🔹 A clean PyTorch training loop (AdamW) with **early stopping** on a validation split and restore-best-weights.
- 🔹 Honest evaluation: accuracy, precision, recall, and F1 on a held-out test split **and** a truly-unseen slice.

## Project structure

```
src/bert_imdb_sentiment/
  config.py         # all paths + hyperparameters in one place
  utils.py          # seeding, device selection, UTF-8 console
  preprocessing.py  # optional spaCy cleaning + label mapping
  data.py           # tokenizing reviews -> train/val/test tensors
  model.py          # build / load the classification model
  train.py          # fine-tuning loop with early stopping
  evaluate.py       # accuracy / precision / recall / F1
  predict.py        # run a saved model on new reviews
  cli.py            # the bert-imdb command-line entry point
data/sample/        # a small balanced sample so everything runs out of the box
tests/              # a fast smoke test of the whole pipeline
```

## Setup

Requires Python 3.10 to 3.12. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

That installs everything, including the CUDA build of PyTorch and the spaCy English model, from the pinned versions in `pyproject.toml`. A GPU is optional: if none is found, the code runs on CPU (just slower). No API keys or accounts are required. Pip users can instead run `pip install -r requirements.txt`.

## Usage

Installing the package exposes a single `bert-imdb` command with four subcommands.

Fine-tune and save the best model (uses the small bundled sample by default):

```
uv run bert-imdb train
```

Train on the full dataset (see Dataset below) with early stopping:

```
uv run bert-imdb train --data "IMDB Dataset.csv" --n-reviews 1500 --epochs 6 --patience 2
```

Evaluate on the held-out test split (same flags rebuild the same split):

```
uv run bert-imdb evaluate --data "IMDB Dataset.csv" --n-reviews 1500
```

Evaluate on reviews the model never trained on (here, rows 1500 to 1800):

```
uv run bert-imdb evaluate --data "IMDB Dataset.csv" --offset 1500 --n-reviews 300 --all
```

Predict sentiment for your own text:

```
uv run bert-imdb predict --text "One of the best films I have seen this year."
```

Useful flags: `--no-clean` (skip spaCy cleaning and use raw text), `--fp16` (mixed precision on CUDA to save memory), `--max-len`, `--batch-size`, `--seed`.

## Dataset

The full dataset is the [IMDB 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) dataset from Kaggle (50,000 labeled reviews, with `review` and `sentiment` columns). It is not committed to this repository; download it from Kaggle and point `--data` at the CSV. A small balanced sample (`data/sample/imdb_sample.csv`) is included so every command works immediately without the download.

## How it works

1. **Preprocess** (`preprocessing.py`): optionally remove stop words and punctuation with spaCy, and map sentiment strings to integer labels.
2. **Tokenize and split** (`data.py`): convert reviews to `input_ids` + `attention_mask`, then make a stratified train / validation / test split.
3. **Train** (`train.py`): fine-tune `bert-base-uncased` with AdamW; early stopping watches the validation loss, keeps the best epoch, and stops when it stops improving.
4. **Evaluate** (`evaluate.py`): report accuracy, precision, recall, and F1 on the test split, or on any unseen slice.
5. **Predict** (`predict.py`): run the saved model on new reviews.

## Notes and limitations

- Trained on 1,500 reviews with `max_len=256` to fit a 4 GB GPU. Both scale up on larger hardware for higher accuracy.
- spaCy cleaning is on by default to match the training setup. `--no-clean` uses raw text, which BERT often handles just as well since it relies on full context.
- Results vary slightly from run to run due to GPU nondeterminism. The reported numbers are from a single fixed-seed run.

## Tests

```
uv run pytest
```

A smoke test runs the full train and evaluate pipeline on a tiny slice to confirm every part is wired together correctly.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Abdullah Ansari (Shahrukh19S).
