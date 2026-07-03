# BERT IMDB Sentiment

Fine-tune a pre-trained BERT model to classify IMDB movie reviews as **positive** or **negative**, using PyTorch and Hugging Face Transformers.

This project takes the classic IMDB sentiment task and walks through the full deep-learning workflow end to end: cleaning the review text, tokenizing it into the input format BERT expects, fine-tuning `bert-base-uncased` for binary classification, and evaluating the result with standard metrics.

> Status: work in progress. Full run results are added after the training milestone.

## What it demonstrates

- Fine-tuning a transformer (`bert-base-uncased`) for a downstream binary-classification task.
- Turning raw text into BERT inputs: `input_ids` and `attention_mask` via `BertTokenizer`.
- A clean PyTorch training loop (AdamW optimizer) with a held-out evaluation split.
- Reporting honest metrics: accuracy, precision, recall, and F1.

## Project layout

```
src/bert_imdb_sentiment/
  config.py         # paths + hyperparameters in one place
  utils.py          # seeding, device selection, console setup
  preprocessing.py  # optional spaCy cleaning + label mapping
  data.py           # tokenizing reviews -> DataLoaders + train/test split
  model.py          # build / load the classification model
  train.py          # fine-tuning loop + save
  evaluate.py       # accuracy / precision / recall / F1
  predict.py        # run a saved model on new reviews
  cli.py            # command-line entry point
data/sample/        # a small, balanced sample so the pipeline runs out of the box
tests/              # a tiny-slice smoke test of the whole pipeline
```

## Dataset

The full dataset is the [IMDB 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) dataset (50,000 labeled reviews). It is not committed to this repository; download it separately and point the tools at it. A small balanced sample (`data/sample/imdb_sample.csv`) is included so you can run the pipeline immediately without the download.

## Getting started

Full setup and usage instructions are added in a later milestone. The project is packaged with a `bert-imdb` command exposing `preprocess`, `train`, `evaluate`, and `predict` subcommands.

## License

To be added before publication.
