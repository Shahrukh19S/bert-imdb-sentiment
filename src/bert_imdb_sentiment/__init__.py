"""bert_imdb_sentiment - fine-tune BERT for IMDB movie-review sentiment classification.

This package organizes the sentiment-classification training workflow into small, focused modules:

    config        - one place for paths and hyperparameters
    utils         - reproducibility (seeding), device selection, console setup
    preprocessing - optional spaCy text cleaning + label mapping
    data          - tokenizing reviews into BERT inputs and building DataLoaders
    model         - building / loading the BertForSequenceClassification model
    train         - the fine-tuning loop (AdamW) and saving the trained model
    evaluate      - accuracy / precision / recall / F1 on a held-out test set
    predict       - running a saved model on new, unseen reviews
    cli           - a small command-line interface tying the pieces together

Everything is driven from the command line via `bert-imdb <subcommand>`.
"""

__version__ = "0.1.0"
