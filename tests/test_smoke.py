"""A fast smoke test: run the whole train -> evaluate pipeline on a tiny slice.

This does not check model quality (a handful of reviews and one epoch cannot teach much). It checks
that every piece is wired together and that evaluation returns the expected, sane metrics. It runs
with --no-clean so it needs neither the spaCy model nor much time.
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

from bert_imdb_sentiment.config import Config  # the run settings we build a tiny version of
from bert_imdb_sentiment.evaluate import evaluate  # scores the saved model on the test split
from bert_imdb_sentiment.train import train  # fine-tunes and saves the model


def _tiny_config(model_dir) -> Config:
    """A minimal config: a few reviews, one epoch, short sequences, no spaCy cleaning."""
    cfg = Config()
    cfg.n_reviews = 40      # a small balanced slice of the bundled sample (20 positive / 20 negative)
    cfg.clean = False       # skip spaCy so the test needs no model download and stays fast
    cfg.max_len = 64        # short sequences keep it quick and low-memory
    cfg.max_epochs = 1      # one epoch is enough to exercise the training loop
    cfg.batch_size = 4
    cfg.model_dir = model_dir  # save the tiny model under a temp dir, not the repo's models/
    return cfg


def test_train_and_evaluate_pipeline(tmp_path):
    """Training then evaluating on a tiny slice should return finite metrics in [0, 1]."""
    cfg = _tiny_config(tmp_path)
    train(cfg)                 # fine-tune and save to tmp_path
    metrics = evaluate(cfg)    # reload and score the held-out test split

    # every metric should be present and a valid fraction
    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in metrics, f"missing metric: {key}"
        assert 0.0 <= metrics[key] <= 1.0, f"{key} out of range: {metrics[key]}"
