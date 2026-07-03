"""Central configuration: file paths and model hyperparameters in one place.

Keeping every tunable in a single dataclass means an experiment is fully described by one
object, and the command-line interface can override any field without the modules that use
them needing to know where the value came from.
"""

from __future__ import annotations  # lets us write `int | None` style type hints on Python 3.10

from dataclasses import dataclass  # decorator that turns a class into a typed settings container
from pathlib import Path  # object-oriented, cross-platform filesystem paths

# Repo root is two levels up from this file:
#   <repo>/src/bert_imdb_sentiment/config.py  ->  <repo>/
# Deriving it from __file__ keeps paths correct no matter where the command is run from.
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    """All paths and hyperparameters for a training/evaluation run."""

    # --- data -----------------------------------------------------------------
    # Default is the small committed sample so the pipeline runs with no download.
    # Point this at the full dataset CSV for a real run.
    data_path: Path = REPO_ROOT / "data" / "sample" / "imdb_sample.csv"
    n_reviews: int | None = None  # cap the rows used (None = every row in data_path)
    offset: int = 0               # skip the first `offset` rows (e.g. to score truly unseen reviews)

    # --- model ----------------------------------------------------------------
    model_name: str = "bert-base-uncased"  # pre-trained checkpoint to fine-tune
    num_labels: int = 2                    # binary classification: negative (0) / positive (1)
    max_len: int = 256                     # tokens per review; 256 keeps memory within ~4 GB VRAM

    # --- training -------------------------------------------------------------
    seed: int = 42
    batch_size: int = 4          # small batch keeps GPU memory low (suited to small-VRAM cards)
    learning_rate: float = 3e-5  # standard fine-tuning learning rate for BERT
    max_epochs: int = 6          # upper bound on epochs; early stopping usually stops sooner
    patience: int = 2            # stop if validation loss does not improve for this many epochs
    test_size: float = 0.2       # fraction held out as the final test set (never seen during training)
    val_size: float = 0.2        # fraction of the remaining data used as the early-stopping validation set

    # --- behavior toggles -----------------------------------------------------
    clean: bool = True      # apply spaCy stop-word/punctuation cleaning before tokenizing
    use_fp16: bool = False  # mixed precision on CUDA (saves VRAM); the trainer may enable it
    eval_all: bool = False  # evaluate on the whole loaded slice instead of the held-out test split

    # --- output ---------------------------------------------------------------
    model_dir: Path = REPO_ROOT / "models"
    model_subdir: str = "bert-imdb"  # saved model + tokenizer live under models/bert-imdb/

    @property
    def model_path(self) -> Path:
        """Directory where the fine-tuned model and tokenizer are saved/loaded."""
        return self.model_dir / self.model_subdir
