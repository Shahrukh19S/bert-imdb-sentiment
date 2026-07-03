"""Command-line interface: `bert-imdb <preprocess|train|evaluate|predict>`.

Heavy imports (torch, transformers) are done lazily inside each branch so that running
`bert-imdb --help` stays instant and does not import the deep-learning stack.
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import argparse  # builds the command-line argument parser
import os  # set an environment variable that quiets a Windows-only Hugging Face cache warning
from pathlib import Path  # for path-type CLI arguments

from .config import Config  # the settings object every subcommand fills in
from .utils import configure_stdout  # force UTF-8 output so the console never crashes on odd text


def _add_common(parser: argparse.ArgumentParser) -> None:
    """Attach the options shared by every subcommand (data source + core knobs)."""
    parser.add_argument("--data", type=str, default=None, help="path to a reviews CSV (columns: review,sentiment)")
    parser.add_argument("--n-reviews", type=int, default=None, help="use only N reviews (after --offset)")
    parser.add_argument("--offset", type=int, default=None, help="skip the first N rows (e.g. to score unseen data)")
    parser.add_argument("--max-len", type=int, default=None, help="max tokens per review")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--no-clean", action="store_true", help="skip spaCy text cleaning (use raw text)")
    parser.add_argument("--fp16", action="store_true", help="use mixed precision on CUDA (saves VRAM)")


def _config_from_args(args: argparse.Namespace) -> Config:
    """Start from defaults and override only the fields the user actually passed on the command line."""
    cfg = Config()
    if args.data is not None:
        cfg.data_path = Path(args.data)
    if args.n_reviews is not None:
        cfg.n_reviews = args.n_reviews
    if args.offset is not None:
        cfg.offset = args.offset
    if args.max_len is not None:
        cfg.max_len = args.max_len
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seed is not None:
        cfg.seed = args.seed
    if getattr(args, "epochs", None) is not None:     # only the train subcommand defines --epochs
        cfg.max_epochs = args.epochs                   # --epochs sets the early-stopping upper bound
    if getattr(args, "patience", None) is not None:   # only the train subcommand defines --patience
        cfg.patience = args.patience
    if getattr(args, "lr", None) is not None:         # only the train subcommand defines --lr
        cfg.learning_rate = args.lr
    cfg.clean = not args.no_clean       # cleaning is on by default; --no-clean turns it off
    cfg.use_fp16 = args.fp16
    cfg.eval_all = getattr(args, "all", False)  # only the evaluate subcommand defines --all
    return cfg


def _build_parser() -> argparse.ArgumentParser:
    """Construct the top-level parser and its four subcommands."""
    parser = argparse.ArgumentParser(prog="bert-imdb", description="Fine-tune BERT for IMDB sentiment.")
    sub = parser.add_subparsers(dest="command", required=True)

    _add_common(sub.add_parser("preprocess", help="clean reviews and print a quick summary"))

    p_train = sub.add_parser("train", help="fine-tune BERT (early stopping) and save the best model")
    _add_common(p_train)
    p_train.add_argument("--epochs", type=int, default=None, help="max epochs (early stopping may stop sooner)")
    p_train.add_argument("--patience", type=int, default=None, help="early-stopping patience in epochs")
    p_train.add_argument("--lr", type=float, default=None, help="learning rate")

    p_eval = sub.add_parser("evaluate", help="evaluate the saved model")
    _add_common(p_eval)
    p_eval.add_argument("--all", action="store_true",
                        help="score every loaded review instead of the test split (use with --offset)")

    p_pred = sub.add_parser("predict", help="predict sentiment for one or more reviews")
    _add_common(p_pred)
    p_pred.add_argument("--text", action="append", default=None, help="a review to classify (repeatable)")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point registered as the `bert-imdb` console command in pyproject.toml."""
    configure_stdout()
    # Quiet a Windows-only Hugging Face warning about symlink support (caching still works without it).
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    args = _build_parser().parse_args(argv)
    cfg = _config_from_args(args)

    if args.command == "preprocess":
        from .preprocessing import add_cleaned_column, load_reviews

        df = add_cleaned_column(load_reviews(cfg.data_path, cfg.n_reviews), clean=cfg.clean)
        print(f"rows: {len(df)} | clean={cfg.clean}")
        print("example cleaned review:", df["cleaned_review"].iloc[0][:80])
    elif args.command == "train":
        from .train import train

        train(cfg)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(cfg)
    elif args.command == "predict":
        from .predict import predict_texts

        # Fall back to two illustrative reviews when the user passes no --text.
        texts = args.text or [
            "An absolute masterpiece, I loved every minute of it.",
            "A boring, poorly acted waste of time.",
        ]
        for text, label in zip(texts, predict_texts(cfg, texts)):
            print(f"[{label}] {text[:70]}")
