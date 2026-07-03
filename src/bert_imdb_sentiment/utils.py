"""Small cross-cutting helpers: console encoding, reproducibility, and device selection."""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import os  # set the PYTHONHASHSEED environment variable for reproducibility
import random  # Python's built-in RNG (seeded below)
import sys  # access stdout/stderr to force UTF-8 encoding

import numpy as np  # numerical arrays; its global RNG is seeded too
import torch  # deep-learning framework; seeds its CPU/CUDA RNGs and selects the device


def configure_stdout() -> None:
    """Force UTF-8 on stdout/stderr so printing never crashes on odd characters.

    On Windows the default console encoding is cp1252, which raises UnicodeEncodeError
    when asked to print characters found in review text or tokenizer output. Reconfiguring
    the streams to UTF-8 (replacing anything unmappable) keeps the CLI robust.
    """
    for stream in (sys.stdout, sys.stderr):
        # reconfigure() exists on the TextIOWrapper Python attaches to the console.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def set_seed(seed: int) -> None:
    """Seed every random-number source we rely on, so a run is reproducible.

    Covers Python's `random`, NumPy, and PyTorch (CPU and CUDA). Setting PYTHONHASHSEED is
    included for completeness (it only affects freshly started interpreter processes).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the CUDA device when a GPU is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
