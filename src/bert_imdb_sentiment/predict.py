"""Run a saved model on new, unseen reviews and return their predicted sentiments."""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

import pandas as pd  # to reuse the same cleaning helper, which operates on a DataFrame
import torch  # forward pass with gradients disabled

from .config import Config  # run settings (model path, cleaning, max_len, ...)
from .data import load_tokenizer  # tokenizer saved alongside the model
from .model import load_model  # load the fine-tuned model
from .preprocessing import INVERSE_LABEL_MAP, add_cleaned_column  # int label -> "positive"/"negative"
from .utils import get_device  # CPU/GPU selection


@torch.no_grad()  # inference only: no gradients
def predict_texts(cfg: Config, texts: list[str]) -> list[str]:
    """Predict sentiment ("positive"/"negative") for each review in `texts`.

    The reviews are cleaned the same way as during training (when cfg.clean is set) so the model
    sees inputs in the same form it was trained on.
    """
    device = get_device()
    tokenizer = load_tokenizer(str(cfg.model_path))
    model = load_model(cfg.model_path, device)
    model.eval()

    # Apply the same optional cleaning step used in training, via the shared helper.
    df = add_cleaned_column(pd.DataFrame({"review": list(texts)}), clean=cfg.clean)
    encoded = tokenizer(
        df["cleaned_review"].tolist(),
        padding=True,
        truncation=True,
        max_length=cfg.max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    logits = model(input_ids, attention_mask=attention_mask).logits
    pred_ids = logits.argmax(dim=1).cpu().tolist()  # highest-scoring class per review
    return [INVERSE_LABEL_MAP[i] for i in pred_ids]  # map integer predictions back to label strings
