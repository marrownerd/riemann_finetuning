from __future__ import annotations

from collections.abc import Iterable

import torch


def encode_batch(tokenizer, examples: Iterable[dict], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    texts = [example["sentence"] for example in examples]
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {name: tensor.to(device) for name, tensor in encoded.items()}
