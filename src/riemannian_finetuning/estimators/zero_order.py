from __future__ import annotations

from typing import Callable

import torch


@torch.no_grad()
def tangent_two_point_scalar(
    loss_at_plus: Callable[[], torch.Tensor] | float,
    loss_at_minus: Callable[[], torch.Tensor] | float,
    epsilon: float,
) -> float:
    plus = loss_at_plus() if callable(loss_at_plus) else loss_at_plus
    minus = loss_at_minus() if callable(loss_at_minus) else loss_at_minus
    if isinstance(plus, torch.Tensor):
        plus = float(plus.detach().float().item())
    if isinstance(minus, torch.Tensor):
        minus = float(minus.detach().float().item())
    return (plus - minus) / (2.0 * epsilon)


@torch.no_grad()
def gaussian_probe(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)
