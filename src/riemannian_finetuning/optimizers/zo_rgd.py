from __future__ import annotations

import torch

from riemannian_finetuning.models.forward_only import ForwardOnlyAdapter, LossFn


class ZORGD:
    def __init__(self, adapter: ForwardOnlyAdapter, learning_rate: float, epsilon: float) -> None:
        self.adapter = adapter
        self.learning_rate = learning_rate
        self.epsilon = epsilon

    @torch.no_grad()
    def step(self, batch: dict[str, torch.Tensor], loss_fn: LossFn) -> float:
        directions, bias_direction = self.adapter.sample_directions()
        scalar = self.adapter.evaluate_pair(batch, loss_fn, self.epsilon, directions, bias_direction)
        self.adapter.apply_rgd_step(directions, scalar, self.learning_rate, bias_direction)
        return scalar


class ZORGDS:
    def __init__(
        self,
        adapter: ForwardOnlyAdapter,
        learning_rate: float,
        epsilon: float,
        beta: float = 0.9,
    ) -> None:
        if not 0 <= beta < 1:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        self.adapter = adapter
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.beta = beta
        self.carried_scalar: float | None = None

    @torch.no_grad()
    def step(self, batch: dict[str, torch.Tensor], loss_fn: LossFn) -> float:
        directions, bias_direction = self.adapter.sample_directions()
        scalar = self.adapter.evaluate_pair(batch, loss_fn, self.epsilon, directions, bias_direction)

        if self.carried_scalar is None:
            smoothed_by_block: dict[str, float] = {}
            previous = scalar
            for name in self.adapter.blocks:
                previous = self.beta * previous + (1.0 - self.beta) * scalar
                smoothed_by_block[name] = previous
            self.carried_scalar = previous
        else:
            smoothed_by_block = {}
            previous = self.carried_scalar
            for name in self.adapter.blocks:
                previous = self.beta * previous + (1.0 - self.beta) * scalar
                smoothed_by_block[name] = previous
            self.carried_scalar = previous

        for name, block in self.adapter.blocks.items():
            tangent = -self.learning_rate * smoothed_by_block[name] * directions[name]
            block.retract_step(tangent)
            self.adapter._parameter_by_name(name).copy_(block.weight)
        for name, base in self.adapter.biases.items():
            new_value = base - self.learning_rate * scalar * bias_direction[name]
            self.adapter.biases[name] = new_value.detach().clone()
            self.adapter._parameter_by_name(name).copy_(new_value)
        return scalar
