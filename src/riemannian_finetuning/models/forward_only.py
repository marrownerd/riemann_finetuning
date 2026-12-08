from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable

import torch

from riemannian_finetuning.manifolds.fixed_rank import FixedRankBlock


LossFn = Callable[[torch.nn.Module, dict[str, torch.Tensor]], torch.Tensor]


class ForwardOnlyAdapter:
    def __init__(
        self,
        model: torch.nn.Module,
        rank: int,
        init_scale: float = 1e-6,
    ) -> None:
        self.model = model
        self.rank = rank
        self.blocks: OrderedDict[str, FixedRankBlock] = OrderedDict()
        self.biases: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._bias_bases: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._param_names: set[str] = set()

        seen_storage: set[tuple[int, int, int, int]] = set()
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            key = (parameter.untyped_storage().data_ptr(), parameter.storage_offset(), parameter.shape.numel(), parameter.element_size())
            if parameter.ndim == 2 and key not in seen_storage:
                effective_rank = min(rank, *parameter.shape)
                if effective_rank < 1:
                    continue
                self.blocks[name] = FixedRankBlock(parameter.detach(), effective_rank, init_scale)
                seen_storage.add(key)
                self._param_names.add(name)
            elif parameter.ndim == 1 and key not in seen_storage:
                self.biases[name] = parameter.detach().clone()
                self._bias_bases[name] = parameter.detach().clone()
                seen_storage.add(key)
                self._param_names.add(name)

        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def _parameter_by_name(self, name: str) -> torch.nn.Parameter:
        for candidate_name, parameter in self.model.named_parameters():
            if candidate_name == name:
                return parameter
        raise KeyError(name)

    def _apply_positive(self, directions: dict[str, torch.Tensor], epsilon: float, bias_direction: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, block in self.blocks.items():
                parameter = self._parameter_by_name(name)
                parameter.copy_(block.weight + epsilon * directions[name])
            for name, base in self.biases.items():
                parameter = self._parameter_by_name(name)
                parameter.copy_(base + epsilon * bias_direction[name])

    def _apply_negative(self, directions: dict[str, torch.Tensor], epsilon: float, bias_direction: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, block in self.blocks.items():
                parameter = self._parameter_by_name(name)
                parameter.copy_(block.weight - epsilon * directions[name])
            for name, base in self.biases.items():
                parameter = self._parameter_by_name(name)
                parameter.copy_(base - epsilon * bias_direction[name])

    def restore(self) -> None:
        with torch.no_grad():
            for name, block in self.blocks.items():
                self._parameter_by_name(name).copy_(block.weight)
            for name, base in self.biases.items():
                self._parameter_by_name(name).copy_(base)

    def sample_directions(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        directions: dict[str, torch.Tensor] = {}
        bias_direction: dict[str, torch.Tensor] = {}
        for name, block in self.blocks.items():
            parameter = self._parameter_by_name(name)
            ambient = torch.randn(block.shape, device=parameter.device, dtype=torch.float32)
            directions[name] = block.tangent_direction(ambient)
        for name, base in self.biases.items():
            bias_direction[name] = torch.randn(base.shape, device=base.device, dtype=base.dtype)
        return directions, bias_direction

    def evaluate_pair(
        self,
        batch: dict[str, torch.Tensor],
        loss_fn: LossFn,
        epsilon: float,
        directions: dict[str, torch.Tensor],
        bias_direction: dict[str, torch.Tensor],
    ) -> float:
        self._apply_positive(directions, epsilon, bias_direction)
        plus = loss_fn(self.model, batch)
        if isinstance(plus, torch.Tensor):
            plus = float(plus.detach().float().item())

        self._apply_negative(directions, epsilon, bias_direction)
        minus = loss_fn(self.model, batch)
        if isinstance(minus, torch.Tensor):
            minus = float(minus.detach().float().item())

        self.restore()
        return (plus - minus) / (2.0 * epsilon)

    def apply_rgd_step(
        self,
        directions: dict[str, torch.Tensor],
        scalar: float,
        learning_rate: float,
        bias_direction: dict[str, torch.Tensor],
        smoothed_scalar: float | None = None,
    ) -> None:
        for name, block in self.blocks.items():
            block.update = block.update.clone()
            tangent = -learning_rate * scalar * directions[name]
            block.retract_step(tangent)
            self._parameter_by_name(name).copy_(block.weight)
        for name, base in self.biases.items():
            new_value = base - learning_rate * scalar * bias_direction[name]
            self.biases[name] = new_value.detach().clone()
            self._parameter_by_name(name).copy_(new_value)

    def state_dict(self) -> dict[str, object]:
        return {
            "blocks": {name: block.update.detach().cpu() for name, block in self.blocks.items()},
            "biases": {name: value.detach().cpu() for name, value in self.biases.items()},
            "rank": self.rank,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        block_state = state["blocks"]
        bias_state = state["biases"]
        for name, block in self.blocks.items():
            block.update = block_state[name].to(block.update.device, dtype=block.update.dtype).clone()
            self._parameter_by_name(name).copy_(block.weight)
        for name, value in self.biases.items():
            loaded = bias_state[name].to(value.device, dtype=value.dtype).clone()
            self.biases[name] = loaded
            self._bias_bases[name] = loaded.clone()
            self._parameter_by_name(name).copy_(loaded)
