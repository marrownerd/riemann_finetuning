from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ThinSVD:
    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor


def thin_svd(x: torch.Tensor) -> ThinSVD:
    if x.ndim != 2:
        raise ValueError("fixed-rank manifold matrices must be two-dimensional")
    u, s, vh = torch.linalg.svd(x.detach().float(), full_matrices=False)
    return ThinSVD(u=u, s=s, vh=vh)


def tangent_project(x: torch.Tensor, z: torch.Tensor, rank: int | None = None) -> torch.Tensor:
    if x.shape != z.shape:
        raise ValueError(f"shape mismatch: x={tuple(x.shape)}, z={tuple(z.shape)}")
    if rank is not None and (rank < 1 or rank > min(x.shape)):
        raise ValueError("rank must satisfy 1 <= rank <= min(shape)")
    decomposition = thin_svd(x)
    if rank is None:
        singular_values = decomposition.s
        tol = max(x.shape) * torch.finfo(singular_values.dtype).eps * (singular_values[0] if singular_values.numel() else 0)
        rank = int(torch.sum(singular_values > tol).item())
        if rank < 1:
            rank = 1
    u = decomposition.u[:, :rank]
    v = decomposition.vh[:rank, :].transpose(0, 1)
    z32 = z.detach().float()
    projected = u @ (u.transpose(0, 1) @ z32)
    projected = projected + z32 @ v @ v.transpose(0, 1)
    projected = projected - u @ (u.transpose(0, 1) @ z32 @ v @ v.transpose(0, 1))
    return projected.to(dtype=z.dtype)


def truncated_svd_retraction(
    x: torch.Tensor,
    tangent: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    if x.shape != tangent.shape:
        raise ValueError("retraction inputs must have identical shapes")
    if rank < 1 or rank > min(x.shape):
        raise ValueError("rank must satisfy 1 <= rank <= min(shape)")
    u, s, vh = torch.linalg.svd((x + tangent).detach().float(), full_matrices=False)
    result = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
    return result.to(dtype=x.dtype)


def is_rank_at_most(x: torch.Tensor, rank: int, tol: float = 1e-7) -> bool:
    s = torch.linalg.svdvals(x.detach().float())
    if s.numel() <= rank:
        return True
    return bool(torch.all(s[rank:] <= tol).item())


class FixedRankBlock:
    def __init__(
        self,
        matrix: torch.Tensor,
        rank: int,
        init_scale: float = 1e-6,
        generator: torch.Generator | None = None,
    ) -> None:
        if matrix.ndim != 2:
            raise ValueError("FixedRankBlock requires a 2D parameter matrix")
        self.rank = rank
        self.shape = tuple(matrix.shape)
        self.base = matrix.detach().clone()
        self.update = self._initialize_update(init_scale, generator).to(matrix.dtype)

    def _initialize_update(
        self,
        init_scale: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        m, n = self.shape
        if generator is None:
            a = torch.randn(m, self.rank, dtype=torch.float32, device=self.base.device)
            b = torch.randn(n, self.rank, dtype=torch.float32, device=self.base.device)
        else:
            a = torch.randn(m, self.rank, dtype=torch.float32, device=self.base.device, generator=generator)
            b = torch.randn(n, self.rank, dtype=torch.float32, device=self.base.device, generator=generator)
        u, _ = torch.linalg.qr(a, mode="reduced")
        v, _ = torch.linalg.qr(b, mode="reduced")
        return init_scale * (u @ v.transpose(0, 1))

    @property
    def weight(self) -> torch.Tensor:
        return self.base + self.update

    def tangent_direction(self, ambient_direction: torch.Tensor) -> torch.Tensor:
        projected = tangent_project(self.update, ambient_direction, rank=self.rank)
        norm = torch.linalg.vector_norm(projected)
        if not torch.isfinite(norm) or norm <= 0:
            raise RuntimeError("tangent probe has a zero or non-finite norm")
        return (projected / norm * (self.shape[0] * self.shape[1]) ** 0.5).to(ambient_direction.dtype)

    def retract_step(self, tangent_step: torch.Tensor) -> None:
        self.update = truncated_svd_retraction(self.update, tangent_step, self.rank)
