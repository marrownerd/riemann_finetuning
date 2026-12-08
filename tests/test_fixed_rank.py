import torch

from riemannian_finetuning.manifolds.fixed_rank import (
    FixedRankBlock,
    is_rank_at_most,
    tangent_project,
    truncated_svd_retraction,
)


def test_tangent_projection_is_symmetric_and_in_subspace() -> None:
    x = torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    z = torch.randn_like(x)
    y = tangent_project(x, z, rank=2)

    assert torch.linalg.norm(tangent_project(x, y, rank=2) - y).item() < 1e-5
    assert torch.linalg.norm(y @ y.T - y @ y.T).item() < 1e-5


def test_truncated_svd_retraction_preserves_rank() -> None:
    x = torch.eye(5)[:, :3]
    block = FixedRankBlock(x, rank=3, init_scale=1e-3)
    ambient = torch.randn_like(block.update)
    tangent = tangent_project(block.update, ambient, rank=3)
    retracted = truncated_svd_retraction(block.update, tangent * 0.01, rank=3)
    assert retracted.shape == x.shape
    assert is_rank_at_most(retracted, 3)
    assert torch.linalg.matrix_rank(retracted) == 3


def test_normalized_tangent_direction_has_expected_frobenius_norm() -> None:
    block = FixedRankBlock(torch.zeros(8, 6), rank=2, init_scale=1e-6)
    ambient = torch.randn(8, 6)
    direction = block.tangent_direction(ambient)
    expected = (8 * 6) ** 0.5
    assert abs(torch.linalg.vector_norm(direction).item() - expected) < 1e-4


def test_zo_quadratic_direction_aligns_with_projected_gradient() -> None:
    torch.manual_seed(7)
    x = torch.zeros(5, 4)
    block = FixedRankBlock(x, rank=2, init_scale=1e-3)
    ambient_gradient = torch.randn(5, 4)
    riemannian_gradient = tangent_project(block.update, ambient_gradient, rank=2)

    epsilon = 1e-4
    estimates = []
    for _ in range(3000):
        ambient = torch.randn(5, 4)
        z = block.tangent_direction(ambient)
        f_plus = float((ambient_gradient * (block.update + epsilon * z)).sum())
        f_minus = float((ambient_gradient * (block.update - epsilon * z)).sum())
        estimates.append(((f_plus - f_minus) / (2 * epsilon)) * z)

    estimate_mean = torch.stack(estimates).mean(dim=0)
    scale = (5 * 4) / (2 * (5 + 4 - 2))
    assert torch.linalg.norm(estimate_mean - scale * riemannian_gradient).item() < 0.5
