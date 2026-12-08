# Paper notes

- Source: https://arxiv.org/abs/2611.10792
- Method: zeroth-order Riemannian optimization on fixed-rank matrix manifolds.
- Optimizers: ZO-RGD and ZO-RGD-S.
- Core geometric pieces:
  1. fixed-rank manifold;
  2. tangent projection;
  3. normalized tangent zero-order estimator;
  4. two-pass directional objective evaluation;
  5. truncated-SVD retraction.
- Important implementation checks:
  - parameterization invariance;
  - alignment with Riemannian gradient in expectation;
  - rank is preserved after retraction;
  - no factor-scaling ambiguity;
