```@meta
CurrentModule = GWBackgroundInference
```

# Noise models and shot-noise variants

This page explains what `GWBackgroundInference` computes when you score a
cross-power data vector, why there are several noise variants, and how the
faster ones are derived from the full model. Each variant is either an exact
rearrangement of the Gaussian density or a controlled approximation, and the
sections below say which.

## The Gaussian model

For every counted detector pair and frequency bin, the data vector ``d`` holds
the cross power estimate, in pair-major order (see [`observation_vector`](@ref)).
It has ``n`` entries. The likelihood is Gaussian,

```math
-2\,\ell(\Lambda) = (d-\mu)^{\mathsf T}\,\Sigma^{-1}\,(d-\mu)
+ \log\det\Sigma + n\log 2\pi ,
```

where ``\Lambda`` is the vector of hyperparameters, ``\mu(\Lambda)`` is the
expected cross power and ``\Sigma(\Lambda)`` is the covariance. The covariance
has two physical parts:

```math
\Sigma(\Lambda) = N + S(\Lambda).
```

* ``N`` is the detector noise. It is diagonal, does not depend on ``\Lambda``,
  and is built once from the detector power spectral densities.
* ``S(\Lambda)`` is the astrophysical shot noise. A finite number of mergers in
  the observation time ``T`` makes the intensity fluctuate around its mean.
  By Campbell's theorem the connected covariance is the product of an overlap
  tensor ``\Gamma`` and the intensity second moment ``M``,

  ```math
  S_{(p,f),(p',f')} \;\propto\; \frac{1}{T}\,
  \Gamma_{p f,\,p' f'}\; M_{f f'}(\Lambda).
  ```

  The code evaluates ``\Gamma`` as
  ``\Gamma^{II} + (\Gamma^{QQ}+\Gamma^{UU})/71 + (69/71)\,\Gamma^{VV}`` for
  isotropically oriented quadrupoles.

Choosing a noise model means choosing how much of ``S(\Lambda)`` you keep.

## Linear structure in the redshift nodes

Every variant relies on one structural fact about a [`CatalogModel`](@ref).
The model integrates over redshift with ``K`` quadrature nodes, and everything
that depends on the hyperparameters enters through per-node weights. Write
``a_k(\Lambda)`` for the node weights of the mean (the Phinney kernel
including the rate and cosmology) and ``v_k(\Lambda)`` for the node weights of
the second moment (``a_k`` times the squared distance ratio). Then

```math
\mu(\Lambda) = \sum_{k=1}^{K} a_k(\Lambda)\, F_k = F\,a(\Lambda),
\qquad
S(\Lambda) = \sum_{k=1}^{K} v_k(\Lambda)\, S_k .
```

The columns ``F_k`` and the matrices ``S_k`` are fixed once the catalog, the
frequency grid and the detectors are fixed. Each ``S_k`` is positive
semi-definite, and ``v_k \ge 0``, so ``S(\Lambda)`` is positive semi-definite
for every ``\Lambda``. The faster variants precompute ``F_k`` and ``S_k`` once and
only recombine them at each proposal.

This holds when the intrinsic average over catalog events does not depend on
``\Lambda``. This is the case for `UniformWeights()`, where the average
spectrum and the second moment of the events are constants. With a
`Reweighting`, the mean is ``\sum_{k,i} a_k(\Lambda)\, w_i(\Lambda)\, s_{ik}``,
which is bilinear in two ``\Lambda``-dependent vectors, so ``F`` is no longer a
constant matrix.

## Detector noise only: `DetectorNoise`

With ``S = 0`` the covariance is the constant diagonal matrix ``N``. The score
costs ``O(n)`` per proposal after evaluating the mean. This is exact if shot
noise is negligible, and it is the baseline the other variants build on.

## Full shot noise: `ShotNoise.Full()`

`ShotNoise.Full()` is the default. At each proposal it builds the dense
``n\times n`` matrix ``S(\Lambda)`` from the second moment, adds ``N``, and
factorizes the result. It is the reference for the other variants.

```math
\text{cost per proposal} \sim O(n^2)\ \text{(build)} + O(n^3)\ \text{(Cholesky)}.
```

Because the Cholesky factor changes with ``\Lambda``, the full model also works
with importance weights over intrinsic samples.

## Fixed shot noise: `ShotNoise.Fixed(model, Λ₀)`

Fixed shot noise evaluates the dense covariance once at a reference population
``\Lambda_0`` and keeps it, so the likelihood is

```math
-2\,\ell_{\rm fixed}(\Lambda) = (d-\mu(\Lambda))^{\mathsf T}\,\Sigma_0^{-1}\,(d-\mu(\Lambda))
+ \log\det\Sigma_0 + n\log 2\pi,
\qquad \Sigma_0 = \Sigma(\Lambda_0).
```

The mean, the total merger rate and the importance ESS still follow the
proposal. Only the covariance is frozen, and it is factorized once.

**This is a different model, not an exact speedup.** Freezing ``\Sigma`` drops two
things:

* the ``\Lambda``-dependence of ``\log\det\Sigma`` and of the quadratic form
  through ``\Sigma``, and
* the covariance part of the Fisher information,

  ```math
  F_{ij}=\partial_i\mu^{\mathsf T}\Sigma^{-1}\partial_j\mu
  +\tfrac12\operatorname{tr}\!\big(\Sigma^{-1}\partial_i\Sigma\,\Sigma^{-1}\partial_j\Sigma\big).
  ```

The estimating equation ``\partial\mu^{\mathsf T}\Sigma_0^{-1}(d-\mu)`` has zero
mean at the true ``\Lambda`` for any ``\Sigma_0``, so the fit is still consistent.
But the posterior is a quasi-likelihood. Its width is correct only when
``\Sigma_0`` is close to ``\Sigma(\Lambda_{\rm true})``. In general the true
variance of the estimator is the sandwich ``A^{-1}BA^{-1}`` with

```math
A=\partial\mu^{\mathsf T}\Sigma_0^{-1}\partial\mu,\qquad
B=\partial\mu^{\mathsf T}\Sigma_0^{-1}\,\Sigma_{\rm true}\,\Sigma_0^{-1}\partial\mu ,
```

while the fixed posterior reports ``A^{-1}``. If the shot noise is comparable to
the detector noise and scales with a parameter you infer, such as the rate, the
posterior can be too narrow by a factor of a few away from ``\Lambda_0``. Use it
when shot noise is small across the posterior, or iterate ``\Lambda_0`` to the
posterior and check that the width does not change.

## Projected shot noise: `ShotNoise.Projected(model, Λ₀; rank = r)`

Projected shot noise keeps the ``\Lambda``-dependence of the shot covariance but
only in a low-dimensional subspace.

**Basis.** Whiten the shot covariance by the detector noise,
``\tilde S = N^{-1/2}\,S\,N^{-1/2}``, and take the eigenvectors ``U`` (an
``n\times r`` matrix) of the largest ``r`` eigenvalues of ``\tilde S(\Lambda_0)``.
Let ``P = UU^{\mathsf T}``.

**Reduced matrices.** The projection of ``\tilde S`` onto the basis is

```math
B(\Lambda) = U^{\mathsf T}\tilde S(\Lambda)\,U
= \sum_{k=1}^{K} v_k(\Lambda)\, \big(U^{\mathsf T}\tilde S_k U\big).
```

The ``K`` matrices ``U^{\mathsf T}\tilde S_k U`` are ``r\times r`` and computed
once. At each proposal the code only forms the weighted sum of ``K`` small
matrices.

**Model.** The approximated covariance is

```math
\Sigma_r = N^{1/2}\,\big(I + U B U^{\mathsf T}\big)\,N^{1/2}.
```

This matrix is block diagonal in ``\operatorname{span}(U)`` and its orthogonal
complement. Define the whitened residual ``x = N^{-1/2}(d-\mu)`` and its
coordinates ``y = U^{\mathsf T}x`` in the basis. Then

```math
-2\,\ell_{\rm proj} = \underbrace{\lVert (I-P)\,x\rVert^2}_{\text{complement}}
+ \underbrace{y^{\mathsf T}(I+B)^{-1}y}_{\text{retained modes}}
+ \log\det(I+B) + \log\det N + n\log 2\pi .
```

With the Cholesky factorization ``I+B = L_K L_K^{\mathsf T}``, the middle term is
``\lVert L_K^{-1} y\rVert^2``.

**What is exact and what is approximate.**

* Given ``\Sigma_r``, the formula above is exact. It is not a further
  approximation. ``\Sigma_r`` is a valid covariance for any ``\Lambda``, because
  ``B \succeq 0``.
* Replacing ``\Sigma`` by ``\Sigma_r`` is the approximation. It sets
  ``(I-P)\tilde S(I-P)`` and the cross terms to zero. The shot noise in the
  discarded ``n-r`` directions is ignored, and the basis is frozen at
  ``\Lambda_0``, so the error also grows as ``\tilde S(\Lambda)`` drifts out of
  ``\operatorname{span}(U)``. To first order in small eigenvalues ``\lambda_j``
  of the discarded part, the error in ``-2\ell`` is of order
  ``\sum_j \lambda_j(\Lambda)``, the trace of the discarded shot covariance.
* At ``r = n`` it equals `ShotNoise.Full()` to rounding error.

Increase `rank` until the posterior stops changing, and check it away from
``\Lambda_0``. Cost per proposal is ``O(r^2K)`` for the reduced matrix and
``O(r^3)`` for its Cholesky factor, plus the compressed residual below.
`cov(d)` and `covariance(obs, m)` rebuild the dense covariance for diagnostics.

## QR compression of the mean

The mean ``\mu = Fa`` involves the ``n\times K`` matrix ``F``, and a naive
likelihood multiplies ``F`` by ``a`` and solves with a factor of ``\Sigma`` at
every proposal. When the covariance factor does not change with ``\Lambda``,
this work can be moved into a one-time preparation step.

Whiten by the fixed covariance factor ``\Sigma = LL^{\mathsf T}`` (a diagonal
for detector noise; the Cholesky factor for fixed noise; ``N^{1/2}`` followed by
the projection for projected noise). Let ``b = L^{-1}d`` and ``W = L^{-1}F``,
and take a QR factorization with ``Q = [Q_1\;Q_2]`` orthogonal,

```math
W = Q\begin{pmatrix} R \\ 0\end{pmatrix}.
```

Orthogonal matrices preserve the Euclidean norm, so

```math
\lVert b - Wa\rVert^2
= \lVert Q^{\mathsf T}(b-Wa)\rVert^2
= \lVert Q_1^{\mathsf T}b - Ra\rVert^2 + \lVert Q_2^{\mathsf T}b\rVert^2 .
```

The second term does not depend on ``a``, so it is a scalar computed once.
The first term costs ``O(K^2)`` per proposal instead of ``O(nK)``, and for a
dense covariance it removes the ``O(n^2)`` triangular solve. The identity needs
no assumption on the rank of ``W``.

Two numerical points follow from this derivation:

* The identity is exact, so the compressed score matches the direct score to
  rounding error, and gradients with `ForwardDiff` agree as well.
* The residual is computed as a difference of two vectors, not by expanding
  ``b^{\mathsf T}b - 2a^{\mathsf T}W^{\mathsf T}b + a^{\mathsf T}W^{\mathsf T}Wa``.
  Adjacent redshift nodes give nearly collinear columns, so ``W`` is badly
  conditioned. The expansion cancels catastrophically near the best fit, and
  forming ``W^{\mathsf T}W`` squares the condition number. QR does neither.

For projected noise, the same compression is applied to the complement of the
retained modes,

```math
W_\perp = (I-P)W,\quad b_\perp = (I-P)b,
```

and the retained modes use the stored matrices ``U^{\mathsf T}W`` and
``U^{\mathsf T}b``.

### When the compression applies

`gwbackground_turing_model` compresses automatically when both conditions hold.
Otherwise it falls back to evaluating the distribution directly.

1. **The whitening is independent of ``\Lambda``.** This is the case for detector
   noise, fixed shot noise, and the complement of the projected basis. It fails
   for `ShotNoise.Full()`, whose factor changes at every proposal.
2. **The response matrix ``F`` is independent of ``\Lambda``.** This requires
   `UniformWeights()`. With a `Reweighting` over intrinsic samples, the importance
   weights ``w_i(\Lambda)`` change the node spectra, so ``F`` would have to be
   rebuilt and refactorized at every proposal, which costs more than the direct
   evaluation. `ShotNoise.Projected` raises an `ArgumentError` for the same
   reason.

In practice this means that the compressed path is for inferring the redshift
evolution, the rate and the cosmology with a fixed intrinsic population. If you
sample intrinsic population parameters with importance weights, use `Full` or
`Fixed`, and the direct likelihood.

## Choosing a variant

| Variant | Covariance | Compression | Exact? | Use when |
|:--|:--|:--|:--|:--|
| `DetectorNoise` | ``N`` | yes (uniform weights) | exact if ``S\approx 0`` | shot noise negligible |
| `Full` | ``N + S(\Lambda)`` | no | reference | validation, importance weights |
| `Fixed(model, Λ₀)` | ``N + S(\Lambda_0)`` | yes (uniform weights) | quasi-likelihood | shot noise small across the posterior |
| `Projected(model, Λ₀; rank)` | ``\Sigma_r(\Lambda)`` | yes (uniform weights) | approximate, converges as ``r\to n`` | shot noise matters, uniform weights |

A reasonable workflow is to validate a faster variant against `Full` on a
handful of points spread over the prior, compare the log likelihood differences
across them, and only then switch to the faster variant for sampling.
