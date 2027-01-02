```@meta
CurrentModule = GWBackground
```

# Noise models and shot-noise variants

Even if you could remove all detector noise, two observations of the same
population would give different cross powers. Each observation contains a
different set of mergers. The resulting fluctuations are called *shot noise*.

The default, [`NoShotNoise`](@ref)`()`, includes detector noise only.
[`FullShotNoise`](@ref)`()` is the reference model for shot noise and updates its
covariance at every proposal. [`FixedShotNoise`](@ref)`(Λ₀)` holds it constant, and
[`ProjectedShotNoise`](@ref)`(Λ₀; rank)` updates it along a few selected directions in the data.
All shot-noise strategies subtype [`AbstractShotNoise`](@ref).

## The Gaussian model

For each detector pair, collect the measured cross powers ``X`` across counted
frequency bins. Stack the pairs one after another to get the data vector ``d`` with
``n`` entries using [`cross_correlation_vector`](@ref). See the
[measurement convention](inference.md#Physical-units-and-normalization) for the
relation to the overlap-normalized estimator.

Each time the sampler proposes a set of hyperparameters ``\Lambda``, the
model predicts a mean cross power ``\mu(\Lambda)``. For detectors ``a`` and
``b`` at frequency ``f``, the prediction is

```math
\mu_{ab}(f \mid \Lambda) = \Gamma_{ab}(f) S_h(f \mid \Lambda).
```

The Gaussian log likelihood measures how well this prediction fits the data.

```math
-2\,\ell(\Lambda) = (d-\mu)^{\mathsf T}\,\Sigma^{-1}\,(d-\mu)
+ \log\det\Sigma + n\log 2\pi ,
```

The first term measures the size of the residual ``d-\mu`` relative to the
noise. The log determinant accounts for how spread out the predictions are.
Both terms depend on the covariance ``\Sigma(\Lambda)``, which has two parts.

```math
\Sigma(\Lambda) = N + S(\Lambda).
```

**Detector noise** contributes ``N``. We build this diagonal matrix once
from the detector power spectral densities. It stays the same for every
population.

**Shot noise** contributes ``S(\Lambda)``. A single merger can contribute
to several frequency bins and detector pairs, so their fluctuations can be
correlated. For pairs ``p,p'`` and frequencies ``f,f'``, Campbell's theorem
gives the connected covariance

```math
S_{(p,f),(p',f')} \;\propto\; \frac{1}{T}\,
\Gamma_{p f,\,p' f'}\; M_{f f'}(\Lambda).
```

Here ``\Gamma`` describes the detector overlap and ``M`` is the second
moment of the intensity. The factor ``1/T`` tells us that a longer observation
averages over more mergers and reduces the shot noise. For isotropically
oriented quadrupoles, the code uses

```math
\Gamma = \Gamma^{II} + \frac{\Gamma^{QQ}+\Gamma^{UU}}{71}
+ \frac{69}{71}\,\Gamma^{VV}.
```

The weights come from the catalog's inclination model, [`QuadrupolarInclination`](@ref),
through [`inclination_moments`](@ref).

## Linear structure in the redshift nodes

The catalog algorithms approximate the integral over redshift by a
weighted sum over ``K`` redshifts, called *quadrature nodes*. With
[`MonteCarlo`](@ref), the average spectrum and second moment of the catalog
events at each node stay fixed as ``\Lambda`` changes.

This lets us separate the calculation into two steps. First, compute each
node's contribution to the mean (``F_k``) and shot covariance (``S_k``)
for the chosen catalog, frequency grid and detectors. Then, at each proposal,
combine these contributions using new weights.

```math
\mu(\Lambda) = \sum_{k=1}^{K} a_k(\Lambda)\, F_k = F\,a(\Lambda),
\qquad
S(\Lambda) = \sum_{k=1}^{K} v_k(\Lambda)\, S_k .
```

The mean uses weights ``a_k(\Lambda)``. The second moment uses
``v_k(\Lambda)``, obtained by multiplying ``a_k`` by the squared distance
ratio. Each ``S_k`` is positive semidefinite. Since ``v_k \ge 0``, their
weighted sum ``S(\Lambda)`` is also positive semidefinite.

With [`ImportanceSampling`](@ref), the weights of individual events change too. If event
``i`` contributes ``s_{ik}`` at node ``k``, the mean becomes

```math
\mu(\Lambda) = \sum_{k,i} a_k(\Lambda)\, w_i(\Lambda)\, s_{ik}.
```

Changing ``w_i(\Lambda)`` changes the average spectrum at each node, so we can no
longer reuse the same matrix ``F``.

## Detector noise only: `NoShotNoise()`

If shot noise is negligible, set ``S = 0``. The covariance is then just
``N``. Since it is diagonal, we can score each entry independently.
Once we have the mean, this costs ``O(n)`` per proposal.

## Full shot noise: `FullShotNoise()`

`FullShotNoise()` serves as the reference for checking shot-noise approximations.
At each proposal, it builds the dense ``n\times n`` matrix
``S(\Lambda)`` from the current second moment, adds ``N``, and factors
the result using Cholesky decomposition.

```math
\text{cost per proposal} \sim O(n^2)\ \text{(build)} + O(n^3)\ \text{(Cholesky)}.
```

Recomputing the covariance lets us use importance weights that change with
the population. The main cost for large data vectors is the factorization.

## Segment-averaged shot noise: `SegmentedShotNoise()`

The measured spectrum is an average over ``N`` contiguous segments of duration ``\tau``, and a
long inspiral can cross ``f`` and ``f'`` in different segments. Let ``u(f)`` be the time left
before coalescence at frequency ``f`` and ``x = [u(f) - u(f')]/\tau`` the number of segments
between the two crossings. If each crossing falls in a single segment, the covariance of the
average is that of `Full` with every source weighted by

```math
g_L(x) = \sum_{|\ell| \le L} \left(1 - \frac{|\ell|}{N}\right) \max(0,\, 1 - |\ell - x|).
```

With `lags = :all` (the default), ``L=N-1`` and ``g(x)=\max(0,1-|x|/N)``.
This approaches `Full` when crossing-time differences are short compared with the entire
observation, even for inspirals longer than one segment. With `lags = :zero`, ``L=0``
and only crossings in the same segment contribute. Intermediate cutoffs can yield
indefinite covariances and are unavailable in the public API.

We approximate each crossing time as uniform between the two bin-edge times. The two
draws are independent even within the same bin, so the diagonal can also decrease.
Wide bins where the chirp rate varies appreciably can violate this approximation.
By default `IMRPhenomD()` uses the component masses and aligned spins of each draw.
We prepare the PhenomD coefficients at the reference redshift once and evaluate
`chirp_time` relative to the merger-ringdown amplitude peak. Crossings at and above
the peak have zero remaining time. For a mass rescaling ``s=(1+z)/(1+z_{\rm ref})``,
the remaining time is ``s\,u_{\rm ref}(sf)``. This timing approximation also applies
to catalogs generated with other waveforms. To choose another model, pass a callback
`time_to_coalescence(f, m₁, m₂)` to [`distribution`](@ref), for example
[`pn_time_to_coalescence`](@ref) for an inspiral-only band.
Preparation evaluates each source at each
redshift node and weights every frequency pair once.

[`simulate`](@ref) and [`project_background`](@ref) place each whole waveform into one
segment. Their connected covariance corresponds to `Full`. The sharp-crossing model
neglects boundary splitting, tapering and overlap.

## Windowed segments

With a window ``w`` and segments that start every ``h``, the average over segments weights the instant ``t`` by

```math
G(t) = \frac{\sum_s w^2(t - s h)}{\left\langle \sum_s w^2 \right\rangle} = \sum_k c_k\, e^{2\pi i k t / h},
```

where ``c_k`` is the Fourier transform of ``w^2`` at ``k / h``, relative to ``k = 0``. A source crosses ``f`` and ``f'`` a time ``\Delta t = u(f) - u(f')`` apart, so its contribution to the shot covariance is multiplied by

```math
\langle G(t)\, G(t + \Delta t) \rangle = 1 + 2 \sum_{k \ge 1} |c_k|^2 \cos\frac{2\pi k \Delta t}{h},
```

averaged over the crossing times inside each frequency bin. The detector-noise variance is multiplied by the value at ``\Delta t = 0``. The mean does not change.

Every ``c_k`` with ``k \ne 0`` vanishes when the squared windows add up to a constant, as for contiguous rectangular segments, or `SineWindow` with an overlap of one half. `Full` is then unchanged. `HannWindow` with an overlap of one half has one harmonic, ``2|c_1|^2 = 1/18``.

For rectangular segments let ``s=h/\tau`` be the stride in segment units, ``r`` the
fractional part of ``1/s``, and ``d`` the fractional part of ``\Delta t/h``. Coverage
alternates between two adjacent integers. Its normalized autocorrelation is

```math
1+s^2\left[\max(0,r-d)+\max(0,r+d-1)-r^2\right].
```

We integrate this periodic triangle exactly over both crossing intervals. For sine and
Hann windows we use analytic Fourier coefficients. For other windows we sample the
summed squared windows over one stride and compute the detector variance directly
from the samples. The shot covariance retains up to 200 Fourier harmonics for
nonrectangular windows, which can miss rapid variations in custom windows.

For uneven time weighting or `SegmentedShotNoise`, pass `time_to_coalescence` to
[`distribution`](@ref) (and [`shot_noise_components`](@ref)) to override the PhenomD
approximation. The callback takes frequency in Hz and detector-frame masses in
solar masses and returns seconds. A taper alone can require timing even at zero overlap.

`Full`, `Fixed` and `Projected` apply this factor. When it differs from one they need [`MonteCarlo`](@ref), which tracks the crossing times of each source. The ends of the observation and the leakage between frequency bins are neglected. `Segmented` supports only contiguous rectangular segments.

## Fixed shot noise: `FixedShotNoise(Λ₀)`

Choose a reference population ``\Lambda_0`` and factor its covariance once.
At each proposal, `Fixed` updates the mean, the total merger rate and the
effective sample size (ESS) of the importance weights. It uses the same
covariance throughout.

```math
-2\,\ell_{\rm fixed}(\Lambda) = (d-\mu(\Lambda))^{\mathsf T}\,\Sigma_0^{-1}\,(d-\mu(\Lambda))
+ \log\det\Sigma_0 + n\log 2\pi,
\qquad \Sigma_0 = \Sigma(\Lambda_0).
```

### How does fixing the covariance affect uncertainty?

Suppose you are inferring the merger rate. Changing the rate changes both
the expected signal and its fluctuations. `Fixed` captures the change in
the mean, but it always gives the residuals the same weight and keeps
``\log\det\Sigma`` constant.

You can see what information this loses in the Fisher matrix for the full
model.

```math
F_{ij}=\partial_i\mu^{\mathsf T}\Sigma^{-1}\partial_j\mu
+\tfrac12\operatorname{tr}\!\big(\Sigma^{-1}\partial_i\Sigma\,\Sigma^{-1}\partial_j\Sigma\big).
```

The first term measures how the mean changes with the parameters. The
second measures how the covariance changes. Fixing ``\Sigma`` makes the
second term vanish.

For any fixed ``\Sigma_0``, the gradient of the fixed log likelihood is

```math
\nabla_\Lambda \ell_{\rm fixed}
= \partial\mu^{\mathsf T}\Sigma_0^{-1}(d-\mu).
```

At the true ``\Lambda``, the residual has zero mean, so the gradient does
too. The fit can therefore remain consistent even when the posterior
width is misleading.

To see why, compare two estimates of uncertainty. The fixed model gives
a local posterior covariance of ``A^{-1}``. Under repeated observations,
the estimator's asymptotic covariance is the *sandwich* ``A^{-1}BA^{-1}``,
where

```math
A=\partial\mu^{\mathsf T}\Sigma_0^{-1}\partial\mu,\qquad
B=\partial\mu^{\mathsf T}\Sigma_0^{-1}\,\Sigma_{\rm true}\,\Sigma_0^{-1}\partial\mu ,
```

When the reference covariance matches the true covariance,

```math
\Sigma_0 = \Sigma(\Lambda_{\rm true})
\quad\Longrightarrow\quad B=A
\quad\Longrightarrow\quad A^{-1}BA^{-1}=A^{-1}.
```

If shot noise is comparable to detector noise and the reference
rate is far from the true rate, the posterior can be several times too
narrow.

Use `Fixed` when shot noise is small across the posterior. Otherwise, try
moving ``\Lambda_0`` near the center of the posterior and refitting.
Check how much the posterior width changes.

## Projected shot noise: `ProjectedShotNoise(Λ₀; rank = r)`

Shot noise may matter much more in some combinations of detector pairs
and frequencies than in others. `Projected` picks the ``r`` combinations
where shot noise is strongest relative to detector noise at ``\Lambda_0``.
We call these combinations the *retained modes*. The modes stay fixed,
but their shot covariance changes at every proposal.

### Choosing the modes

First, divide each data entry by its detector noise standard deviation.
This is called *whitening*. In these units, detector noise has identity
covariance and shot noise has covariance

```math
\tilde S = N^{-1/2}\,S\,N^{-1/2}.
```

At ``\Lambda_0``, take the eigenvectors of ``\tilde S(\Lambda_0)`` with
the largest ``r`` eigenvalues. Stack them as columns of the ``n\times r``
matrix ``U``. The projector onto these modes is

```math
P = UU^{\mathsf T}.
```

### Updating the covariance

In the retained modes, the shot covariance is

```math
B(\Lambda) = U^{\mathsf T}\tilde S(\Lambda)\,U
= \sum_{k=1}^{K} v_k(\Lambda)\, \big(U^{\mathsf T}\tilde S_k U\big).
```

We compute the ``K`` matrices in parentheses once.
Each is only ``r\times r``, so at each proposal we can update ``B``
by taking a weighted sum of small matrices.

Adding detector noise and returning to the original units gives

```math
\Sigma_r = N^{1/2}\,\big(I + U B U^{\mathsf T}\big)\,N^{1/2}.
```

### Evaluating the likelihood

In whitened units, the retained modes have covariance ``I+B``. The
remaining directions have only detector noise. Let ``x`` be the whitened residual and ``y`` its
coordinates along the retained modes.

```math
x = N^{-1/2}(d-\mu), \qquad y = U^{\mathsf T}x.
```

We can now score the remaining component ``(I-P)x`` and the retained
modes separately.

```math
-2\,\ell_{\rm proj} = \underbrace{\lVert (I-P)\,x\rVert^2}_{\text{complement}}
+ \underbrace{y^{\mathsf T}(I+B)^{-1}y}_{\text{retained modes}}
+ \log\det(I+B) + \log\det N + n\log 2\pi .
```

A Cholesky factorization lets us evaluate the second term by solving
a triangular system.

```math
I+B = L_K L_K^{\mathsf T}, \qquad
y^{\mathsf T}(I+B)^{-1}y = \lVert L_K^{-1} y\rVert^2.
```

Building the reduced matrix costs ``O(r^2K)`` per proposal and
factoring it costs ``O(r^3)``. The next section explains how to reduce
the cost of computing the residual.

### Checking the approximation

The likelihood above is exact for ``\Sigma_r``, which is a valid covariance
because ``B \succeq 0``. The approximation enters when we replace
``\Sigma`` with ``\Sigma_r``. We drop the shot covariance in the ``n-r`` discarded
directions, along with their cross terms with the retained modes.

The discarded covariance and its trace are

```math
\tilde S_\perp = (I-P)\tilde S(I-P), \qquad
\operatorname{tr}(\tilde S_\perp) = \sum_j \lambda_j(\Lambda).
```

When the discarded eigenvalues ``\lambda_j`` are small and cross terms
are negligible, this trace gives a first-order scale for the error in
``-2\ell``. Away from ``\Lambda_0``, more shot noise may fall outside
the retained modes.

Check the approximation away from ``\Lambda_0`` and increase `rank` until
the posterior stops changing. At ``r = n``, the result agrees with
`FullShotNoise()` up to rounding error. For diagnostics, `cov(d)` and
`cov(family(Λ))` rebuild the dense covariance.

## QR compression of the mean

The data vector has ``n`` entries, but the mean ``\mu = Fa`` depends on
only ``K`` weights. When ``K`` is much smaller than ``n``, we can save
work by separating the part of the residual that changes with ``a``
from the part that stays constant.

Factor the fixed covariance and whiten the data and the ``n\times K``
response matrix once.

```math
\Sigma = LL^{\mathsf T}, \qquad b = L^{-1}d, \qquad W = L^{-1}F.
```

For detector noise, ``L`` is diagonal. For fixed shot noise, it is the
Cholesky factor. Now factor ``W`` using QR and split the orthogonal
matrix ``Q`` into two blocks.

```math
W = Q\begin{pmatrix} R \\ 0\end{pmatrix}, \qquad Q = [Q_1\;Q_2].
```

The columns of ``Q_1`` span all possible whitened means. The component of
the data along ``Q_2`` is therefore the same for every residual. Since
an orthogonal change of coordinates preserves length, we get

```math
\lVert b - Wa\rVert^2
= \lVert Q^{\mathsf T}(b-Wa)\rVert^2
= \lVert Q_1^{\mathsf T}b - Ra\rVert^2 + \lVert Q_2^{\mathsf T}b\rVert^2 .
```

We compute the second term once and store it as a single number. The
first term costs ``O(K^2)`` per proposal, down from ``O(nK)`` for the
matrix-vector product. For a dense fixed covariance, we also save an
``O(n^2)`` triangular solve at each proposal.

This identity holds even if ``W`` is rank deficient. The compressed and
direct likelihoods agree up to rounding error, as do their `ForwardDiff`
gradients.

### Why use QR?

Near the best fit, the residual can be small even when the data and the
prediction are both large. Expanding the squared norm gives

```math
\lVert b-Wa\rVert^2 =
b^{\mathsf T}b - 2a^{\mathsf T}W^{\mathsf T}b + a^{\mathsf T}W^{\mathsf T}Wa.
```

The large terms on the right can cancel, costing us precision.
Nearby redshift nodes also
give nearly parallel columns of ``W``, and forming ``W^{\mathsf T}W``
squares its condition number. QR avoids both problems by letting us
subtract the vectors before squaring the norm.

### How does this work for projected noise?

For `Projected`, whiten with ``N^{-1/2}``. Only the directions outside
the retained modes have fixed covariance, so we apply QR to

```math
W_\perp = (I-P)W,\quad b_\perp = (I-P)b,
```

For the retained modes, we store ``U^{\mathsf T}W`` and ``U^{\mathsf T}b``
and use them to compute ``y`` at each proposal.

### When the compression applies

[`likelihood`](@ref)`(family, X)` uses QR automatically when two conditions hold.

1. **The whitening stays fixed.** This holds for detector noise, fixed
   shot noise and the complement of the projected modes. With
   `FullShotNoise()` or `SegmentedShotNoise()`, the covariance factor changes at each proposal.
2. **The response matrix ``F`` stays fixed.** With `MonteCarlo`,
   you can vary the redshift evolution, rate and cosmology while keeping
   the intrinsic population fixed. With `ImportanceSampling`, the event weights
   ``w_i(\Lambda)`` change the node spectra, so we would have to rebuild
   and factor ``F`` at every proposal.

When compression is unavailable, the sampler evaluates the likelihood
directly. If you infer intrinsic population parameters with importance
weights and want to include shot noise, use `Full` or `Fixed` with even time weighting.
`ProjectedShotNoise` and `SegmentedShotNoise` raise an `ArgumentError` with `ImportanceSampling`.

## Physical shot-noise budget

`FullShotNoise()` is a sum of physical terms, and [`shot_noise_components`](@ref)`(estimator, background, Λ; mask = nothing)` returns them without adding work to ordinary likelihood evaluations. For the counted vector with exposure ``T`` (seconds), total merger rate ``\mathcal{R}`` and mean ``\mu``, it returns `(; count, intensity, linear, circular)` with

```math
\text{count}_{ij} = \frac{\mu_i\mu_j}{\mathcal{R}T},\qquad
\text{intensity}_{ij} = \frac{(5/2)^2}{T} II_{ij} M_{ij} - \text{count}_{ij},
```

```math
\text{linear}_{ij} = \frac{(5/2)^2}{T}\frac{QQ_{ij}+UU_{ij}}{71} M_{ij},\qquad
\text{circular}_{ij} = \frac{(5/2)^2}{T}\frac{69}{71} VV_{ij} M_{ij},
```

where ``M`` is the raw intensity second moment per unit time, ``QQ+UU`` is returned as `linear`, the weights ``1/71`` and ``69/71`` are those of [`QuadrupolarInclination`](@ref), and the Stokes overlaps use the isotropic sky average computed by [`orf`](@ref)`(Stokes(), network, f)`. The four matrices sum to the shot component of `covariance_components(family, Λ)` for the same mask, cross-band blocks included, and are all zero when the merger rate is zero. The total Fisher correction already includes the mixed terms, so the split attributes the budget but is not a sum of separate Fisher terms.

## Optimal amplitude weights

`amplitude_weights(family, Λ)` returns weights ``w = \Sigma^{-1}\mu / (\mu^T\Sigma^{-1}\mu)`` with unit response ``w^T\mu = 1``, for every strategy. `None` divides by the diagonal, `Full` and `Segmented` solve densely, `Fixed` reuses the cached factor and `Projected` solves in the whitened reduced basis without rebuilding the dense covariance. `amplitude_weights(μ, Σ)` reuses a mean and covariance you already computed, and a zero response throws an `ArgumentError`. The amplitude estimate from a data vector `x` is `dot(w, x)`, with variance `dot(w, Σ, w)`.

## Choosing a variant

Uneven time weighting requires `MonteCarlo` for `Full`, `Fixed` and `Projected`.

| Variant | Covariance | QR compression | When to use it |
|:--|:--|:--|:--|
| `NoShotNoise()` | ``N`` | With `MonteCarlo` | Default. Shot noise is negligible (``S\approx 0``). |
| `FullShotNoise()` | ``N + S(\Lambda)`` | No | You need the full likelihood or a reference for comparison. |
| `FixedShotNoise(Λ₀)` | ``N + S(\Lambda_0)`` | With `MonteCarlo` | Shot noise varies little across the posterior and ``\Lambda_0`` is representative. |
| `SegmentedShotNoise()` | Lag-weighted shot noise plus detector noise | No. Requires `MonteCarlo`. | Account for observation edges or compare independent segments. |
| `ProjectedShotNoise(Λ₀; rank)` | ``\Sigma_r(\Lambda)`` | Yes. Requires `MonteCarlo`. | A few modes capture most of the shot noise. The result approaches `Full` as ``r\to n``. |

Before sampling, choose a few points spread across the prior. At each
point, subtract the `Full` log likelihood from the faster variant's log
likelihood. A constant offset cancels when comparing proposals. If the
difference varies across points, the approximation changes their relative
probabilities.
