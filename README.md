# Censoring-Aware Gaussian Processes (CAGP)

This repository contains a modified version of `GPy` with a censoring-aware
Gaussian process regression model. It builds on the idea in
[DanieleGammelli/CensoredGP](https://github.com/DanieleGammelli/CensoredGP),
but extends the censored Gaussian likelihood in two practical ways:

- It supports censoring from below and from above.
- It introduces `sigma_missing`, which makes hard censoring thresholds soft.

The main entry point is:

```python
GPy.models.GPCensoredRegression(X, Y, censoring, sigma_missing=...)
```

## What The Model Assumes

For each training row `i`, the model receives:

- `X[i]`: the input location.
- `Y[i]`: either the exact observed value or the censoring threshold.
- `censoring[i]`: the censoring status.

The censoring codes are:

| Code | Meaning | Likelihood event |
| --- | --- | --- |
| `0` | Exact observation | `y = Y[i]` with Gaussian noise |
| `-1` | Censored from below | latent/observed value is `<= Y[i]` |
| `+1` | Censored from above | latent/observed value is `>= Y[i]` |

Use these signed codes explicitly. A binary legacy censoring array from the
original below-censoring-only setup should be converted so censored rows use
`-1`.

## Difference From The Original CensoredGP

The original CensoredGP modification models censored observations below a
threshold. This version generalizes that representation:

- Use `censoring = -1` when the true value is known only to be below the
  threshold stored in `Y`.
- Use `censoring = +1` when the true value is known only to be above the
  threshold stored in `Y`.

This is useful for datasets with lower limits of detection, upper saturation
limits, or both at the same time.

## Soft Thresholds With `sigma_missing`

Hard censoring assumes the threshold is exact. In many applications the
threshold itself may be uncertain, rounded, or produced by a noisy detection
process. This repository adds:

```python
sigma_missing
```

For censored observations, the likelihood uses the usual Gaussian observation
variance plus `sigma_missing ** 2`. Larger values make the threshold softer:
the model treats the censoring boundary as less precise. Exact observations
still use the standard Gaussian observation variance.

## Minimal Example

```python
import numpy as np
import GPy

X = np.linspace(0.0, 10.0, 80)[:, None]
f = np.sin(X)

lower_threshold = -0.6
upper_threshold = 0.7

Y = f.copy()
censoring = np.zeros_like(Y, dtype=int)

below = f < lower_threshold
above = f > upper_threshold

Y[below] = lower_threshold
censoring[below] = -1

Y[above] = upper_threshold
censoring[above] = +1

kernel = GPy.kern.RBF(input_dim=1)
model = GPy.models.GPCensoredRegression(
    X,
    Y,
    censoring,
    kernel=kernel,
    sigma_missing=0.05,
)

model.optimize(messages=True, max_iters=1000)

Xnew = np.linspace(0.0, 10.0, 200)[:, None]
mean, variance = model.predict(Xnew)
```

For censored rows, the threshold is the value already stored in `Y`. The model
does not have a separate threshold array.

## Proof Of Concept Notebook

See:

```text
notebooks/censoring_aware_gp_proof_of_concept.ipynb
```

The notebook simulates a one-dimensional regression problem with both lower
and upper censoring. It fits:

- a standard uncensored GP on the clipped observations, and
- the censoring-aware GP on the same `Y` values plus the censoring indicators.

It then compares RMSE against the known latent function. The censored-aware
model should recover the latent function more accurately because it knows that
some values are thresholds rather than exact observations.

## Environment

Create the conda environment with:

```bash
conda env create -f environment.yml
```

Then activate it and open the notebook:

```bash
conda activate censored-gp
jupyter notebook notebooks/censoring_aware_gp_proof_of_concept.ipynb
```
