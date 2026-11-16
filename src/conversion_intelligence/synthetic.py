from __future__ import annotations

import argparse
import math
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Keep the original arithmetic except where exp(-logit) would overflow."""

    probabilities = np.empty_like(logits, dtype=float)
    direct = logits >= -np.log(np.finfo(float).max)
    probabilities[direct] = 1 / (1 + np.exp(-logits[direct]))
    small_tail = np.exp(logits[~direct])
    probabilities[~direct] = small_tail / (1 + small_tail)
    return probabilities


def generate_synthetic_conversion_data(
    rows: int = 50_000,
    *,
    seed: int = 42,
    target_rate: float = 0.0323,
) -> pd.DataFrame:
    """Generate a fixture with calibrated expected, not fixed sampled, prevalence.

    The Bernoulli labels can deviate from target_rate or contain only one class.
    These synthetic rates are not observed customer or experiment baselines.
    """

    if rows < 100:
        raise ValueError("rows must be at least 100")
    rate_error = "target_rate must be a finite real number strictly between zero and one"
    if isinstance(target_rate, bool) or not isinstance(target_rate, Real):
        raise ValueError(rate_error)
    if not 0 < target_rate < 1:
        raise ValueError(rate_error)
    try:
        target_rate = float(target_rate)
    except (ValueError, OverflowError):
        raise ValueError(rate_error) from None
    if not np.isfinite(target_rate) or not 0 < target_rate < 1:
        raise ValueError(rate_error)

    rng = np.random.default_rng(seed)
    countries = rng.choice(["US", "China", "UK", "Germany"], rows, p=[0.56, 0.24, 0.15, 0.05])
    sources = rng.choice(["Seo", "Ads", "Direct"], rows, p=[0.49, 0.28, 0.23])
    age = np.clip(np.rint(rng.normal(30.5, 8.0, rows)), 17, 80).astype(int)
    new_user = rng.binomial(1, 0.685, rows)
    pages = np.maximum(1, rng.negative_binomial(3, 0.39, rows) + 1)

    linear = (
        -0.035 * (age - 30)
        - 0.65 * new_user
        + 0.43 * (pages - 5)
        + 0.35 * (countries == "Germany")
        + 0.22 * (countries == "UK")
        - 0.70 * (countries == "China")
        + 0.08 * (sources == "Direct")
    )

    low, high = -15.0, 5.0
    # Preserve historical fixtures when their target was already bracketed.
    # Otherwise every row is below the target at logit(target) - max(linear),
    # and above it at logit(target) - min(linear). A unit margin makes the
    # inequalities strict despite endpoint rounding; there is no clipping.
    target_logit = np.log(target_rate) - np.log1p(-target_rate)
    if _sigmoid(linear + low).mean() > target_rate:
        low = min(low, float(target_logit - linear.max() - 1))
    if _sigmoid(linear + high).mean() < target_rate:
        high = max(high, float(target_logit - linear.min() + 1))
    for _ in range(80):
        intercept = (low + high) / 2
        mean_rate = _sigmoid(linear + intercept).mean()
        if mean_rate < target_rate:
            low = intercept
        else:
            high = intercept
    probabilities = _sigmoid(linear + (low + high) / 2)
    if not math.isclose(float(probabilities.mean()), target_rate, rel_tol=1e-10, abs_tol=0):
        raise ValueError("target_rate is too extreme for reliable float probability calibration")
    converted = rng.binomial(1, probabilities)

    return pd.DataFrame(
        {
            "country": countries,
            "age": age,
            "new_user": new_user,
            "source": sources,
            "total_pages_visited": pages,
            "converted": converted,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate schema-compatible synthetic data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-rate", type=float, default=0.0323)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        data = generate_synthetic_conversion_data(
            args.rows,
            seed=args.seed,
            target_rate=args.target_rate,
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(
        f"Wrote {len(data):,} rows to {args.output} "
        f"(conversion rate {data.converted.mean():.2%})"
    )


if __name__ == "__main__":
    main()
