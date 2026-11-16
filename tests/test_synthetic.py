from __future__ import annotations

import hashlib
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import conversion_intelligence.synthetic as synthetic
from conversion_intelligence.synthetic import generate_synthetic_conversion_data


def test_synthetic_data_matches_contract_and_target_rate() -> None:
    data = generate_synthetic_conversion_data(rows=20_000, seed=7, target_rate=0.04)
    assert list(data.columns) == [
        "country",
        "age",
        "new_user",
        "source",
        "total_pages_visited",
        "converted",
    ]
    assert abs(data["converted"].mean() - 0.04) < 0.01


def _capture_probabilities(
    monkeypatch: pytest.MonkeyPatch,
    *,
    target_rate: float,
    seed: int = 42,
    rows: int = 2_000,
    fail_on_label_draw: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Observe the Bernoulli parameter, not the random sample mean."""
    original_default_rng = np.random.default_rng
    captured: list[np.ndarray] = []

    class GeneratorSpy:
        def __init__(self, generator: np.random.Generator) -> None:
            self.generator = generator

        def __getattr__(self, name: str) -> object:
            return getattr(self.generator, name)

        def binomial(self, n: int, p: object, size: object = None) -> np.ndarray:
            if np.ndim(p) > 0:
                assert not fail_on_label_draw, "Unsupported calibration must precede label draws"
                captured.append(np.asarray(p, dtype=float).copy())
            return self.generator.binomial(n, p, size)

    with monkeypatch.context() as patch:
        patch.setattr(
            synthetic.np.random,
            "default_rng",
            lambda seed: GeneratorSpy(original_default_rng(seed)),
        )
        data = generate_synthetic_conversion_data(rows=rows, seed=seed, target_rate=target_rate)
    assert len(captured) == 1
    return data, captured[0]


@pytest.mark.parametrize("seed", [7, 42, 100])
@pytest.mark.parametrize("target_rate", [0.0323, 0.99, 0.9999, 1e-8])
def test_expected_rate_is_calibrated_before_bernoulli_sampling(
    monkeypatch: pytest.MonkeyPatch, seed: int, target_rate: float
) -> None:
    data, probabilities = _capture_probabilities(
        monkeypatch, seed=seed, target_rate=target_rate
    )
    assert probabilities.shape == (len(data),)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities.mean() == pytest.approx(target_rate, rel=1e-10, abs=0)


def test_upper_tail_targets_do_not_share_a_saturated_probability_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lower_data, lower_probabilities = _capture_probabilities(monkeypatch, target_rate=0.99)
    upper_data, upper_probabilities = _capture_probabilities(monkeypatch, target_rate=0.9999)
    pd.testing.assert_frame_equal(
        lower_data.drop(columns="converted"), upper_data.drop(columns="converted")
    )
    assert not np.array_equal(lower_probabilities, upper_probabilities)


def test_default_label_fixture_is_unchanged() -> None:
    data = generate_synthetic_conversion_data(rows=50_000, seed=42)
    # Captured from the pre-fix generator: protect the canonical default draws.
    digest = hashlib.sha256(data["converted"].to_numpy(dtype="uint8").tobytes()).hexdigest()
    assert digest == "cb7ba18f0be8e8346bcad851e03e4e6a080994ac6ffa5ec295535f2bdf80d18c"


@pytest.mark.parametrize("target_rate", [0.0323, 0.99, 1e-8])
def test_same_seed_and_target_reproduce_all_rows(target_rate: float) -> None:
    first = generate_synthetic_conversion_data(rows=1_000, seed=42, target_rate=target_rate)
    second = generate_synthetic_conversion_data(rows=1_000, seed=42, target_rate=target_rate)
    pd.testing.assert_frame_equal(first, second)


def test_tiny_expected_rate_does_not_force_a_positive_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, probabilities = _capture_probabilities(monkeypatch, target_rate=1e-8, rows=100)
    assert probabilities.mean() == pytest.approx(1e-8, rel=1e-10, abs=0)
    # A legitimate Bernoulli sample can have one class; do not force prevalence.
    assert data["converted"].eq(0).all()


def test_very_low_float_target_avoids_sigmoid_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        _, probabilities = _capture_probabilities(monkeypatch, target_rate=1e-310)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities.mean() == pytest.approx(1e-310, rel=1e-10, abs=0)


def test_unreliable_smallest_float_calibration_fails_before_label_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="target_rate.*reliable.*calibration"):
        _capture_probabilities(
            monkeypatch,
            target_rate=float(np.nextafter(0.0, 1.0)),
            rows=100,
            fail_on_label_draw=True,
        )


@pytest.mark.parametrize("target_rate", [0, 1, -0.1, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_target_rate_is_rejected(target_rate: float) -> None:
    with pytest.raises(ValueError, match="target_rate"):
        generate_synthetic_conversion_data(rows=100, target_rate=target_rate)


@pytest.mark.parametrize(
    "target_rate",
    [
        True, np.bool_(False), "0.2", None, 1j, np.array(0.2), np.array([0.2]),
        np.ma.masked,
        pytest.param(Fraction(1, 10**1000), id="underflows-float"),
        pytest.param(Fraction(10**1000 - 1, 10**1000), id="rounds-to-one"),
    ],
)
def test_target_rate_rejects_non_real_or_unrepresentable_scalars(target_rate: object) -> None:
    with pytest.raises(ValueError, match="target_rate"):
        generate_synthetic_conversion_data(rows=100, target_rate=target_rate)


@pytest.mark.parametrize("target_rate", [np.float64(0.0323), Fraction(323, 10_000)])
def test_supported_real_scalar_targets_keep_default_draws(target_rate: object) -> None:
    expected = generate_synthetic_conversion_data(rows=1_000, seed=42)
    actual = generate_synthetic_conversion_data(rows=1_000, seed=42, target_rate=target_rate)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("target_rate", ["0", "nan", "5e-324"])
def test_cli_invalid_or_unsupported_rate_exits_before_creating_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_rate: str,
) -> None:
    output = tmp_path / "not-created" / "synthetic.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["conversion-synthesize", "--output", str(output), "--rows", "100",
         "--target-rate", target_rate],
    )
    with pytest.raises(SystemExit) as error:
        synthetic.main()
    assert error.value.code == 2
    assert not output.exists()
    assert not output.parent.exists()
    captured = capsys.readouterr()
    assert "target_rate" in captured.err
    assert "Traceback" not in captured.err


def test_cli_writes_a_valid_high_tail_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "synthetic.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["conversion-synthesize", "--output", str(output), "--rows", "100",
         "--target-rate", "0.99"],
    )
    synthetic.main()
    expected = generate_synthetic_conversion_data(rows=100, target_rate=0.99)
    pd.testing.assert_frame_equal(pd.read_csv(output), expected)
    captured = capsys.readouterr()
    assert "Wrote 100 rows" in captured.out
    assert captured.err == ""
