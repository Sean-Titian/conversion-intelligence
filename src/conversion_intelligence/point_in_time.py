"""Reference implementation and audits for point-in-time session features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import resources
from numbers import Integral

import numpy as np
import pandas as pd

from .event_contract import ValidatedPointInTimeInputs
from .schema import require_unique_column_names

OUTPUT_COLUMNS = (
    "score_id",
    "session_id",
    "user_id",
    "score_at_us",
    "country",
    "age",
    "new_user",
    "source",
    "seconds_since_session_start",
    "pages_observed_at_score_time",
    "unique_page_categories_observed",
    "feature_max_event_at_us",
    "seconds_since_last_page_view",
)
IDENTIFIER_COLUMNS = frozenset({"score_id", "session_id", "user_id"})
MODEL_FEATURE_COLUMNS = tuple(
    column
    for column in OUTPUT_COLUMNS
    if column
    not in IDENTIFIER_COLUMNS
    | {"score_at_us", "feature_max_event_at_us"}
)
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


@dataclass(frozen=True)
class PointInTimeAudit:
    session_rows: int
    score_request_rows: int
    page_event_rows: int
    candidate_event_score_pairs: int
    eligible_event_score_pairs: int
    exact_score_boundary_pairs_excluded: int
    exact_availability_boundary_pairs_included: int
    future_event_score_pairs_excluded: int
    late_event_score_pairs_excluded: int
    zero_history_score_requests: int
    output_rows: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class PointInTimeFeatureResult:
    features: pd.DataFrame
    audit: PointInTimeAudit


def load_point_in_time_sql() -> str:
    """Load the versioned Spark SQL query from the installed package."""

    return (
        resources.files("conversion_intelligence")
        .joinpath("sql", "point_in_time_features.sql")
        .read_text(encoding="utf-8")
    )


def _validate_feature_values(frame: pd.DataFrame) -> None:
    """Reject impossible values and history combinations after type normalization."""

    pages = frame["pages_observed_at_score_time"]
    categories = frame["unique_page_categories_observed"]
    elapsed = frame["seconds_since_session_start"]
    event_time = frame["feature_max_event_at_us"]
    recency = frame["seconds_since_last_page_view"]
    zero_history = pages.eq(0)
    checks = (
        ("age must be between 13 and 100", ~frame["age"].between(13, 100)),
        ("new_user must be binary", ~frame["new_user"].isin([0, 1])),
        ("seconds_since_session_start must be non-negative", elapsed.lt(0)),
        ("pages_observed_at_score_time must be non-negative", pages.lt(0)),
        ("unique_page_categories_observed must be non-negative", categories.lt(0)),
        ("Observed categories must not exceed pages", categories.gt(pages)),
        ("Positive page history requires observed categories", pages.gt(0) & categories.eq(0)),
        (
            "Page history requires consistent nullable event-time and recency fields",
            zero_history.ne(event_time.isna()) | zero_history.ne(recency.isna()),
        ),
        ("seconds_since_last_page_view must be non-negative", recency.lt(0)),
        ("Page recency must not exceed session elapsed time", recency.gt(elapsed)),
    )
    for message, invalid in checks:
        count = int(invalid.fillna(False).sum())
        if count:
            raise ValueError(f"{message}; count={count}")

    # Absolute epoch times may be negative. Subtract Python integers so valid
    # int64 endpoints cannot wrap before the duration is floored to seconds.
    expected_recency = pd.Series(
        [
            pd.NA if pd.isna(event) else (int(score) - int(event)) // 1_000_000
            for score, event in zip(frame["score_at_us"], event_time, strict=True)
        ],
        index=frame.index,
        dtype="Int64",
    )
    inconsistent = recency.ne(expected_recency).fillna(False)
    if inconsistent.any():
        raise ValueError(
            "Page recency must match the floored score/event time difference; "
            f"count={int(inconsistent.sum())}"
        )


def _normalize_integer_output(
    series: pd.Series, *, nullable: bool
) -> pd.api.extensions.ExtensionArray:
    """Validate original scalars before conversion can round or wrap them."""
    normalized: list[int | None] = []
    invalid = 0
    dtype = getattr(series.dtype, "numpy_dtype", series.dtype)
    dtype_precision = None
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        dtype_precision = int(np.finfo(dtype).nmant) + 1
    # Iterating the backing array preserves float32 (rather than boxing it to float64).
    for value, missing in zip(series.array, series.isna(), strict=True):
        if nullable and missing:
            normalized.append(None)
            continue
        if isinstance(value, (bool, np.bool_, np.timedelta64)):
            invalid += 1
            continue
        if isinstance(value, Integral):
            integer = int(value)
        elif nullable and isinstance(value, (float, np.floating)) and np.isfinite(value):
            integer = int(value)
            float_type = type(value) if isinstance(value, np.floating) else float
            precision = int(np.finfo(float_type).nmant) + 1
            if dtype_precision is not None:
                precision = min(precision, dtype_precision)
            if value != integer or abs(integer) >= (1 << precision):
                invalid += 1
                continue
        else:
            invalid += 1
            continue
        if not INT64_MIN <= integer <= INT64_MAX:
            invalid += 1
            continue
        normalized.append(integer)
    if invalid:
        kind = "nullable numeric" if nullable else "integer"
        raise ValueError(
            f"{series.name} violates the {kind} contract (exact signed int64); count={invalid}"
        )
    return pd.array(normalized, dtype="Int64" if nullable else "int64")


def canonicalize_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize engine output and validate types, domains, and history consistency."""

    require_unique_column_names(frame.columns, context="Point-in-time feature output")
    missing = sorted(set(OUTPUT_COLUMNS) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(OUTPUT_COLUMNS))
    if missing or unexpected:
        raise ValueError(
            f"Unexpected feature schema; missing={missing}, unexpected={unexpected}"
        )
    result = frame.loc[:, OUTPUT_COLUMNS].copy()
    for column in ("score_id", "session_id", "user_id", "country", "source"):
        invalid_value = result[column].map(
            lambda value: not isinstance(value, str) or not value.strip()
        ).astype("bool")
        invalid = result[column].isna() | invalid_value
        if invalid.any():
            raise ValueError(
                f"{column} violates the non-empty string contract; count={int(invalid.sum())}"
            )
        result[column] = result[column].astype("string")
    result = result.sort_values("score_id", kind="stable").reset_index(drop=True)
    for column in (
        "score_at_us",
        "age",
        "new_user",
        "seconds_since_session_start",
        "pages_observed_at_score_time",
        "unique_page_categories_observed",
    ):
        result[column] = _normalize_integer_output(result[column], nullable=False)
    for column in ("feature_max_event_at_us", "seconds_since_last_page_view"):
        result[column] = _normalize_integer_output(result[column], nullable=True)
    if result["score_id"].duplicated().any():
        raise ValueError("Feature output contains duplicate score_id rows")
    if (result["feature_max_event_at_us"] >= result["score_at_us"]).fillna(False).any():
        raise ValueError("Feature output contains an event at or after score time")
    _validate_feature_values(result)
    if set(result.columns).intersection({"converted", "outcome", "outcome_at"}):
        raise ValueError("Feature output must not contain outcome fields")
    return result


def _event_score_pairs(inputs: ValidatedPointInTimeInputs) -> pd.DataFrame:
    # A request from a session with no events creates a null on the right of
    # the left join. Preserve microseconds, including integers above 2**53.
    event_clocks = {column: "Int64" for column in ("event_at_us", "available_at_us")}
    return inputs.score_requests.merge(
        inputs.page_events.astype(event_clocks),
        on="session_id",
        how="left",
        validate="many_to_many",
    )


def build_reference_features(
    inputs: ValidatedPointInTimeInputs,
) -> PointInTimeFeatureResult:
    """Build a small-batch Pandas reference for the Spark SQL contract."""

    pairs = _event_score_pairs(inputs)
    has_event = pairs["event_id"].notna()
    occurred_before_score = has_event & (pairs["event_at_us"] < pairs["score_at_us"])
    available_by_score = has_event & (
        pairs["available_at_us"] <= pairs["score_at_us"]
    )
    eligible = occurred_before_score & available_by_score
    exact_boundary = has_event & (pairs["event_at_us"] == pairs["score_at_us"])
    availability_boundary = eligible & (
        pairs["available_at_us"] == pairs["score_at_us"]
    )
    future = has_event & (pairs["event_at_us"] > pairs["score_at_us"])
    late = occurred_before_score & ~available_by_score

    eligible_pairs = pairs.loc[eligible, ["score_id", "event_at_us", "page_category"]]
    if eligible_pairs.empty:
        aggregates = pd.DataFrame(
            {
                "score_id": pd.Series(dtype=inputs.score_requests["score_id"].dtype),
                "pages_observed_at_score_time": pd.Series(dtype="Int64"),
                "unique_page_categories_observed": pd.Series(dtype="Int64"),
                "feature_max_event_at_us": pd.Series(dtype="Int64"),
            }
        )
    else:
        aggregates = (
            eligible_pairs.groupby("score_id", sort=False)
            .agg(
                pages_observed_at_score_time=("event_at_us", "size"),
                unique_page_categories_observed=("page_category", "nunique"),
                feature_max_event_at_us=("event_at_us", "max"),
            )
            .reset_index()
        )
        aggregates = aggregates.astype({"feature_max_event_at_us": "Int64"})

    base = inputs.score_requests.merge(
        inputs.sessions,
        on="session_id",
        how="inner",
        validate="many_to_one",
    )
    output = base.merge(aggregates, on="score_id", how="left", validate="one_to_one")
    output["pages_observed_at_score_time"] = (
        output["pages_observed_at_score_time"].fillna(0).astype("int64")
    )
    output["unique_page_categories_observed"] = (
        output["unique_page_categories_observed"].fillna(0).astype("int64")
    )
    output["seconds_since_session_start"] = (
        (output["score_at_us"] - output["session_start_at_us"]) // 1_000_000
    ).astype("int64")
    output["seconds_since_last_page_view"] = (
        (output["score_at_us"] - output["feature_max_event_at_us"]) // 1_000_000
    ).astype("Int64")
    features = canonicalize_feature_frame(output.loc[:, OUTPUT_COLUMNS])

    audit = PointInTimeAudit(
        session_rows=len(inputs.sessions),
        score_request_rows=len(inputs.score_requests),
        page_event_rows=len(inputs.page_events),
        candidate_event_score_pairs=int(has_event.sum()),
        eligible_event_score_pairs=int(eligible.sum()),
        exact_score_boundary_pairs_excluded=int(exact_boundary.sum()),
        exact_availability_boundary_pairs_included=int(availability_boundary.sum()),
        future_event_score_pairs_excluded=int(future.sum()),
        late_event_score_pairs_excluded=int(late.sum()),
        zero_history_score_requests=int(
            (features["pages_observed_at_score_time"] == 0).sum()
        ),
        output_rows=len(features),
    )
    if audit.output_rows != audit.score_request_rows:
        raise ValueError("Point-in-time join changed the score-request grain")
    return PointInTimeFeatureResult(features=features, audit=audit)
