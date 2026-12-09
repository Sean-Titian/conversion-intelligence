"""Hand-authored fixtures shared by the Pandas and Spark contract tests."""

import pandas as pd
import pytest

from conversion_intelligence.synthetic_events import SyntheticEventBundle


@pytest.fixture
def wide_epoch_bundle() -> SyntheticEventBundle:
    """Exercise exact microsecond and floor arithmetic, not realistic session ages."""
    score = 2**53 + 4
    almost_next_second = 9_007_199_999_999_999
    long_start = score - almost_next_second
    sessions = pd.DataFrame(
        {
            "session_id": ["fixture-session-a", "fixture-session-b", "fixture-session-c"],
            "user_id": ["fixture-user-a", "fixture-user-b", "fixture-user-c"],
            "session_start_at": pd.to_datetime(
                [score - 7_000_003, score - 2_000_000, long_start], unit="us", utc=True
            ),
            "country": ["fixture-country"] * 3,
            "age": [35] * 3,
            "new_user": [0] * 3,
            "source": ["fixture-source"] * 3,
        }
    )
    score_requests = pd.DataFrame(
        {
            "score_id": ["fixture-score-a", "fixture-score-b", "fixture-score-c"],
            "session_id": sessions["session_id"],
            "score_at": pd.to_datetime([score] * 3, unit="us", utc=True),
        }
    )
    page_events = pd.DataFrame(
        {
            "event_id": [
                "fixture-event-eligible",
                "fixture-event-late",
                "fixture-event-tied",
                "fixture-event-long",
            ],
            "session_id": ["fixture-session-a"] * 3 + ["fixture-session-c"],
            "event_at": pd.to_datetime(
                [score - 1, score - 3, score, long_start], unit="us", utc=True
            ),
            "available_at": pd.to_datetime(
                [score, score + 1, score, long_start], unit="us", utc=True
            ),
            "page_category": ["observed", "late", "tied", "long"],
        }
    )
    return SyntheticEventBundle(sessions, score_requests, page_events)
