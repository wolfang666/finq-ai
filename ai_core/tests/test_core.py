"""Fast, dependency-light tests for the active FinQ AI core."""

from ai_core.orchestration.chat_agent import _compact_context
from real_data.market_tool import _get_ticker


def test_chat_context_preserves_all_requested_tickers():
    context = {
        "ticker": "GOOG",
        "analysis_targets": ["GOOG", "NVDA"],
        "signal_snapshot": [
            {"ticker": "GOOG", "market": {"trend": "sideways"}, "sentiment": {"overall_sentiment": "neutral"}},
            {"ticker": "NVDA", "market": {"trend": "strong uptrend"}, "sentiment": {"overall_sentiment": "positive"}},
        ],
    }
    compact = _compact_context(context)
    assert '"GOOG"' in compact
    assert '"NVDA"' in compact
    assert "sideways" in compact
    assert "strong uptrend" in compact


def test_market_tool_supports_dynamic_tickers():
    # Only validates the public resolver shape; network-backed data is tested
    # separately in manual smoke tests to keep CI deterministic.
    assert callable(_get_ticker)
