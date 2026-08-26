from ai_core.guardrails_layer import validate_input, validate_output


def test_blocks_general_programming_request():
    ok, reason = validate_input(
        "Write me a Python program to sort an array.",
        has_financial_context=True,
        allowed_tickers=["GOOG", "NVDA"],
    )
    assert not ok
    assert reason


def test_allows_financial_question_with_current_context():
    ok, reason = validate_input(
        "Which stock has lower volatility?",
        has_financial_context=True,
        allowed_tickers=["GOOG", "NVDA"],
    )
    assert ok
    assert reason is None


def test_allows_ticker_followup():
    ok, reason = validate_input(
        "What about NVDA?",
        has_financial_context=True,
        allowed_tickers=["GOOG", "NVDA"],
    )
    assert ok
    assert reason is None


def test_blocks_unsupported_personalized_prediction():
    ok, reason = validate_output(
        "You should definitely buy NVDA next month because it will rise.",
        allowed_tickers=["NVDA"],
        grounding_context="NVDA sentiment=positive",
    )
    assert not ok
    assert reason


def test_allows_grounded_financial_answer():
    ok, reason = validate_output(
        "GOOG has positive sentiment and a price of 338.47.",
        allowed_tickers=["GOOG"],
        grounding_context="GOOG price=338.47 sentiment=positive",
    )
    assert ok
    assert reason is None


def test_allows_derived_portfolio_risk_reasoning():
    ok, reason = validate_output(
        "With $1,000, an equal-weight allocation across the watchlist would "
        "spread exposure across the stocks and can be compared using the supplied "
        "historical volatility and drawdown metrics.",
        allowed_tickers=["INTC", "LRCX", "AMD"],
        grounding_context=(
            "INTC volatility=63.45%, LRCX volatility=51.21%, "
            "AMD volatility=58.22%, capital=1000"
        ),
    )
    assert ok
    assert reason is None


def test_allows_derived_stock_ranking():
    ok, reason = validate_output(
        "LRCX has the lowest historical volatility among the three stocks.",
        allowed_tickers=["INTC", "LRCX", "AMD"],
        grounding_context=(
            "INTC volatility=63.45%, LRCX volatility=51.21%, "
            "AMD volatility=58.22%"
        ),
    )
    assert ok
    assert reason is None


def test_allows_portfolio_language_not_direct_trade_advice():
    ok, reason = validate_output(
        "You should review diversification and concentration risk before "
        "comparing the allocation scenarios.",
        allowed_tickers=["NVDA", "GOOG"],
        grounding_context="NVDA volatility=50%, GOOG volatility=40%",
    )
    assert ok
    assert reason is None
