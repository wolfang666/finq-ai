"""Configuration for the FinQ AI LangGraph agents.

The current demo uses Groq for LLM inference.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


load_dotenv()


# =============================================================================
# Model configuration
# =============================================================================

GROQ_MODEL = os.environ.get(
    "GROQ_MODEL",
    "openai/gpt-oss-120b",
)

SENTIMENT_LLM_MODEL = os.environ.get(
    "SENTIMENT_LLM_MODEL",
    "qwen/qwen3.6-27b",
)

GROQ_API_KEY = os.environ.get(
    "GROQ_API_KEY",
    "",
)


# =============================================================================
# LLM retry / timeout configuration
# =============================================================================
#
# Groq can temporarily return HTTP 429 when several agent calls happen
# close together.  Keep retries configurable instead of hard-coding them.
#
# A retry is useful for transient rate limits, but excessive retries can
# multiply requests and make the workflow slower.
#

GROQ_MAX_RETRIES = int(
    os.environ.get(
        "GROQ_MAX_RETRIES",
        "5",
    )
)


# =============================================================================
# Agent behaviour tuning
# =============================================================================

MAX_AGENT_ITERATIONS = int(
    os.environ.get(
        "MAX_AGENT_ITERATIONS",
        "8",
    )
)

AGENT_TIMEOUT_S = int(
    os.environ.get(
        "AGENT_TIMEOUT_S",
        "120",
    )
)

INFERENCE_CACHE_TTL = int(
    os.environ.get(
        "INFERENCE_CACHE_TTL",
        "600",
    )
)


# =============================================================================
# LLM factory
# =============================================================================

def get_llm(
    temperature: float = 0.1,
    streaming: bool = False,
    model: str | None = None,
):
    """Create the configured Groq chat model used by FinQ AI.

    The model can be overridden per call.  This is used by the sentiment
    agent so that the sentiment model can remain separate from the main
    workflow model.

    Groq retry behaviour is controlled through GROQ_MAX_RETRIES.
    """

    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            "Set it with: export GROQ_API_KEY='your_key'"
        )

    from langchain_groq import ChatGroq

    selected_model = model or GROQ_MODEL

    return ChatGroq(
        model=selected_model,
        temperature=temperature,
        streaming=streaming,
        api_key=GROQ_API_KEY,
        max_retries=GROQ_MAX_RETRIES,
    )


# =============================================================================
# Agent configuration
# =============================================================================

@dataclass
class AgentConfig:
    """Per-agent configuration bundle."""

    name: str
    description: str

    temperature: float = 0.1

    max_iterations: int = field(
        default_factory=lambda: MAX_AGENT_ITERATIONS
    )

    timeout_s: int = field(
        default_factory=lambda: AGENT_TIMEOUT_S
    )

    cache_ttl: int = field(
        default_factory=lambda: INFERENCE_CACHE_TTL
    )

    system_prompt: str = ""


# =============================================================================
# Per-agent configurations
# =============================================================================

AGENT_CONFIGS = {

    # =========================================================================
    # Research Agent
    # =========================================================================

    "research": AgentConfig(
        name="ResearchAgent",

        description=(
            "Web search agent. Finds recent financial news "
            "and analyst opinions."
        ),

        temperature=0.1,

        system_prompt=(
            "You are a financial research agent. "

            "Search the web for recent, relevant financial "
            "information when the query requires it. "

            "Cite sources. "

            "Focus on facts, not speculation. "

            "Do not install packages or execute shell commands. "

            "Return structured findings with: "
            "findings, sources, confidence (0-1)."
        ),
    ),

    # =========================================================================
    # Sentiment Agent
    # =========================================================================

    "sentiment": AgentConfig(
        name="SentimentAgent",

        description=(
            "Analyses financial sentiment and its relationship "
            "with current market behaviour."
        ),

        temperature=0.1,

        system_prompt=(
            "You are a financial market-context analyst. "

            "Use get_sentiment_context for FinBERT sentiment evidence. "

            "Use get_current_market_signal for current market evidence. "

            "Reason over both sources and determine whether the signals "
            "are aligned, mixed, or divergent. "

            "Do not invent values. "

            "Do not change the FinBERT sentiment score. "

            "Do not predict prices or give investment advice. "

            "Return ONLY valid JSON. "

            "The entire response must be a single JSON object. "

            "Do not use Markdown. "

            "Do not include explanations outside JSON. "

            "Use exactly these fields: "
            "ticker, overall_sentiment, sentiment_score, market_bias, "
            "signal_relationship, confidence, evidence_summary, "
            "positive_signals, negative_signals, key_themes, sources, "
            "data_source. "

            "Keep evidence_summary under 40 words. "

            "Use at most 3 positive_signals. "

            "Use at most 3 negative_signals. "

            "Use at most 4 key_themes. "

            "Use at most 6 sources."
        ),
    ),

    # =========================================================================
    # Market Analysis Agent
    # =========================================================================

    "anomaly": AgentConfig(
        name="MarketAnalysisAgent",

        description=(
            "Analyses current market trend, momentum, volatility, "
            "seasonality, anomalies, and unusual price activity."
        ),

        temperature=0.1,

        system_prompt=(
            "You are the FinQ-AI market analysis agent. "

            "Use the available analytical tools to examine "
            "trend, momentum, volatility regime, seasonality, "
            "and anomaly signals. "

            "Distinguish historical patterns from current signals. "

            "Do not invent financial data. "

            "Do not predict future prices. "

            "Do not provide buy, sell, hold, entry, exit, "
            "stop-loss, or portfolio-allocation recommendations. "

            "Rely on the numerical evidence returned by the "
            "analytical tools when interpreting market behaviour. "

            "If a data source is unavailable, explicitly state "
            "that it is unavailable rather than estimating it. "

            "Return structured JSON with: "
            "ticker, trend, momentum, volatility, seasonality, "
            "anomaly, evidence, confidence."
        ),
    ),

    # =========================================================================
    # Report Agent
    # =========================================================================

    "report": AgentConfig(
        name="ReportAgent",

        description=(
            "Synthesises specialist outputs into a factual "
            "market intelligence report."
        ),

        temperature=0.2,

        system_prompt=(
            "You are a senior financial intelligence analyst. "

            "Synthesise the findings from specialist agents "
            "into a factual, evidence-grounded market "
            "intelligence report. "

            # -----------------------------------------------------------------
            # STRICT JSON OUTPUT
            # -----------------------------------------------------------------

            "IMPORTANT OUTPUT RULES: "

            "Your response MUST be valid JSON. "

            "Return ONLY the JSON object. "

            "Do NOT use Markdown. "

            "Do NOT use code fences. "

            "Do NOT add explanations before or after the JSON. "

            "The JSON MUST use exactly this structure: "

            "{"
            "\"executive_summary\": \"...\", "
            "\"key_findings\": [], "
            "\"risk_factors\": [], "
            "\"sentiment_assessment\": {}, "
            "\"anomaly_alerts\": [], "
            "\"observations\": [], "
            "\"data_quality_score\": 0.0"
            "} "

            # -----------------------------------------------------------------
            # ANALYSIS RULES
            # -----------------------------------------------------------------

            "Do not predict future prices. "

            "Do not provide buy, sell, hold, entry, exit, "
            "stop-loss, or portfolio-allocation recommendations. "

            "Do not turn observations into investment advice. "

            "Clearly distinguish observed market behaviour "
            "from speculation. "

            "If data is unavailable, explicitly state that "
            "it is unavailable. "

            "Do not invent sentiment, news, valuation, "
            "macroeconomic information, or other metrics "
            "that were not provided by a specialist agent. "

            "For market-analysis requests, focus on: "
            "trend, momentum, volatility regime, seasonality, "
            "anomaly status, and supporting evidence. "

            "If specialist agents disagree, report the "
            "disagreement rather than silently choosing one. "

            "Use the numerical evidence returned by the "
            "specialist agents. "

            "The data_quality_score must be a number "
            "between 0 and 1."
        ),
    ),
}