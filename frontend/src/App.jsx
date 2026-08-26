import { useCallback, useEffect } from "react";
import Header from "./components/Header";
import QueryPanel from "./components/QueryPanel";
import Watchlist from "./components/Watchlist";
import Chat from "./components/Chat";
import AnalysisDashboard from "./components/AnalysisDashboard";
import WatchlistPage from "./components/WatchlistPage";
import { AppStateProvider, useAppState, useAppDispatch } from "./AppStateContext";
import StockComparison from "./components/StockComparison";
import { useStockSignals } from "./utils/useStockSignals";

async function readJsonResponse(response) {
  const text = await response.text();
  let data = null;
  if (text.trim()) {
    try { data = JSON.parse(text); }
    catch { throw new Error(`API returned a non-JSON response (${response.status}).`); }
  }
  if (!response.ok) throw new Error(data?.detail || data?.error || `API request failed with HTTP ${response.status}.`);
  if (data === null) throw new Error(`API returned an empty response (HTTP ${response.status}).`);
  return data;
}

function buildChatContext(analysis, targets = [], signals = {}) {
  if (!analysis && !targets.length) return {};
  return {
    ticker: analysis?.final_report?.ticker ?? analysis?.ticker ?? targets[0] ?? "",
    analysis_targets: targets,
    report: analysis?.final_report ?? {},
    sentiment: analysis?.sentiment_analysis ?? {},
    market: analysis?.market_analysis ?? {},
    market_summary: analysis?.research_findings?.summary ?? "",
    signal_snapshot: targets.map(t => signals[t]).filter(Boolean),
  };
}

// Resolve multiple stocks mentioned in a natural-language analysis query.
// The backend workflow still performs the full agentic analysis for the first
// target; the compact signal endpoint supplies deterministic comparison data
// for every target without waiting for several expensive full workflows.
async function resolveAnalysisTargets(query) {
  const stop = new Set([
    "analyse", "analyze", "analysis", "compare", "comparison", "sentiment", "sentiments",
    "market", "markets", "behavior", "behaviour", "behaviours", "trend", "trends",
    "volatility", "momentum", "risk", "risks", "stock", "stocks", "share", "shares",
    "price", "prices", "performance", "current", "latest", "recent", "about", "with",
    "and", "or", "the", "for", "of", "to", "on", "in", "by", "is", "are", "based",
    "using", "give", "show", "me", "what", "which", "how", "strong", "best", "worst",
  ]);

  const found = [];
  const add = value => {
    const t = String(value || "").trim().toUpperCase();
    if (t && !found.includes(t)) found.push(t);
  };

  // Explicit ticker symbols are deterministic and require no resolver call.
  for (const token of query.match(/\b[A-Z]{1,6}(?:\.[A-Z]{1,3})?\b/g) || []) add(token);

  const normalized = query.toLowerCase().replace(/[’']/g, "").replace(/[^a-z0-9.\s&-]/g, " ");

  // Resolve remaining meaningful tokens so arbitrary supported company names
  // can still work without maintaining a giant hard-coded ticker dictionary.
  const tokens = normalized.split(/\s+/).filter(t => /^[a-z][a-z0-9.-]{2,15}$/.test(t) && !stop.has(t));
  const candidates = Array.from(new Set(tokens)).slice(0, 8);
  const unresolved = candidates;

  const resolved = await Promise.all(unresolved.map(async candidate => {
    try {
      const response = await fetch("/api/watchlist/resolve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: candidate }),
      });
      if (!response.ok) return null;
      const data = await response.json();
      return data?.success && data?.ticker ? String(data.ticker).toUpperCase() : null;
    } catch { return null; }
  }));
  resolved.forEach(add);

  return found.slice(0, 8);
}

function signalToAnalysis(signal) {
  if (!signal) return null;
  const market = signal.market || {};
  const sentiment = signal.sentiment || {};
  const ticker = signal.ticker;
  const trend = {
    trend: market.trend,
    trend_strength: market.trend_strength,
    price: market.price,
    momentum_20_pct: market.momentum_20_pct,
    sma_20: market.sma_20,
    sma_50: market.sma_50,
  };
  const volatility = {
    current_volatility_pct: market.volatility_pct,
    historical_percentile: market.volatility_percentile,
    regime: market.volatility_regime,
  };
  const anomaly = {
    is_anomaly: market.anomaly,
    anomaly_score: market.anomaly_score,
  };

  const score = sentiment.sentiment_score;
  const sentimentLabel = sentiment.overall_sentiment || "unavailable";
  const positive = Array.isArray(sentiment.positive_signals) ? sentiment.positive_signals : [];
  const negative = Array.isArray(sentiment.negative_signals) ? sentiment.negative_signals : [];
  const themes = Array.isArray(sentiment.key_themes) ? sentiment.key_themes : [];
  const evidenceSummary = sentiment.evidence_summary ||
    (sentiment.article_count != null
      ? `FinBERT evidence from ${sentiment.article_count} analysed article(s).`
      : "FinBERT sentiment evidence is available from the current signal snapshot.");

  // The deterministic signal endpoint is a valid fallback for the full report.
  // This prevents a transient report-agent failure from producing a blank report.
  const executiveSummary =
    `${ticker} shows ${market.trend || "an unavailable"} market behaviour with ` +
    `${market.volatility_regime || "unavailable"} volatility. ` +
    `Current sentiment is ${sentimentLabel}.`;

  return {
    ticker,
    final_report: {
      ticker,
      executive_summary: executiveSummary,
      key_findings: [
        market.trend ? `${ticker} is currently in a ${String(market.trend).replaceAll("_", " ")} trend.` : null,
        market.momentum_20_pct != null ? `20-day momentum is ${Number(market.momentum_20_pct) >= 0 ? "+" : ""}${Number(market.momentum_20_pct).toFixed(2)}%.` : null,
        sentiment.article_count != null ? `${sentiment.article_count} sentiment article(s) were analysed.` : null,
      ].filter(Boolean),
      risk_factors: [
        market.volatility_regime ? `Volatility regime: ${String(market.volatility_regime).replaceAll("_", " ")}.` : null,
        market.anomaly ? "An anomaly signal is present in the current market snapshot." : null,
      ].filter(Boolean),
      sentiment_assessment: {
        ...sentiment,
        overall_sentiment: sentimentLabel,
        sentiment_score: score,
        confidence: sentiment.confidence || "medium",
        market_bias: sentiment.market_bias || "neutral",
        signal_relationship: sentiment.signal_relationship || "neutral",
        evidence_summary: evidenceSummary,
        positive_signals: positive,
        negative_signals: negative,
        key_themes: themes,
      },
    },
    sentiment_analysis: {
      ...sentiment,
      evidence_summary: evidenceSummary,
      positive_signals: positive,
      negative_signals: negative,
      key_themes: themes,
    },
    market_analysis: { ticker, current_signal: { trend, volatility, anomaly, return_pct: market.return_pct } },
    anomaly_results: anomaly,
  };
}

function mergeAnalysisWithSignal(baseAnalysis, signal) {
  if (!signal) return baseAnalysis;
  const fallback = signalToAnalysis(signal);
  if (!baseAnalysis) return fallback;

  const baseReport = baseAnalysis.final_report || {};
  const baseSentiment = baseAnalysis.sentiment_analysis || {};
  const fallbackReport = fallback.final_report || {};
  const fallbackSentiment = fallback.sentiment_analysis || {};

  return {
    ...fallback,
    ...baseAnalysis,
    ticker: baseAnalysis.ticker || fallback.ticker,
    final_report: {
      ...fallbackReport,
      ...baseReport,
      ticker: baseReport.ticker || fallbackReport.ticker,
      executive_summary: baseReport.executive_summary || fallbackReport.executive_summary,
      sentiment_assessment: {
        ...fallbackReport.sentiment_assessment,
        ...(baseReport.sentiment_assessment || {}),
        positive_signals: baseReport.sentiment_assessment?.positive_signals?.length
          ? baseReport.sentiment_assessment.positive_signals
          : fallbackReport.sentiment_assessment.positive_signals,
        negative_signals: baseReport.sentiment_assessment?.negative_signals?.length
          ? baseReport.sentiment_assessment.negative_signals
          : fallbackReport.sentiment_assessment.negative_signals,
        key_themes: baseReport.sentiment_assessment?.key_themes?.length
          ? baseReport.sentiment_assessment.key_themes
          : fallbackReport.sentiment_assessment.key_themes,
      },
    },
    sentiment_analysis: {
      ...fallbackSentiment,
      ...baseSentiment,
      evidence_summary: baseSentiment.evidence_summary || fallbackSentiment.evidence_summary,
      positive_signals: baseSentiment.positive_signals?.length ? baseSentiment.positive_signals : fallbackSentiment.positive_signals,
      negative_signals: baseSentiment.negative_signals?.length ? baseSentiment.negative_signals : fallbackSentiment.negative_signals,
      key_themes: baseSentiment.key_themes?.length ? baseSentiment.key_themes : fallbackSentiment.key_themes,
    },
    market_analysis: baseAnalysis.market_analysis || fallback.market_analysis,
    anomaly_results: baseAnalysis.anomaly_results || fallback.anomaly_results,
  };
}

function MainPage() {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const {
    query, analysis, analysisPreview, analysisLoading, analysisError, mainChatMessages,
    analysisTargets, activeAnalysisTicker, stockSignals,
  } = state;

  useStockSignals(analysisTargets);

  // Do not make the detailed LangGraph job the critical path for the Main
  // page. The deterministic shared signal snapshot is already a valid
  // analysis surface, so show the primary stock as soon as its market +
  // sentiment data is ready. The full agentic report can replace it later.
  useEffect(() => {
    const primary = analysisTargets[0];
    const signal = primary ? stockSignals?.[primary] : null;
    if (!analysisLoading || analysis || analysisPreview || !signal) return;
    dispatch({ type: "ANALYSIS_PREVIEW_SUCCESS", payload: signalToAnalysis(signal) });
  }, [analysisTargets, stockSignals, analysisLoading, analysis, dispatch]);

  const setQuery = useCallback(v => dispatch({ type: "SET_QUERY", payload: v }), [dispatch]);

  async function analyse() {
    const trimmed = query.trim();
    if (!trimmed || analysisLoading) return;
    dispatch({ type: "ANALYSIS_START" });

    try {
      const targets = await resolveAnalysisTargets(trimmed);
      if (targets.length) dispatch({ type: "ANALYSIS_TARGETS_SET", payload: targets });

      const submit = await fetch("/analyse/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed, symbols: targets.length ? [targets[0]] : [], mode: "full" }),
      });
      const job = await readJsonResponse(submit);
      let result = null;
      for (let attempt = 0; attempt < 360; attempt++) {
        await new Promise(r => setTimeout(r, 1000));
        const status = await readJsonResponse(await fetch(job.poll_url));
        if (status.status === "complete") { result = status.result; break; }
        if (status.status === "failed") throw new Error(status.error || "Analysis failed");
      }
      if (!result) throw new Error("Analysis timed out after 6 minutes.");

      const primary = result?.ticker || result?.final_report?.ticker;
      if (primary) {
        const nextTargets = targets.length ? targets : [primary];
        if (!nextTargets.includes(primary)) nextTargets.unshift(primary);
        dispatch({ type: "ANALYSIS_TARGETS_SET", payload: nextTargets });
        dispatch({ type: "SET_ACTIVE_ANALYSIS_TICKER", payload: primary });
      }
      dispatch({ type: "ANALYSIS_SUCCESS", payload: result });
    } catch (err) {
      dispatch({ type: "ANALYSIS_ERROR", payload: err.message || "Analysis failed" });
    }
  }

  const dashboardBaseAnalysis = analysis || analysisPreview;
  const primaryTicker = dashboardBaseAnalysis?.final_report?.ticker ?? dashboardBaseAnalysis?.ticker ?? analysisTargets[0] ?? "";
  const activeTicker = activeAnalysisTicker || primaryTicker;
  const activeSignal = stockSignals?.[activeTicker];

  // Dashboard and chat intentionally use different context boundaries.
  // For multi-stock analysis, the dashboard must NEVER inherit the combined
  // full-report narrative. It is a per-ticker surface, so always derive it
  // from the selected ticker's shared signal snapshot. The full combined
  // analysis remains available separately to the chat context below.
  const dashboardAnalysis = analysisTargets.length > 1
    ? (activeSignal ? signalToAnalysis(activeSignal) : null)
    : (activeSignal
        ? mergeAnalysisWithSignal(dashboardBaseAnalysis, activeSignal)
        : dashboardBaseAnalysis);
  const history = state.marketHistory?.[activeTicker] || [];
  const historyLoading = Boolean(state.marketHistoryLoading?.[activeTicker]);
  const historyError = state.marketHistoryErrors?.[activeTicker] || "";

  useEffect(() => {
    if (!activeTicker || history.length > 1 || historyLoading) return;
    dispatch({ type: "MARKET_HISTORY_START", ticker: activeTicker });
    fetch(`/api/market/history/${encodeURIComponent(activeTicker)}?period=1y`)
      .then(async response => {
        const text = await response.text();
        let data = {};
        if (text.trim()) data = JSON.parse(text);
        if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
        return data;
      })
      .then(data => {
        const points = Array.isArray(data?.points) ? data.points : [];
        if (points.length < 2) throw new Error("No usable OHLC price history was returned.");
        dispatch({ type: "MARKET_HISTORY_SUCCESS", ticker: activeTicker, points });
      })
      .catch(error => dispatch({ type: "MARKET_HISTORY_ERROR", ticker: activeTicker, payload: error.message || "Chart data unavailable" }));
  }, [activeTicker, history.length, historyLoading, dispatch]);

  return (
    <div className="app">
      <Header page="main" onNavigate={page => dispatch({ type: "SET_PAGE", payload: page })} />
      <div className="workspace">
        <aside className="sidebar">
          <QueryPanel query={query} setQuery={setQuery} onAnalyse={analyse} loading={analysisLoading} />
          <Watchlist />
          <Chat
            ticker={activeTicker}
            // Keep the chat multi-stock aware. Unlike the dashboard, chat
            // should retain the combined report plus every ticker snapshot.
            context={buildChatContext(dashboardBaseAnalysis, analysisTargets, stockSignals)}
            messages={mainChatMessages}
            onAppend={msg => dispatch({ type: "MAIN_CHAT_APPEND", payload: msg })}
          />
          {analysisError && <div className="error">{analysisError}</div>}
        </aside>
        <div className="main-content-stack">
          {analysisTargets.length > 1 && (
            <div className="analysis-selector">
              <div>
                <span className="analysis-selector-label">ANALYSIS TARGETS</span>
                <small>{analysisTargets.length} stocks from your query</small>
              </div>
              <div className="analysis-tabs">
                {analysisTargets.map(ticker => {
                  const ready = Boolean(stockSignals?.[ticker]);
                  return (
                    <button
                      key={ticker}
                      className={activeTicker === ticker ? "active" : ""}
                      onClick={() => dispatch({ type: "SET_ACTIVE_ANALYSIS_TICKER", payload: ticker })}
                    >
                      <i className={ready ? "ready" : "pending"} /> {ticker}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          {dashboardAnalysis ? (
            <AnalysisDashboard analysis={dashboardAnalysis} history={history} historyError={historyError} analysisLoading={analysisLoading} />
          ) : analysisTargets.length > 0 ? (
            <div className="analysis-loading-empty" aria-live="polite">
              <div className="empty-state">
                <div className="empty-state-spinner" />
                <p>Loading analysis<br /><small>Signals will appear as each stock is ready.</small></p>
              </div>
            </div>
          ) : (
            <AnalysisDashboard analysis={null} history={history} historyError={historyError} analysisLoading={analysisLoading} />
          )}
          {analysisTargets.length > 1 && <StockComparison tickers={analysisTargets} activeTicker={activeTicker} onSelect={ticker => dispatch({ type: "SET_ACTIVE_ANALYSIS_TICKER", payload: ticker })} />}
        </div>
      </div>
    </div>
  );
}

function AppRouter() {
  const { page } = useAppState();
  const dispatch = useAppDispatch();
  if (page === "watchlist") {
    return (
      <div className="app">
        <Header page="watchlist" onNavigate={page => dispatch({ type: "SET_PAGE", payload: page })} />
        <WatchlistPage />
      </div>
    );
  }
  return <MainPage />;
}

export default function App() {
  return <AppStateProvider><AppRouter /></AppStateProvider>;
}
