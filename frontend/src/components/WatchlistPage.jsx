/**
 * WatchlistPage.jsx
 *
 * Full-page watchlist experience using shared AppStateContext.
 * State persists across navigation — no resets on mount/unmount.
 *
 * Left  — Watchlist chat (context-aware: knows screening results + portfolio)
 * Right — Discover, watchlist manager, portfolio insights
 */

import { useEffect, useRef, useState } from "react";
import { useAppState, useAppDispatch } from "../AppStateContext";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { normalizeMarkdown } from "../utils/markdown";
import { useStockSignals } from "../utils/useStockSignals";

// ── Discovery universe ───────────────────────────────────────────────────────

const DISCOVERY_UNIVERSE = [
  "AAPL","MSFT","NVDA","AMZN","META",
  "GOOGL","AVGO","TSLA","JPM","LLY",
  "V","MA","WMT","ORCL","XOM",
  "COST","NFLX","AMD","ADBE","CRM",
  "QCOM","INTC","CSCO","IBM","NOW",
  "UBER","INTU","TXN","AMAT","MU",
  "LRCX","PANW","PLTR","CRWD","SHOP",
  "ABNB","BKNG","ISRG","GE","CAT",
  "GS","MS","HD","KO","PEP",
  "MCD","UNH","JNJ","GLD","QQQ",
];

// ── Helpers ──────────────────────────────────────────────────────────────────

async function apiFetch(url, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = null;
  if (text.trim()) {
    try { data = JSON.parse(text); }
    catch { throw new Error(`Non-JSON response from ${url} (${response.status})`); }
  }
  if (!response.ok) {
    throw new Error(data?.detail || data?.error || `HTTP ${response.status}`);
  }
  return data;
}

function fmt(v, type) {
  if (v == null || !isFinite(v)) return "—";
  if (type === "pct")   return `${(v * 100).toFixed(1)}%`;
  if (type === "pct+")  return `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`;
  if (type === "ratio") return v.toFixed(2);
  return String(v);
}

function trend(v) {
  if (v == null) return "";
  return v >= 0 ? "up" : "down";
}

// ── Build watchlist chat context (rich: includes screening + portfolio) ───────

function buildWatchlistChatContext(state) {
  const {
    watchlist,
    screeningResults,
    screeningConfig,
    portfolioResult,
    portfolioCapital,
    portfolioWeights,
    stockSignals,
  } = state;

  return {
    ticker:    watchlist[0] || "",
    watchlist: watchlist,

    screening: screeningResults
      ? {
          period:  screeningConfig?.period ?? screeningResults.period ?? "unknown",
          topN:    screeningConfig?.topN ?? screeningResults.stocks?.length ?? 0,
          stocks:  (screeningResults.stocks ?? []).map(s => ({
            ticker:            s.ticker,
            annualized_return: s.annReturn,
            sharpe:            s.sharpe,
            volatility:        s.vol,
            max_drawdown:      s.drawdown,
            momentum_30d:      s.momentum,
          })),
        }
      : null,

    portfolio: portfolioResult
      ? {
          capital:         portfolioCapital,
          weights:         portfolioWeights,
          period:          portfolioResult.period,
          metrics:         portfolioResult.metrics,
          equal_weight:    portfolioResult.equal_weight_portfolio,
          diversification: portfolioResult.diversification,
          correlations:    portfolioResult.correlations ?? null,
        }
      : null,

    // Deterministic multi-stock sentiment + market-behaviour snapshot.
    // This is the key additional context for Watchlist Chat.
    signal_snapshot: Object.values(stockSignals || {}).filter(item => watchlist.includes(item.ticker)).map(item => ({
      ticker: item.ticker,
      market: item.market,
      sentiment: item.sentiment,
    })),

    market_summary: [
      `Watchlist: ${watchlist.join(", ")}.`,
      screeningResults ? `Screened ${screeningResults.stocks?.length ?? 0} stocks over ${screeningConfig?.period ?? "?"}.` : "",
      portfolioResult  ? `Portfolio analysed over ${portfolioResult.period} lookback.` : "",
    ].filter(Boolean).join(" "),
  };
}

// ── Watchlist Chat ────────────────────────────────────────────────────────────

function WatchlistChat({ context, watchlist }) {
  const state    = useAppState();
  const dispatch = useAppDispatch();
  const messages = state.watchlistChatMessages;

  const [question, setQuestion] = useState("");
  const [loading, setLoading]   = useState(false);
  const bodyRef = useRef(null);

  // Auto-scroll
  if (bodyRef.current) bodyRef.current.scrollTop = bodyRef.current.scrollHeight;

  const enabled = watchlist.length > 0;

  function appendMsg(msg) {
    dispatch({ type: "WL_CHAT_APPEND", payload: msg });
  }

  async function ask() {
    const q = question.trim();
    if (!q || loading || !enabled) return;

    setQuestion("");
    const history = messages;
    appendMsg({ role: "user", content: q });
    setLoading(true);

    try {
      const data = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          ticker: watchlist[0] || "",
          context,
          history,
        }),
      });
      appendMsg({ role: "assistant", content: data.answer });
    } catch (err) {
      appendMsg({ role: "assistant", content: `Error: ${err.message}` });
    } finally {
      setLoading(false);
    }
  }

  return (
    <aside className="wl-chat-panel">
      <div className="wl-panel-head">
        <span className="wl-panel-label">WATCHLIST CHAT</span>
        {watchlist.length > 0 && (
          <span className="wl-live-pill">
            <i /> {watchlist.slice(0, 3).join(" · ")}
            {watchlist.length > 3 && ` +${watchlist.length - 3}`}
          </span>
        )}
      </div>

      <div className="wl-chat-body" ref={bodyRef}>
        {messages.length === 0 && (
          <div className="wl-empty-chat">
            <div className="wl-empty-icon">✦</div>
            <p>Ask anything about your<br />watchlist or portfolio</p>
            {!enabled && <small>Add stocks to your watchlist first.</small>}
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`wl-message wl-message--${m.role}`}>
            <span className="wl-message-label">{m.role === "user" ? "YOU" : "FINQ·AI"}</span>
            {m.role === "assistant" ? (
              <div className="wl-message-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {normalizeMarkdown(m.content)}
                </ReactMarkdown>
              </div>
            ) : (
              <p>{m.content}</p>
            )}
          </div>
        ))}

        {loading && <div className="wl-typing">FINQ·AI is thinking…</div>}
      </div>

      <div className="wl-chat-input">
        <input
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={e => e.key === "Enter" && ask()}
          placeholder={enabled ? "Ask about your watchlist…" : "Add stocks to begin"}
          disabled={!enabled}
        />
        <button onClick={ask} disabled={!enabled || loading}>Ask ↗</button>
      </div>
    </aside>
  );
}

// ── Discover section ─────────────────────────────────────────────────────────

function DiscoverSection({ onAdd, watchlist }) {
  const state    = useAppState();
  const dispatch = useAppDispatch();

  const { screeningResults, screeningConfig, screeningLoading, screeningError } = state;

  // Local controls — when they change user must re-run Screen
  const [period, setPeriod] = useState(screeningConfig?.period ?? "1y");
  const [topN,   setTopN]   = useState(screeningConfig?.topN   ?? 10);

  const rows = screeningResults?.stocks ?? [];

  async function discover() {
    dispatch({ type: "SCREENING_START" });
    try {
      const params = new URLSearchParams();
      DISCOVERY_UNIVERSE.forEach(t => params.append("tickers", t));
      params.set("period", period);
      const data = await apiFetch(`/api/watchlist/analyse?${params}`);
      const metrics = data.metrics || {};

      const ranked = Object.values(metrics)
        .map(m => ({
          ticker:    m.ticker,
          annReturn: m.annualized_return,
          sharpe:    m.sharpe_ratio,
          vol:       m.annualized_volatility,
          drawdown:  m.max_drawdown,
          momentum:  m.momentum_30d,
        }))
        .filter(m => m.annReturn != null && m.sharpe != null)
        .sort((a, b) => {
          const score = m => (
            0.30 * (m.annReturn  ?? 0) +
            0.25 * (m.sharpe     ?? 0) +
            0.20 * (m.momentum   ?? 0) -
            0.15 * Math.abs(m.vol ?? 0) +
            0.10 * (m.drawdown   ?? 0)
          );
          return score(b) - score(a);
        })
        .slice(0, topN);

      dispatch({
        type: "SCREENING_SUCCESS",
        payload: {
          results: { period, stocks: ranked },
          config:  { period, topN },
        },
      });
    } catch (err) {
      dispatch({ type: "SCREENING_ERROR", payload: err.message });
    }
  }

  return (
    <section className="wl-section">
      <div className="wl-section-header">
        <div>
          <div className="wl-section-title">DISCOVER STOCKS</div>
          <div className="wl-section-sub">Historical screening</div>
        </div>
        <div className="wl-discover-controls">
          <select value={period} onChange={e => setPeriod(e.target.value)}>
            <option value="6mo">6 months</option>
            <option value="1y">1 year</option>
            <option value="2y">2 years</option>
            <option value="3y">3 years</option>
          </select>
          <select value={topN} onChange={e => setTopN(Number(e.target.value))}>
            <option value={5}>Top 5</option>
            <option value={10}>Top 10</option>
            <option value={15}>Top 15</option>
          </select>
          <button className="wl-btn-primary" onClick={discover} disabled={screeningLoading}>
            {screeningLoading ? "Screening…" : "Screen ↗"}
          </button>
        </div>
      </div>

      {screeningError && <div className="wl-error">{screeningError}</div>}

      {rows.length > 0 && (
        <div className="wl-table-wrap">
          <table className="wl-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Ticker</th>
                <th>Ann. Return</th>
                <th>Sharpe</th>
                <th>Volatility</th>
                <th>Max DD</th>
                <th>30D Mom.</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, i) => {
                const inList = watchlist.includes(row.ticker);
                return (
                  <tr key={row.ticker}>
                    <td className="wl-table-rank">{i + 1}</td>
                    <td><strong className="wl-ticker">{row.ticker}</strong></td>
                    <td className={`wl-num ${trend(row.annReturn)}`}>{fmt(row.annReturn, "pct+")}</td>
                    <td className="wl-num">{fmt(row.sharpe, "ratio")}</td>
                    <td className="wl-num">{fmt(row.vol, "pct")}</td>
                    <td className={`wl-num ${trend(-(row.drawdown ?? 0))}`}>{fmt(row.drawdown, "pct+")}</td>
                    <td className={`wl-num ${trend(row.momentum)}`}>{fmt(row.momentum, "pct+")}</td>
                    <td>
                      <button
                        className={inList ? "wl-btn-remove-sm" : "wl-btn-add-sm"}
                        onClick={() => onAdd(row.ticker)}
                        disabled={inList}
                      >
                        {inList ? "Added" : "+ Add"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// ── Watchlist management ─────────────────────────────────────────────────────

function WatchlistManager({ watchlist, onAdd, onRemove, onAnalyse, analysing, stale }) {
  const [input, setInput]             = useState("");
  const [resolving, setResolving]     = useState(false);
  const [resolveError, setResolveError] = useState("");

  async function handleAdd() {
    const raw = input.trim();
    if (!raw) return;

    if (/^[A-Z]{1,6}(-[A-Z])?$/.test(raw)) {
      onAdd(raw);
      setInput("");
      return;
    }

    setResolving(true);
    setResolveError("");
    try {
      const result = await apiFetch("/api/watchlist/resolve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: raw }),
      });
      if (result.success && result.ticker) {
        onAdd(result.ticker);
        setInput("");
      } else {
        setResolveError(result.error || `Could not resolve "${raw}" to a ticker.`);
      }
    } catch (err) {
      setResolveError(err.message);
    } finally {
      setResolving(false);
    }
  }

  return (
    <section className="wl-section">
      <div className="wl-section-header">
        <div>
          <div className="wl-section-title">YOUR WATCHLIST</div>
          <div className="wl-section-sub">
            {watchlist.length ? `${watchlist.length} stock${watchlist.length > 1 ? "s" : ""} tracked` : "Empty — add stocks below"}
          </div>
        </div>
        {watchlist.length >= 2 && (
          <button className="wl-btn-primary" onClick={onAnalyse} disabled={analysing}>
            {analysing ? "Analysing…" : "Run Portfolio Insights ↗"}
          </button>
        )}
      </div>

      {/* Stale badge */}
      {stale && (
        <div className="wl-stale-banner">
          Portfolio insights are stale — watchlist has changed.{" "}
          <button className="wl-btn-link" onClick={onAnalyse} disabled={analysing}>
            Re-run ↗
          </button>
        </div>
      )}

      {/* Chips */}
      {watchlist.length > 0 && (
        <div className="wl-chips">
          {watchlist.map(t => (
            <div key={t} className="wl-chip">
              <span>{t}</span>
              <button className="wl-chip-remove" onClick={() => onRemove(t)}>×</button>
            </div>
          ))}
        </div>
      )}

      {/* Add input */}
      <div className="wl-add-row">
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && handleAdd()}
          placeholder="Type a name or ticker — e.g. Nvidia, TSLA, Reliance"
          disabled={resolving}
        />
        <button className="wl-btn-secondary" onClick={handleAdd} disabled={resolving || !input.trim()}>
          {resolving ? "Resolving…" : "+ Add"}
        </button>
      </div>

      {resolveError && <div className="wl-error">{resolveError}</div>}
    </section>
  );
}

// ── Portfolio Insights ───────────────────────────────────────────────────────

function PortfolioInsights({ result, signals }) {
  if (!result) return null;

  const { metrics, equal_weight_portfolio: portfolio, diversification: div } = result;

  const stockRows = Object.values(metrics).map(m => ({
    ticker:   m.ticker,
    ret:      m.annualized_return,
    vol:      m.annualized_volatility,
    sharpe:   m.sharpe_ratio,
    drawdown: m.max_drawdown,
    momentum: m.momentum_30d,
  }));

  return (
    <section className="wl-section">
      <div className="wl-section-header">
        <div>
          <div className="wl-section-title">PORTFOLIO INSIGHTS</div>
          <div className="wl-section-sub">Equal-weight historical simulation · {result.period} lookback</div>
        </div>
        <div className="wl-status-pill">COMPLETE</div>
      </div>

      <div className="wl-metric-row">
        <PortfolioMetric label="ANN. RETURN"  value={fmt(portfolio.annualized_return, "pct+")} cls={trend(portfolio.annualized_return)} />
        <PortfolioMetric label="VOLATILITY"   value={fmt(portfolio.annualized_volatility, "pct")} />
        <PortfolioMetric label="SHARPE RATIO" value={fmt(portfolio.sharpe_ratio, "ratio")} />
        <PortfolioMetric label="MAX DRAWDOWN" value={fmt(portfolio.max_drawdown, "pct+")} cls={trend(-(portfolio.max_drawdown ?? 0))} />
      </div>

      <div className="wl-table-wrap" style={{marginTop: "1px"}}>
        <table className="wl-table">
          <thead>
            <tr>
              <th>Stock</th>
              <th>Ann. Return</th>
              <th>Sharpe</th>
              <th>Volatility</th>
              <th>Max DD</th>
              <th>30D Mom.</th>
            </tr>
          </thead>
          <tbody>
            {stockRows.map(r => (
              <tr key={r.ticker}>
                <td><strong className="wl-ticker">{r.ticker}</strong></td>
                <td className={`wl-num ${trend(r.ret)}`}>{fmt(r.ret, "pct+")}</td>
                <td className="wl-num">{fmt(r.sharpe, "ratio")}</td>
                <td className="wl-num">{fmt(r.vol, "pct")}</td>
                <td className={`wl-num ${trend(-(r.drawdown ?? 0))}`}>{fmt(r.drawdown, "pct+")}</td>
                <td className={`wl-num ${trend(r.momentum)}`}>{fmt(r.momentum, "pct+")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <DiversificationCard div={div} />

      <WatchlistSignalSummary signals={signals} />

      <div className="wl-disclaimer">
        Historical analysis only. Portfolio Insights does not provide personalized
        investment advice or future-return predictions.
      </div>
    </section>
  );
}

function PortfolioMetric({ label, value, cls }) {
  return (
    <div className="wl-pf-metric">
      <small>{label}</small>
      <strong className={cls}>{value}</strong>
    </div>
  );
}

function DiversificationCard({ div }) {
  if (!div) return null;
  const pair = div.highest_correlation_pair;
  const insights = [
    div.highest_historical_return    && `<strong>${div.highest_historical_return}</strong> had the highest historical annualized return.`,
    div.lowest_historical_volatility && `<strong>${div.lowest_historical_volatility}</strong> had the lowest historical volatility.`,
    div.best_historical_sharpe       && `<strong>${div.best_historical_sharpe}</strong> achieved the strongest Sharpe ratio.`,
    div.largest_historical_drawdown  && `<strong>${div.largest_historical_drawdown}</strong> experienced the largest historical drawdown.`,
  ].filter(Boolean);

  return (
    <div className="wl-div-card">
      <div className="wl-div-header">
        <div className="wl-section-title" style={{padding: 0}}>DIVERSIFICATION</div>
        <span className={`wl-div-pill wl-div-${div.diversification_level}`}>
          {div.diversification_level?.toUpperCase()} DIVERSIFICATION
        </span>
      </div>
      <div className="wl-div-stats">
        <div className="wl-div-stat">
          <small>AVG |CORRELATION|</small>
          <strong>{fmt(div.average_absolute_correlation, "ratio")}</strong>
        </div>
        {pair && (
          <div className="wl-div-stat">
            <small>HIGHEST PAIR</small>
            <strong>{pair[0]} ↔ {pair[1]}</strong>
            <span className="wl-corr-val">{pair[2].toFixed(2)}</span>
          </div>
        )}
      </div>
      {insights.length > 0 && (
        <ul className="wl-insights-list">
          {insights.map((line, i) => (
            <li key={i} dangerouslySetInnerHTML={{ __html: line }} />
          ))}
        </ul>
      )}
    </div>
  );
}

// ── Small signal summary (supporting insight, not the main UI) ────────────────

function WatchlistSignalSummary({ signals }) {
  const rows = Object.values(signals || {});
  if (!rows.length) return null;

  const positiveTrend = rows.filter(r => /uptrend/i.test(r.market?.trend || "")).length;
  const negativeTrend = rows.filter(r => /downtrend/i.test(r.market?.trend || "")).length;
  const highVol = rows.filter(r => (r.market?.volatility_regime || "").toLowerCase() === "high").length;
  const anomalies = rows.filter(r => r.market?.anomaly).length;
  const sentimentCounts = rows.reduce((acc, row) => {
    const label = (row.sentiment?.overall_sentiment || "unknown").toLowerCase();
    acc[label] = (acc[label] || 0) + 1;
    return acc;
  }, {});

  const sentimentText = [
    sentimentCounts.positive ? `${sentimentCounts.positive} positive` : "",
    sentimentCounts.neutral ? `${sentimentCounts.neutral} neutral` : "",
    sentimentCounts.negative ? `${sentimentCounts.negative} negative` : "",
  ].filter(Boolean).join(", ");

  return (
    <div className="wl-signal-summary">
      <div className="wl-section-title">WATCHLIST SIGNAL SUMMARY</div>
      <p>
        Across {rows.length} tracked stocks, {positiveTrend} show an upward trend
        {negativeTrend ? ` and ${negativeTrend} show a downward trend` : ""}.
        {sentimentText ? ` Sentiment is ${sentimentText}.` : ""}
        {highVol ? ` ${highVol} ${highVol === 1 ? "stock is" : "stocks are"} in a high-volatility regime.` : ""}
        {anomalies ? ` ${anomalies} ${anomalies === 1 ? "anomaly is" : "anomalies are"} currently flagged.` : " No current anomalies are flagged."}
      </p>
    </div>
  );
}


// ── Main WatchlistPage ───────────────────────────────────────────────────────

export default function WatchlistPage() {
  const state    = useAppState();
  const dispatch = useAppDispatch();

  const {
    watchlist,
    portfolioResult,
    portfolioAnalysing,
    portfolioError,
    portfolioStale,
    stockSignals,
  } = state;

  // Reuse the Main-page signal cache. If the user lands directly on Watchlist,
  // the same shared loader fills only the missing tickers.
  useStockSignals(watchlist);

  // Build rich context for the chat
  const chatContext = buildWatchlistChatContext(state);
  const watchlistKey = watchlist.join("|");

  function addTicker(ticker) {
    const t = ticker.trim().toUpperCase();
    if (t) dispatch({ type: "ADD_TICKER", payload: t });
  }

  function removeTicker(ticker) {
    dispatch({ type: "REMOVE_TICKER", payload: ticker });
  }

  async function runPortfolioInsights() {
    if (watchlist.length < 2) return;
    dispatch({ type: "PORTFOLIO_START" });
    try {
      const params = new URLSearchParams();
      watchlist.forEach(t => params.append("tickers", t));
      params.set("period", "3y");
      const data = await apiFetch(`/api/watchlist/analyse?${params}`);
      dispatch({ type: "PORTFOLIO_SUCCESS", payload: data });
    } catch (err) {
      dispatch({ type: "PORTFOLIO_ERROR", payload: err.message || "Portfolio analysis failed." });
    }
  }

  return (
    <div className="wl-page" style={{ "--finq-sidebar-width": "480px" }}>
      {/* Left: Chat */}
      <WatchlistChat context={chatContext} watchlist={watchlist} />
      {/* Right: Portfolio UI */}
      <div className="wl-main">
        <div className="wl-main-header">
          <div>
            <div className="wl-page-eyebrow">FINQ · AI</div>
            <h1 className="wl-page-title">Watchlist</h1>
          </div>
          <div className="wl-historical-badge">Historical analysis</div>
        </div>

        <DiscoverSection onAdd={addTicker} watchlist={watchlist} />

        <WatchlistManager
          watchlist={watchlist}
          onAdd={addTicker}
          onRemove={removeTicker}
          onAnalyse={runPortfolioInsights}
          analysing={portfolioAnalysing}
          stale={portfolioStale}
        />

        {portfolioError && <div className="wl-error wl-error--page">{portfolioError}</div>}

        <PortfolioInsights
          result={portfolioStale ? null : portfolioResult}
          signals={stockSignals}
        />

        {portfolioStale && portfolioResult && (
          <div className="wl-stale-insights">
            <div className="wl-section-title">PORTFOLIO INSIGHTS</div>
            <div className="wl-stale-msg">
              Stale — watchlist changed.{" "}
              <button className="wl-btn-link" onClick={runPortfolioInsights} disabled={portfolioAnalysing}>
                Re-run Portfolio Insights ↗
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
