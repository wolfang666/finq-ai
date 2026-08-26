import { useEffect, useRef, useState } from "react";
import { useAppState } from "../AppStateContext";

function pct(v, digits = 1) {
  const n = Number(v);
  return Number.isFinite(n) ? `${n >= 0 ? "+" : ""}${n.toFixed(digits)}%` : "—";
}
function num(v, digits = 3) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : "—";
}
function label(v) {
  if (v == null || v === "") return "—";
  return String(v).replaceAll("_", " ");
}
function sentimentTone(v) {
  const s = String(v || "").toLowerCase();
  return s === "positive" ? "up" : s === "negative" ? "down" : "neutral";
}

export default function StockComparison({ tickers = [], activeTicker = "", onSelect }) {
  const state = useAppState();
  const signals = state.stockSignals || {};
  const loading = state.stockSignalLoading || {};
  const errors = state.stockSignalErrors || {};
  const [activeIndex, setActiveIndex] = useState(Math.max(0, tickers.indexOf(activeTicker)));
  const scroller = useRef(null);

  useEffect(() => {
    const index = Math.max(0, tickers.indexOf(activeTicker));
    setActiveIndex(index);
  }, [activeTicker, tickers.join("|")]);

  if (tickers.length < 2) return null;

  function select(ticker, index) {
    setActiveIndex(index);
    onSelect?.(ticker);
    scroller.current?.children[index]?.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
  }

  function move(direction) {
    const next = Math.max(0, Math.min(tickers.length - 1, activeIndex + direction));
    select(tickers[next], next);
  }

  const ready = tickers.filter(t => signals[t]).length;

  return (
    <section className="card stock-comparison">
      <div className="comparison-header">
        <div>
          <div className="section-title">SIGNAL COMPARISON</div>
          <p>Compare sentiment and market behaviour for the stocks in your analysis.</p>
        </div>
        <div className="comparison-progress">
          <span>{ready}/{tickers.length} ANALYZED</span>
          <button onClick={() => move(-1)} disabled={activeIndex <= 0}>‹</button>
          <button onClick={() => move(1)} disabled={activeIndex >= tickers.length - 1}>›</button>
        </div>
      </div>

      <div className="analysis-ticker-strip">
        {tickers.map((ticker, index) => (
          <button
            key={ticker}
            className={activeTicker === ticker ? "active" : ""}
            onClick={() => select(ticker, index)}
          >
            <i className={signals[ticker] ? "ready" : loading[ticker] ? "pending" : "error"} />
            {ticker}
          </button>
        ))}
      </div>

      <div className="comparison-track" ref={scroller}>
        {tickers.map((ticker, index) => {
          const item = signals[ticker];
          const market = item?.market || {};
          const sentiment = item?.sentiment || {};
          const tone = sentimentTone(sentiment.overall_sentiment);
          const anomalyScore = market.anomaly_score ?? market.anomalyScore;
          const isActive = activeTicker === ticker;

          if (!item) {
            return (
              <article
                className={`comparison-card comparison-card-loading ${isActive ? "selected" : ""}`}
                key={ticker}
                onClick={() => select(ticker, index)}
              >
                <div className="comparison-card-top">
                  <strong>{ticker}</strong>
                  <span className="comparison-badge neutral">{loading[ticker] ? "LOADING" : "UNAVAILABLE"}</span>
                </div>
                <div className="comparison-loading-copy">
                  {errors[ticker] ? errors[ticker] : "Loading sentiment and market signals…"}
                </div>
              </article>
            );
          }

          return (
            <article
              className={`comparison-card ${isActive ? "selected" : ""}`}
              key={ticker}
              onClick={() => select(ticker, index)}
              role="button"
              tabIndex={0}
              onKeyDown={e => e.key === "Enter" && select(ticker, index)}
            >
              <div className="comparison-card-top">
                <strong>{ticker}</strong>
                <span className={`comparison-badge ${tone}`}>{label(sentiment.overall_sentiment).toUpperCase()}</span>
              </div>

              <div className="comparison-score">
                <span>Sentiment score</span>
                <b className={tone}>{num(sentiment.sentiment_score)}</b>
              </div>

              <div className="comparison-grid">
                <div><small>TREND</small><b>{label(market.trend)}</b></div>
                <div><small>TREND STRENGTH</small><b>{num(market.trend_strength)}</b></div>
                <div><small>MOMENTUM 20D</small><b className={Number(market.momentum_20_pct) >= 0 ? "up" : "down"}>{pct(market.momentum_20_pct)}</b></div>
                <div><small>VOLATILITY</small><b>{Number.isFinite(Number(market.volatility_pct)) ? `${Number(market.volatility_pct).toFixed(1)}%` : "—"}</b></div>
                <div><small>VOL. PERCENTILE</small><b>{Number.isFinite(Number(market.volatility_percentile)) ? `${Number(market.volatility_percentile).toFixed(1)}%` : "—"}</b></div>
                <div><small>REGIME</small><b>{label(market.volatility_regime)}</b></div>
                <div><small>ANOMALY (0–1)</small><b>{num(anomalyScore)} / 1.00</b></div>
                <div><small>PRICE</small><b>{Number.isFinite(Number(market.price)) ? `$${Number(market.price).toFixed(2)}` : "—"}</b></div>
              </div>

              <div className="comparison-sentiment-meta">
                <span>Confidence <b>{label(sentiment.confidence || "medium")}</b></span>
                <span>Articles <b>{sentiment.article_count ?? "—"}</b></span>
                <span>Pos/Neg <b>{sentiment.positive_count ?? "—"}/{sentiment.negative_count ?? "—"}</b></span>
              </div>
              {(market.flags?.length || sentiment.divergence != null) ? (
                <div className="comparison-extra">
                  {market.flags?.length > 0 && <span>Flags: {market.flags.slice(0, 2).join(" · ")}</span>}
                  {sentiment.divergence != null && <span>Divergence: {num(sentiment.divergence)}</span>}
                </div>
              ) : null}
              <div className="comparison-footer">
                <span>Signal relationship</span>
                <b>{label(sentiment.signal_relationship || "—")}</b>
              </div>
              <div className="comparison-select-hint">Click to view this stock above</div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
