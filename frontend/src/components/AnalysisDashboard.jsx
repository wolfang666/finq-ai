
import InteractivePriceChart from "./InteractivePriceChart";

function valueOr(value, fallback = "—") {
  return value === undefined || value === null || value === "" ? fallback : value;
}

function pretty(value) {
  if (value === undefined || value === null || value === "") return "—";
  return String(value).replaceAll("_", " ");
}

function pct(value, digits = 2) {
  if (value === undefined || value === null || !Number.isFinite(Number(value))) return "—";
  return `${Number(value).toFixed(digits)}%`;
}

function signedPct(value, digits = 2) {
  if (value === undefined || value === null || !Number.isFinite(Number(value))) return "—";
  const n = Number(value);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

function formatAnomaly(value) {
  const n = Number(value);
  return Number.isFinite(n) ? `${n.toFixed(3)} / 1.00` : "—";
}

export default function AnalysisDashboard({ analysis, history = [], historyError = "", analysisLoading = false }) {
  if (!analysis) {
    return (
      <main className="dashboard empty-main">
        <div className="empty-state">
          <div>✦</div>
          <p>Enter a query<br />to begin analysis</p>
        </div>
      </main>
    );
  }

  return <DashboardContent analysis={analysis} history={history} historyError={historyError} analysisLoading={analysisLoading} />;
}

function DashboardContent({ analysis, history, historyError, analysisLoading }) {
  const report = analysis.final_report || {};
  const sentiment = analysis.sentiment_analysis || {};
  const market = analysis.market_analysis || {};
  const current = market.current_signal || {};
  const trend = current.trend || market.trend_analysis || {};
  const volatility = current.volatility || market.volatility_regime || {};
  const anomaly = current.anomaly || analysis.anomaly_results || {};
  const ticker = market.ticker || report.ticker || analysis.ticker || "—";
  const price = trend.price;
  const dailyReturn = current.return_pct;

  const sentimentValue = sentiment.overall_sentiment || report.sentiment_assessment?.overall_sentiment;
  const sentimentScore = sentiment.sentiment_score ?? report.sentiment_assessment?.sentiment_score;
  const confidence = sentiment.confidence ?? report.sentiment_assessment?.confidence;
  const anomalyDetected = Boolean(anomaly.is_anomaly);
  const anomalyScore = anomaly.ensemble_score ?? anomaly.anomaly_score;

  return (
    <main className="dashboard">
      <section className="stock-header">
        <div>
          <div className="eyebrow">FINQ · MARKET ANALYSIS</div>
          <div className="stock-title-row">
            <h1>{ticker}</h1>
            {price != null && <strong className="stock-price">${Number(price).toFixed(2)}</strong>}
            {dailyReturn != null && (
              <span className={`stock-change ${Number(dailyReturn) >= 0 ? "up" : "down"}`}>
                {signedPct(dailyReturn)}
              </span>
            )}
          </div>
        </div>
        <div className="status-pill">{analysisLoading ? "SIGNALS READY" : "ANALYSIS COMPLETE"}</div>
      </section>

      <section className="metrics">
        <Metric label="TREND" value={pretty(trend.trend)} />
        <Metric label="SENTIMENT" value={pretty(sentimentValue)} />
        <Metric label="VOLATILITY" value={pretty(volatility.regime)} />
        <Metric label="ANOMALY" value={anomalyDetected ? "Detected" : "Clear"} />
      </section>

      <SentimentOverview sentiment={sentiment} report={report} />

      <section className="card chart-card">
        <div className="section-title">
          <span>PRICE & TREND</span>
          <span className="chart-source">YAHOO FINANCE</span>
        </div>
        <InteractivePriceChart points={history} />
        {historyError && <div className="chart-error">Chart data unavailable · {historyError}</div>}
      </section>

      <section className="card">
        <div className="section-title">MARKET CONTEXT</div>
        <div className="context-grid">
          <Context label="Momentum 20D" value={signedPct(trend.momentum_20_pct)} />
          <Context label="Trend Strength" value={valueOr(trend.trend_strength)} />
          <Context label="Volatility Percentile" value={volatility.historical_percentile != null ? pct(volatility.historical_percentile, 1) : "—"} />
          <Context label="Anomaly Score (0–1)" value={formatAnomaly(anomalyScore)} />
        </div>
      </section>

      <section className="card insight">
        <div className="section-title">MARKET INSIGHT</div>
        <p>{report.executive_summary || "Analysis completed, but the report did not return an executive summary."}</p>
        <div className="insight-meta">
          <span>Sentiment: <b>{pretty(sentimentValue)}</b>{sentimentScore != null ? ` · ${Number(sentimentScore).toFixed(3)}` : ""}</span>
          <span>Confidence: <b>{pretty(confidence)}</b></span>
          <span>Anomaly: <b>{anomalyDetected ? "Detected" : "Clear"}</b></span>
        </div>
      </section>
    </main>
  );
}

function SentimentOverview({ sentiment, report }) {
  const score = sentiment.sentiment_score ?? sentiment.sentiment_index ?? report.sentiment_assessment?.sentiment_score;
  const label = pretty(sentiment.overall_sentiment ?? report.sentiment_assessment?.overall_sentiment);
  const confidence = pretty(sentiment.confidence ?? report.sentiment_assessment?.confidence);
  const marketBias = pretty(sentiment.market_bias ?? report.sentiment_assessment?.market_bias);
  const relationship = pretty(sentiment.signal_relationship ?? report.sentiment_assessment?.signal_relationship);
  const evidence = sentiment.evidence_summary ?? report.sentiment_assessment?.evidence_summary ?? "";
  const themes = Array.isArray(sentiment.key_themes) ? sentiment.key_themes : [];
  const positive = Array.isArray(sentiment.positive_signals) ? sentiment.positive_signals : [];
  const negative = Array.isArray(sentiment.negative_signals) ? sentiment.negative_signals : [];
  const features = sentiment.features || {};
  const articleCount = features.total_articles ?? sentiment.article_count;
  const sourceCount = features.source_count ?? sentiment.sources?.length;
  const source = sentiment.data_source ?? sentiment.source_type ?? "FinBERT";

  if (!sentiment || Object.keys(sentiment).length === 0) return null;

  const numericScore = Number(score);
  const scoreText = Number.isFinite(numericScore) ? numericScore.toFixed(3) : "—";
  const scorePct = Number.isFinite(numericScore)
    ? Math.max(0, Math.min(100, ((numericScore + 1) / 2) * 100))
    : 50;
  const sentimentClass = String(label).toLowerCase() === "positive" ? "up" : String(label).toLowerCase() === "negative" ? "down" : "neutral";

  return (
    <section className="card sentiment-card">
      <div className="section-title">
        <span>SENTIMENT INTELLIGENCE</span>
        <span className="sentiment-source">{String(source).toUpperCase()}</span>
      </div>

      <div className="sentiment-topline">
        <div className="sentiment-stat primary">
          <small>OVERALL SENTIMENT</small>
          <strong className={sentimentClass}>{String(label).toUpperCase()}</strong>
          <div className="sentiment-meter" aria-label={`Sentiment score ${scoreText}`}>
            <span className="sentiment-meter-fill" style={{ width: `${scorePct}%` }} />
            <i className="sentiment-meter-mid" />
          </div>
          <div className="sentiment-score">Score <b>{scoreText}</b></div>
        </div>
        <SentimentStat label="CONFIDENCE" value={confidence} />
        <SentimentStat label="MARKET BIAS" value={marketBias} />
        <SentimentStat label="SIGNAL RELATIONSHIP" value={relationship} />
      </div>

      {evidence && <div className="sentiment-evidence">{evidence}</div>}

      {(articleCount != null || sourceCount != null) && (
        <div className="sentiment-data-row">
          {articleCount != null && <span><b>{articleCount}</b> articles analysed</span>}
          {sourceCount != null && <span><b>{sourceCount}</b> sources</span>}
        </div>
      )}

      {(positive.length || negative.length || themes.length) > 0 && (
        <div className="sentiment-details">
          {positive.length > 0 && <SignalList title="POSITIVE SIGNALS" items={positive} tone="up" />}
          {negative.length > 0 && <SignalList title="NEGATIVE SIGNALS" items={negative} tone="down" />}
          {themes.length > 0 && <SignalList title="KEY THEMES" items={themes} tone="neutral" />}
        </div>
      )}
    </section>
  );
}

function SentimentStat({ label, value }) {
  return (
    <div className="sentiment-stat">
      <small>{label}</small>
      <strong>{String(value ?? "—").toUpperCase()}</strong>
    </div>
  );
}

function SignalList({ title, items, tone }) {
  return (
    <div className="signal-list">
      <small>{title}</small>
      <ul>
        {items.slice(0, 3).map((item, index) => (
          <li key={`${title}-${index}`} className={tone}>{typeof item === "string" ? item : item?.title || item?.summary || JSON.stringify(item)}</li>
        ))}
      </ul>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <small>{label}</small>
      <strong>{String(value ?? "—")}</strong>
    </div>
  );
}

function Context({ label, value }) {
  return (
    <div>
      <small>{label}</small>
      <strong>{String(value ?? "—")}</strong>
    </div>
  );
}

