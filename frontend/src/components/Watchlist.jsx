/**
 * Watchlist.jsx — compact sidebar snapshot.
 *
 * Uses shared watchlist from AppStateContext.
 * Only fetches once per watchlist change (uses cached data when tickers haven't changed).
 */

import { useEffect } from "react";
import { useAppState, useAppDispatch } from "../AppStateContext";

async function readJsonResponse(response) {
  const text = await response.text();
  let data = null;
  if (text.trim()) {
    try { data = JSON.parse(text); }
    catch { throw new Error(`Watchlist API returned non-JSON (${response.status}).`); }
  }
  if (!response.ok) {
    throw new Error(data?.detail || data?.error || `HTTP ${response.status}`);
  }
  return data;
}

export default function Watchlist() {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const { watchlist, watchlistPreview: items, watchlistPreviewKey, watchlistPreviewLoading, watchlistPreviewError } = state;

  const tickers = Array.isArray(watchlist) ? watchlist : [];
  const tickerKey = tickers.join(",");

  useEffect(() => {
    if (!tickers.length) {
      if (watchlistPreviewKey !== "") {
        dispatch({ type: "WATCHLIST_PREVIEW_SUCCESS", payload: { items: [], key: "" } });
      }
      return;
    }
    if (watchlistPreviewKey === tickerKey || watchlistPreviewLoading) return;

    dispatch({ type: "WATCHLIST_PREVIEW_START" });
    const params = new URLSearchParams();
    tickers.forEach(t => params.append("tickers", t));
    params.set("period", "1y");

    fetch(`/api/watchlist/analyse?${params}`)
      .then(readJsonResponse)
      .then(data => {
        const metrics = data.metrics || {};
        const nextItems = Object.values(metrics).map(m => ({
          ticker: m.ticker,
          return: (m.cumulative_return ?? 0) * 100,
          vol: (m.annualized_volatility ?? 0) * 100,
        }));
        dispatch({ type: "WATCHLIST_PREVIEW_SUCCESS", payload: { items: nextItems, key: tickerKey } });
      })
      .catch(err => dispatch({ type: "WATCHLIST_PREVIEW_ERROR", payload: err.message }));
  }, [tickerKey, watchlistPreviewKey, watchlistPreviewLoading, dispatch]);

  return (
    <section className="panel watchlist">
      <div className="section-title">
        <span>WATCHLIST</span>
        <small>{items.length ? `${items.length} TRACKED` : watchlistPreviewLoading ? "LOADING" : "—"}</small>
      </div>

      <div className="watch-grid">
        {items.map(item => (
          <div className="watch-item" key={item.ticker}>
            <strong>{item.ticker}</strong>
            <span className={item.return >= 0 ? "up" : "down"}>
              {item.return >= 0 ? "+" : ""}{item.return.toFixed(1)}%
            </span>
            <small>{item.vol.toFixed(1)}% vol</small>
          </div>
        ))}
        {!items.length && (
          <div className="watch-loading">
            {watchlistPreviewError ? "Watchlist unavailable" : watchlist.length ? "Loading watchlist…" : "No stocks added yet"}
          </div>
        )}
      </div>

      <button className="secondary" onClick={() => dispatch({ type: "SET_PAGE", payload: "watchlist" })}>
        OPEN WATCHLIST ↗
      </button>
    </section>
  );
}
