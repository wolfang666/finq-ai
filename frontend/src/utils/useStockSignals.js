import { useEffect } from "react";
import { useAppState, useAppDispatch } from "../AppStateContext";

/**
 * Load comparison signals independently per ticker.
 *
 * Important: this hook never waits for the complete comparison. Every ticker
 * gets its own request and is committed to the shared AppState cache as soon
 * as it is ready, so cards can render progressively (1/4, 2/4, ...).
 */
export function useStockSignals(tickers = []) {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const signals = state.stockSignals || {};
  const loading = state.stockSignalLoading || {};
  const key = tickers.map(t => String(t).trim().toUpperCase()).filter(Boolean).join("|");

  useEffect(() => {
    const requested = Array.from(new Set(
      tickers.map(t => String(t || "").trim().toUpperCase()).filter(Boolean)
    ));
    if (!requested.length) return;

    requested.forEach(ticker => {
      if (signals[ticker] || loading[ticker]) return;

      dispatch({ type: "STOCK_SIGNAL_START", ticker });

      fetch(`/api/watchlist/compare?tickers=${encodeURIComponent(ticker)}&detailed=true`, {
        headers: { Accept: "application/json" },
      })
        .then(async response => {
          const text = await response.text();
          let data = {};
          if (text.trim()) {
            try { data = JSON.parse(text); }
            catch { throw new Error(`Comparison API returned invalid JSON (HTTP ${response.status}).`); }
          }
          if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);

          // Be tolerant of backend key casing while keeping the canonical
          // ticker in the client cache.
          const rawSignals = data?.signals || {};
          const item = rawSignals[ticker] ||
            Object.entries(rawSignals).find(([key]) => key.toUpperCase() === ticker)?.[1];

          if (!item) {
            const apiError = data?.errors?.[ticker];
            throw new Error(apiError || "No market/sentiment signal returned.");
          }
          return item;
        })
        .then(item => dispatch({
          type: "STOCK_SIGNAL_SUCCESS",
          ticker,
          payload: item,
        }))
        .catch(err => dispatch({
          type: "STOCK_SIGNAL_ERROR",
          ticker,
          payload: err.message || "Signal unavailable",
        }));
    });
  }, [key, dispatch]);

  return {
    signals,
    loading,
    errors: state.stockSignalErrors || {},
    ready: tickers.filter(t => Boolean(signals[String(t).toUpperCase()])),
  };
}
