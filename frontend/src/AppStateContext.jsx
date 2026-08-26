/**
 * AppStateContext.jsx
 *
 * Single source of truth for all shared FINQ.AI application state.
 * Persists to sessionStorage under key "finqai_session_state".
 * Navigation between Main and Watchlist must NOT reset this state.
 */

import { createContext, useContext, useReducer, useEffect, useRef } from "react";

const SESSION_KEY = "finqai_session_state";

// ── Initial state ─────────────────────────────────────────────────────────────

const initialState = {
  // Navigation
  page: "main",

  // Watchlist (ONE source of truth)
  watchlist: [],

  // Main analysis
  query: "",
  analysisTargets: [],
  activeAnalysisTicker: "",
  analysis: null,
  analysisPreview: null,
  analysisLoading: false,
  analysisError: "",

  // Cached market history by ticker — survives page navigation
  marketHistory: {},
  marketHistoryLoading: {},
  marketHistoryErrors: {},

  // Chat — Main page
  mainChatMessages: [],

  // Chat — Watchlist page
  watchlistChatMessages: [],

  // Shared stock signal cache. Main page owns the comparison experience;
  // Watchlist can reuse whatever has already been loaded here.
  // { TICKER: { ticker, market, sentiment } }
  stockSignals: {},
  stockSignalLoading: {},
  stockSignalErrors: {},

  // Compact watchlist preview cache used by the left sidebar.
  watchlistPreview: [],
  watchlistPreviewKey: "",
  watchlistPreviewLoading: false,
  watchlistPreviewError: "",

  // Screening
  screeningResults: null,       // { period, topN, stocks: [...] }
  screeningConfig: null,        // { period, topN }
  screeningLoading: false,
  screeningError: "",

  // Portfolio
  portfolioResult: null,        // full API response
  portfolioCapital: null,       // number | null
  portfolioWeights: null,       // { TICKER: weight } | null
  portfolioStale: false,        // true when watchlist/capital/weights changed after last run
  portfolioAnalysing: false,
  portfolioError: "",
};

// ── Reducer ───────────────────────────────────────────────────────────────────

function reducer(state, action) {
  switch (action.type) {
    // Navigation
    case "SET_PAGE":
      return { ...state, page: action.payload };

    // Watchlist mutations
    case "SET_WATCHLIST":
      return {
        ...state,
        watchlist: action.payload,
        portfolioStale: state.portfolioResult != null,
      };
    case "ADD_TICKER": {
      const t = action.payload;
      if (state.watchlist.includes(t)) return state;
      return {
        ...state,
        watchlist: [...state.watchlist, t],
        portfolioStale: state.portfolioResult != null,
      };
    }
    case "REMOVE_TICKER":
      return {
        ...state,
        watchlist: state.watchlist.filter(t => t !== action.payload),
        portfolioStale: state.portfolioResult != null,
      };

    // Query + analysis
    case "SET_QUERY":
      return { ...state, query: action.payload };
    case "ANALYSIS_START":
      return { ...state, analysisLoading: true, analysisError: "", analysis: null, analysisPreview: null, analysisTargets: [], activeAnalysisTicker: "" };
    case "ANALYSIS_PREVIEW_SUCCESS":
      return { ...state, analysisPreview: action.payload, analysisError: "" };
    case "ANALYSIS_SUCCESS":
      return { ...state, analysisLoading: false, analysis: action.payload, analysisPreview: null, analysisError: "" };
    case "ANALYSIS_ERROR":
      return { ...state, analysisLoading: false, analysisError: action.payload };
    case "ANALYSIS_TARGETS_SET": {
      const targets = Array.from(new Set((action.payload || []).map(t => String(t).trim().toUpperCase()).filter(Boolean)));
      return {
        ...state,
        analysisTargets: targets,
        activeAnalysisTicker: state.activeAnalysisTicker && targets.includes(state.activeAnalysisTicker)
          ? state.activeAnalysisTicker
          : (targets[0] || ""),
      };
    }
    case "SET_ACTIVE_ANALYSIS_TICKER":
      return { ...state, activeAnalysisTicker: action.payload };

    // Main-page chart cache
    case "MARKET_HISTORY_START":
      return {
        ...state,
        marketHistoryLoading: { ...state.marketHistoryLoading, [action.ticker]: true },
        marketHistoryErrors: { ...state.marketHistoryErrors, [action.ticker]: "" },
      };
    case "MARKET_HISTORY_SUCCESS":
      return {
        ...state,
        marketHistory: { ...state.marketHistory, [action.ticker]: action.points || [] },
        marketHistoryLoading: { ...state.marketHistoryLoading, [action.ticker]: false },
        marketHistoryErrors: { ...state.marketHistoryErrors, [action.ticker]: "" },
      };
    case "MARKET_HISTORY_ERROR":
      return {
        ...state,
        marketHistoryLoading: { ...state.marketHistoryLoading, [action.ticker]: false },
        marketHistoryErrors: { ...state.marketHistoryErrors, [action.ticker]: action.payload },
      };

    // Main chat
    case "MAIN_CHAT_APPEND":
      return { ...state, mainChatMessages: [...state.mainChatMessages, action.payload] };
    case "MAIN_CHAT_SET":
      return { ...state, mainChatMessages: action.payload };

    // Watchlist chat
    case "WL_CHAT_APPEND":
      return { ...state, watchlistChatMessages: [...state.watchlistChatMessages, action.payload] };
    case "WL_CHAT_SET":
      return { ...state, watchlistChatMessages: action.payload };

    // Shared stock signal cache
    case "STOCK_SIGNAL_START":
      return {
        ...state,
        stockSignalLoading: { ...state.stockSignalLoading, [action.ticker]: true },
        stockSignalErrors: { ...state.stockSignalErrors, [action.ticker]: "" },
      };
    case "STOCK_SIGNAL_SUCCESS":
      return {
        ...state,
        stockSignals: { ...state.stockSignals, [action.ticker]: action.payload },
        stockSignalLoading: { ...state.stockSignalLoading, [action.ticker]: false },
        stockSignalErrors: { ...state.stockSignalErrors, [action.ticker]: "" },
      };
    case "STOCK_SIGNAL_ERROR":
      return {
        ...state,
        stockSignalLoading: { ...state.stockSignalLoading, [action.ticker]: false },
        stockSignalErrors: { ...state.stockSignalErrors, [action.ticker]: action.payload },
      };

    // Compact watchlist preview cache
    case "WATCHLIST_PREVIEW_START":
      return { ...state, watchlistPreviewLoading: true, watchlistPreviewError: "" };
    case "WATCHLIST_PREVIEW_SUCCESS":
      return {
        ...state,
        watchlistPreview: action.payload.items || [],
        watchlistPreviewKey: action.payload.key || "",
        watchlistPreviewLoading: false,
        watchlistPreviewError: "",
      };
    case "WATCHLIST_PREVIEW_ERROR":
      return { ...state, watchlistPreviewLoading: false, watchlistPreviewError: action.payload };


    // Screening
    case "SCREENING_START":
      return { ...state, screeningLoading: true, screeningError: "" };
    case "SCREENING_SUCCESS":
      return {
        ...state,
        screeningLoading: false,
        screeningResults: action.payload.results,
        screeningConfig: action.payload.config,
        screeningError: "",
      };
    case "SCREENING_ERROR":
      return { ...state, screeningLoading: false, screeningError: action.payload };

    // Portfolio
    case "PORTFOLIO_START":
      return { ...state, portfolioAnalysing: true, portfolioError: "" };
    case "PORTFOLIO_SUCCESS":
      return {
        ...state,
        portfolioAnalysing: false,
        portfolioResult: action.payload,
        portfolioStale: false,
        portfolioError: "",
      };
    case "PORTFOLIO_ERROR":
      return { ...state, portfolioAnalysing: false, portfolioError: action.payload };
    case "SET_PORTFOLIO_CAPITAL":
      return {
        ...state,
        portfolioCapital: action.payload,
        portfolioStale: state.portfolioResult != null,
      };
    case "SET_PORTFOLIO_WEIGHTS":
      return {
        ...state,
        portfolioWeights: action.payload,
        portfolioStale: state.portfolioResult != null,
      };
    case "MARK_PORTFOLIO_STALE":
      return { ...state, portfolioStale: true };

    // Bulk restore (sessionStorage)
    case "RESTORE":
      return { ...initialState, ...action.payload };

    default:
      return state;
  }
}

// ── Context ───────────────────────────────────────────────────────────────────

const AppStateContext = createContext(null);
const AppDispatchContext = createContext(null);

// ── sessionStorage helpers ────────────────────────────────────────────────────

function safeGetSession() {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function safeSaveSession(state) {
  try {
    // Strip non-serialisable or transient fields
    const toSave = {
      page:                  state.page,
      watchlist:             state.watchlist,
      query:                 state.query,
      analysisTargets:       state.analysisTargets,
      activeAnalysisTicker:  state.activeAnalysisTicker,
      analysis:              state.analysis,
      analysisError:         state.analysisError,
      marketHistory:         state.marketHistory,
      mainChatMessages:      state.mainChatMessages,
      watchlistChatMessages: state.watchlistChatMessages,
      stockSignals: state.stockSignals,
      watchlistPreview: state.watchlistPreview,
      watchlistPreviewKey: state.watchlistPreviewKey,
      screeningResults:      state.screeningResults,
      screeningConfig:       state.screeningConfig,
      portfolioResult:       state.portfolioResult,
      portfolioCapital:      state.portfolioCapital,
      portfolioWeights:      state.portfolioWeights,
      portfolioStale:        state.portfolioStale,
    };
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(toSave));
  } catch {
    // sessionStorage quota or unavailable — silently continue
  }
}

// ── Provider ──────────────────────────────────────────────────────────────────

export function AppStateProvider({ children }) {
  // Seed from sessionStorage on first mount
  const restored = safeGetSession();
  const [state, dispatch] = useReducer(
    reducer,
    restored
      ? {
          ...initialState,
          ...restored,
          // Older builds seeded demo stocks. Do not carry those defaults into
          // the user-controlled Watchlist.
          watchlist: Array.isArray(restored.watchlist) &&
            JSON.stringify(restored.watchlist.map(String).map(t => t.toUpperCase())) ===
              JSON.stringify(["NVDA", "MSFT", "GOOGL", "AMD"])
            ? []
            : (Array.isArray(restored.watchlist) ? restored.watchlist : []),
          // Never restore a stale prefilled analysis query on app startup.
          query: "",
          analysisLoading: false,
          portfolioAnalysing: false,
          screeningLoading: false,
          marketHistoryLoading: {},
          marketHistoryErrors: {},
        }
      : initialState
  );

  // Persist to sessionStorage whenever state changes
  const stateRef = useRef(state);
  stateRef.current = state;

  useEffect(() => {
    safeSaveSession(state);
  }, [state]);

  return (
    <AppStateContext.Provider value={state}>
      <AppDispatchContext.Provider value={dispatch}>
        {children}
      </AppDispatchContext.Provider>
    </AppStateContext.Provider>
  );
}

// ── Hooks ─────────────────────────────────────────────────────────────────────

export function useAppState() {
  const ctx = useContext(AppStateContext);
  if (!ctx) throw new Error("useAppState must be used inside AppStateProvider");
  return ctx;
}

export function useAppDispatch() {
  const ctx = useContext(AppDispatchContext);
  if (!ctx) throw new Error("useAppDispatch must be used inside AppStateProvider");
  return ctx;
}
