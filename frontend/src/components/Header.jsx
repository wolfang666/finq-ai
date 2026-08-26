export default function Header({ page = "main", onNavigate }) {
  return (
    <header className="topbar">
      <div style={{ display: "flex", alignItems: "center", gap: "18px" }}>
        <div className="brand">FINQ<span>.AI</span></div>
        {page === "watchlist" && (
          <button
            className="header-back"
            type="button"
            onClick={() => onNavigate?.("main")}
            aria-label="Back to analysis"
          >
            ← BACK
          </button>
        )}
      </div>
      <div className="live"><i /> LIVE</div>
    </header>
  );
}
