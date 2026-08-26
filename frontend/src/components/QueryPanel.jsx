export default function QueryPanel({query, setQuery, onAnalyse, loading}) {
  return (
    <section className="query-panel">
      <input
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => event.key === "Enter" && onAnalyse()}
        placeholder="Analyse a stock or ask about market behaviour…"
        name="finq-analysis-query"
        autoComplete="new-password"
        data-lpignore="true"
        autoCorrect="off"
        spellCheck={false}
        aria-label="Analysis query"
      />
      <button onClick={onAnalyse} disabled={loading}>
        {loading ? "ANALYSING…" : "ANALYSE ↗"}
      </button>
    </section>
  );
}
