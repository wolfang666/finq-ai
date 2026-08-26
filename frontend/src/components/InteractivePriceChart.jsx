import { useMemo, useState } from "react";

const RANGES = [
  { key: "30d", label: "30D", count: 30 },
  { key: "60d", label: "60D", count: 60 },
  { key: "3mo", label: "3M", count: 90 },
  { key: "6mo", label: "6M", count: 180 },
  { key: "1y", label: "1Y", count: 260 },
];

function money(value) {
  return Number.isFinite(Number(value)) ? `$${Number(value).toFixed(2)}` : "—";
}
function dateLabel(value) {
  if (!value) return "—";
  const d = new Date(`${value}T00:00:00Z`);
  return new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric" }).format(d);
}
function movingAverage(points, window) {
  return points.map((point, index) => {
    if (index < window - 1) return null;
    const values = points.slice(index - window + 1, index + 1).map(p => Number(p.close));
    return values.reduce((a, b) => a + b, 0) / values.length;
  });
}

export default function InteractivePriceChart({ points = [] }) {
  const [range, setRange] = useState("60d");
  const [show20, setShow20] = useState(true);
  const [show50, setShow50] = useState(true);
  const [hoverIndex, setHoverIndex] = useState(null);

  const data = useMemo(() => {
    const config = RANGES.find(item => item.key === range) || RANGES[1];
    return points.slice(-config.count).filter(p => Number.isFinite(Number(p.close)));
  }, [points, range]);

  const chart = useMemo(() => {
    if (data.length < 2) return null;
    const width = 1100, height = 330, left = 18, right = 18, top = 16, bottom = 34;
    const ma20 = movingAverage(data, 20);
    const ma50 = movingAverage(data, 50);
    const candles = data.flatMap(p => [Number(p.high ?? p.close), Number(p.low ?? p.close)]).filter(Number.isFinite);
    const overlays = [
      ...candles,
      ...(show20 ? ma20.filter(Number.isFinite) : []),
      ...(show50 ? ma50.filter(Number.isFinite) : []),
    ];
    const rawMin = Math.min(...overlays), rawMax = Math.max(...overlays);
    const pad = Math.max((rawMax - rawMin) * 0.08, rawMax * 0.002);
    const min = rawMin - pad, max = rawMax + pad;
    const x = i => left + (i / (data.length - 1)) * (width - left - right);
    const y = v => top + (1 - (v - min) / Math.max(max - min, 0.0001)) * (height - top - bottom);
    const path = series => series.map((v, i) => Number.isFinite(v) ? `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}` : "").filter(Boolean).join(" ");
    return { width, height, bottom, x, y, ma20, ma50, path };
  }, [data, show20, show50]);

  if (!chart) return <div className="chart-placeholder">Loading market price history…</div>;

  const selectedIndex = hoverIndex == null ? data.length - 1 : hoverIndex;
  const selected = data[selectedIndex];
  const selectedX = chart.x(selectedIndex);
  const open = Number(selected.open ?? selected.close);
  const high = Number(selected.high ?? selected.close);
  const low = Number(selected.low ?? selected.close);
  const close = Number(selected.close);
  const selected20 = chart.ma20[selectedIndex];
  const selected50 = chart.ma50[selectedIndex];
  const candleWidth = Math.max(2.5, Math.min(10, (chart.width - 40) / data.length * 0.62));

  return (
    <div className="interactive-chart">
      <div className="chart-toolbar">
        <div className="chart-range-group" role="group" aria-label="Chart range">
          {RANGES.map(item => (
            <button key={item.key} type="button" className={range === item.key ? "active" : ""} onClick={() => { setRange(item.key); setHoverIndex(null); }}>
              {item.label}
            </button>
          ))}
        </div>
        <div className="chart-toggle-group" role="group" aria-label="Chart overlays">
          <button type="button" className="active candle-toggle"><i className="legend-candle" /> CANDLES</button>
          <button type="button" className={show20 ? "active" : ""} onClick={() => setShow20(v => !v)}><i className="legend-ma20" /> MA20</button>
          <button type="button" className={show50 ? "active" : ""} onClick={() => setShow50(v => !v)}><i className="legend-ma50" /> MA50</button>
        </div>
      </div>

      <div className="chart-readout">
        <div><small>{dateLabel(selected.date)}</small><strong>{money(close)}</strong></div>
        <div><small>OPEN</small><strong>{money(open)}</strong></div>
        <div><small>HIGH</small><strong>{money(high)}</strong></div>
        <div><small>LOW</small><strong>{money(low)}</strong></div>
        <div><small>MA20</small><strong>{money(selected20)}</strong></div>
        <div><small>MA50</small><strong>{money(selected50)}</strong></div>
        <div className="chart-readout-hint">Move across chart to inspect</div>
      </div>

      <div className="interactive-chart-wrap">
        <svg
          viewBox={`0 0 ${chart.width} ${chart.height}`}
          preserveAspectRatio="none"
          className="interactive-chart-svg"
          role="img"
          aria-label="Interactive candlestick stock price chart"
          onMouseLeave={() => setHoverIndex(null)}
          onMouseMove={event => {
            const rect = event.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
            setHoverIndex(Math.round(ratio * (data.length - 1)));
          }}
          onTouchMove={event => {
            const touch = event.touches[0]; if (!touch) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (touch.clientX - rect.left) / rect.width));
            setHoverIndex(Math.round(ratio * (data.length - 1)));
          }}
        >
          {[0.2, 0.4, 0.6, 0.8].map(v => (
            <line key={v} x1="0" x2={chart.width} y1={chart.height * v} y2={chart.height * v} className="chart-grid" />
          ))}
          {data.map((p, i) => {
            const o = Number(p.open ?? p.close), h = Number(p.high ?? p.close), l = Number(p.low ?? p.close), c = Number(p.close);
            const rising = c >= o;
            const cx = chart.x(i);
            const bodyTop = chart.y(Math.max(o, c));
            const bodyBottom = chart.y(Math.min(o, c));
            const bodyHeight = Math.max(1.5, bodyBottom - bodyTop);
            return (
              <g key={`${p.date}-${i}`} className={rising ? "candle candle-up" : "candle candle-down"}>
                <line x1={cx} x2={cx} y1={chart.y(h)} y2={chart.y(l)} className="candle-wick" />
                <rect x={cx - candleWidth / 2} y={bodyTop} width={candleWidth} height={bodyHeight} className="candle-body" />
              </g>
            );
          })}
          {show20 && <path d={chart.path(chart.ma20)} className="chart-ma20" />}
          {show50 && <path d={chart.path(chart.ma50)} className="chart-ma50" />}
          <line x1={selectedX} x2={selectedX} y1={10} y2={chart.height - chart.bottom} className="chart-crosshair" />
        </svg>
      </div>

      <div className="chart-footer">
        <span>{dateLabel(data[0]?.date)}</span>
        <span>Last {money(data.at(-1)?.close)}</span>
        <span>{dateLabel(data.at(-1)?.date)}</span>
      </div>
    </div>
  );
}
