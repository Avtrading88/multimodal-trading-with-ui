import { useEffect, useMemo, useRef, useState } from "react";
import {
  ComposedChart,
  Line,
  Area,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
  ReferenceLine,
  PieChart,
  Pie,
  Cell,
} from "recharts";

import "./App.css";

function useLocalStorageState(key, initialValue) {
  const [value, setValue] = useState(() => {
    try {
      const raw = localStorage.getItem(key);
      if (raw == null) return initialValue;
      return JSON.parse(raw);
    } catch {
      return initialValue;
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // ignore quota / private mode
    }
  }, [key, value]);

  return [value, setValue];
}

const DEFAULT_API_URL = "http://localhost:8000";
const PRESETS = [
  { value: "AAPL", label: "AAPL — Apple" },
  { value: "NVDA", label: "NVDA — NVIDIA" },
  { value: "MSFT", label: "MSFT — Microsoft" },
  { value: "TSLA", label: "TSLA — Tesla" },
  { value: "BTC-USD", label: "BTC-USD — Bitcoin (USD)" },
  { value: "ETH-USD", label: "ETH-USD — Ethereum (USD)" },
];

function normalizeTicker(input) {
  return String(input || "")
    .trim()
    .toUpperCase();
}

function safeJsonParse(text) {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export default function App() {
  const [ticker, setTicker] = useState("AAPL");
  const [customTicker, setCustomTicker] = useState("AAPL");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [successMsg, setSuccessMsg] = useState("");
  const [result, setResult] = useState(null);
  const [showTechnical, setShowTechnical] = useState(false);

  const [apiUrl, setApiUrl] = useLocalStorageState(
    "trading_ui_api_url",
    import.meta?.env?.VITE_API_URL || DEFAULT_API_URL
  );

  const [timeWindow, setTimeWindow] = useLocalStorageState(
    "trading_ui_time_window",
    180
  );

  const [seriesToggles, setSeriesToggles] = useLocalStorageState(
    "trading_ui_series_toggles",
    { price: true, equity: true, signal: true }
  );

  const [runHistory, setRunHistory] = useLocalStorageState(
    "trading_ui_run_history",
    []
  );

  const [watchlist, setWatchlist] = useLocalStorageState(
    "trading_ui_watchlist",
    ["AAPL", "NVDA", "BTC-USD"]
  );

  const [compareTicker, setCompareTicker] = useState("NVDA");
  const [compareResult, setCompareResult] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [showCompare, setShowCompare] = useState(false);

  const lastRunAbortRef = useRef(null);

  const activeTicker = useMemo(
    () => normalizeTicker(customTicker || ticker),
    [customTicker, ticker]
  );

  const chartData = useMemo(() => {
    if (!result?.series?.dates) return [];

    const dates = result.series.dates || [];
    const close = result.series.close || [];
    const equity = result.series.equity || [];
    const signal = result.series.signal || [];

    const base = dates.map((d, i) => ({
      date: d?.slice(0, 10) || String(i),
      close: close[i] ?? null,
      equity: (equity[i] ?? close[i]) ?? null,
      signal: signal[i] ?? null,
    }));

    const w = Number(timeWindow);
    if (!Number.isFinite(w) || w <= 0) return base;
    return base.slice(Math.max(0, base.length - w));
  }, [result, timeWindow]);

  const compareChartData = useMemo(() => {
    if (!showCompare || !compareResult?.series?.dates) return null;
    const dates = compareResult.series.dates || [];
    const close = compareResult.series.close || [];
    const base = dates.map((d, i) => ({
      date: d?.slice(0, 10) || String(i),
      compareClose: close[i] ?? null,
    }));
    const w = Number(timeWindow);
    if (!Number.isFinite(w) || w <= 0) return base;
    return base.slice(Math.max(0, base.length - w));
  }, [compareResult, showCompare, timeWindow]);

  const mergedChartData = useMemo(() => {
    if (!compareChartData) return chartData;
    const map = new Map(chartData.map((row) => [row.date, { ...row }]));
    for (const row of compareChartData) {
      const existing = map.get(row.date);
      if (existing) existing.compareClose = row.compareClose;
      else map.set(row.date, { date: row.date, close: null, equity: null, signal: null, ...row });
    }
    return Array.from(map.values()).sort((a, b) =>
      String(a.date).localeCompare(String(b.date))
    );
  }, [chartData, compareChartData]);


  const chartExplainers = [
    {
      title: "Stock price",
      text: "Shows how the selected asset moved. Useful for seeing the market trend.",
    },
    {
      title: "Strategy value",
      text: "Shows how the trading strategy equity changed over time.",
    },
    {
      title: "Signals",
      text: "Green bars mean the model preferred long exposure. Red bars mean short or risk-off pressure.",
    },
  ];

  const fancyChartData = useMemo(() => {
    if (!mergedChartData?.length) return [];

    let peak = 1;
    let prevEquity = null;

    return mergedChartData.map((row) => {
      const equity = Number(row.equity ?? 1);

      if (Number.isFinite(equity)) {
        peak = Math.max(peak, equity);
      }

      const drawdown = peak > 0 && Number.isFinite(equity) ? (equity / peak - 1) * 100 : 0;
      const dailyReturn = prevEquity && equity ? ((equity / prevEquity) - 1) * 100 : 0;

      if (Number.isFinite(equity) && equity > 0) {
        prevEquity = equity;
      }

      const signal = Number(row.signal ?? 0);

      return {
        ...row,
        drawdown,
        dailyReturn,
        longSignal: signal > 0 ? Math.abs(signal) : 0,
        shortSignal: signal < 0 ? Math.abs(signal) : 0,
      };
    });
  }, [mergedChartData]);

  const signalPieData = useMemo(() => {
    if (!mergedChartData?.length) return [];

    const longDays = mergedChartData.filter((x) => Number(x.signal) > 0).length;
    const shortDays = mergedChartData.filter((x) => Number(x.signal) < 0).length;
    const cashDays = Math.max(0, mergedChartData.length - longDays - shortDays);

    return [
      { name: "Cash / no trade", value: cashDays, color: "#64748b" },
      { name: "Long", value: longDays, color: "#22c55e" },
      { name: "Short", value: shortDays, color: "#ef4444" },
    ];
  }, [mergedChartData]);

  const returnHistogramData = useMemo(() => {
    if (!fancyChartData?.length) return [];

    const bins = [
      { name: "Big loss", range: "< -2%", min: -999, max: -2, count: 0 },
      { name: "Small loss", range: "-2% to 0%", min: -2, max: 0, count: 0 },
      { name: "Small gain", range: "0% to 2%", min: 0, max: 2, count: 0 },
      { name: "Big gain", range: "> 2%", min: 2, max: 999, count: 0 },
    ];

    for (const row of fancyChartData) {
      const r = Number(row.dailyReturn);
      if (!Number.isFinite(r)) continue;

      const bin = bins.find((b) => r >= b.min && r < b.max);
      if (bin) bin.count += 1;
    }

    return bins;
  }, [fancyChartData]);

  async function postRun({ runTicker, signal }) {
    const url = `${String(apiUrl || DEFAULT_API_URL).replace(/\/$/, "")}/run`;
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker: runTicker }),
      signal,
    });

    const text = await response.text();
    const data = safeJsonParse(text);

    if (!response.ok) {
      const detail = data?.detail || text || "Unknown error";
      if (String(detail).toLowerCase().includes("missing price csv")) {
        throw new Error(
          `Price data is missing for ${runTicker}. Please download data for this asset first.`
        );
      }
      throw new Error(String(detail).slice(0, 5000));
    }

    return data ?? {};
  }

  function pushHistory(entry) {
    setRunHistory((prev) => {
      const next = [entry, ...(Array.isArray(prev) ? prev : [])];
      return next.slice(0, 25);
    });
  }

  async function handleAnalyze() {
    setLoading(true);
    setErrorMsg("");
    setSuccessMsg("");
    setResult(null);

    setCompareResult(null);
    setShowCompare(false);

    if (lastRunAbortRef.current) {
      lastRunAbortRef.current.abort();
    }
    const ac = new AbortController();
    lastRunAbortRef.current = ac;

    try {
      const runTicker = activeTicker;
      if (!runTicker) throw new Error("Please enter a ticker symbol.");

      const data = await postRun({ runTicker, signal: ac.signal });
      setResult(data);
      setSuccessMsg(`Analysis complete for ${runTicker}`);

      pushHistory({
        ts: Date.now(),
        ticker: runTicker,
        run_id: data?.run_id ?? null,
        metrics: data?.metrics ?? null,
        series: data?.series ?? null,
      });
    } catch (err) {
      if (String(err.message).includes("Failed to fetch")) {
        setErrorMsg(
          `Cannot connect to backend. Please make sure it is running and reachable at ${apiUrl}`
        );
      } else if (String(err.name) === "AbortError") {
        setErrorMsg("Request was cancelled.");
      } else {
        setErrorMsg(err.message);
      }
    } finally {
      setLoading(false);
    }
  }

  async function handleCompare() {
    setCompareLoading(true);
    setErrorMsg("");
    setSuccessMsg("");

    try {
      const baseTicker = activeTicker;
      const other = normalizeTicker(compareTicker);
      if (!baseTicker) throw new Error("Please enter a base ticker first.");
      if (!other) throw new Error("Please enter a compare ticker.");
      if (other === baseTicker) throw new Error("Compare ticker must be different.");

      if (!result) {
        const data = await postRun({ runTicker: baseTicker });
        setResult(data);
      }

      const compareData = await postRun({ runTicker: other });
      setCompareResult(compareData);
      setShowCompare(true);
      setSuccessMsg(`Comparison ready: ${baseTicker} vs ${other}`);
    } catch (err) {
      if (String(err.message).includes("Failed to fetch")) {
        setErrorMsg(
          `Cannot connect to backend. Please make sure it is running and reachable at ${apiUrl}`
        );
      } else {
        setErrorMsg(err.message);
      }
    } finally {
      setCompareLoading(false);
    }
  }

  const metrics = result?.metrics || {};

  function formatMetricValue(key, value) {
    if (value === null || value === undefined) return "-";

    if (typeof value === "string") return value;

    if (typeof value === "number") {
      const k = key.toLowerCase();
      if (k.includes("accuracy")) return (value * 100).toFixed(2) + "%";
      if (k.includes("drawdown")) return (value * 100).toFixed(2) + "%";
      if (k.includes("cagr")) return (value * 100).toFixed(2) + "%";
      if (k.includes("vol")) return (value * 100).toFixed(2) + "%";
      return Number.isInteger(value) ? String(value) : value.toFixed(4);
    }

    return String(value);
  }

  const preferredMetricOrder = [
    "accuracy",
    "sharpe",
    "cagr",
    "ann_vol",
    "max_drawdown",
    "avg_trade_ret",
    "turnover",
  ];

  const metricEntries = Object.entries(metrics);
  const sortedMetricEntries = [
    ...preferredMetricOrder
      .filter((k) => k in metrics)
      .map((k) => [k, metrics[k]]),
    ...metricEntries.filter(
      ([k]) =>
        !preferredMetricOrder.includes(k) &&
        k !== "equity_csv" &&
        k !== "evidently_report"
    ),
  ];

  const primaryMetrics = [
    ["accuracy", "Model Accuracy"],
    ["sharpe", "Sharpe"],
    ["cagr", "CAGR"],
    ["ann_vol", "Ann. Vol"],
    ["max_drawdown", "Max Drawdown"],
    ["avg_trade_ret", "Avg Trade"],
    ["turnover", "Turnover"],
  ];

  function getMetric(key) {
    if (!(key in metrics)) return null;
    return formatMetricValue(key, metrics[key]);
  }

  function downloadText(filename, text, mime = "text/plain") {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportJson() {
    if (!result) return;
    downloadText(
      `${activeTicker || "run"}-analysis.json`,
      JSON.stringify(result, null, 2),
      "application/json"
    );
  }

  function exportSeriesCsv() {
    const s = result?.series;
    if (!s?.dates) return;
    const rows = ["date,close,equity,signal"];
    for (let i = 0; i < s.dates.length; i++) {
      const d = String(s.dates[i] || "").slice(0, 10);
      const c = s.close?.[i] ?? "";
      const e = s.equity?.[i] ?? "";
      const sig = s.signal?.[i] ?? "";
      rows.push(`${d},${c},${e},${sig}`);
    }
    downloadText(`${activeTicker || "run"}-series.csv`, rows.join("\n"), "text/csv");
  }

  function addToWatchlist(sym) {
    const s = normalizeTicker(sym);
    if (!s) return;
    setWatchlist((prev) => {
      const arr = Array.isArray(prev) ? prev : [];
      if (arr.includes(s)) return arr;
      return [s, ...arr].slice(0, 20);
    });
  }

  function removeFromWatchlist(sym) {
    const s = normalizeTicker(sym);
    setWatchlist((prev) =>
      Array.isArray(prev) ? prev.filter((x) => x !== s) : []
    );
  }

  function loadFromHistory(item) {
    if (!item) return;
    setResult({ series: item.series, metrics: item.metrics, run_id: item.run_id });
    setCustomTicker(item.ticker);
    setTicker(item.ticker);
    setSuccessMsg(`Loaded saved run for ${item.ticker}`);
    setErrorMsg("");
  }

  const backendHint = String(apiUrl || DEFAULT_API_URL);
  const canExport = Boolean(result);
  const mergedTickerLabel = showCompare
    ? `${activeTicker} vs ${normalizeTicker(compareTicker)}`
    : activeTicker;

  return (
    <div className="page">
      <div className="container">
        <header className="topbar">
          <div>
            <div className="title">Trading Analysis Dashboard</div>
            <div className="subtitle">
              Pick an asset and click Analyze to view model signals, portfolio performance,
              risk, and easy-to-read trading explanations. Works with stocks
              and crypto tickers.
            </div>
          </div>

          <div className="statusPill" title={loading ? "Running analysis" : "Ready"}>
            <span className={`dot ${loading ? "dotBusy" : "dotOk"}`} />
            {loading ? "Running" : "Ready"}
          </div>
        </header>

        {/* Controls */}
        <section className="card controls">
          <div className="controlBlock">
            <label className="label">Ticker preset</label>
            <select
              className="select"
              value={ticker}
              onChange={(e) => {
                const v = e.target.value;
                setTicker(v);
                setCustomTicker(v);
              }}
              disabled={loading || compareLoading}
            >
              {PRESETS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>

            <div className="row">
              <div className="rowGrow">
                <label className="label">Or type a ticker</label>
                <input
                  className="input"
                  value={customTicker}
                  onChange={(e) => setCustomTicker(e.target.value)}
                  placeholder="e.g. SPY, AMZN, EURUSD=X"
                  disabled={loading || compareLoading}
                  spellCheck={false}
                />
              </div>
              <button
                className="button buttonGhost compact"
                onClick={() => addToWatchlist(activeTicker)}
                disabled={loading || compareLoading}
                title="Save to watchlist"
              >
                + Watch
              </button>
            </div>
          </div>

          <div className="controlBlock">
            <label className="label">Time window (days)</label>
            <div className="seg">
              {[30, 90, 180, 365, 999999].map((n) => (
                <button
                  key={n}
                  className={`segBtn ${Number(timeWindow) === n ? "segBtnActive" : ""}`}
                  onClick={() => setTimeWindow(n)}
                  disabled={loading || compareLoading}
                  title={n === 999999 ? "Show all points" : `Show last ${n} points`}
                >
                  {n === 999999 ? "ALL" : n}
                </button>
              ))}
            </div>
            <div className="hint">Filters the chart only (does not change backend run).</div>
          </div>

          <div className="controlBlock right">
            <div className="row rightRow">
              <button
                className="button"
                onClick={handleAnalyze}
                disabled={loading || compareLoading}
              >
                {loading ? "Analyzing…" : "Analyze"}
              </button>
              <button
                className="button buttonGhost"
                onClick={() => {
                  if (lastRunAbortRef.current) lastRunAbortRef.current.abort();
                }}
                disabled={!loading}
                title="Cancel in-flight request"
              >
                Cancel
              </button>
            </div>
            <div className="hint">
              Backend: <span className="mono">{backendHint}</span>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="sectionHeader">
            <div>
              <div className="sectionKicker">Options</div>
              <div className="sectionTitle">Compare • Toggle series • Export</div>
            </div>
            <div className="sectionRight">
              <button
                className="button buttonGhost"
                onClick={() => setShowTechnical(false)}
                title="Hide debug section"
              >
                Clean view
              </button>
            </div>
          </div>

          <div className="grid2">
            <div className="subCard">
              <div className="subTitle">Compare</div>
              <div className="row">
                <input
                  className="input"
                  value={compareTicker}
                  onChange={(e) => setCompareTicker(e.target.value)}
                  placeholder="Compare ticker (e.g. SPY)"
                  disabled={loading || compareLoading}
                  spellCheck={false}
                />
                <button
                  className="button"
                  onClick={handleCompare}
                  disabled={loading || compareLoading}
                  title="Runs the backend for the compare ticker and overlays its price line"
                >
                  {compareLoading ? "Comparing…" : "Compare"}
                </button>
                {showCompare && (
                  <button
                    className="button buttonGhost"
                    onClick={() => {
                      setShowCompare(false);
                      setCompareResult(null);
                    }}
                    disabled={loading || compareLoading}
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="hint">
                Overlay: <span className="mono">{mergedTickerLabel}</span>
              </div>
            </div>

            <div className="subCard">
              <div className="subTitle">Chart series</div>
              <div className="toggleRow">
                {[
                  { key: "price", label: "Price" },
                  { key: "equity", label: "Equity" },
                  { key: "signal", label: "Signal" },
                ].map((t) => (
                  <button
                    key={t.key}
                    className={`chip ${seriesToggles?.[t.key] ? "chipOn" : ""}`}
                    onClick={() =>
                      setSeriesToggles((prev) => ({
                        ...(prev || {}),
                        [t.key]: !prev?.[t.key],
                      }))
                    }
                    disabled={loading}
                  >
                    {seriesToggles?.[t.key] ? "✓ " : ""}
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="row spaced">
                <button
                  className="button buttonGhost"
                  onClick={() => setSeriesToggles({ price: true, equity: true, signal: true })}
                  disabled={loading}
                >
                  Reset
                </button>
                <div className="row">
                  <button
                    className="button buttonGhost"
                    onClick={exportJson}
                    disabled={!canExport}
                    title="Download full backend output"
                  >
                    Export JSON
                  </button>
                  <button
                    className="button buttonGhost"
                    onClick={exportSeriesCsv}
                    disabled={!canExport}
                    title="Download dates/close/equity/signal"
                  >
                    Export CSV
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div className="grid2">
            <div className="subCard">
              <div className="subTitle">Backend URL</div>
              <div className="row">
                <input
                  className="input"
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  placeholder={DEFAULT_API_URL}
                  disabled={loading || compareLoading}
                  spellCheck={false}
                />
                <button
                  className="button buttonGhost"
                  onClick={() => setApiUrl(DEFAULT_API_URL)}
                  disabled={loading || compareLoading}
                >
                  Reset
                </button>
              </div>
              <div className="hint">
                Tip: set <span className="mono">VITE_API_URL</span> in <span className="mono">.env</span> for defaults.
              </div>
            </div>

            <div className="subCard">
              <div className="subTitle">Watchlist</div>
              {Array.isArray(watchlist) && watchlist.length ? (
                <div className="watchlist">
                  {watchlist.map((sym) => (
                    <div key={sym} className="watchItem">
                      <button
                        className="linkBtn"
                        onClick={() => {
                          setCustomTicker(sym);
                          setTicker(sym);
                        }}
                        title="Use this ticker"
                      >
                        {sym}
                      </button>
                      <button
                        className="iconBtn"
                        onClick={() => removeFromWatchlist(sym)}
                        title="Remove"
                      >
                        ✕
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty">No saved tickers yet. Use “+ Watch”.</div>
              )}
            </div>
          </div>

          {Array.isArray(runHistory) && runHistory.length > 0 && (
            <div className="subCard" style={{ marginTop: 12 }}>
              <div className="subTitle">Recent runs (saved locally)</div>
              <div className="history">
                {runHistory.slice(0, 10).map((h, idx) => (
                  <button
                    key={`${h.ts}-${idx}`}
                    className="historyRow"
                    onClick={() => loadFromHistory(h)}
                    title="Click to load"
                  >
                    <span className="mono">{h.ticker}</span>
                    <span className="muted">
                      {new Date(h.ts).toLocaleString()} {h.run_id ? `• ${String(h.run_id).slice(0, 8)}…` : ""}
                    </span>
                  </button>
                ))}
              </div>
              <div className="row spaced" style={{ marginTop: 10 }}>
                <div className="hint">Stored in your browser (localStorage).</div>
                <button
                  className="button buttonGhost"
                  onClick={() => setRunHistory([])}
                  disabled={loading}
                >
                  Clear history
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Messages */}
        {errorMsg && (
          <div className="alert alertError">❌ {errorMsg}</div>
        )}

        {successMsg && (
          <div className="alert alertSuccess">✅ {successMsg}</div>
        )}

        {/* Metrics */}
        <section className="card">
          <div className="sectionHeader">
            <div>
              <div className="sectionKicker">Key results</div>
              <div className="sectionTitle">Performance snapshot</div>
            </div>
            <div className="sectionRight">
              <span className="badge">{activeTicker}</span>
              {result?.run_id && (
                <span className="badge badgeSoft">
                  Run: {String(result.run_id).slice(0, 8)}…
                </span>
              )}
            </div>
          </div>

          {sortedMetricEntries.length === 0 ? (
            <div className="empty">Run an analysis to populate metrics.</div>
          ) : (
            <div className="metricGrid">
              {primaryMetrics
                .map(([key, label]) => ({ key, label, value: getMetric(key) }))
                .filter((m) => m.value !== null)
                .map((m) => (
                  <div key={m.key} className="metricCard">
                    <div className="metricLabel">{m.label}</div>
                    <div className="metricValue">{m.value}</div>
                  </div>
                ))}

              {sortedMetricEntries
                .filter(([k]) => !primaryMetrics.some(([pk]) => pk === k))
                .slice(0, 6)
                .map(([key, value]) => (
                  <div key={key} className="metricCard metricCardSoft">
                    <div className="metricLabel">
                      {key.replaceAll("_", " ").toUpperCase()}
                    </div>
                    <div className="metricValue">{formatMetricValue(key, value)}</div>
                  </div>
                ))}
            </div>
          )}
        </section>

        {/* Charts */}
        <section className="card">
          <div className="sectionHeader">
            <div>
              <div className="sectionKicker">Charts</div>
              <div className="sectionTitle">Easy trading story</div>
            </div>
            <div className="sectionRight">
              {showCompare && (
                <span className="badge badgeSoft">
                  Compare: {normalizeTicker(compareTicker)}
                </span>
              )}
              <span className="badge badgeSoft">Human-readable view</span>
            </div>
          </div>

          <div className="chartExplainerGrid">
            {chartExplainers.map((item) => (
              <div key={item.title} className="chartExplainer">
                <div className="chartExplainerTitle">{item.title}</div>
                <div className="chartExplainerText">{item.text}</div>
              </div>
            ))}
          </div>

          <div className="chartWrap chartWrapLarge">
            {loading ? (
              <div className="skeleton" />
            ) : fancyChartData.length === 0 ? (
              <div className="empty">
                No chart data yet. Run an analysis to see price, strategy value, and model signals.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={fancyChartData}
                  margin={{ top: 18, right: 24, bottom: 26, left: 10 }}
                >
                  <defs>
                    <linearGradient id="equityGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.42} />
                      <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0.03} />
                    </linearGradient>
                    <linearGradient id="longGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#22c55e" stopOpacity={0.55} />
                      <stop offset="95%" stopColor="#22c55e" stopOpacity={0.06} />
                    </linearGradient>
                    <linearGradient id="shortGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#ef4444" stopOpacity={0.55} />
                      <stop offset="95%" stopColor="#ef4444" stopOpacity={0.06} />
                    </linearGradient>
                  </defs>

                  <CartesianGrid stroke="rgba(255,255,255,0.07)" vertical={false} />
                  <XAxis
                    dataKey="date"
                    minTickGap={34}
                    tick={{ fill: "rgba(255,255,255,0.58)", fontSize: 12 }}
                    axisLine={{ stroke: "rgba(255,255,255,0.14)" }}
                    tickLine={false}
                  />
                  <YAxis
                    yAxisId="price"
                    domain={["auto", "auto"]}
                    tick={{ fill: "rgba(255,255,255,0.58)", fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis yAxisId="equity" hide domain={["auto", "auto"]} />
                  <YAxis yAxisId="signal" hide domain={[0, 1]} />

                  <Tooltip
                    contentStyle={{
                      background: "rgba(10, 15, 30, 0.96)",
                      border: "1px solid rgba(255,255,255,0.14)",
                      borderRadius: 14,
                      color: "#fff",
                      boxShadow: "0 22px 60px rgba(0,0,0,0.45)",
                    }}
                    formatter={(value, name) => {
                      if (value == null) return ["-", name];
                      if (String(name).includes("Signal")) return [Number(value).toFixed(2), name];
                      return [Number(value).toFixed(2), name];
                    }}
                    labelStyle={{ color: "rgba(255,255,255,0.72)" }}
                  />
                  <Legend
                    verticalAlign="bottom"
                    wrapperStyle={{ color: "rgba(255,255,255,0.76)", fontSize: 12, paddingTop: 12 }}
                  />
                  <ReferenceLine yAxisId="signal" y={0} stroke="rgba(255,255,255,0.12)" />

                  {seriesToggles?.signal && (
                    <>
                      <Bar
                        yAxisId="signal"
                        dataKey="longSignal"
                        name="Green bars: model wants LONG"
                        barSize={3}
                        fill="url(#longGradient)"
                        radius={[3, 3, 0, 0]}
                        isAnimationActive
                      />
                      <Bar
                        yAxisId="signal"
                        dataKey="shortSignal"
                        name="Red bars: model wants SHORT"
                        barSize={3}
                        fill="url(#shortGradient)"
                        radius={[3, 3, 0, 0]}
                        isAnimationActive
                      />
                    </>
                  )}

                  {seriesToggles?.equity && (
                    <Area
                      yAxisId="equity"
                      type="monotone"
                      dataKey="equity"
                      name="Purple area: strategy value"
                      stroke="#8b5cf6"
                      fill="url(#equityGradient)"
                      strokeWidth={3}
                      dot={false}
                      activeDot={{ r: 5 }}
                      isAnimationActive
                    />
                  )}

                  {seriesToggles?.price && (
                    <Line
                      yAxisId="price"
                      type="monotone"
                      dataKey="close"
                      name="Orange line: selected asset price"
                      stroke="#f59e0b"
                      dot={false}
                      strokeWidth={2.5}
                      activeDot={{ r: 5 }}
                      isAnimationActive
                    />
                  )}

                  {showCompare && (
                    <Line
                      yAxisId="price"
                      type="monotone"
                      dataKey="compareClose"
                      name={`Blue dashed line: ${normalizeTicker(compareTicker)} comparison`}
                      stroke="#60a5fa"
                      dot={false}
                      strokeWidth={2.3}
                      strokeDasharray="6 4"
                      activeDot={{ r: 5 }}
                      isAnimationActive
                    />
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            )}
          </div>

          {fancyChartData.length > 0 && (
            <div className="analyticsGrid">
              <div className="miniChartCard">
                <div className="miniTitle">Risk: worst drops from previous highs</div>
                <div className="miniHelp">This shows how far the strategy fell after reaching a high point. Closer to 0 is better.</div>
                <ResponsiveContainer width="100%" height={180}>
                  <ComposedChart data={fancyChartData} margin={{ top: 8, right: 10, bottom: 6, left: 0 }}>
                    <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                    <XAxis dataKey="date" hide />
                    <YAxis
                      tick={{ fill: "rgba(255,255,255,0.45)", fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                      tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "rgba(10, 15, 30, 0.96)",
                        border: "1px solid rgba(255,255,255,0.14)",
                        borderRadius: 12,
                        color: "#fff",
                      }}
                      formatter={(value) => [`${Number(value).toFixed(2)}%`, "Drawdown"]}
                    />
                    <Area
                      type="monotone"
                      dataKey="drawdown"
                      name="Drawdown"
                      stroke="#ef4444"
                      fill="#ef4444"
                      fillOpacity={0.18}
                      strokeWidth={2}
                      dot={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>

              <div className="miniChartCard">
                <div className="miniTitle">Daily result buckets</div>
                <div className="miniHelp">Counts how often the strategy had big or small daily gains/losses.</div>
                <ResponsiveContainer width="100%" height={180}>
                  <ComposedChart data={returnHistogramData} margin={{ top: 8, right: 10, bottom: 6, left: 0 }}>
                    <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "rgba(255,255,255,0.48)", fontSize: 10 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: "rgba(255,255,255,0.45)", fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "rgba(10, 15, 30, 0.96)",
                        border: "1px solid rgba(255,255,255,0.14)",
                        borderRadius: 12,
                        color: "#fff",
                      }}
                      formatter={(value, name, item) => [value, `${item?.payload?.range || "Days"}`]}
                    />
                    <Bar dataKey="count" name="Number of days" fill="#60a5fa" radius={[8, 8, 0, 0]} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>

              <div className="miniChartCard">
                <div className="miniTitle">Time spent in each mode</div>
                <div className="miniHelp">Shows how often the strategy was long, short, or in cash/no trade.</div>
                <ResponsiveContainer width="100%" height={180}>
                  <PieChart>
                    <Pie
                      data={signalPieData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={48}
                      outerRadius={72}
                      paddingAngle={4}
                    >
                      {signalPieData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        background: "rgba(10, 15, 30, 0.96)",
                        border: "1px solid rgba(255,255,255,0.14)",
                        borderRadius: 12,
                        color: "#fff",
                      }}
                    />
                    <Legend wrapperStyle={{ color: "rgba(255,255,255,0.65)", fontSize: 12 }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </section>

        {/* Technical Details */}
        <section className="card">
          <div className="sectionHeader">
            <div>
              <div className="sectionKicker">Debug</div>
              <div className="sectionTitle">Technical details</div>
            </div>
            <div className="sectionRight">
              <button
                className="button buttonGhost"
                onClick={() => setShowTechnical((v) => !v)}
              >
                {showTechnical ? "Hide" : "Show"}
              </button>
            </div>
          </div>

          {showTechnical ? (
            <pre className="code">{JSON.stringify(result, null, 2)}</pre>
          ) : (
            <div className="empty">
              Toggle this on if you want to see raw backend output (helpful for debugging).
            </div>
          )}
        </section>

        <footer className="footer">
          <span>Built with React + Recharts</span>
          <span className="sep">•</span>
          <span className="muted">Glass UI • watchlist • compare • export</span>
        </footer>
      </div>
    </div>
  );
}