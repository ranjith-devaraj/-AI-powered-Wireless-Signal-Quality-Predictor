import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, AlertCircle, Loader2, Radio, Sparkles } from "lucide-react";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const DISTANCE_CURVE_POINTS = [
  10, 50, 100, 200, 300, 400, 500, 600, 700, 800,
];

export default function App() {
  const [distance, setDistance] = useState(450);
  const [interference, setInterference] = useState(0.25);
  const [frequencyBand, setFrequencyBand] = useState("sub-6GHz");

  const [prediction, setPrediction] = useState(null);
  const [curveData, setCurveData] = useState([]);
  const [health, setHealth] = useState({ status: "checking", metrics: null });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Check backend health on mount and run an initial prediction
  useEffect(() => {
    let active = true;

    async function init() {
      try {
        const res = await fetch(`${API_BASE_URL}/health`);
        if (!res.ok) throw new Error("Health check failed");
        const data = await res.json();
        if (active) {
          setHealth({ status: "online", metrics: data.metrics });
        }
        await runPrediction(450, 0.25, "sub-6GHz");
      } catch {
        if (active) {
          setHealth({ status: "offline", metrics: null });
        }
      }
    }

    init();
    return () => {
      active = false;
    };
  }, []);

  async function fetchSinglePrediction(dist, interf, band) {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        distance_from_tower: Number(dist),
        interference_level: Number(interf),
        frequency_band: band,
      }),
    });

    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.detail || `API error (${response.status})`);
    }
    return response.json();
  }

  async function runPrediction(
    dist = distance,
    interf = interference,
    band = frequencyBand
  ) {
    setLoading(true);
    setError("");

    try {
      // Predict current point + distance curve in parallel using /predict
      const [mainResult, ...curveResults] = await Promise.all([
        fetchSinglePrediction(dist, interf, band),
        ...DISTANCE_CURVE_POINTS.map((d) =>
          fetchSinglePrediction(d, interf, band)
        ),
      ]);

      setPrediction(mainResult);
      setCurveData(
        DISTANCE_CURVE_POINTS.map((d, idx) => ({
          distance: d,
          signal_quality: curveResults[idx].signal_quality,
          label: curveResults[idx].quality_label,
        }))
      );
      setHealth((prev) => ({ ...prev, status: "online" }));
    } catch (err) {
      setError(
        err.message ||
          "Could not reach the FastAPI backend. Ensure uvicorn is running on port 8000."
      );
      setHealth((prev) => ({ ...prev, status: "offline" }));
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    runPrediction();
  }

  return (
    <div className="app-shell">
      <header className="header">
        <div>
          <div className="title-row">
            <div className="logo-badge">
              <Radio size={22} />
            </div>
            <div>
              <h1>Wireless Signal Quality Predictor</h1>
              <p className="subtitle">
                NVIDIA Sionna Channel Simulation + Scikit-Learn Random Forest
              </p>
            </div>
          </div>
        </div>

        <div className="health-pill" title="FastAPI Backend Status">
          <span
            className={`health-dot ${
              health.status === "online" ? "online" : "offline"
            }`}
          />
          {health.status === "online" ? (
            <span>
              API Online
              {health.metrics?.r2_score
                ? ` • R² ${health.metrics.r2_score}`
                : ""}
            </span>
          ) : health.status === "checking" ? (
            <span>Connecting to API...</span>
          ) : (
            <span>API Offline (port 8000)</span>
          )}
        </div>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <strong>Prediction failed:</strong> {error}. Make sure the FastAPI
            server is running (<code>uvicorn main:app --reload</code>).
          </div>
        </div>
      )}

      <main className="dashboard-grid">
        {/* Input Parameters Form */}
        <section className="card">
          <h2 className="card-title">Channel Parameters</h2>
          <p className="card-desc">
            Adjust link-level parameters to predict 5G/6G signal quality.
          </p>

          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <div className="label-row">
                <label htmlFor="distance-range">Distance from Tower</label>
                <span className="mono-value">{distance} m</span>
              </div>
              <input
                id="distance-range"
                type="range"
                min={10}
                max={800}
                step={10}
                value={distance}
                onChange={(e) => setDistance(Number(e.target.value))}
                className="range-input"
              />
              <input
                type="number"
                min={10}
                max={800}
                value={distance}
                onChange={(e) =>
                  setDistance(
                    Math.max(10, Math.min(800, Number(e.target.value) || 10))
                  )
                }
                className="number-input"
                aria-label="Distance in meters"
              />
            </div>

            <div className="form-group">
              <div className="label-row">
                <label htmlFor="interference-range">Interference Level</label>
                <span className="mono-value">
                  {interference.toFixed(2)} ({Math.round(interference * 100)}%)
                </span>
              </div>
              <input
                id="interference-range"
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={interference}
                onChange={(e) => setInterference(Number(e.target.value))}
                className="range-input"
              />
              <p className="helper-text">
                0.00 = clean spectrum • 1.00 = severe co-channel interference
              </p>
            </div>

            <div className="form-group">
              <div className="label-row">
                <label htmlFor="band-select">Frequency Band</label>
              </div>
              <select
                id="band-select"
                value={frequencyBand}
                onChange={(e) => setFrequencyBand(e.target.value)}
                className="select-input"
              >
                <option value="sub-6GHz">sub-6GHz (3.5 GHz • Wide Range)</option>
                <option value="mmWave">mmWave (28 GHz • High Path Loss)</option>
              </select>
            </div>

            <button type="submit" className="predict-btn" disabled={loading}>
              {loading ? (
                <>
                  <Loader2 size={18} className="spin" />
                  Predicting...
                </>
              ) : (
                <>
                  <Sparkles size={18} />
                  Predict Signal Quality
                </>
              )}
            </button>
          </form>
        </section>

        {/* Results + Distance Curve */}
        <div className="results-stack">
          <section className="card">
            <h2 className="card-title">Predicted Signal Quality</h2>
            <p className="card-desc">
              Real-time ML inference from the trained channel model.
            </p>

            {prediction ? (
              <>
                <div className="result-header">
                  <div className="score-block">
                    <span className="score-number">
                      {prediction.signal_quality.toFixed(1)}
                    </span>
                    <span className="score-unit">/ 100</span>
                  </div>

                  <span className={`status-badge ${prediction.color_indicator}`}>
                    <span className="status-dot" />
                    {prediction.quality_label}
                  </span>
                </div>

                <div className="progress-track">
                  <div
                    className={`progress-fill ${prediction.color_indicator}`}
                    style={{ width: `${prediction.signal_quality}%` }}
                  />
                </div>

                <div className="metrics-row">
                  <div className="metric-item">
                    <span className="metric-label">Estimated SNR</span>
                    <span className="metric-value">
                      {prediction.estimated_snr_db} dB
                    </span>
                  </div>
                  <div className="metric-item">
                    <span className="metric-label">Frequency Band</span>
                    <span className="metric-value">{frequencyBand}</span>
                  </div>
                  <div className="metric-item">
                    <span className="metric-label">Distance</span>
                    <span className="metric-value">{distance} m</span>
                  </div>
                </div>
              </>
            ) : (
              <p className="helper-text">
                {loading
                  ? "Running prediction..."
                  : "Click 'Predict Signal Quality' to view results."}
              </p>
            )}
          </section>

          <section className="card">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.5rem",
                marginBottom: "0.25rem",
              }}
            >
              <Activity size={18} color="var(--accent)" />
              <h2 className="card-title" style={{ marginBottom: 0 }}>
                Signal Attenuation vs. Distance
              </h2>
            </div>
            <p className="card-desc">
              Predicted quality across 10 m – 800 m at{" "}
              <strong>{Math.round(interference * 100)}%</strong> interference (
              {frequencyBand}).
            </p>

            <div className="chart-container">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={curveData}
                  margin={{ top: 10, right: 16, left: -10, bottom: 5 }}
                >
                  <defs>
                    <linearGradient id="signalFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#0284c7" stopOpacity={0.28} />
                      <stop offset="95%" stopColor="#0284c7" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="distance"
                    tickFormatter={(v) => `${v}m`}
                    tick={{ fontSize: 12, fill: "#64748b" }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tick={{ fontSize: 12, fill: "#64748b" }}
                  />
                  <Tooltip
                    formatter={(value) => [`${value} / 100`, "Signal Quality"]}
                    labelFormatter={(label) => `Distance: ${label} m`}
                    contentStyle={{
                      borderRadius: "10px",
                      border: "1px solid #e2e8f0",
                      fontSize: "0.85rem",
                    }}
                  />
                  <ReferenceLine
                    x={distance}
                    stroke="#0f172a"
                    strokeDasharray="4 4"
                  />
                  <Area
                    type="monotone"
                    dataKey="signal_quality"
                    stroke="#0284c7"
                    strokeWidth={2.5}
                    fill="url(#signalFill)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
