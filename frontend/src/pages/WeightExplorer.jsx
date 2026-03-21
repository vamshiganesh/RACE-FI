import React, { useEffect, useMemo, useState } from "react";
import { postComputeWeights } from "../api/client.js";

function clamp(x, lo, hi) {
  return Math.max(lo, Math.min(hi, x));
}

function percentileToColor(t) {
  // t in [0,1]: low->blue, high->red
  const r = Math.round(20 + 235 * t);
  const g = Math.round(80 + 30 * (1 - Math.abs(t - 0.5) * 2));
  const b = Math.round(200 - 160 * t);
  return `rgb(${r},${g},${b})`;
}

function Histogram({ values, bins = 25 }) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const eps = 1e-12;
  const edges = Array.from({ length: bins + 1 }, (_, i) => min + (i * (max - min + eps)) / bins);
  const counts = Array.from({ length: bins }, () => 0);

  values.forEach((v) => {
    const idx = clamp(Math.floor(((v - min) / (max - min + eps)) * bins), 0, bins - 1);
    counts[idx] += 1;
  });

  const maxCount = Math.max(...counts, 1);
  return (
    <div className="border border-gray-800 rounded p-3 bg-gray-950/40">
      <svg width="100%" height="160" viewBox={`0 0 ${bins * 18} 160`}>
        {counts.map((c, i) => {
          const h = (c / maxCount) * 140;
          return (
            <rect
              key={i}
              x={i * 18 + 2}
              y={160 - h}
              width={14}
              height={h}
              fill="#10b981"
              opacity={0.8}
            />
          );
        })}
      </svg>
    </div>
  );
}

export default function WeightExplorer() {
  const [dataset, setDataset] = useState("ihr");
  const [alpha, setAlpha] = useState(0.5);
  const [eflMult, setEflMult] = useState(1.0);
  const [severityLevel, setSeverityLevel] = useState("Medium");

  const severityValue = useMemo(() => {
    if (severityLevel === "Low") return 1.0;
    if (severityLevel === "Medium") return 2.5;
    if (severityLevel === "High") return 5.0;
    if (severityLevel === "Critical") return 10.0;
    return 2.5;
  }, [severityLevel]);

  const [debounceTimer, setDebounceTimer] = useState(null);
  const [weightsResp, setWeightsResp] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (debounceTimer) clearTimeout(debounceTimer);
    const t = setTimeout(() => {
      // Without a separate dataset endpoint, we send synthetic EFL/Severity values
      // matching the slider semantics. Backend still returns ILDS/X_2d and combines them.
      const n = 500;
      const efl_values = Array.from({ length: n }, () => 100.0 * eflMult);
      const severity_values = Array.from({ length: n }, () => severityValue);
      setError(null);
      postComputeWeights({
        alpha,
        efl_values,
        severity_values,
        dataset,
      })
        .then((resp) => setWeightsResp(resp))
        .catch((e) => setError(e?.message || String(e)));
    }, 300);

    setDebounceTimer(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alpha, eflMult, severityValue, dataset]);

  const { weights, X_2d, isRare, alpha_used } = weightsResp || {};
  const values = weights || [];
  const sorted = useMemo(() => (values && values.length ? [...values].sort((a, b) => a - b) : []), [values]);

  const colorScale = (v) => {
    if (!sorted.length) return "#94a3b8";
    const rank = sorted.findIndex((x) => x >= v);
    const t = rank < 0 ? 1 : rank / (sorted.length - 1 || 1);
    return percentileToColor(t);
  };

  return (
    <div className="p-4">
      <div className="flex gap-4 mb-4">
        <div className="min-w-[260px] border border-gray-800 rounded p-3 bg-gray-950/40">
          <div className="text-sm text-gray-300 mb-2">Dataset</div>
          <select value={dataset} onChange={(e) => setDataset(e.target.value)} className="bg-gray-900 border border-gray-700 rounded p-2 w-full">
            <option value="ihr">ihr</option>
            <option value="ieee_cis">ieee_cis</option>
            <option value="paysim">paysim</option>
          </select>

          <div className="mt-4 text-sm text-gray-300">alpha: {alpha.toFixed(1)}</div>
          <input type="range" min="0" max="1" step="0.1" value={alpha} onChange={(e) => setAlpha(parseFloat(e.target.value))} className="w-full" />

          <div className="mt-4 text-sm text-gray-300">EFL multiplier: {eflMult.toFixed(1)}x</div>
          <input type="range" min="0.1" max="10" step="0.1" value={eflMult} onChange={(e) => setEflMult(parseFloat(e.target.value))} className="w-full" />

          <div className="mt-4 text-sm text-gray-300">Severity level</div>
          <select value={severityLevel} onChange={(e) => setSeverityLevel(e.target.value)} className="bg-gray-900 border border-gray-700 rounded p-2 w-full">
            {["Low", "Medium", "High", "Critical"].map((x) => (
              <option key={x} value={x}>
                {x} (x{clamp(
                  x === "Low" ? 1 : x === "Medium" ? 2.5 : x === "High" ? 5 : 10,
                  0,
                  10
                )})
              </option>
            ))}
          </select>

          <div className="mt-3 text-xs text-gray-400">
            Current alpha: {alpha.toFixed(1)} | Spearman-selected alpha: {alpha_used != null ? alpha_used.toFixed(3) : "-"}
          </div>
          {error ? <div className="text-red-400 mt-2 text-sm">{error}</div> : null}
        </div>

        <div className="flex-1">
          <Histogram values={values} />
        </div>
      </div>

      <div className="border border-gray-800 rounded p-3 bg-gray-950/40">
        <div className="text-sm text-gray-300 mb-2">W_i scatter (high=red, low=blue)</div>
        {X_2d && weights && isRare ? (
          <svg width="100%" height="420" viewBox={`0 0 600 420`} style={{ borderRadius: 8, border: "1px solid #1f2937" }}>
            {(() => {
              const pts = X_2d.map((p, i) => ({ x: p[0], y: p[1], w: weights[i], isRare: isRare[i] }));
              const xs = pts.map((p) => p.x);
              const ys = pts.map((p) => p.y);
              const xMin = Math.min(...xs);
              const xMax = Math.max(...xs);
              const yMin = Math.min(...ys);
              const yMax = Math.max(...ys);
              const sx = (x) => ((x - xMin) / (xMax - xMin || 1)) * 600;
              const sy = (y) => 420 - ((y - yMin) / (yMax - yMin || 1)) * 420;

              return pts.map((p, i) => {
                const r = p.isRare ? 5 : 3;
                const fill = p.isRare ? "#f97316" : colorScale(p.w);
                return <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={r} fill={fill} opacity={p.isRare ? 0.95 : 0.7} />;
              });
            })()}
          </svg>
        ) : (
          <div className="text-gray-400">Move sliders to compute weights.</div>
        )}
      </div>
    </div>
  );
}

