import React, { useMemo, useState } from "react";
import ScatterPlot from "../components/ScatterPlot.jsx";
import VoronoiPlot from "../components/VoronoiPlot.jsx";
import { postComputeWeights, postClusterStep } from "../api/client.js";

function kmeansPlusPlus(points, k, seed = 42) {
  // Minimal k-means++ initializer in JS for centroids visual start.
  const rng = (function () {
    let t = seed;
    return () => {
      t = (t * 9301 + 49297) % 233280;
      return t / 233280;
    };
  })();
  const n = points.length;
  const centroids = [];
  const first = Math.floor(rng() * n);
  centroids.push(points[first]);

  const distSq = (a, b) => {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    return dx * dx + dy * dy;
  };

  for (let i = 1; i < k; i++) {
    const dists = points.map((p) => {
      let best = Infinity;
      for (const c of centroids) best = Math.min(best, distSq(p, c));
      return best;
    });
    const sum = dists.reduce((s, x) => s + x, 0);
    let r = rng() * sum;
    for (let j = 0; j < n; j++) {
      r -= dists[j];
      if (r <= 0) {
        centroids.push(points[j]);
        break;
      }
    }
  }
  return centroids.map((c) => ({ x: c[0], y: c[1] }));
}

export default function Visualizer() {
  const [dataset, setDataset] = useState("ihr");
  const [k, setK] = useState(3);
  const [alpha, setAlpha] = useState(0.5);
  const [eflMult, setEflMult] = useState(1.0);
  const [severityLevel, setSeverityLevel] = useState("Medium");
  const severityValue = useMemo(() => {
    if (severityLevel === "Low") return 1.0;
    if (severityLevel === "Medium") return 2.5;
    if (severityLevel === "High") return 5.0;
    return 10.0;
  }, [severityLevel]);

  const [overlayVoronoi, setOverlayVoronoi] = useState(true);
  const [running, setRunning] = useState(false);

  const [basePoints, setBasePoints] = useState(null); // {x,y,isRare} for plot
  const [pointsKm, setPointsKm] = useState(null);
  const [pointsFi, setPointsFi] = useState(null);
  const [centroidsKm, setCentroidsKm] = useState(null);
  const [centroidsFi, setCentroidsFi] = useState(null);
  const [weightsW, setWeightsW] = useState(null);

  const load = async () => {
    // Reuse compute-weights endpoint to get PCA points + ILDS/W for FI-RPPC side.
    const n = 500;
    const efl_values = Array.from({ length: n }, () => 100.0 * eflMult);
    const severity_values = Array.from({ length: n }, () => severityValue);

    const resp = await postComputeWeights({ alpha, efl_values, severity_values, dataset });
    const X_2d = resp.X_2d || [];
    const isRare = resp.isRare || [];
    const W = resp.weights || [];

    const pts = X_2d.map((p, i) => ({ x: p[0], y: p[1], isRare: !!isRare[i], cluster: 0 }));
    setBasePoints(pts.map((p) => ({ x: p.x, y: p.y, isRare: p.isRare })));
    setPointsKm(pts);
    setPointsFi(pts);
    setWeightsW(W);

    const centroidInit = kmeansPlusPlus(X_2d, k, 42);
    setCentroidsKm(centroidInit);
    // FI centroids start from the same initial positions for a fair side-by-side.
    setCentroidsFi(centroidInit);
  };

  const play = async () => {
    if (running) return;
    if (!basePoints || !pointsKm || !pointsFi || !centroidsKm || !centroidsFi || !weightsW) return;
    setRunning(true);

    const X_2d = basePoints.map((p) => [p.x, p.y]);
    const W_km = Array.from({ length: basePoints.length }, () => 1.0);
    const W_fi = weightsW;

    let step = 0;
    const maxSteps = 15;

    // Keep iterating until we see convergence or maxSteps.
    while (step < maxSteps) {
      const reqKm = { X_2d, W: W_km, k, step, centroids: centroidsKm.map((c) => [c.x, c.y]) };
      const reqFi = { X_2d, W: W_fi, k, step, centroids: centroidsFi.map((c) => [c.x, c.y]) };

      const [respKm, respFi] = await Promise.all([postClusterStep(reqKm), postClusterStep(reqFi)]);

      const newKm = respKm.centroids.map((c) => ({ x: c[0], y: c[1] }));
      const newFi = respFi.centroids.map((c) => ({ x: c[0], y: c[1] }));
      setCentroidsKm(newKm);
      setCentroidsFi(newFi);

      const labelsKm = respKm.labels || [];
      const labelsFi = respFi.labels || [];
      setPointsKm((prev) =>
        prev.map((p, i) => ({
          ...p,
          cluster: labelsKm[i] != null ? labelsKm[i] : p.cluster,
        })),
      );
      setPointsFi((prev) =>
        prev.map((p, i) => ({
          ...p,
          cluster: labelsFi[i] != null ? labelsFi[i] : p.cluster,
        })),
      );

      step += 1;

      if (respKm.converged && respFi.converged) break;
      await new Promise((r) => setTimeout(r, 500));
    }

    setRunning(false);
  };

  return (
    <div className="p-4">
      <div className="card p-4 mb-4">
        <div className="flex flex-col lg:flex-row lg:items-end gap-3">
          <div className="w-full lg:w-52">
            <div className="text-sm text-gray-300 mb-1">Dataset</div>
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              className="w-full bg-gray-900 border border-gray-700 rounded p-2"
            >
              <option value="ihr">ihr</option>
              <option value="ieee_cis">ieee_cis</option>
              <option value="paysim">paysim</option>
            </select>
          </div>

          <div className="w-full lg:w-72">
            <div className="text-sm text-gray-300 mb-1 flex items-center justify-between">
              <span>k</span>
              <span className="text-xs text-gray-400">{k}</span>
            </div>
            <input
              type="range"
              min="2"
              max="7"
              step="1"
              value={k}
              onChange={(e) => setK(parseInt(e.target.value, 10))}
              className="w-full"
            />
          </div>

          <div className="flex-1" />

          <label className="flex items-center gap-2 text-sm text-gray-300 select-none">
            <input
              type="checkbox"
              checked={overlayVoronoi}
              onChange={(e) => setOverlayVoronoi(e.target.checked)}
            />
            Voronoi overlay
          </label>

          <div className="flex gap-2">
            <button
              className="px-4 py-2 rounded border border-gray-700 bg-gray-950/20 hover:bg-gray-950/35 disabled:opacity-60 disabled:cursor-not-allowed"
              onClick={load}
              disabled={running}
            >
              Load
            </button>
            <button
              className="px-4 py-2 rounded bg-green-600 hover:bg-green-500 disabled:opacity-60 disabled:cursor-not-allowed"
              onClick={play}
              disabled={running}
            >
              {running ? "Playing..." : "Play"}
            </button>
          </div>
        </div>
      </div>

      <div className="card p-4">
        <div className="viz-shell">
          <div className="rounded-lg overflow-hidden border border-gray-800 bg-gray-950/20">
            <div className="p-3 border-b border-gray-800 flex items-center justify-between">
              <div className="font-semibold text-gray-200">K-Means</div>
              <div className="text-xs text-gray-500">baseline</div>
            </div>
            <div className="p-3">
              {pointsKm && centroidsKm ? (
                overlayVoronoi ? (
                  <VoronoiPlot points={pointsKm} centroids={centroidsKm} width={560} height={460} />
                ) : (
                  <ScatterPlot points={pointsKm} centroids={centroidsKm} width={560} height={460} />
                )
              ) : (
                <div className="text-gray-400">Click Load to initialize.</div>
              )}
            </div>
          </div>

          <div className="rounded-lg overflow-hidden border border-gray-800 bg-gray-950/20">
            <div className="p-3 border-b border-gray-800 flex items-center justify-between">
              <div className="font-semibold text-gray-200">FI-RPPC</div>
              <div className="text-xs text-gray-500">risk-weighted</div>
            </div>
            <div className="p-3">
              {pointsFi && centroidsFi ? (
                overlayVoronoi ? (
                  <VoronoiPlot points={pointsFi} centroids={centroidsFi} width={560} height={460} />
                ) : (
                  <ScatterPlot points={pointsFi} centroids={centroidsFi} width={560} height={460} />
                )
              ) : (
                <div className="text-gray-400">Click Load to initialize.</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

