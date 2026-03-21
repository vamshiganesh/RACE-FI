import React, { useEffect, useMemo, useState } from "react";
import MetricCard from "../components/MetricCard.jsx";
import ProgressBar from "../components/ProgressBar.jsx";
import AlgorithmTable from "../components/AlgorithmTable.jsx";
import useWebSocket from "../hooks/useWebSocket.js";
import useExperiment from "../hooks/useExperiment.js";
import { getResults } from "../api/client.js";

export default function Dashboard() {
  const [dataset, setDataset] = useState("ihr");
  const [progress, setProgress] = useState({ iteration: 0, total: 30, message: "" });
  const { jobId, error, startExperiment } = useExperiment();
  const { messages, isConnected } = useWebSocket(jobId);
  const [results, setResults] = useState(null);

  useEffect(() => {
    if (!messages || messages.length === 0) return;
    const last = messages[messages.length - 1];
    if (last.type === "progress") {
      setProgress({ iteration: last.iteration, total: last.total, message: last.message });
    }
    if (last.type === "result") {
      getResults(dataset)
        .then((r) => setResults(r.results || {}))
        .catch(() => {});
    }
  }, [messages, dataset]);

  const bestCards = useMemo(() => {
    if (!results) return null;
    const algos = Object.keys(results);
    const getBest = (metric) =>
      algos
        .map((a) => ({ algo: a, val: results[a]?.[metric]?.mean ?? 0 }))
        .sort((x, y) => y.val - x.val)[0] || null;

    return {
      nmi: getBest("nmi"),
      rpps: getBest("rpps"),
      ari: getBest("ari"),
      silhouette: getBest("silhouette"),
    };
  }, [results]);

  return (
    <div className="p-4">
      <div className="grid grid-cols-4 gap-3 mb-4">
        <MetricCard title="Best NMI (mean)" value={bestCards?.nmi?.val?.toFixed?.(3) ?? "-"} />
        <MetricCard title="Best RPPS (mean)" value={bestCards?.rpps?.val?.toFixed?.(3) ?? "-"} />
        <MetricCard title="Best ARI (mean)" value={bestCards?.ari?.val?.toFixed?.(3) ?? "-"} />
        <MetricCard title="Best Silhouette (mean)" value={bestCards?.silhouette?.val?.toFixed?.(3) ?? "-"} />
      </div>

      <div className="flex gap-3 items-center mb-4">
        <div className="flex gap-2">
          {["ihr", "ieee_cis", "paysim"].map((d) => (
            <button
              key={d}
              className={`px-3 py-1 rounded border ${dataset === d ? "border-green-500" : "border-gray-700"}`}
              onClick={() => setDataset(d)}
            >
              {d}
            </button>
          ))}
        </div>

        <div className="flex-1" />

        <button
          className="px-4 py-2 rounded bg-green-600 hover:bg-green-500"
          onClick={() => startExperiment({ dataset, algorithm: "firppc", n_runs: 30, k: 7 })}
          disabled={isConnected && progress.iteration > 0}
        >
          Run Experiment
        </button>
      </div>

      <ProgressBar iteration={progress.iteration} total={progress.total} />
      {error ? <div className="text-red-400 mt-2">{String(error)}</div> : null}
      <div className="mt-4">
        <AlgorithmTable dataset={dataset} results={results || {}} />
      </div>
    </div>
  );
}

