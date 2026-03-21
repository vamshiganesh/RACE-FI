import React from "react";

function fmtMeanStd(x) {
  const mean = x?.mean ?? 0;
  const std = x?.std ?? 0;
  return `${mean.toFixed(3)} +/- ${std.toFixed(3)}`;
}

export default function AlgorithmTable({ dataset, results }) {
  const algos = Object.keys(results || {});
  if (algos.length === 0) return <div className="p-3 text-gray-300">No results yet.</div>;

  const isFI = (algo) => algo.startsWith("firppc");

  return (
    <div className="overflow-auto border border-gray-800 rounded">
      <table className="min-w-[720px] w-full text-sm">
        <thead className="bg-gray-900/60 text-gray-300">
          <tr>
            <th className="text-left p-2">Algorithm</th>
            <th className="text-left p-2">NMI</th>
            <th className="text-left p-2">RPPS</th>
            <th className="text-left p-2">ARI</th>
            <th className="text-left p-2">Silhouette</th>
          </tr>
        </thead>
        <tbody>
          {algos.map((algo) => {
            const row = results[algo] || {};
            const cls = isFI(algo) ? "bg-green-900/20" : "bg-gray-950/20";
            return (
              <tr key={algo} className={cls}>
                <td className="p-2 whitespace-nowrap font-medium">{algo}</td>
                <td className="p-2">{fmtMeanStd(row.nmi)}</td>
                <td className="p-2">{fmtMeanStd(row.rpps)}</td>
                <td className="p-2">{fmtMeanStd(row.ari)}</td>
                <td className="p-2">{fmtMeanStd(row.silhouette)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

