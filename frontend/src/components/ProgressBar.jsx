import React from "react";

export default function ProgressBar({ iteration, total }) {
  const pct = total ? Math.round((iteration / total) * 100) : 0;
  return (
    <div className="w-full">
      <div className="flex justify-between text-xs text-gray-400 mb-1">
        <span>{iteration}</span>
        <span>{total ? `${pct}%` : "-"}</span>
      </div>
      <div className="w-full bg-gray-800 rounded h-3 overflow-hidden">
        <div className="h-3 bg-green-500" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

