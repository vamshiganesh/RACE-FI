import React from "react";

export default function MetricCard({ title, value, subvalue }) {
  return (
    <div className="border border-gray-800 rounded p-3 bg-gray-900/40">
      <div className="text-sm text-gray-300">{title}</div>
      <div className="text-2xl font-semibold">{value}</div>
      {subvalue ? <div className="text-xs text-gray-400">{subvalue}</div> : null}
    </div>
  );
}

