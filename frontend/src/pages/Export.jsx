import React, { useState } from "react";
import { postExportLatex } from "../api/client.js";

export default function ExportPage() {
  const [dataset, setDataset] = useState("ihr");
  const [latex, setLatex] = useState("");
  const [error, setError] = useState(null);

  const generate = async () => {
    setError(null);
    try {
      const resp = await postExportLatex({ dataset });
      setLatex(resp.latex || "");
    } catch (e) {
      setError(e?.message || String(e));
    }
  };

  return (
    <div className="p-4">
      <div className="flex gap-3 items-end mb-3">
        <div>
          <div className="text-sm text-gray-300 mb-1">Dataset</div>
          <select value={dataset} onChange={(e) => setDataset(e.target.value)} className="bg-gray-900 border border-gray-700 rounded p-2">
            <option value="ihr">ihr</option>
            <option value="ieee_cis">ieee_cis</option>
            <option value="paysim">paysim</option>
          </select>
        </div>
        <div className="flex-1" />
        <button className="px-4 py-2 rounded bg-green-600 hover:bg-green-500 border border-green-500" onClick={generate}>
          Generate LaTeX
        </button>
      </div>
      {error ? <div className="text-red-400 mb-2">{error}</div> : null}
      <div className="border border-gray-800 rounded p-3 bg-gray-950/40">
        <textarea value={latex} readOnly rows={12} className="w-full bg-black border border-gray-800 rounded p-2 font-mono text-sm" />
        <div className="mt-2 flex gap-2">
          <button
            className="px-3 py-1 rounded border border-gray-700 text-gray-200"
            onClick={async () => {
              await navigator.clipboard.writeText(latex || "");
            }}
          >
            Copy to clipboard
          </button>
        </div>
        <div className="text-xs text-gray-500 mt-2">Paste directly into your paper's results section.</div>
      </div>
    </div>
  );
}

