import React, { useState } from "react";
import Dashboard from "./pages/Dashboard.jsx";
import Visualizer from "./pages/Visualizer.jsx";
import WeightExplorer from "./pages/WeightExplorer.jsx";
import ExportPage from "./pages/Export.jsx";

export default function App() {
  const [tab, setTab] = useState("dashboard");

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      <div className="flex gap-2 p-4 border-b border-gray-800">
        <button className="px-3 py-1 rounded bg-gray-800" onClick={() => setTab("dashboard")}>
          Dashboard
        </button>
        <button className="px-3 py-1 rounded bg-gray-800" onClick={() => setTab("visualizer")}>
          Visualizer
        </button>
        <button className="px-3 py-1 rounded bg-gray-800" onClick={() => setTab("weights")}>
          Weight Explorer
        </button>
        <button className="px-3 py-1 rounded bg-gray-800" onClick={() => setTab("export")}>
          Export
        </button>
      </div>

      {tab === "dashboard" ? <Dashboard /> : null}
      {tab === "visualizer" ? <Visualizer /> : null}
      {tab === "weights" ? <WeightExplorer /> : null}
      {tab === "export" ? <ExportPage /> : null}
    </div>
  );
}

