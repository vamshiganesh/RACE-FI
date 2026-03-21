const BACKEND_HTTP = import.meta.env.VITE_BACKEND_HTTP || "http://localhost:8000";
const BACKEND_WS = import.meta.env.VITE_BACKEND_WS || "ws://localhost:8000";

export async function postRunExperiment(payload) {
  const res = await fetch(`${BACKEND_HTTP}/run-experiment`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getResults(dataset) {
  const res = await fetch(`${BACKEND_HTTP}/results/${dataset}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getResultsForAlgorithm(dataset, algorithm) {
  const res = await fetch(`${BACKEND_HTTP}/results/${dataset}/${algorithm}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function postComputeWeights(payload) {
  const res = await fetch(`${BACKEND_HTTP}/compute-weights`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function postClusterStep(payload) {
  const res = await fetch(`${BACKEND_HTTP}/cluster-step`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function postExportLatex(payload) {
  const res = await fetch(`${BACKEND_HTTP}/export-latex`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export const backendWsUrl = BACKEND_WS;

