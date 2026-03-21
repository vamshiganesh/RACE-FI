import { useState } from "react";
import { postRunExperiment } from "../api/client.js";

export default function useExperiment() {
  const [jobId, setJobId] = useState(null);
  const [error, setError] = useState(null);

  const startExperiment = async (payload) => {
    setError(null);
    const res = await postRunExperiment(payload);
    setJobId(res.job_id);
    return res.job_id;
  };

  return { jobId, error, startExperiment };
}

