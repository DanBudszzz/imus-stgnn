import { useEffect, useRef, useState } from "react";
import { api } from "./lib.js";

/** Starts a training run and follows it. Picks up a run already in progress. */
export default function Train({ data, reload, quiet = false }) {
  const { meta, result } = data;
  const [job, setJob] = useState(data.job);
  const [error, setError] = useState(null);
  const done = useRef(reload);
  done.current = reload;

  useEffect(() => {
    if (job?.state !== "running") return;
    const t = setInterval(async () => {
      try {
        const j = await api(`/jobs/${job.id}`);
        setJob(j);
        if (j.state === "done") done.current();
        if (j.state === "failed") setError(j.error);
      } catch (e) {
        setJob(null);
        setError(e.message);
      }
    }, 1200);
    return () => clearInterval(t);
  }, [job?.id, job?.state]);

  const start = () => {
    setError(null);
    api(`/datasets/${meta.id}/train`, { method: "POST" }).then(setJob).catch((e) => setError(e.message));
  };

  if (job?.state === "running")
    return (
      <div role="status" className="min-w-56">
        <p className="font-semibold">Training, {Math.round(job.progress * 100)}%</p>
        <div className="my-1.5 h-2 overflow-hidden rounded-full bg-overprint-wash">
          <div className="h-full rounded-full bg-overprint transition-[width] duration-300" style={{ width: `${Math.max(2, job.progress * 100)}%` }} />
        </div>
        <p className="text-sm text-soft">{job.step}. You can leave this page.</p>
      </div>
    );
  return (
    <div>
      <button className={quiet ? "btn-quiet" : "btn"} onClick={start}>{result ? "Train again" : "Train the forecast"}</button>
      {error && <p role="alert" className="mt-2 max-w-prose text-sm font-medium text-wrong">{error}</p>}
    </div>
  );
}
