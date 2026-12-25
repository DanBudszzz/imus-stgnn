import { useCallback, useEffect, useState } from "react";
import { ChartNoAxesColumn, Info, Map as MapIcon, Plus } from "lucide-react";
import Accuracy from "./Accuracy.jsx";
import AddData from "./AddData.jsx";
import MapView from "./MapView.jsx";
import { api, plural } from "./lib.js";

const VIEWS = [
  { id: "map", label: "Map", icon: MapIcon },
  { id: "accuracy", label: "Accuracy", icon: ChartNoAxesColumn },
  { id: "add", label: "Add data", icon: Plus },
];
const fromHash = () => {
  const [view, id] = window.location.hash.slice(1).split("/");
  return { view: VIEWS.some((v) => v.id === view) ? view : "map", id: id || null };
};

export default function App() {
  const [route, setRoute] = useState(fromHash);
  const [datasets, setDatasets] = useState(null);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const go = useCallback((view, id) => { window.location.hash = id ? `${view}/${id}` : view; }, []);
  useEffect(() => {
    const on = () => setRoute(fromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const refresh = useCallback(() =>
    api("/datasets").then((d) => { setDatasets(d); setError(null); }).catch((e) => setError(e.message)), []);
  useEffect(() => { refresh(); }, [refresh]);

  const id = route.id ?? datasets?.[datasets.findIndex((d) => d.id === "imus-demo")]?.id ?? datasets?.[0]?.id;
  const load = useCallback(() => {
    if (!id) return;
    api(`/datasets/${id}`).then((d) => { setData(d); setError(null); }).catch((e) => { setData(null); setError(e.message); });
  }, [id]);
  useEffect(load, [load]);

  const stale = data && data.meta.id !== id;
  const m = data?.meta;
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="bg-forest text-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2 lg:px-6">
          <h1 className="text-lg">Area Forecast</h1>
          <nav aria-label="Views" className="order-3 -mx-1 flex w-full gap-1 sm:order-none sm:mx-0 sm:w-auto">
            {VIEWS.map(({ id: v, label, icon: Icon }) => (
              <button key={v} onClick={() => go(v, id)} aria-current={route.view === v ? "page" : undefined}
                className={`flex min-h-10 items-center gap-2 rounded-md px-3 font-semibold transition-colors duration-150 ${
                  route.view === v ? "bg-white text-forest" : "text-forest-ink hover:bg-forest-lift hover:text-white"}`}>
                <Icon size={17} aria-hidden /> {label}
              </button>
            ))}
          </nav>
          {datasets?.length > 0 && route.view !== "add" && (
            <label className="ml-auto flex min-w-0 items-center gap-2 text-sm text-forest-ink">
              <span className="max-sm:sr-only">Dataset</span>
              <select value={id} onChange={(e) => go(route.view, e.target.value)}
                className="min-h-10 min-w-0 max-w-[52vw] rounded-md border border-forest-ink/50 bg-forest-lift px-2 font-semibold text-white sm:max-w-xs">
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </select>
            </label>
          )}
        </div>
      </header>

      {m?.synthetic && route.view !== "add" && (
        <p className="bg-notice text-notice-ink">
          <span className="mx-auto flex max-w-[1440px] items-start gap-2 px-4 py-2 font-medium lg:px-6">
            <Info size={18} className="mt-0.5 shrink-0" aria-hidden />
            Synthetic demo. The boundaries are real, but every incident is computer-generated. Nothing here describes a real place.
          </span>
        </p>
      )}

      <main className="mx-auto w-full max-w-[1440px] grow px-4 py-4 lg:px-6 lg:py-5">
        {error && route.view !== "add" && (
          <div role="alert" className="sheet flex flex-wrap items-center justify-between gap-3 p-4">
            <p>{error}</p>
            <button className="btn-quiet" onClick={() => { refresh(); load(); }}>Try again</button>
          </div>
        )}
        {route.view === "add" ? (
          <AddData onCreated={(newId) => { refresh(); go("map", newId); }} />
        ) : !data ? (
          !error && <Skeleton />
        ) : (
          <div className={`transition-opacity duration-200 ${stale ? "opacity-50" : ""}`} aria-busy={stale || undefined}>
            {route.view === "map"
              ? <MapView key={m.id} data={data} reload={() => { load(); refresh(); }} />
              : <Accuracy key={m.id} data={data} reload={() => { load(); refresh(); }} />}
          </div>
        )}
      </main>
      {m && route.view !== "add" && (
        <footer className="mx-auto w-full max-w-[1440px] px-4 pb-5 text-sm text-soft lg:px-6">
          {m.source && <>{m.source} </>}
          {plural(m.areas, "area")}, {plural(m.periods.length, m.period)}. Counts reflect what was reported, not everything
          that happened, and say nothing about any person.
          {!m.bundled && <Delete key={m.id} meta={m} onDeleted={() => { setData(null); refresh(); go("map"); }} />}
        </footer>
      )}
    </div>
  );
}

function Delete({ meta, onDeleted }) {
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState(null);
  const link = "min-h-8 font-semibold underline underline-offset-3 hover:text-ink";
  if (!asking) return <div className="mt-1"><button className={link} onClick={() => setAsking(true)}>Delete this dataset</button></div>;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-3 text-ink" role="group" aria-label="Confirm deletion">
      <span>Delete “{meta.name}” and its forecasts? This cannot be undone.</span>
      <button className="btn-quiet !border-wrong !text-wrong" onClick={() =>
        api(`/datasets/${meta.id}`, { method: "DELETE" }).then(onDeleted).catch((e) => setError(e.message))}>Delete</button>
      <button className="btn-quiet" onClick={() => setAsking(false)}>Keep it</button>
      {error && <span role="alert" className="font-medium text-wrong">{error}</span>}
    </div>
  );
}

function Skeleton() {
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_26rem]" aria-label="Loading" role="status">
      <div className="sheet h-[60vh] animate-pulse" /><div className="sheet h-[60vh] animate-pulse" />
    </div>
  );
}
