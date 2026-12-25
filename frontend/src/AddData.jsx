import { useState } from "react";
import { api, csvHead, guessAreas, guessRecords } from "./lib.js";

export default function AddData({ onCreated }) {
  const [records, setRecords] = useState(null); // { file, columns, rows }
  const [areas, setAreas] = useState(null);     // { file, columns, n, sample }
  const [m, setM] = useState({ name: "", source: "", period: "week", synthetic: false, by: "area" });
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setM((s) => ({ ...s, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value }));

  const readRecords = async (file) => {
    if (!file) return;
    setError(null);
    const head = csvHead(await file.slice(0, 200_000).text());
    if (!head.columns.length || !head.rows.length) return setError("The records file has no rows. It needs a header row, then one row per incident.");
    const g = guessRecords(head.columns);
    setRecords({ file, ...head });
    setM((s) => ({ ...s, ...g, by: g.area || !g.lat ? "area" : "point" }));
  };
  const readAreas = async (file) => {
    if (!file) return;
    setError(null);
    try {
      const gj = JSON.parse(await file.text());
      const props = gj.features[0].properties;
      setAreas({ file, columns: Object.keys(props), n: gj.features.length, sample: props });
      setM((s) => ({ ...s, ...guessAreas(Object.keys(props)) }));
    } catch {
      setAreas(null);
      setError("The map file could not be read. It must be GeoJSON with one shape per area.");
    }
  };

  const ready = records && areas && m.date && m.area_id && m.area_name && (m.by === "area" ? m.area : m.lat && m.lon);
  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const { by, ...rest } = m;
    const mapping = { ...rest, name: m.name || records.file.name.replace(/\.csv$/i, ""), ...(by === "area" ? { lat: null, lon: null } : { area: null }) };
    const body = new FormData();
    body.append("records", records.file);
    body.append("areas", areas.file);
    body.append("mapping", JSON.stringify(mapping));
    try {
      onCreated((await api("/datasets", { method: "POST", body })).id);
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };
  const used = records && [m.date, m.count, ...(m.by === "area" ? [m.area] : [m.lat, m.lon])].filter(Boolean);
  const unused = records?.columns.filter((c) => !used.includes(c)) ?? [];

  return (
    <form onSubmit={submit} className="mx-auto max-w-4xl space-y-4">
      <div>
        <h2 className="text-2xl">Add data</h2>
        <p className="mt-1 max-w-[70ch]">Use records you are authorized to process. Only counts per area and period are saved; the uploaded file is not kept.</p>
      </div>

      <section className="sheet p-4 sm:p-5">
        <h3 className="text-lg">Incident records</h3>
        <File label="CSV file, one row per incident" accept=".csv,text/csv" onFile={readRecords} />
        {records && (
          <>
            <div className="mt-4 overflow-x-auto rounded-md border border-rule">
              <table className="w-full text-sm">
                <thead><tr className="bg-sage text-left">{records.columns.map((c) => <th key={c} scope="col" className={`whitespace-nowrap px-3 py-1.5 font-semibold ${used.includes(c) ? "" : "font-normal text-soft line-through"}`}>{c}</th>)}</tr></thead>
                <tbody>{records.rows.map((r, i) => <tr key={i} className="border-t border-rule/70">{records.columns.map((c, j) => <td key={c} className={`max-w-56 truncate px-3 py-1.5 ${used.includes(c) ? "" : "text-soft"}`}>{used.includes(c) ? r[j] : "not read"}</td>)}</tr>)}</tbody>
              </table>
            </div>
            {unused.length > 0 && <p className="mt-1.5 text-sm text-soft">Crossed-out columns are ignored and never stored.</p>}
            <fieldset className="mt-4">
              <legend className="font-semibold">Each record says where it happened by</legend>
              <div className="mt-1 flex flex-wrap gap-x-6">
                {[["area", "Area name or code"], ["point", "Latitude and longitude"]].map(([v, t]) => (
                  <label key={v} className="flex min-h-10 items-center gap-2"><input type="radio" name="by" value={v} checked={m.by === v} onChange={set("by")} />{t}</label>
                ))}
              </div>
            </fieldset>
            <div className="mt-2 grid gap-4 sm:grid-cols-3">
              <Pick label="Date" value={m.date} set={set("date")} options={records.columns} />
              {m.by === "area" ? <Pick label="Area" value={m.area} set={set("area")} options={records.columns} /> : (
                <><Pick label="Latitude" value={m.lat} set={set("lat")} options={records.columns} /><Pick label="Longitude" value={m.lon} set={set("lon")} options={records.columns} /></>
              )}
              <Pick label="Count" value={m.count} set={set("count")} options={records.columns} none="One per row" />
            </div>
          </>
        )}
      </section>

      <section className="sheet p-4 sm:p-5">
        <h3 className="text-lg">Area boundaries</h3>
        <File label="GeoJSON file, one shape per area" accept=".json,.geojson,application/geo+json,application/json" onFile={readAreas} />
        {areas && (
          <>
            <p className="mt-3">{areas.n} areas found. The first is “{String(areas.sample[m.area_name] ?? "")}”.</p>
            <div className="mt-3 grid gap-4 sm:grid-cols-2">
              <Pick label="Unique code" value={m.area_id} set={set("area_id")} options={areas.columns} />
              <Pick label="Name to show" value={m.area_name} set={set("area_name")} options={areas.columns} />
            </div>
          </>
        )}
      </section>

      <section className="sheet p-4 sm:p-5">
        <h3 className="text-lg">About this dataset</h3>
        <div className="mt-3 grid gap-4 sm:grid-cols-2">
          <Label text="Name"><input className="field" value={m.name} onChange={set("name")} maxLength={80} /></Label>
          <Label text="Source and permission"><input className="field" value={m.source} onChange={set("source")} maxLength={200} /></Label>
          <Label text="Forecast by">
            <select className="field" value={m.period} onChange={set("period")}><option value="week">Week</option><option value="day">Day</option><option value="month">Month</option></select>
          </Label>
          <label className="flex min-h-10 items-center gap-2 sm:self-end"><input type="checkbox" checked={m.synthetic} onChange={set("synthetic")} className="size-4" />These records are synthetic</label>
        </div>
      </section>

      {error && <p role="alert" className="rounded-md border border-wrong bg-[#fdeeea] p-3 font-medium text-wrong">{error}</p>}
      <div className="flex flex-wrap items-center gap-4 pb-4">
        <button className="btn" disabled={!ready || busy}>{busy ? "Building the panel…" : "Add dataset"}</button>
        {!ready && <p className="text-soft">{!records ? "Choose a records file first." : !areas ? "Choose a boundaries file next." : "Choose a column for each field."}</p>}
      </div>
    </form>
  );
}

const Label = ({ text, children }) => <label className="block"><span className="mb-1 block font-semibold">{text}</span>{children}</label>;
const Pick = ({ label, value, set, options, none = "Choose a column" }) => (
  <Label text={label}><select className="field" value={value ?? ""} onChange={set}><option value="">{none}</option>{options.map((o) => <option key={o}>{o}</option>)}</select></Label>
);
const File = ({ label, accept, onFile }) => (
  <label className="mt-1 block"><span className="mb-2 block text-soft">{label}</span>
    <input type="file" accept={accept} onChange={(e) => onFile(e.target.files[0])}
      className="block w-full rounded-md border border-field bg-sage p-1.5 file:mr-3 file:min-h-9 file:rounded file:border-0 file:bg-forest file:px-4 file:font-semibold file:text-white hover:file:bg-forest-lift" />
  </label>
);
