export async function api(path, options) {
  let r;
  try {
    r = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("The server did not answer. Check that it is still running, then try again.");
  }
  if (r.status === 204) return null;
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const d = body?.detail;
    throw new Error(typeof d === "string" ? d : `The server could not complete that (${r.status}).`);
  }
  return body;
}

export const num = (x, d = 1) =>
  x == null || Number.isNaN(x) ? "–" : x.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });
export const pct = (x) => (x == null || Number.isNaN(x) ? "–" : `${Math.round(x * 100)}%`);
export const pct1 = (x) => `${num(x * 100, 1)}%`;
export const plural = (n, one, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
export const list = (xs) =>
  xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`;

const day = (iso, o) => new Date(`${iso}T00:00:00`).toLocaleDateString("en", o);
export function when(iso, period) {
  if (period === "month") return day(iso, { month: "long", year: "numeric" });
  const d = day(iso, { month: "short", day: "numeric", year: "numeric" });
  return period === "week" ? `Week of ${d}` : d;
}
export const shortDate = (iso) => day(iso, { month: "short", year: "numeric" });

/** Class breaks shared by every period, so colours can be compared across weeks.
 *  The darkest class is kept for the top tenth. */
export function breaks(rows, shares = [0.2, 0.45, 0.7, 0.9]) {
  const v = rows.flat().sort((a, b) => a - b);
  const top = v[v.length - 1] ?? 0;
  const per = top >= 20 ? 1 : top >= 8 ? 2 : 10;
  const cuts = shares.map((q) => Math.round((v[Math.floor(q * (v.length - 1))] ?? 0) * per) / per);
  return [...new Set(cuts)].filter((x) => x > 0);
}
export const classOf = (x, cuts) => cuts.filter((c) => x >= c).length;

/** Fit lon/lat polygons into a box. Areas here are city-sized, so a flat projection is enough. */
export function project(geojson, width, height, pad = 6) {
  const polys = geojson.features.map((f) =>
    f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates);
  const pts = polys.flat(3);
  const lat = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  const k = Math.cos((lat * Math.PI) / 180);
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x * k); x1 = Math.max(x1, x * k);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const s = Math.min((width - 2 * pad) / (x1 - x0), (height - 2 * pad) / (y1 - y0));
  const ox = (width - s * (x1 - x0)) / 2, oy = (height - s * (y1 - y0)) / 2;
  const at = ([x, y]) => `${(ox + (x * k - x0) * s).toFixed(1)},${(oy + (y1 - y) * s).toFixed(1)}`;
  return polys.map((p) => p.map((poly) => poly.map((ring) => `M${ring.map(at).join("L")}Z`).join("")).join(""));
}

/** "better" means the GNN's misses were smaller and the whole interval agrees. */
export const reading = (v) => (v.high < 0 ? "better" : v.low > 0 ? "worse" : "unclear");

const PLAIN = {
  historical: "the plain average", last: "repeating the last count", winters: "Holt-Winters",
  forest: "random forest", mlp: "the MLP",
};
export function verdict(versus) {
  const by = { better: [], worse: [], unclear: [] };
  for (const [k, name] of Object.entries(PLAIN)) if (versus[k]) by[reading(versus[k].mae)].push(name);
  const parts = [];
  if (by.better.length) parts.push(`The graph model came closer than ${list(by.better)}.`);
  if (by.worse.length) parts.push(`It did worse than ${list(by.worse)}.`);
  if (by.unclear.length)
    parts.push(`${by.better.length || by.worse.length ? "It" : "The graph model"} was too close to call against ${list(by.unclear)}.`);
  return parts.join(" ");
}
/** Hit rate is "higher is better", so the interval reads the other way round. A gap under half a
 *  percentage point changes no decision, so it is a tie however narrow the interval. */
export function hotspotVerdict(versus) {
  const v = versus.historical.hit_rate;
  if (Math.abs(v.diff) < 0.005) return "But it was no better than a plain average at picking hotspots.";
  if (v.low > 0) return "It also picked hotspots better than a plain average.";
  if (v.high < 0) return "But it picked hotspots less well than a plain average.";
  return "But it was no better than a plain average at picking hotspots.";
}
export function graphVerdict(versus) {
  const none = reading(versus.gnn_no_edges.mae), mixed = reading(versus.gnn_shuffled.mae);
  if (none === "better")
    return mixed === "better"
      ? "Yes. Taking the links away, or wiring them to the wrong places, made forecasts worse."
      : "Partly. Taking the links away made forecasts worse, but wrong links did about as well as right ones.";
  if (none === "worse") return "No. The same network forecast better without the links.";
  return "Not shown. The same network did about as well with the links taken away.";
}

/** Read the first rows of a CSV, enough for column choices and a preview. */
export function csvHead(text, rows = 4) {
  const out = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length && out.length < rows; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') (cell += '"'), i++;
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") row.push(cell), (cell = "");
    else if (c === "\n") {
      row.push(cell.replace(/\r$/, ""));
      if (row.some(Boolean)) out.push(row);
      (row = []), (cell = "");
    } else cell += c;
  }
  if (out.length < rows && (cell || row.length)) out.push([...row, cell]);
  return { columns: (out[0] ?? []).map((c) => c.replace(/^\uFEFF/, "").trim()), rows: out.slice(1) };
}

const find = (cols, ...tests) => {
  for (const t of tests) {
    const hit = cols.find((c) => t.test(c));
    if (hit) return hit;
  }
  return "";
};
export const guessRecords = (c) => {
  const lat = find(c, /^lat/i, /^y$/i), lon = find(c, /^(lon|lng)/i, /^x$/i);
  const area = find(c, /barangay|brgy/i, /psgc|area|district|zone|ward/i, /location|place/i);
  return {
    date: find(c, /date.*(commit|occur|incident)|(commit|occur|incident).*date/i, /date/i, /^(day|time|when)/i),
    area, lat: area ? "" : lat, lon: area ? "" : lon, count: find(c, /^(n|count|incidents|total)$/i),
  };
};
export const guessAreas = (c) => ({
  area_id: find(c, /psgc|pcode|code/i, /(^|_)id$/i, /name|_en$/i) || c[0] || "",
  area_name: find(c, /name/i, /_en$/i, /barangay|brgy/i) || c[0] || "",
});
