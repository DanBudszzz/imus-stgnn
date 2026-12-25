import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Flag, X } from "lucide-react";
import AreaMap from "./AreaMap.jsx";
import History from "./History.jsx";
import Train from "./Train.jsx";
import { breaks, classOf, list, num, pct, plural, when } from "./lib.js";

const RAMP = ["#f8e3ee", "#edb0d0", "#d86aa8", "#b0207a", "#6b0d48"];
const CLOSER = "#2271b3", FARTHER = "#c7701a", SAME = "#d9e0db";

export default function MapView({ data, reload }) {
  const { meta, geojson, counts, result } = data;
  const names = useMemo(() => geojson.features.map((f) => f.properties.name), [geojson]);
  const steps = useMemo(() => {
    if (!result) return [];
    const { backtest: b, future: f } = result;
    return [
      ...b.periods.map((date, i) => ({ date, expected: b.forecast[i], actual: b.observed[i], flagged: b.flagged[i] })),
      ...f.periods.map((date, i) => ({ date, expected: f.forecast[i], flagged: f.flagged[i], future: i + 1 })),
    ];
  }, [result]);
  const next = steps.findIndex((s) => s.future);
  const [at, setAt] = useState(next);
  const [layer, setLayer] = useState("expected");
  const [picked, setPicked] = useState(null);

  if (!result) return <Untrained data={data} names={names} reload={reload} />;

  const step = steps[Math.min(at, steps.length - 1)];
  const shown = step.future ? "expected" : layer;
  const cuts = breaks(result.backtest.forecast);
  const ramp = RAMP.slice(RAMP.length - cuts.length - 1);
  const total = step.actual?.reduce((a, b) => a + b, 0);
  const held = step.actual?.reduce((a, v, i) => a + (step.flagged[i] ? v : 0), 0);
  const nFlag = step.flagged.filter(Boolean).length;
  const best = step.actual && [...step.actual].sort((a, b) => b - a).slice(0, nFlag).reduce((a, b) => a + b, 0);
  const links = picked == null ? [] : neighbours(result.graph, picked);
  const unit = meta.period;

  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_25rem] xl:grid-cols-[minmax(0,1fr)_29rem]">
      <section className="sheet min-w-0" aria-label="Map">
        <div className="flex items-start justify-between gap-4 px-4 pt-4 max-sm:flex-col max-sm:gap-2">
          <div className="min-w-0 sm:min-h-[4.75rem]">
            <h2 className="text-xl">{when(step.date, unit)}</h2>
            <p className="text-soft">
              {step.future
                ? `Forecast, ${step.future === 1 ? `next ${unit}` : `${step.future} ${unit}s ahead`}. ${plural(nFlag, "area")} flagged.`
                : total > 0
                  ? `${plural(nFlag, "flagged area")} held ${pct(held / total)} of reported incidents. A perfect pick would have held ${pct(best / total)}.`
                  : "No incidents were reported."}
            </p>
          </div>
          <div role="group" aria-label="Map shows" className="flex shrink-0 rounded-md border border-field p-0.5">
            {[["expected", "Expected"], ["actual", "Reported"]].map(([k, t]) => (
              <button key={k} aria-pressed={shown === k} disabled={k === "actual" && Boolean(step.future)} onClick={() => setLayer(k)}
                title={k === "actual" && step.future ? "Not known yet for a future period" : undefined}
                className={`min-h-9 rounded-[4px] px-3 font-semibold transition-colors duration-150 disabled:text-field ${shown === k ? "bg-forest text-white" : "enabled:hover:bg-sage"}`}>{t}</button>
            ))}
          </div>
        </div>

        <Timeline steps={steps} at={at} next={next} set={setAt} unit={unit} />

        <div className="grid gap-4 px-4 pb-4 md:grid-cols-[minmax(0,1fr)_11.5rem]">
          <AreaMap geojson={geojson} flagged={step.flagged} selected={picked} onSelect={setPicked}
            linked={links.map((l) => l.i)}
            fill={(i) => ramp[classOf(step[shown][i], cuts)]}
            watermark={meta.synthetic ? "SYNTHETIC RECORDS" : null}
            label={`Map of ${shown === "actual" ? "reported" : "expected"} incidents by area. The list on this page has the same numbers.`}
            tip={(i) => (
              <>
                <p className="font-semibold">{names[i]}</p>
                <p><strong>{num(step.expected[i])}</strong> expected{step.actual && <>, <strong>{num(step.actual[i], 0)}</strong> reported</>}</p>
                {step.flagged[i] && <p>Flagged</p>}
              </>
            )} />
          <aside className="grid content-start gap-5 max-md:grid-cols-2 max-[420px]:grid-cols-1">
            <Legend cuts={cuts} ramp={ramp} what={shown === "actual" ? "Reported" : "Expected"} unit={unit} flags linked={links.length > 0} />
            <Reliability data={data} names={names} />
          </aside>
        </div>
      </section>

      <section className="min-w-0 space-y-4" aria-label="Areas">
        {picked != null && (
          <Detail data={data} name={names[picked]} i={picked} links={links} names={names} steps={steps} at={at}
            setAt={setAt} close={() => setPicked(null)} pick={setPicked} />
        )}
        <AreaList names={names} step={step} picked={picked} pick={setPicked} share={result.settings} counts={counts} />
      </section>
    </div>
  );
}

function neighbours(graph, i) {
  return graph.target
    .map((t, e) => (t === i ? { i: graph.source[e], w: graph.weight[e] } : null))
    .filter(Boolean).sort((a, b) => b.w - a.w);
}

function Timeline({ steps, at, next, set, unit }) {
  const split = ((next - 0.5) / (steps.length - 1)) * 100;
  return (
    <div className="px-4 pb-3 pt-3">
      <div className="flex items-center gap-2">
        <button className="btn-quiet !min-h-10 !px-2.5" aria-label={`Previous ${unit}`} disabled={at === 0} onClick={() => set(at - 1)}><ChevronLeft size={18} aria-hidden /></button>
        <div className="relative grow">
          <div aria-hidden className="absolute inset-y-0 right-0 rounded bg-overprint-wash" style={{ left: `${split}%` }} />
          <input type="range" min={0} max={steps.length - 1} value={at} onChange={(e) => set(+e.target.value)}
            aria-label="Period" aria-valuetext={when(steps[at].date, unit)} className="relative block h-10 w-full bg-transparent" />
        </div>
        <button className="btn-quiet !min-h-10 !px-2.5" aria-label={`Next ${unit}`} disabled={at === steps.length - 1} onClick={() => set(at + 1)}><ChevronRight size={18} aria-hidden /></button>
      </div>
      <div className="mt-1 flex justify-between gap-4 px-12 text-sm text-soft">
        <span>{plural(next, `past ${unit}`)}, hidden from training</span>
        <button className="font-semibold text-overprint-deep underline underline-offset-3 hover:text-ink disabled:no-underline disabled:text-soft" disabled={at === next} onClick={() => set(next)}>Next {unit}</button>
      </div>
    </div>
  );
}

function Legend({ cuts, ramp, what, unit, flags, linked }) {
  const d = cuts.some((c) => c % 1) ? 1 : 0;
  const text = (i) => (i === 0 ? `Under ${num(cuts[0], d)}` : i === cuts.length ? `${num(cuts.at(-1), d)} or more` : `${num(cuts[i - 1], d)} to ${num(cuts[i], d)}`);
  return (
    <div>
      <h3 className="mb-1.5">{what} incidents per {unit}</h3>
      <ul className="space-y-1 text-sm">
        {ramp.map((c, i) => <li key={c} className="flex items-center gap-2"><span className="h-4 w-6 rounded-[3px]" style={{ background: c }} />{text(i)}</li>).reverse()}
        {flags && <li className="flex items-center gap-2 pt-1"><span className="h-4 w-6 shrink-0 rounded-[3px] border-[2.5px] border-ink" />Flagged by the forecast</li>}
        {linked && (
          <li className="flex items-center gap-2">
            <svg width="24" height="16" aria-hidden><rect width="24" height="16" rx="3" fill="#f1f6f2" /><rect width="24" height="16" rx="3" fill="url(#links)" /></svg>
            Neighbours of your pick
          </li>
        )}
      </ul>
    </div>
  );
}

/** The inset old map sheets carried in the margin: how far to trust each part of the map. */
function Reliability({ data, names }) {
  const { area_error: e } = data.result;
  const gain = e.mae.map((m, i) => (e.baseline_mae[i] - m) / Math.max(e.baseline_mae[i], 0.05));
  const kind = (g) => (g > 0.02 ? "closer" : g < -0.02 ? "farther" : "same");
  const color = { closer: CLOSER, farther: FARTHER, same: SAME };
  const n = gain.reduce((a, g) => ({ ...a, [kind(g)]: a[kind(g)] + 1 }), { closer: 0, same: 0, farther: 0 });
  return (
    <div>
      <h3>Reliability</h3>
      <p className="mb-1.5 text-sm text-soft">Average miss in past {data.meta.period}s, next to a plain average.</p>
      <div className="rounded-md border border-rule bg-sage p-1">
        <AreaMap small geojson={data.geojson} fill={(i) => color[kind(gain[i])]}
          label={`The forecast was closer than a plain average in ${n.closer} areas, about the same in ${n.same}, and farther off in ${n.farther}.`}
          tip={(i) => <><p className="font-semibold">{names[i]}</p><p>Off by <strong>{num(e.mae[i], 2)}</strong></p><p>Plain average <strong>{num(e.baseline_mae[i], 2)}</strong></p></>} />
      </div>
      <ul className="mt-1.5 space-y-0.5 text-sm">
        {[["closer", "Closer"], ["same", "About the same"], ["farther", "Farther off"]].map(([k, t]) => (
          <li key={k} className="flex items-center gap-2"><span className="h-3 w-4 rounded-[2px]" style={{ background: color[k] }} />{t}<span className="ml-auto font-semibold tabular-nums">{n[k]}</span></li>
        ))}
      </ul>
    </div>
  );
}

function Detail({ data, name, i, links, names, steps, at, setAt, close, pick }) {
  const { result, meta } = data, ref = useRef(null);
  const step = steps[at], e = result.area_error;
  useEffect(() => {
    if (window.matchMedia("(max-width: 1023px)").matches) ref.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }, [i]);
  const points = steps.map((s) => ({ date: s.date, forecast: s.expected[i], actual: s.actual?.[i], future: s.future }));
  const lean = e.bias[i] > 0.1 * Math.max(e.mae[i], 0.1) ? "It tended to forecast too many." : e.bias[i] < -0.1 * Math.max(e.mae[i], 0.1) ? "It tended to forecast too few." : "";
  return (
    <div className="sheet scroll-mt-3 p-4" ref={ref}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-xl">{name}</h2>
          <p className="flex items-center gap-1.5 text-soft">{step.flagged[i] ? <><Flag size={15} className="fill-ink text-ink" aria-hidden /> Flagged</> : "Not flagged"} for {when(step.date, meta.period).replace(/^W/, "w")}</p>
        </div>
        <button className="btn-quiet !min-h-9 !px-2" onClick={close} aria-label={`Close ${name}`}><X size={17} aria-hidden /></button>
      </div>
      <div className="mt-3"><History points={points} period={meta.period} at={at} onPick={setAt} /></div>
      <p className="mt-2">
        On average the forecast missed by <strong>{num(e.mae[i], 2)}</strong>; a plain average missed by <strong>{num(e.baseline_mae[i], 2)}</strong>. {lean}
      </p>
      {links.length > 0 && (
        <>
          <h3 className="mt-4">Neighbours the model weighed most</h3>
          <ul className="mt-1">
            {links.slice(0, 4).map((l) => (
              <li key={l.i} className="grid grid-cols-[minmax(0,1fr)_6rem_2.75rem] items-center gap-3 py-1">
                <button className="truncate text-left underline decoration-field underline-offset-3 hover:decoration-ink" onClick={() => pick(l.i)}>{names[l.i]}</button>
                <span className="h-2 rounded-r-sm bg-overprint" style={{ width: `${Math.max(3, l.w * 100)}%` }} aria-hidden />
                <span className="text-right tabular-nums">{pct(l.w)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-1 text-sm text-soft">Shares of attention, not proof that one area affects another.</p>
        </>
      )}
    </div>
  );
}

function AreaList({ names, step, picked, pick, share }) {
  const past = Boolean(step.actual);
  const [sort, setSort] = useState({ key: "expected", down: true });
  const [q, setQ] = useState("");
  const key = sort.key === "actual" && !past ? "expected" : sort.key;
  const rows = names.map((name, i) => ({ i, name })).filter((r) => r.name.toLowerCase().includes(q.trim().toLowerCase()))
    .sort((a, b) => (sort.down ? -1 : 1) * (key === "name" ? a.name.localeCompare(b.name, "en", { numeric: true }) : step[key][a.i] - step[key][b.i]));
  const Th = ({ k, children, right }) => (
    <th scope="col" aria-sort={key === k ? (sort.down ? "descending" : "ascending") : "none"} className={`sticky top-0 bg-sage p-0 font-semibold ${right ? "text-right" : "text-left"}`}>
      <button className={`flex min-h-10 w-full items-center gap-1 px-3 hover:bg-ground ${right ? "justify-end" : ""}`} onClick={() => setSort({ key: k, down: key === k ? !sort.down : k !== "name" })}>
        {children}{key === k && (sort.down ? <ArrowDown size={14} aria-hidden /> : <ArrowUp size={14} aria-hidden />)}
      </button>
    </th>
  );
  return (
    <div className="sheet overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3">
        <h2 className="text-lg">All areas</h2>
        <input type="search" className="field !w-44" placeholder="Find an area" aria-label="Find an area" value={q} onChange={(e) => setQ(e.target.value)} />
        <p className="w-full text-sm text-soft">Flagged means among the {share.flagged_per_period} highest forecasts of {names.length}. It is a ranking, not a judgement of the place.</p>
      </div>
      <div className="relative max-h-[30rem] overflow-y-auto border-t border-rule">
        <table className="w-full">
          <thead><tr><Th k="name">Area</Th><Th k="expected" right>Expected</Th>{past && <Th k="actual" right>Reported</Th>}</tr></thead>
          <tbody>
            {rows.map(({ i, name }) => (
              <tr key={i} onClick={() => pick(i)} className={`cursor-pointer border-t border-rule/70 ${picked === i ? "bg-[#e3effa]" : "hover:bg-sage"}`}>
                <td className="px-3 py-1.5">
                  <button className="flex items-center gap-2 text-left" aria-pressed={picked === i} onClick={(e) => { e.stopPropagation(); pick(i); }}>
                    <span className="w-4">{step.flagged[i] && <Flag size={14} className="fill-ink" role="img" aria-label="Flagged" />}</span>{name}
                  </button>
                </td>
                <td className="px-3 text-right">{num(step.expected[i])}</td>
                {past && <td className="px-3 text-right">{num(step.actual[i], 0)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && <p className="p-4 text-soft">No area matches “{q}”.</p>}
      </div>
    </div>
  );
}

function Untrained({ data, names, reload }) {
  const { meta, geojson, counts } = data, r = meta.report;
  const mean = names.map((_, i) => counts.reduce((a, row) => a + row[i], 0) / counts.length);
  const cuts = breaks([mean]), ramp = RAMP.slice(RAMP.length - cuts.length - 1);
  const lost = [[r.rows_unmatched_area, "had no matching area"], [r.rows_bad_date, "had no readable date"], [r.rows_bad_count, "had no usable count"]].filter(([n]) => n);
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_25rem]">
      <section className="sheet p-4" aria-label="Map">
        <h2 className="text-xl">Average reported incidents per {meta.period}</h2>
        <div className="mt-3 grid gap-4 md:grid-cols-[minmax(0,1fr)_11.5rem]">
          <AreaMap geojson={geojson} fill={(i) => ramp[classOf(mean[i], cuts)]} watermark={meta.synthetic ? "SYNTHETIC RECORDS" : null}
            label="Map of average reported incidents by area" tip={(i) => <><p className="font-semibold">{names[i]}</p><p><strong>{num(mean[i])}</strong> on average</p></>} />
          <Legend cuts={cuts} ramp={ramp} what="Reported" unit={meta.period} />
        </div>
      </section>
      <section className="sheet space-y-4 p-4">
        <div>
          <h2 className="text-xl">Ready to train</h2>
          <p className="mt-1">{plural(r.rows_used, "record")} matched, from {when(r.first_date)} to {when(r.last_date)}.
            {lost.length > 0 && ` Left out: ${list(lost.map(([n, why]) => `${n.toLocaleString("en")} that ${why}`))}.`}</p>
          {r.columns_dropped.length > 0 && <p className="mt-2">These columns were never stored: {list(r.columns_dropped)}.</p>}
        </div>
        <div>
          <h3>How sparse are the counts?</h3>
          <table className="mt-1 w-full">
            <thead><tr className="text-left text-sm text-soft"><th scope="col" className="py-1 font-medium">Grouped by</th><th scope="col" className="text-right font-medium">Average</th><th scope="col" className="text-right font-medium">Zeros</th><th scope="col" className="text-right font-medium">Periods</th></tr></thead>
            <tbody>{Object.entries(r.coverage).map(([p, c]) => (
              <tr key={p} className={`border-t border-rule ${p === meta.period ? "font-semibold" : ""}`}><th scope="row" className="py-1.5 text-left font-[inherit]">{p[0].toUpperCase() + p.slice(1)}{p === meta.period && " (chosen)"}</th><td className="text-right">{num(c.mean_count)}</td><td className="text-right">{pct(c.zero_share)}</td><td className="text-right">{c.periods}</td></tr>
            ))}</tbody>
          </table>
          <p className="mt-2 text-sm text-soft">Mostly zeros means there is little to learn from. A longer period may work better.</p>
        </div>
        <Train data={data} reload={reload} />
      </section>
    </div>
  );
}
