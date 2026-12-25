import { scaleLinear } from "d3-scale";
import Train from "./Train.jsx";
import { graphVerdict, hotspotVerdict, num, pct, pct1, reading, shortDate, verdict } from "./lib.js";

const ORDER = ["historical", "last", "winters", "forest", "mlp", "gnn_no_edges", "gnn_shuffled"];
const RESULT = { better: "GNN closer", worse: "GNN farther off", unclear: "Too close to call" };

export default function Accuracy({ data, reload }) {
  const { result: r, meta, labels } = data;
  if (!r)
    return (
      <section className="sheet max-w-2xl space-y-3 p-5">
        <h2 className="text-xl">No accuracy results yet</h2>
        <p>Training holds back the most recent {meta.period}s, forecasts them, and compares every method on the same ones.</p>
        <Train data={data} reload={reload} />
      </section>
    );
  const { evaluation: ev, split, settings } = r, one = ev.by_horizon[0], p = meta.period;
  const rows = Object.keys(one).sort((a, b) => one[a].mae - one[b].mae);
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="min-w-0 space-y-4">
        <section className="sheet p-4 sm:p-5">
          <h2 className="max-w-[46ch] text-2xl">{verdict(ev.versus)}</h2>
          <p className="mt-2 max-w-[70ch]">
            Tested on {split.test_periods} {p}s the models never saw. The graph model missed by {num(one.gnn.mae, 2)} incidents
            per area per {p}; a plain average missed by {num(one.historical.mae, 2)}.
          </p>
          <p className="mt-2 max-w-[70ch]">
            <strong>{hotspotVerdict(ev.versus)}</strong> Areas it flagged held {pct1(one.gnn.hit_rate)} of incidents; areas
            flagged by a plain average held {pct1(one.historical.hit_rate)}.
          </p>
          <h3 className="mt-6 text-lg">Average miss: graph model minus each method</h3>
          <Intervals versus={ev.versus} labels={labels} />
          <p className="max-w-[70ch] text-sm text-soft">Lines are 95% intervals. A line that crosses zero could go either way.</p>
        </section>

        <section className="sheet overflow-hidden">
          <h2 className="px-4 pt-4 text-lg sm:px-5">Every method, one {p} ahead</h2>
          <div className="overflow-x-auto">
            <table className="mt-2 w-full min-w-[38rem]">
              <thead><tr className="border-b border-rule bg-sage text-left align-bottom">
                <th scope="col" className="px-4 py-2 font-semibold sm:pl-5">Method</th>
                {[["Average miss", "MAE"], ["Large misses", "RMSE"], ["Incidents in flagged areas", "Hit rate"], ["Per unit of land", "PAI"], ["Hotspots found", "F1"]].map(([t, s]) => (
                  <th key={s} scope="col" className="px-3 py-2 text-right font-semibold">{t}<span className="block text-sm font-normal text-soft">{s}</span></th>
                ))}
              </tr></thead>
              <tbody>{rows.map((k) => (
                <tr key={k} className={`border-b border-rule/70 last:border-0 ${k === "gnn" ? "bg-overprint-wash font-semibold" : ""}`}>
                  <th scope="row" className="px-4 py-2 text-left font-[inherit] sm:pl-5">{labels[k]}</th>
                  <td className="px-3 text-right">{num(one[k].mae, 3)}</td><td className="px-3 text-right">{num(one[k].rmse, 3)}</td>
                  <td className="px-3 text-right">{pct(one[k].hit_rate)}</td><td className="px-3 text-right">{num(one[k].pai, 2)}</td><td className="px-3 text-right">{num(one[k].f1, 2)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </section>

        <section className="sheet overflow-hidden">
          <h2 className="px-4 pt-4 text-lg sm:px-5">Average miss further ahead</h2>
          <div className="overflow-x-auto">
            <table className="mt-2 w-full min-w-[30rem]">
              <thead><tr className="border-b border-rule bg-sage"><th scope="col" className="px-4 py-2 text-left font-semibold sm:pl-5">Method</th>
                {ev.by_horizon.map((_, h) => <th key={h} scope="col" className="px-3 text-right font-semibold">{h + 1} {p}{h ? "s" : ""}</th>)}</tr></thead>
              <tbody>{rows.map((k) => (
                <tr key={k} className={`border-b border-rule/70 last:border-0 ${k === "gnn" ? "bg-overprint-wash font-semibold" : ""}`}>
                  <th scope="row" className="px-4 py-2 text-left font-[inherit] sm:pl-5">{labels[k]}</th>
                  {ev.by_horizon.map((t, h) => <td key={h} className="px-3 text-right">{num(t[k].mae, 3)}</td>)}
                </tr>
              ))}</tbody>
            </table>
          </div>
        </section>
      </div>

      <aside className="space-y-4">
        <section className="sheet p-4">
          <h2 className="text-lg">Do the neighbour links help?</h2>
          <p className="mt-1">{graphVerdict(ev.versus)} {linkSize(one)}</p>
          <p className="mt-2 text-sm text-soft">Checked by retraining the same network with its links removed, then with them attached to the wrong areas.</p>
        </section>
        <section className="sheet p-4">
          <h2 className="text-lg">How it was tested</h2>
          <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5">
            {[["Learned from", split.train], ["Tuned on", split.validation], ["Tested on", split.test]].map(([t, [a, b]]) => (
              <div key={t} className="contents"><dt className="text-soft">{t}</dt><dd>{shortDate(a)} to {shortDate(b)}</dd></div>
            ))}
            <dt className="text-soft">Repeats</dt><dd>{settings.seeds} random starts, errors averaged</dd>
            <dt className="text-soft">Network</dt><dd>{settings.areas} areas, {settings.edges} shared borders</dd>
            <dt className="text-soft">Hotspot rule</dt><dd>Top {settings.flagged_per_period} areas each {p}, the same for every method</dd>
          </dl>
        </section>
        <section className="sheet p-4">
          <h2 className="text-lg">What this cannot tell you</h2>
          <ul className="mt-2 list-disc space-y-1.5 pl-5 marker:text-field">
            <li>Whether incidents happened but were never reported.</li>
            <li>Why counts rise or fall.</li>
            <li>How well the model would do in another place.</li>
          </ul>
        </section>
        <Train data={data} reload={reload} quiet />
      </aside>
    </div>
  );
}

function linkSize(one) {
  const cut = (1 - one.gnn.mae / one.gnn_no_edges.mae) * 100;
  if (Math.abs(cut) < 0.1) return "The average miss changed by less than 0.1%.";
  return `With the links, the average miss was ${num(Math.abs(cut), 1)}% ${cut > 0 ? "smaller" : "larger"}.`;
}

function Intervals({ versus, labels }) {
  const keys = ORDER.filter((k) => versus[k]);
  const all = keys.flatMap((k) => [versus[k].mae.low, versus[k].mae.high]);
  const x = scaleLinear([Math.min(0, ...all), Math.max(0, ...all)], [3, 97]).nice(5);
  const d = Math.min(...keys.map((k) => Math.abs(versus[k].mae.diff))) < 0.05 ? 3 : 2;
  const at = (v) => `${x(v)}%`;
  return (
    <div className="my-3" role="list" aria-label="Differences in average miss">
      <div aria-hidden className="grid text-sm text-soft sm:grid-cols-[10.5rem_minmax(0,1fr)_9rem] sm:gap-x-4">
        <div className="relative h-6 sm:col-start-2">
          <span className="absolute left-0">Graph model closer</span><span className="absolute right-0">Other closer</span>
        </div>
      </div>
      {keys.map((k) => {
        const v = versus[k].mae, s = reading(v);
        return (
          <div key={k} role="listitem" className="grid items-center border-t border-rule/70 py-1.5 sm:grid-cols-[10.5rem_minmax(0,1fr)_9rem] sm:gap-x-4"
            title={`${num(v.diff, d)} (${num(v.low, d)} to ${num(v.high, d)})`}>
            <span className="font-medium">{labels[k]}</span>
            <span className="relative block h-7" aria-hidden>
              <span className="absolute inset-y-0 w-px bg-soft" style={{ left: at(0) }} />
              <span className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full" style={{ left: at(v.low), width: `${x(v.high) - x(v.low)}%`, background: s === "unclear" ? "#7f968a" : "#b0207a" }} />
              <span className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2" style={{ left: at(v.diff), background: s === "unclear" ? "#fff" : "#b0207a", borderColor: s === "unclear" ? "#4c6157" : "#b0207a" }} />
            </span>
            <span className="text-sm"><strong className="tabular-nums">{v.diff > 0 ? "+" : ""}{num(v.diff, d)}</strong> <span className="block text-soft">{RESULT[s]}</span></span>
          </div>
        );
      })}
    </div>
  );
}
