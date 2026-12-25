import { scaleLinear } from "d3-scale";
import { useEffect, useRef, useState } from "react";
import { num, shortDate, when } from "./lib.js";

/** One area's reported counts and the forecasts made for them. `points`: {date, actual, forecast, future} */
export default function History({ points, period, at, onPick }) {
  const box = useRef(null);
  const [w, setW] = useState(360);
  const [hover, setHover] = useState(null);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setW(e.contentRect.width));
    o.observe(box.current);
    return () => o.disconnect();
  }, []);
  const H = 168, L = 32, R = 10, T = 8, B = 22;
  const top = Math.max(1, ...points.map((p) => Math.max(p.actual ?? 0, p.forecast ?? 0)));
  const x = scaleLinear([0, points.length - 1], [L, w - R]);
  const y = scaleLinear([0, top], [H - B, T]).nice(4);
  const line = (key) => {
    let pen = "M";
    return points.map((p, i) => {
      if (p[key] == null) { pen = "M"; return ""; }
      const s = `${pen}${x(i).toFixed(1)},${y(p[key]).toFixed(1)}`;
      pen = "L";
      return s;
    }).join("");
  };
  const future = points.findIndex((p) => p.future);
  const i = hover ?? at;
  const nearest = (e) => {
    const b = box.current.getBoundingClientRect();
    return Math.max(0, Math.min(points.length - 1, Math.round(x.invert(e.clientX - b.left))));
  };
  const p = points[i];
  return (
    <figure>
      <figcaption className="mb-1 flex flex-wrap gap-x-4 gap-y-0.5 text-sm text-soft">
        <Key color="#2271b3">Reported</Key><Key color="#b0207a">Forecast</Key>
      </figcaption>
      <div ref={box} className="relative touch-pan-y" onPointerMove={(e) => setHover(nearest(e))} onPointerLeave={() => setHover(null)}
        onClick={(e) => onPick?.(nearest(e))}>
        <svg width={w} height={H} role="img" className="block"
          aria-label={`Reported and forecast counts from ${shortDate(points[0].date)} to ${shortDate(points.at(-1).date)}`}>
          {future > 0 && <rect x={x(future - 0.5)} y={T} width={w - R - x(future - 0.5)} height={H - B - T} fill="#fbeaf3" />}
          {y.ticks(4).filter(Number.isInteger).map((t) => (
            <g key={t}>
              <line x1={L} x2={w - R} y1={y(t)} y2={y(t)} stroke={t ? "#e3ebe5" : "#7f968a"} />
              <text x={L - 6} y={y(t) + 4} textAnchor="end" fontSize="12" fill="#4c6157" className="tabular-nums">{t}</text>
            </g>
          ))}
          <text x={L} y={H - 5} fontSize="12" fill="#4c6157">{shortDate(points[0].date)}</text>
          <text x={w - R} y={H - 5} fontSize="12" textAnchor="end" fill="#4c6157">{shortDate(points.at(-1).date)}</text>
          {p && <line x1={x(i)} x2={x(i)} y1={T} y2={H - B} stroke="#4c6157" />}
          <path d={line("actual")} fill="none" stroke="#2271b3" strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" />
          <path d={line("forecast")} fill="none" stroke="#b0207a" strokeWidth="2.25" strokeLinejoin="round" strokeLinecap="round" />
          {p?.actual != null && <circle cx={x(i)} cy={y(p.actual)} r="4.5" fill="#2271b3" stroke="#fff" strokeWidth="2" />}
          {p?.forecast != null && <circle cx={x(i)} cy={y(p.forecast)} r="4.5" fill="#b0207a" stroke="#fff" strokeWidth="2" />}
        </svg>
      </div>
      {p && (
        <p className="mt-1 min-h-6 text-sm text-soft" aria-live="off">
          {when(p.date, period)}: <strong className="text-ink">{num(p.forecast)}</strong> expected
          {p.actual != null ? <>, <strong className="text-ink">{num(p.actual, 0)}</strong> reported</> : ", not known yet"}
        </p>
      )}
    </figure>
  );
}

export const Key = ({ color, children }) => (
  <span className="inline-flex items-center gap-1.5">
    <span className="h-0.5 w-4 rounded-full" style={{ background: color }} aria-hidden />{children}
  </span>
);
