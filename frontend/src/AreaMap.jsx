import { useMemo, useState } from "react";
import { project } from "./lib.js";

const W = 640, H = 620;

/** Areas as filled shapes. The list beside it carries the same numbers for keyboard and screen readers. */
export default function AreaMap({ geojson, fill, flagged, selected, linked, onSelect, tip, label, watermark, small }) {
  const paths = useMemo(() => project(geojson, W, H, small ? 4 : 10), [geojson, small]);
  const [hover, setHover] = useState(null);
  const order = paths.map((_, i) => i);
  const outline = (i, props) => <path key={i} d={paths[i]} fill="none" pointerEvents="none" strokeLinejoin="round" {...props} />;
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="block h-auto w-full"
        onPointerLeave={() => setHover(null)}>
        <defs>
          <pattern id="links" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <path d="M0 0V7" stroke="#17251f" strokeWidth="1.6" opacity=".55" />
          </pattern>
        </defs>
        {order.map((i) => (
          <path key={i} d={paths[i]} fill={fill(i)} stroke="#fff" strokeWidth={small ? 2 : 1.2} strokeLinejoin="round"
            className={onSelect ? "cursor-pointer" : ""}
            onClick={onSelect && (() => onSelect(i))}
            onPointerMove={tip && ((e) => {
              const b = e.currentTarget.ownerSVGElement.getBoundingClientRect();
              setHover({ i, x: e.clientX - b.left, y: e.clientY - b.top, right: e.clientX - b.left > b.width / 2 });
            })} />
        ))}
        {linked?.map((i) => <path key={`l${i}`} d={paths[i]} fill="url(#links)" pointerEvents="none" />)}
        {flagged && order.filter((i) => flagged[i]).map((i) => outline(i, { stroke: "#17251f", strokeWidth: 2.6 }))}
        {hover && onSelect && outline(hover.i, { stroke: "#fff", strokeWidth: 3 })}
        {selected != null && outline(selected, { stroke: "#fff", strokeWidth: 7 })}
        {selected != null && outline(selected, { stroke: "#2271b3", strokeWidth: 4 })}
        {watermark && (
          <text x={W - 10} y={H - 12} textAnchor="end" fontSize="17" fontWeight="650" fill="#4c6157">{watermark}</text>
        )}
      </svg>
      {hover && tip && (
        <div className="pointer-events-none absolute z-10 w-max max-w-56 rounded-md bg-ink px-3 py-2 text-sm text-white shadow-[0_6px_16px_-4px_rgb(23_37_31/0.4)]"
          style={{ top: hover.y + 14, ...(hover.right ? { right: `calc(100% - ${hover.x - 10}px)` } : { left: hover.x + 14 }) }}>
          {tip(hover.i)}
        </div>
      )}
    </div>
  );
}
