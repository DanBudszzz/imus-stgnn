import { describe, expect, it } from "vitest";
import { breaks, classOf, csvHead, graphVerdict, guessAreas, guessRecords, hotspotVerdict, project, verdict } from "./lib.js";

const v = (low, high) => ({ mae: { diff: (low + high) / 2, low, high } });
const better = v(-2, -1), worse = v(1, 2), unclear = v(-1, 1);

describe("verdicts never claim more than the interval supports", () => {
  it("separates better, worse and too close to call", () => {
    expect(verdict({ historical: better, last: better, winters: worse, forest: unclear })).toBe(
      "The graph model came closer than the plain average and repeating the last count. It did worse than Holt-Winters. It was too close to call against random forest.");
    expect(verdict({ mlp: unclear })).toBe("The graph model was too close to call against the MLP.");
  });
  it("reads hotspot results with higher as better", () => {
    const h = (low, high) => ({ historical: { hit_rate: { diff: (low + high) / 2, low, high } } });
    expect(hotspotVerdict(h(0.01, 0.02))).toMatch(/better than/);
    expect(hotspotVerdict(h(-0.01, 0.02))).toMatch(/no better/);
    expect(hotspotVerdict(h(-0.002, -0.001))).toMatch(/no better/);
    expect(hotspotVerdict(h(-0.02, -0.01))).toMatch(/less well/);
  });
  it("only credits the links when removing them hurts", () => {
    expect(graphVerdict({ gnn_no_edges: better, gnn_shuffled: better })).toMatch(/^Yes/);
    expect(graphVerdict({ gnn_no_edges: better, gnn_shuffled: unclear })).toMatch(/^Partly/);
    expect(graphVerdict({ gnn_no_edges: unclear, gnn_shuffled: better })).toMatch(/^Not shown/);
    expect(graphVerdict({ gnn_no_edges: worse, gnn_shuffled: better })).toMatch(/^No\./);
  });
});

describe("reading files", () => {
  it("handles quotes, commas, CRLF and a missing last newline", () => {
    const r = csvHead('\uFEFFdate,"place, full",n\r\n2024-01-01,"A ""x"", B",2\r\n2024-01-02,C,3');
    expect(r.columns).toEqual(["date", "place, full", "n"]);
    expect(r.rows).toEqual([["2024-01-01", 'A "x", B', "2"], ["2024-01-02", "C", "3"]]);
  });
  it("prefers the date of the incident and the barangay", () => {
    expect(guessRecords(["id", "date_reported", "date_committed", "barangay", "lat", "lon"]))
      .toMatchObject({ date: "date_committed", area: "barangay", lat: "" });
    expect(guessRecords(["when", "latitude", "longitude"])).toMatchObject({ lat: "latitude", lon: "longitude" });
    expect(guessAreas(["adm4_psgc", "adm4_en"])).toEqual({ area_id: "adm4_psgc", area_name: "adm4_en" });
  });
});

describe("map", () => {
  it("fits shapes in the box with north up", () => {
    const sq = (y) => ({ geometry: { type: "Polygon", coordinates: [[[0, y], [1, y], [1, y + 1], [0, y]]] } });
    const [south, north] = project({ features: [sq(0), sq(1)] }, 100, 100, 0);
    const y = (p) => Math.min(...p.match(/,([\d.]+)/g).map((s) => +s.slice(1)));
    expect(y(north)).toBe(0);
    expect(y(south)).toBeCloseTo(50, 0);
  });
  it("classes counts on fixed breaks", () => {
    const cuts = breaks([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]);
    expect(classOf(0, cuts)).toBe(0);
    expect(classOf(10, cuts)).toBe(cuts.length);
  });
});
