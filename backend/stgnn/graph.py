"""Build the area graph from geometry alone: no names, census data or points of interest."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from shapely import STRtree
from shapely.affinity import scale

from .ingest import Areas


@dataclass
class Graph:
    edge_index: np.ndarray  # [2, E], both directions of every pair
    edge_attr: np.ndarray   # [E, 2]: share of the receiver's border, relative distance

    def to_networkx(self, n: int) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(self.edge_index.T.tolist())
        return g


def contiguity_graph(areas: Areas, tolerance: float = 0.02) -> Graph:
    """Link areas that share a border.

    `tolerance` is a fraction of the typical area's width. It closes the slivers that
    simplified map files leave between neighbours. Any disconnected group is joined to
    its nearest area, so every node can exchange messages.
    """
    lat0 = np.mean([g.centroid.y for g in areas.geoms])
    k = max(np.cos(np.radians(lat0)), 0.05) if abs(lat0) <= 90 else 1.0
    geoms = [scale(g, xfact=k, yfact=1, origin=(0, 0)) for g in areas.geoms]
    n = len(geoms)
    tol = tolerance * float(np.median([np.sqrt(g.area) for g in geoms]))
    grown = [g.buffer(tol) for g in geoms]
    a, b = STRtree(grown).query(grown, predicate="intersects")
    border: dict[tuple[int, int], float] = {}
    for i, j in zip(a.tolist(), b.tolist()):
        if i != j:
            shared = geoms[i].boundary.intersection(grown[j]).length
            if shared > 3 * tol:  # longer than a corner touch
                border[(i, j)] = shared
    pairs = {(min(i, j), max(i, j)) for i, j in border}

    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(pairs)
    while (comps := list(nx.connected_components(g))) and len(comps) > 1:
        small = min(comps, key=len)
        rest = [x for x in range(n) if x not in small]
        i, j = min(((i, j) for i in small for j in rest),
                   key=lambda p: geoms[p[0]].distance(geoms[p[1]]))
        g.add_edge(i, j)
        pairs.add((min(i, j), max(i, j)))

    src, dst, attr = [], [], []
    cent = [x.centroid for x in geoms]
    typical = np.median([cent[i].distance(cent[j]) for i, j in pairs]) or 1.0
    for i, j in sorted(pairs):
        for s, d in ((i, j), (j, i)):
            src.append(s), dst.append(d)
            attr.append([border.get((d, s), 0.0) / geoms[d].length,
                         cent[s].distance(cent[d]) / typical])
    return Graph(np.array([src, dst]), np.array(attr, dtype=np.float32))


def shuffled_graph(graph: Graph, n: int, seed: int) -> Graph:
    """Same wiring pattern, wrong places: node labels are permuted."""
    perm = np.random.default_rng(seed).permutation(n)
    return Graph(perm[graph.edge_index], graph.edge_attr)


def empty_graph() -> Graph:
    return Graph(np.zeros((2, 0), dtype=int), np.zeros((0, 2), dtype=np.float32))
