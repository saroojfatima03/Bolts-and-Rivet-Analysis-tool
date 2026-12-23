"""Find the metal plates a bolt clamps, straight from a Nastran BDF.

Works on the BdfData that RIVET_BOLT_COMB.parse_bdf() returns (no pyNastran needed).

  1. Fasteners are the CBAR / CBEAM / CBUSH / CFAST elements the reader already found.  Elements
     that share a GRID AND lie on the same line are one bolt modelled in several pieces; elements
     that share a GRID but point a different way are neighbouring bolts in a row, and are kept
     apart (a row of CBARs chained end to end must not collapse into one metres-long "bolt").
  2. The plates of a bolt are the shell / solid elements attached to its GRIDs, either directly or
     through an RBE2 / RBE3 spider.  A bolt end that touches no element falls back to the nearest
     element centroid within a search radius - reported as a DISTANCE match, i.e. a guess.
  3. Each plate PID gives one clamped part:
        PSHELL + MAT1  -> metal, thickness = T on the PSHELL card
        PSOLID + MAT1  -> metal, thickness MEASURED along the bolt axis from the solid mesh
        PCOMP / PCOMPG / MAT8 / MAT9 / MAT2 -> not metal: reported, but the stack cannot be applied
     Layers are ordered along the bolt axis.
  4. Bolts that clamp the same PIDs in the same order with the same diameter form one STACK, so a
     row of 40 identical bolts is offered once.

Material allowables are never inferred here: the BDF material name is matched to a materials.mat
entry by name only, and an unmatched layer is left for the user to pick.

Units: thicknesses and diameters are returned in mm (model length x BdfData.len_mm).
"""
import math
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

SHELLS = ("CQUAD4", "CQUAD8", "CTRIA3", "CTRIA6")
FASTENER_CARDS = ("CBAR", "CBEAM", "CBUSH", "CFAST")
METAL_PROPS = ("PSHELL", "PSOLID")
COMPOSITE_PROPS = ("PCOMP", "PCOMPG", "PCOMPLS")
COLLINEAR_COS = 0.94        # |cos| between two element axes above which they are one bolt (about 20 deg)
SOLID_PATCH = 2.5           # solid thickness is measured within this many bolt diameters of the axis
IN_PLANE_COS = 0.5          # |cos(bolt axis, shell normal)| below this = the element lies in the plate plane
_RANK = {"node": 0, "RBE": 1, "distance": 2}


@dataclass
class StackLayer:
    pid: int
    card: str                       # PSHELL / PSOLID / PCOMP ...
    t_mm: Optional[float]           # None = could not be determined
    mid: Optional[int]
    mat_card: str                   # MAT1 / MAT8 ...
    mat_name: str                   # name from the '$ Material Record' comment, or 'MID n'
    E_MPa: Optional[float]
    metal: bool
    method: str                     # node / RBE / distance
    pos: float = 0.0                # position along the bolt axis (model units), for ordering
    pset: str = ""                  # Patran property-set name, if any
    note: str = ""
    bat_material: str = ""          # matched materials.mat name ('' = user must pick)


@dataclass
class BoltStack:
    eids: List[int]                 # one representative fastener element per bolt
    dia_mm: Optional[float]
    layers: List[StackLayer]
    warnings: List[str] = field(default_factory=list)
    in_plane: bool = False          # True = not a bolt at all (lies in the plate plane)

    @property
    def n_bolts(self): return len(self.eids)

    @property
    def total_t(self):
        ts = [l.t_mm for l in self.layers]
        return sum(ts) if ts and all(t is not None for t in ts) else None

    @property
    def methods(self): return sorted({l.method for l in self.layers})

    @property
    def usable(self):
        """Can this stack be put into the Clamped Parts table as it is?"""
        return (len(self.layers) >= 2 and all(l.metal for l in self.layers)
                and all(l.t_mm is not None and l.t_mm > 0 for l in self.layers))

    @property
    def status(self):
        if not self.layers: return "no plates found"
        if len(self.layers) < 2: return "only 1 plate found"
        if not all(l.metal for l in self.layers): return "contains a non-metal layer"
        if not all(l.t_mm for l in self.layers): return "a thickness is unknown"
        return "OK" if "distance" not in self.methods else "OK (distance match - check)"

    def describe(self):
        return " | ".join("%s %s t=%s" % (l.card, l.pid, "%.3g" % l.t_mm if l.t_mm else "?") for l in self.layers)


# ---------------------------------------------------------------- helpers
def _xyz(m, nid):
    p = m.node_xyz.get(nid)
    return None if p is None else np.asarray(p, float)


def _axis(m, e):
    n = e.get("nodes") or ()
    if len(n) < 2: return None
    a, b = _xyz(m, n[0]), _xyz(m, n[1])
    if a is None or b is None: return None
    v = b - a; L = np.linalg.norm(v)
    return v / L if L > 1e-9 else None


class _UF:
    def __init__(self): self.p = {}
    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def _norm(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# [M-09] BDF MATERIAL NAME -> materials.mat entry (name match only, nothing inferred)
def match_material(name, db_names):
    """BDF material name -> materials.mat entry, by name only ('' when nothing fits).
    Exact (ignoring case / punctuation) first, then the longest database name contained in it,
    e.g. 'Al 7075-T7351 plate' -> 'AL7075'.  Temperature variants ('... 975K') are never picked."""
    n = _norm(name)
    if not n: return ""
    cands = [d for d in db_names if not re.search(r"\d+k$", _norm(d)) and "test" not in _norm(d)]
    for d in cands:
        if _norm(d) == n: return d
    hits = [d for d in cands if len(_norm(d)) >= 4 and _norm(d) in n]
    return max(hits, key=lambda d: len(_norm(d))) if hits else ""


# ---------------------------------------------------------------- fasteners -> bolts
def fasteners(m, eids=None, pids=None, group=None):
    """Fastener elements to consider -> {eid: elem}.  Filters are optional and combine with AND."""
    out = OrderedDict()
    for eid, e in sorted(m.elems.items()):
        if e.get("etype") not in FASTENER_CARDS: continue
        if eids and eid not in eids: continue
        if pids and e.get("pid") not in pids: continue
        if group and e.get("group") != group: continue
        if e.get("pid") in getattr(m, "non_round", {}): continue          # beams / stringers, not bolts
        out[eid] = e
    return out


def bolts(m, elems):
    """Group fastener elements into bolts: shared GRID + same line.  -> list of [eid, ...]."""
    uf, by_node, axes = _UF(), defaultdict(list), {}
    for eid, e in elems.items():
        uf.find(eid); axes[eid] = _axis(m, e)
        for n in (e.get("nodes") or ())[:2]:
            if n: by_node[n].append(eid)
    for n, es in by_node.items():
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = axes[es[i]], axes[es[j]]
                if a is None or b is None or abs(float(a @ b)) >= COLLINEAR_COS:
                    uf.union(es[i], es[j])
    groups = defaultdict(list)
    for eid in elems: groups[uf.find(eid)].append(eid)
    return [sorted(g) for g in groups.values()]


# ---------------------------------------------------------------- plates of one bolt
class _Index:
    """Reverse lookups over the plate mesh, built once per model."""
    def __init__(self, m):
        self.m = m
        self.by_node = defaultdict(list)
        for eid, nodes in m.plate_nodes.items():
            for n in nodes: self.by_node[n].append(eid)
        self._tree = None

    def normal(self, eid):
        """Unit normal of a SHELL element (None for solids / degenerate elements)."""
        ns = self.m.plate_nodes.get(eid, ())
        if len(ns) not in (3, 4, 6, 8) or self.m.element_properties.get(eid) is None: return None
        if self.m.properties.get(self.m.element_properties[eid], {}).get("card") == "PSOLID": return None
        p = [self.m.node_xyz.get(n) for n in ns[:3]]
        if any(x is None for x in p): return None
        a, b, c = (np.asarray(x, float) for x in p)
        v = np.cross(b - a, c - a); L = np.linalg.norm(v)
        return v / L if L > 1e-12 else None

    def centroid(self, eid):
        pts = [self.m.node_xyz[n] for n in self.m.plate_nodes.get(eid, ()) if n in self.m.node_xyz]
        return np.mean(np.asarray(pts, float), axis=0) if pts else None

    def nearest(self, p, radius):
        """Plate element whose centroid is nearest to point p, if within `radius` (model units)."""
        if self._tree is None:
            eids, cs = [], []
            for eid in self.m.plate_nodes:
                c = self.centroid(eid)
                if c is not None: eids.append(eid); cs.append(c)
            self._eids, self._cs = np.asarray(eids), np.asarray(cs, float).reshape(-1, 3)
            try:
                from scipy.spatial import cKDTree
                self._tree = cKDTree(self._cs) if len(cs) else False
            except ImportError:
                self._tree = False
        if not len(self._cs): return None
        if self._tree is False:
            d = np.linalg.norm(self._cs - p, axis=1); i = int(np.argmin(d)); dist = float(d[i])
        else:
            dist, i = self._tree.query(p); dist, i = float(dist), int(i)
        return int(self._eids[i]) if dist <= radius else None


def _median_edge(m, sample=2000):
    ls = []
    for k, (eid, nodes) in enumerate(m.plate_nodes.items()):
        if k >= sample: break
        if len(nodes) >= 2 and nodes[0] in m.node_xyz and nodes[1] in m.node_xyz:
            ls.append(math.dist(m.node_xyz[nodes[0]], m.node_xyz[nodes[1]]))
    return float(np.median(ls)) if ls else 0.0


# [F-S01] PSOLID PLATE THICKNESS - measured along the bolt axis
def _solid_thickness(m, idx, pid, seed_eids, axis, centre, radius):
    """Extent of PID `pid` along the bolt axis, using that PID's solid elements whose centroids lie
    within `radius` of the axis line, grown out from the elements the bolt is attached to."""
    if axis is None: return None
    seen, todo, nodes = set(seed_eids), list(seed_eids), set()
    while todo:
        eid = todo.pop()
        ns = m.plate_nodes.get(eid, ())
        nodes.update(ns)
        for n in ns:
            for nb in idx.by_node.get(n, ()):
                if nb in seen or m.element_properties.get(nb) != pid: continue
                seen.add(nb)
                c = idx.centroid(nb)
                if c is None: continue
                r = c - centre; lat = np.linalg.norm(r - (r @ axis) * axis)
                if lat <= radius: todo.append(nb)
    proj = [float((np.asarray(m.node_xyz[n], float) - centre) @ axis) for n in nodes if n in m.node_xyz]
    return (max(proj) - min(proj)) if len(proj) >= 2 else None


# [F-S02] CLAMPED-PART LAYER - PSHELL T, PCOMP plies, MAT1 = metal test
def _layer(m, pid, method, len_mm):
    prop = m.properties.get(pid, {})
    card = prop.get("card", "?")
    mids = prop.get("mids") or []
    mid = mids[0] if mids else None
    mat = m.materials.get(mid, {}) if mid else {}
    mcard = mat.get("card", "")
    metal = card in METAL_PROPS and mcard == "MAT1" and len(set(mids)) <= 1
    t, note = None, ""
    if card == "PSHELL":
        t = prop.get("t") * len_mm if prop.get("t") else None
        if not t: note = "PSHELL has no thickness T"
    elif card in COMPOSITE_PROPS:
        plies = prop.get("plies") or []
        t = sum(p[1] or 0.0 for p in plies) * len_mm or None
        note = "composite laminate - not handled in the metal stack"
    if card in METAL_PROPS and mcard and mcard != "MAT1":
        note = "%s material is not isotropic metal" % mcard
    elif card in METAL_PROPS and len(set(mids)) > 1:
        note = "PSHELL with different MID1/MID2/MID3 - not a plain metal plate"
    elif card in METAL_PROPS and not mcard:
        note = "material MID %s not found" % mid
    return StackLayer(pid=pid, card=card, t_mm=t, mid=mid, mat_card=mcard,
                      mat_name=mat.get("name", "MID %s" % mid if mid else "-"), E_MPa=mat.get("E_MPa"),
                      metal=metal, method=method, pset=m.pid_names.get(pid, ""), note=note)


def stack_of_bolt(m, idx, bolt_eids, radius_mm=None):
    """-> BoltStack for one bolt (its elements as returned by bolts())."""
    len_mm = m.len_mm or 1.0
    es = [m.elems[e] for e in bolt_eids]
    dias = [e.get("dia") for e in es if e.get("dia")]
    dia_model = max(dias) if dias else None
    nodes = []
    for e in es:
        for n in (e.get("nodes") or ())[:2]:
            if n and n not in nodes: nodes.append(n)
    axis = next((a for a in (_axis(m, e) for e in es) if a is not None), None)
    pts = [_xyz(m, n) for n in nodes if _xyz(m, n) is not None]
    centre = np.mean(pts, axis=0) if pts else None
    warnings = []

    # PID -> (method, attached element ids, positions along the axis)
    found = OrderedDict()
    def add(pid, method, eid, p):
        f = found.setdefault(pid, {"method": method, "eids": set(), "pos": []})
        if _RANK[method] < _RANK[f["method"]]: f["method"] = method          # keep the most direct match
        f["eids"].add(eid)
        if p is not None and axis is not None and centre is not None: f["pos"].append(float((p - centre) @ axis))

    rad = None
    for n in nodes:
        hit = False
        for via, ns in (("node", [n]), ("RBE", sorted(m.rbe_links.get(n, ())))):
            for nn in ns:
                for eid in idx.by_node.get(nn, ()):
                    pid = m.element_properties.get(eid)
                    if pid is None: continue
                    add(pid, via, eid, idx.centroid(eid) if via == "RBE" else _xyz(m, n)); hit = True
        if not hit and _xyz(m, n) is not None:
            if rad is None:
                rad = (radius_mm / len_mm) if radius_mm else max(1.5 * (dia_model or 0.0), 0.75 * _median_edge(m))
            if rad > 0:
                eid = idx.nearest(_xyz(m, n), rad)
                if eid is not None:
                    add(m.element_properties.get(eid), "distance", eid, _xyz(m, n))

    # A through-bolt crosses its plates; an element lying IN the plate plane is a beam / stiffener
    # (seen for real: R_AC_SIII_1's 144 round 'R_Beam' CBARs chained along the fuselage skin).
    if axis is not None:
        coss = [abs(float(axis @ n)) for n in (idx.normal(eid) for f in found.values() for eid in f["eids"]) if n is not None]
        if coss and float(np.median(coss)) < IN_PLANE_COS:
            return BoltStack(eids=[bolt_eids[0]], dia_mm=dia_model * len_mm if dia_model else None, layers=[],
                             warnings=["lies in the plane of the shells it touches - a beam or stiffener, not a bolt"],
                             in_plane=True)

    layers = []
    for pid, f in found.items():
        if pid is None: continue
        L = _layer(m, pid, f["method"], len_mm)
        L.pos = float(np.mean(f["pos"])) if f["pos"] else 0.0
        if L.card == "PSOLID" and L.metal:
            r = SOLID_PATCH * (dia_model or 0.0) or 2 * _median_edge(m)
            t = _solid_thickness(m, idx, pid, f["eids"], axis, centre, r)
            L.t_mm = t * len_mm if t else None
            if not L.t_mm: L.note = "solid thickness could not be measured (no bolt axis)"
            else: L.note = "thickness measured from the solid mesh along the bolt axis"
        layers.append(L)
    layers.sort(key=lambda l: l.pos)

    if axis is None and len(layers) > 1:
        warnings.append("Bolt elements have zero length, so the layer ORDER is the order found, not the order along the bolt.")
    # adjacent shell mid-surfaces should be (t1 + t2)/2 apart if the plates touch
    for a, b in zip(layers, layers[1:]):
        if a.card == b.card == "PSHELL" and a.t_mm and b.t_mm and axis is not None:
            gap = abs(b.pos - a.pos) * len_mm; want = (a.t_mm + b.t_mm) / 2
            if gap > 1e-6 and not (0.5 * want <= gap <= 1.5 * want):
                warnings.append("PID %d -> PID %d: mid-surfaces are %.3g mm apart, the plates' half-thicknesses add to %.3g mm "
                                "(shell offset ZOFFS, a gap, or a filler not modelled?)" % (a.pid, b.pid, gap, want))
    return BoltStack(eids=[bolt_eids[0]], dia_mm=dia_model * len_mm if dia_model else None, layers=layers, warnings=warnings)


def find_stacks(m, eids=None, pids=None, group=None, radius_mm=None, db_names=()):
    """All bolts in the (filtered) model, grouped into identical stacks.
    -> (list of BoltStack sorted by bolt count, summary text)."""
    elems = fasteners(m, eids, pids, group)
    idx = _Index(m)
    groups = OrderedDict()
    bl = bolts(m, elems); in_plane = 0
    for b in bl:
        st = stack_of_bolt(m, idx, b, radius_mm)
        if st.in_plane:
            in_plane += len(b); continue
        sig = tuple((l.card, l.pid) for l in st.layers)
        key = (min(sig, sig[::-1]), round(st.dia_mm or 0.0, 3))
        if key in groups:
            g = groups[key]; g.eids.extend(st.eids)
            for w in st.warnings:
                if w not in g.warnings: g.warnings.append(w)
        else:
            groups[key] = st
    out = sorted(groups.values(), key=lambda s: (not s.usable, -s.n_bolts))
    for s in out:
        for L in s.layers: L.bat_material = match_material(L.mat_name, db_names) if L.metal else ""
    skipped = sum(1 for e in m.elems.values() if e.get("pid") in getattr(m, "non_round", {}))
    summary = "%d fastener element(s) -> %d bolt(s) -> %d distinct stack(s), %d usable as metal clamped parts" % (
        len(elems), len(bl), len(out), sum(1 for s in out if s.usable))
    if in_plane: summary += "  |  %d element(s) lying in the plate plane ignored (beams / stiffeners, not bolts)" % in_plane
    if skipped: summary += "  |  %d beam element(s) with a non-round section ignored" % skipped
    return out, summary
