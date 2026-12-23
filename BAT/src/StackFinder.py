"""Distance-based discovery of the plates a rivet passes through.

The connectivity method (tracing a fastener through shared GRIDs and RBE spiders) assumes that
fasteners which share a node are the SAME fastener modelled as several short elements.  In a real
aircraft model the opposite is usually true: a row of rivets is modelled as CBARs chained end to
end, so node sharing means "the next rivet along", and the whole row collapses into one object
with a grip of several metres.

This module makes no connectivity assumption.  It takes each rivet's position, collects every
shell / solid element whose centroid lies within a search radius, groups those elements by PID,
and reads the laminate from the PCOMP / PCOMPG / PSHELL card of each PID.  Rivets that see the
same set of PIDs form one section.

Units: everything here is in model units; the caller scales to mm with BdfData.len_mm.
"""
import math
import re
from collections import Counter, OrderedDict

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:                                        # pragma: no cover - scipy is a hard dep of the tool
    cKDTree = None

SHELL_CARDS = ("CQUAD4", "CQUAD8", "CTRIA3", "CTRIA6")
SOLID_CARDS = ("CTETRA", "CHEXA", "CPENTA", "CPYRAM")
LAMINATE_PROPS = ("PCOMP", "PCOMPG", "PCOMPLS")
PLATE_PROPS = LAMINATE_PROPS + ("PSHELL", "PSOLID")
DEFAULT_CORE_MIN_T = 2.0        # a ply at least this thick is reported as a core, not a laminate ply


# ----------------------------------------------------------------- geometry
def element_centroids(m, kinds=None):
    """-> (eids, centroids Nx3, pids) for every shell / solid element with known nodes.
    `kinds`: restrict to these element cards (default: shells + solids)."""
    want = set(kinds or (SHELL_CARDS + SOLID_CARDS))
    eids, cent, pids = [], [], []
    xyz = m.node_xyz
    for eid, nodes in m.plate_nodes.items():
        card = (m.elems.get(eid) or {}).get("etype") or m.element_cards.get(eid) if hasattr(m, "element_cards") else None
        pts = [xyz[n] for n in nodes if n in xyz]
        if len(pts) < 3: continue
        if want and card and card not in want: continue
        eids.append(eid); cent.append(np.mean(np.asarray(pts, float), axis=0))
        pids.append(m.element_properties.get(eid))
    return (np.asarray(eids, dtype=np.int64), np.asarray(cent, float).reshape(-1, 3),
            np.asarray([-1 if p is None else p for p in pids], dtype=np.int64))


def rivet_points(m, eids=None, grids=None):
    """Rivet positions in basic coordinates.
    eids  : fastener element IDs -> midpoint of their end GRIDs, plus the element axis.
    grids : GRID IDs             -> the node itself, no axis.
    -> OrderedDict {rivet_id: dict(xyz, axis|None, eid|None, nodes)}"""
    out, xyz = OrderedDict(), m.node_xyz
    for eid in (eids or ()):
        e = m.elems.get(eid)
        if not e: continue
        ns = [n for n in e.get("nodes", ()) if n and n in xyz]
        if not ns: continue
        pts = np.asarray([xyz[n] for n in ns], float)
        axis = None
        if len(pts) >= 2:
            v = pts[-1] - pts[0]; L = np.linalg.norm(v)
            axis = v / L if L > 1e-12 else None
        out[eid] = dict(xyz=pts.mean(axis=0), axis=axis, eid=eid, nodes=tuple(ns))
    for g in (grids or ()):
        if g in xyz: out["G%d" % g] = dict(xyz=np.asarray(xyz[g], float), axis=None, eid=None, nodes=(g,))
    return out


def parse_id_list(text, available=None):
    """'1001-1050, 2001 2003' -> sorted ids. 'ALL' / blank -> `available` (or [])."""
    t = str(text or "").strip()
    if not t or t.upper() == "ALL": return sorted(available or [])
    out = set()
    for part in re.split(r"[,\s;]+", t):
        if not part: continue
        mm = re.match(r"^(\d+)\s*(?:-|:|\.\.)\s*(\d+)$", part)
        if mm:
            a, b = int(mm.group(1)), int(mm.group(2))
            out.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit(): out.add(int(part))
        else: raise ValueError("'%s' is not an ID or a range like 1001-1050." % part)
    return sorted(out & set(available)) if available is not None else sorted(out)


def parse_sets(path_or_lines):
    """SET definitions in a BDF / case control: 'SET 12 = 1001, 1002 THRU 1010' -> {12: [ids]}."""
    lines = path_or_lines
    if isinstance(path_or_lines, str):
        with open(path_or_lines, "r", errors="replace") as fh: lines = fh.readlines()
    sets, cur, buf = {}, None, ""
    for ln in lines:
        s = ln.rstrip("\n")
        if cur is not None:
            buf += " " + s.strip()
            if not s.rstrip().endswith(","): sets[cur] = _expand_set(buf); cur = None; buf = ""
            continue
        mm = re.match(r"^\s*SET\s+(\d+)\s*=\s*(.*)$", s, re.I)
        if mm:
            cur, buf = int(mm.group(1)), mm.group(2)
            if not buf.rstrip().endswith(","): sets[cur] = _expand_set(buf); cur = None; buf = ""
        if s.strip().upper().startswith("BEGIN BULK") and cur is None and sets: break
    return sets


def _expand_set(body):
    out, toks = [], [t for t in re.split(r"[,\s]+", body.strip()) if t]
    i = 0
    while i < len(toks):
        if i + 2 < len(toks) and toks[i + 1].upper() == "THRU":
            try: out += list(range(int(toks[i]), int(toks[i + 2]) + 1)); i += 3; continue
            except ValueError: pass
        if toks[i].isdigit(): out.append(int(toks[i]))
        i += 1
    return sorted(set(out))


# ----------------------------------------------------------------- laminate
def ply_table(m, pid, core_min_t=DEFAULT_CORE_MIN_T, core_mids=()):
    """PCOMP / PCOMPG / PCOMPLS / PSHELL / PSOLID -> dict describing the stack of that property."""
    pr = (m.properties or {}).get(pid) or {}
    card = pr.get("card", "?")
    plies = list(pr.get("plies") or [])
    out = dict(pid=pid, card=card, name=(m.pid_names or {}).get(pid, ""), plies=[], n_plies=0,
               t=None, t_laminate=0.0, t_core=0.0, core_plies=[], mids=[], layup="")
    if card in LAMINATE_PROPS and plies:
        ang = []
        for k, p in enumerate(plies):
            mid, t, th = (list(p) + [None, None, None])[:3]
            t = float(t or 0.0); th = float(th or 0.0)
            is_core = (t >= core_min_t) or (mid in set(core_mids))
            rec = dict(i=k + 1, mid=mid, t=t, theta=th, core=is_core)
            out["plies"].append(rec)
            if is_core: out["core_plies"].append(rec); out["t_core"] += t
            else: out["t_laminate"] += t; ang.append(th)
            if mid is not None and mid not in out["mids"]: out["mids"].append(mid)
        out["n_plies"] = len(out["plies"])
        out["t"] = out["t_laminate"] + out["t_core"]
        out["layup"] = "/".join(("%g" % a).rstrip() for a in ang)
    elif card == "PSHELL":
        out["t"] = pr.get("t"); out["mids"] = [x for x in (pr.get("mids") or []) if x][:1]
        out["n_plies"] = 1 if out["t"] else 0
        out["t_laminate"] = float(out["t"] or 0.0)
    else:                                                   # PSOLID and anything else: thickness unknown here
        out["mids"] = [x for x in (pr.get("mids") or []) if x][:1]
    return out


def material_of(m, mid):
    """MAT1 / MAT8 record of a MID, as parse_bdf stored it (may be empty)."""
    return (m.materials or {}).get(mid) or {}


# ----------------------------------------------------------------- the search
def find_rivet_stacks(m, rivets, radius, core_min_t=DEFAULT_CORE_MIN_T, core_mids=(),
                      kinds=None, min_elems=1):
    """For every rivet, the PIDs whose elements have a centroid within `radius` of it.

    -> {rivet_id: dict(pids=[...], counts={pid: n}, order=[pid...], axial={pid: s},
                       boundary=[dropped pids], xyz, axis)}
    `order` sorts the plates along the rivet axis when the rivet has one, which is the stacking
    order end A -> end B; without an axis the PIDs are ordered by how many elements were found.
    `boundary` lists PIDs dropped because another PID sits at the same height along the axis
    (a rivet on the edge of two zones): the THINNEST of the pair is kept, which is conservative.
    """
    eids, cent, pids = element_centroids(m, kinds)
    if not len(eids): return {}
    if cKDTree is None: raise RuntimeError("scipy is required for the distance search (pip install scipy).")
    tree = cKDTree(cent)
    thick = {}
    out = OrderedDict()
    for rid, r in rivets.items():
        idx = tree.query_ball_point(r["xyz"], radius)
        if not idx: out[rid] = dict(pids=[], counts={}, order=[], axial={}, boundary=[], **_xy(r)); continue
        cnt = Counter(int(pids[i]) for i in idx if pids[i] >= 0)
        cnt = {p: n for p, n in cnt.items() if n >= min_elems and (m.properties or {}).get(p, {}).get("card") in PLATE_PROPS}
        if not cnt: out[rid] = dict(pids=[], counts={}, order=[], axial={}, boundary=[], **_xy(r)); continue
        axial = {}
        if r.get("axis") is not None:
            u = r["axis"]
            for p in cnt:
                sel = [i for i in idx if pids[i] == p]
                axial[p] = float(np.mean((cent[sel] - r["xyz"]) @ u))
        for p in cnt:
            if p not in thick:
                pt = ply_table(m, p, core_min_t, core_mids); thick[p] = float(pt["t"] or 0.0)
        order = sorted(cnt, key=lambda p: (axial.get(p, 0.0), -cnt[p])) if axial else sorted(cnt, key=lambda p: -cnt[p])
        keep, dropped = [], []
        for p in order:                                      # two PIDs at the same height = zone boundary
            if keep and axial:
                q = keep[-1]
                if abs(axial[p] - axial[q]) < max(thick[p], thick[q], 1e-9):
                    if thick[p] < thick[q]: dropped.append(keep.pop()); keep.append(p)
                    else: dropped.append(p)
                    continue
            keep.append(p)
        out[rid] = dict(pids=keep, counts=cnt, order=keep, axial=axial, boundary=dropped, **_xy(r))
    return out


def _xy(r):
    return dict(xyz=tuple(float(x) for x in r["xyz"]), axis=None if r.get("axis") is None else tuple(float(x) for x in r["axis"]))


def sections_from(found, m=None, core_min_t=DEFAULT_CORE_MIN_T, core_mids=()):
    """Rivets with the same PID stack form one section. -> list of dicts, biggest first."""
    groups = OrderedDict()
    for rid, f in found.items():
        key = tuple(f["pids"])
        g = groups.setdefault(key, dict(pids=list(key), rivets=[], boundary_rivets=[]))
        g["rivets"].append(rid)
        if f["boundary"]: g["boundary_rivets"].append(rid)
    out = sorted(groups.values(), key=lambda g: (-len(g["rivets"]), g["pids"]))
    for i, g in enumerate(out):
        g["name"] = "Section %s" % chr(ord("A") + i) if i < 26 else "Section %d" % (i + 1)
        g["layers"] = [ply_table(m, p, core_min_t, core_mids) for p in g["pids"]] if m is not None else []
        g["n_plies"] = sum(l["n_plies"] for l in g["layers"])
        g["t"] = sum(float(l["t"] or 0.0) for l in g["layers"])
    return out


def section_rows(found, sections, limit=None):
    """Confirmation table: one row per rivet - rivet | PIDs | elements per PID | plies | t | section."""
    sec_of = {r: s["name"] for s in sections for r in s["rivets"]}
    lay_of = {s["name"]: {l["pid"]: l for l in s["layers"]} for s in sections}
    rows = []
    for rid, f in found.items():
        name = sec_of.get(rid, "-")
        lay = lay_of.get(name, {})
        rows.append(dict(
            rivet=rid, pids=list(f["pids"]),
            counts=[f["counts"].get(p, 0) for p in f["pids"]],
            plies=[lay.get(p, {}).get("n_plies", 0) for p in f["pids"]],
            t=[lay.get(p, {}).get("t") for p in f["pids"]],
            section=name, boundary=list(f["boundary"])))
        if limit and len(rows) >= limit: break
    return rows


def median_element_size(m, sample=2000):
    """Median edge length of the shell / solid mesh, in model units. The search radius has to be
    of this order: a rivet sits far from a centroid when the mesh is coarse."""
    xyz, out = m.node_xyz, []
    for eid, ns in m.plate_nodes.items():
        pts = [xyz[n] for n in ns if n in xyz]
        if len(pts) >= 2: out.append(float(np.linalg.norm(np.asarray(pts[0], float) - np.asarray(pts[1], float))))
        if len(out) >= sample: break
    return float(np.median(out)) if out else 0.0


def default_radius(m, d_rivet_model=0.0):
    """A radius that works for a fine mesh (2 x D) and still reaches on a coarse one."""
    return max(2.0 * (d_rivet_model or 0.0), 0.75 * median_element_size(m))


def pitch_estimate(rivets):
    """Median nearest-neighbour distance between rivets, in model units (0 if fewer than 2)."""
    if len(rivets) < 2 or cKDTree is None: return 0.0
    pts = np.asarray([r["xyz"] for r in rivets.values()], float)
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


def stack_entries(m, pids, axial=None):
    """PIDs -> the layer entries RivetTab._fill_layers expects (same shape as the old
    connectivity method produced), ordered along the rivet axis when that is known."""
    lm = getattr(m, "len_mm", 1.0) or 1.0
    out = []
    for p in pids:
        pr = (m.properties or {}).get(p, {}) or {}
        card = pr.get("card", "?")
        plies = pr.get("plies")
        if card == "PSHELL": t = pr.get("t")
        elif plies and card != "PCOMPLS": t = sum(float(x[1] or 0) for x in plies)
        else: t = None
        out.append(dict(pid=p, card=card, mids=pr.get("mids", []), t_mm=(t * lm) if t else None,
                        pos=(axial or {}).get(p, 0.0), plies=plies, name=(m.pid_names or {}).get(p, "")))
    return out


def free_edges_of_pid(m, pid, cache):
    """Edges used by exactly one element of this property = the boundary of that plate.
    -> (A Nx3, B Nx3) endpoint arrays in model units."""
    if pid in cache: return cache[pid]
    cnt, xyz = Counter(), m.node_xyz
    for eid, ns in m.plate_nodes.items():
        if m.element_properties.get(eid) != pid or len(ns) < 3: continue
        ns = [n for n in ns if n]
        for a, b in zip(ns, list(ns[1:]) + [ns[0]]):
            cnt[(min(a, b), max(a, b))] += 1
    seg = [(xyz[a], xyz[b]) for (a, b), c in cnt.items() if c == 1 and a in xyz and b in xyz]
    out = ((np.asarray([s[0] for s in seg], float).reshape(-1, 3),
            np.asarray([s[1] for s in seg], float).reshape(-1, 3)) if seg else (np.empty((0, 3)), np.empty((0, 3))))
    cache[pid] = out
    return out


def edge_distance(m, xyz, pid, cache, exclude=0.0):
    """Distance from a rivet to the nearest FREE edge of that plate's mesh, in model units.
    `exclude` drops edges closer than that (the ring of a modelled hole). None if there is none."""
    A, B = free_edges_of_pid(m, pid, cache)
    if not len(A): return None
    P = np.asarray(xyz, float)
    AB = B - A; AP = P - A
    L2 = np.einsum("ij,ij->i", AB, AB)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.clip(np.where(L2 > 1e-24, np.einsum("ij,ij->i", AP, AB) / np.where(L2 > 0, L2, 1.0), 0.0), 0.0, 1.0)
    d = np.linalg.norm(AP - AB * s[:, None], axis=1)
    d = d[d > exclude]
    return float(d.min()) if d.size else None


def section_edges(m, found, section, exclude=0.0):
    """Median free-edge distance of a section's rivets, per PID (model units). -> {pid: e}"""
    cache, acc = {}, {p: [] for p in section["pids"]}
    for rid in section["rivets"]:
        f = found.get(rid)
        if not f: continue
        for p in section["pids"]:
            e = edge_distance(m, f["xyz"], p, cache, exclude)
            if e is not None: acc[p].append(e)
    return {p: float(np.median(v)) for p, v in acc.items() if v}


def describe(m, found, sections, radius, len_mm=1.0):
    """Plain-text summary of a search, for the GUI banner and the test output."""
    n = len(found); none = sum(1 for f in found.values() if not f["pids"])
    bnd = sum(1 for f in found.values() if f["boundary"])
    out = ["%d rivet(s) searched at R = %g (%g mm); %d found no plate; %d on a zone boundary."
           % (n, radius, radius * len_mm, none, bnd)]
    for s in sections:
        cores = sum(len(l["core_plies"]) for l in s["layers"])
        out.append("  %s: PID %s - %d rivet(s), %d ply/plies, t = %.3f mm%s" % (
            s["name"], "/".join(str(p) for p in s["pids"]), len(s["rivets"]), s["n_plies"], s["t"] * len_mm,
            ", %d core ply/plies" % cores if cores else ""))
    return "\n".join(out)
