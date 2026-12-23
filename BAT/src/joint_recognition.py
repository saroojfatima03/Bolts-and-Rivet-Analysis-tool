"""joint_recognition.py - joint recognition from a Nastran / Patran BDF (no GUI code, no extra libraries).

Put this file next to RIVET_BOLT_COMB.py.  Command line:  python joint_recognition.py model.bdf [mm|m|in|ft]

WHAT IT DOES (every value carries a source: auto / inferred / manual / missing)
  1 BDF parser        GRID, CBAR, CBEAM, CBUSH, CFAST, CQUAD4/R, CTRIA3/R, PSHELL, PCOMP, MAT1, MAT8, RBE2, RBE3, section cards
  2 Joint recognition fastener end -> rigid (RBE2/RBE3) group -> shell elements -> plate (connected shell mesh)
  3 Classification    fasteners in series (shared / coincident stations) = one joint; layers = n, shear planes = n - 1
  4 Materials         PSHELL + MAT1 -> metal;  PCOMP / MAT8 -> composite (layup, ply thickness, ply count)
  5 Plate geometry    thickness, plate size, nearest free edge (edge distance e) and pitch s   [INFERRED - verify]
  6 Plate checks      bearing, shear-out, net-section (+ bypass load you enter)
  7 Report            plate result per joint x load case x layer

WHAT THE BDF CANNOT GIVE (stays 'missing' / manual): bearing / shear / tension allowables, drilled hole diameter, countersink,
plate width and bypass load.  Composite checks use the laminate allowables YOU enter (no ply-by-ply failure criterion)."""
import math, re, sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

AUTO, INFERRED, MANUAL, MISSING = "auto", "inferred", "manual", "missing"
FASTENERS = ("CBAR", "CBEAM", "CBUSH", "CFAST")
SHELLS = {"CQUAD4": 4, "CQUADR": 4, "CTRIA3": 3, "CTRIAR": 3}
LENGTH_UNITS = {"mm": 1.0, "m": 1000.0, "in": 25.4, "ft": 304.8}
BRG_ULT_RATIO, BRG_YLD_RATIO, SHEAR_RATIO = 1.4, 1.3, 0.6        # screening ratios for METAL layers (Fbru/Ftu, Fbry/Fty, Fsu/Ftu)

_SHORT = re.compile(r"^([+-]?\d*\.?\d*)([+-]\d+)$")
_PSET = re.compile(r'\$\s*Pset:\s*"([^"]+)"\s*will be (?:imaged to|imported as)\s*:?\s*"?[^"\d]*?(\d+)', re.I)
_INTRE = re.compile(r"^[+-]?\d+$")


# ================================ 1  BDF PARSER ================================
def _real(s):
    s = (s or "").strip().replace("D", "E").replace("d", "e")
    try: return float(s)
    except ValueError:
        m = _SHORT.match(s)
        return float(m.group(1) + "E" + m.group(2)) if m and m.group(1) not in ("", "+", "-") else None


def _int(s):
    s = (s or "").strip()
    return int(s) if _INTRE.match(s) else None


def _split_card(line):
    """One bulk-data line (free / fixed 8 / large 16) -> (name or marker, fields)."""
    if "," in line:
        f = [x.strip() for x in line.split(",")]; return f[0].rstrip("*").upper(), f[1:]
    raw = line[:8].strip(); w, n = (16, 4) if raw.endswith("*") or raw.startswith("*") else (8, 8)
    return raw.rstrip("*").upper(), [line[8 + i * w: 8 + (i + 1) * w].strip() for i in range(n)]


def read_cards(lines):
    """-> list of (name, first-line fields, [continuation-line fields]) ; also collects Patran Pset names."""
    cards, names, i, n = [], {}, 0, len(lines)
    while i < n:
        line = lines[i]; i += 1
        if line.startswith("$"):
            m = _PSET.search(line)
            if m: names[int(m.group(2))] = m.group(1)
            continue
        if not line.strip() or not line[0].isalpha(): continue
        name, fl = _split_card(line.split("$")[0]); cont = []
        while i < n and lines[i].strip() and not lines[i][0].isalpha() and not lines[i].startswith("$"):
            cont.append(_split_card(lines[i].split("$")[0])[1]); i += 1
        cards.append((name, fl, cont))
    return cards, names


@dataclass
class BdfModel:
    path: str
    nodes: Dict[int, tuple] = field(default_factory=dict)
    shells: Dict[int, tuple] = field(default_factory=dict)        # eid -> (pid, nodes)
    pshell: Dict[int, dict] = field(default_factory=dict)         # pid -> dict(mid, t)
    pcomp: Dict[int, dict] = field(default_factory=dict)          # pid -> dict(plies=[(mid, t, theta)], sym)
    mats: Dict[int, dict] = field(default_factory=dict)           # mid -> dict(card, E, nu)
    rigid: List[tuple] = field(default_factory=list)              # (card, eid, [nodes])
    fasteners: Dict[int, dict] = field(default_factory=dict)
    sect_dia: Dict[int, float] = field(default_factory=dict)      # fastener property id -> diameter (model units)
    names: Dict[int, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def parse_bdf_model(path) -> BdfModel:
    with open(path, errors="replace") as fh: lines = [l.rstrip("\r\n") for l in fh]
    cards, names = read_cards(lines); m = BdfModel(path, names=names)
    for name, fl, cont in cards:
        f = lambda k: fl[k] if k < len(fl) else ""
        if name == "GRID":
            nid = _int(f(0))
            if nid is None: continue
            if f(1) not in ("", "0"): m.warnings.append("GRID %d uses coordinate system %s: coordinates are NOT transformed" % (nid, f(1)))
            m.nodes[nid] = tuple(_real(f(k)) or 0.0 for k in (2, 3, 4))
        elif name in SHELLS:
            k = SHELLS[name]; eid, pid = _int(f(0)), _int(f(1)); nds = tuple(_int(f(2 + j)) for j in range(k))
            if eid is not None and None not in nds: m.shells[eid] = (pid, nds)
        elif name == "PSHELL":
            pid = _int(f(0))
            if pid is not None: m.pshell[pid] = dict(mid=_int(f(1)), t=_real(f(2)))
        elif name in ("PCOMP", "PCOMPG"):
            pid = _int(f(0)); plies, last = [], [None, None]
            if pid is None: continue
            if name == "PCOMPG":
                m.pcomp[pid] = dict(plies=[], sym=False, partial=True); m.warnings.append("PCOMPG %d: plies not read (use PCOMP)" % pid); continue
            for row in cont:
                row = (row + [""] * 8)[:8]
                for q in (0, 4):
                    mid, t, th = _int(row[q]), _real(row[q + 1]), _real(row[q + 2])
                    if not any(row[q:q + 4]): continue
                    mid = mid if mid is not None else last[0]; t = t if t is not None else last[1]; last = [mid, t]
                    plies.append((mid, t, th if th is not None else 0.0))
            m.pcomp[pid] = dict(plies=plies, sym=f(7).upper().startswith("SYM"))
        elif name == "MAT1":
            mid = _int(f(0))
            if mid is not None: m.mats[mid] = dict(card="MAT1", E=_real(f(1)), nu=_real(f(3)))
        elif name == "MAT8":
            mid = _int(f(0))
            if mid is not None: m.mats[mid] = dict(card="MAT8", E=_real(f(1)), nu=_real(f(3)))
        elif name == "RBE2":
            nds = [x for x in (_int(t) for t in fl[3:] + [t for r in cont for t in r]) if x is not None]
            if _int(f(1)) is not None: m.rigid.append(("RBE2", _int(f(0)), [_int(f(1))] + nds))
        elif name == "RBE3":
            toks, nds = fl[4:] + [t for r in cont for t in r], []
            if _int(f(2)) is not None: nds.append(_int(f(2)))
            skip = False
            for t in toks:
                if not t: continue
                if skip: skip = False; continue
                if "." in t or re.search(r"\d[EeDd][+-]?\d", t): skip = True; continue          # weight -> next token is the component
                if t.upper() in ("UM", "ALPHA"): break
                g = _int(t)
                if g is not None: nds.append(g)
            m.rigid.append(("RBE3", _int(f(0)), nds))
        elif name in FASTENERS:
            eid = _int(f(0))
            if eid is None: continue
            d = dict(etype=name, pid=_int(f(1)))
            if name == "CFAST":
                c0 = (cont[0] + [""] * 3) if cont else [""] * 3
                xyz = tuple(_real(c0[k]) for k in range(3))
                d.update(ptype=f(2).upper() or "PROP", ida=_int(f(3)), idb=_int(f(4)), gs=_int(f(5)), ga=_int(f(6)), gb=_int(f(7)),
                         xs=xyz if None not in xyz else None)
            else: d.update(ga=_int(f(2)), gb=_int(f(3)))
            m.fasteners[eid] = d
        elif name in ("PBARL", "PBAR", "PBEAM", "PROD", "PFAST"):
            pid = _int(f(0)); dia = None
            if pid is None: continue
            if name == "PBARL" and f(3).upper() == "ROD":
                r = next((_real(t) for row in cont for t in row if _real(t)), None); dia = 2 * r if r else None
            elif name == "PFAST": dia = _real(f(1))
            elif name in ("PBAR", "PBEAM", "PROD"):
                a = _real(f(2)); dia = 2 * math.sqrt(a / math.pi) if a and a > 0 else None
            if dia and dia > 0: m.sect_dia[pid] = dia
    if any(l.upper().startswith("INCLUDE") for l in lines): m.warnings.append("INCLUDE statement found: included files are NOT read")
    return m


def guess_units(model):
    """-> (length factor to mm, stress factor to MPa, note) guessed from the largest Young's modulus (override in the GUI)."""
    E = max((x["E"] for x in model.mats.values() if x.get("E")), default=None)
    if E is None: return 1.0, 1.0, "units unknown (no MAT cards): mm / MPa assumed"
    if E >= 1e9: return 1000.0, 1e-6, "E = %.3g: m / N / Pa assumed" % E
    if E >= 3e6: return 25.4, 0.006894757, "E = %.3g: in / lbf / psi assumed" % E
    return 1.0, 1.0, "E = %.3g: mm / N / MPa assumed" % E


# ================================ DATA ================================
@dataclass
class LayerInfo:
    idx: int
    plate: Optional[int] = None; pid: Optional[int] = None; ptype: str = ""; name: str = ""; kind: str = ""; material: str = ""
    E_mpa: Optional[float] = None; t: Optional[float] = None; layup: str = ""; ply_t: Optional[float] = None; n_plies: int = 0
    edge: Optional[float] = None; width: Optional[float] = None; bbox: Optional[tuple] = None; xyz: Optional[tuple] = None
    ftu: float = 0.0; fty: float = 0.0; fbru: float = 0.0; fbry: float = 0.0; fsu: float = 0.0
    src: Dict[str, str] = field(default_factory=dict); flags: List[str] = field(default_factory=list)

    def allowables(self):
        """-> (Fbru, Fbry, Fsu, Ftu, notes).  METAL: blank values are derived from Ftu / Fty (screening); COMPOSITE: only what you entered."""
        bu, by, su, notes = self.fbru, self.fbry, self.fsu, []
        if self.kind == "metal":
            if bu <= 0 and self.ftu > 0: bu = BRG_ULT_RATIO * self.ftu; notes.append("Fbru = %.1f x Ftu" % BRG_ULT_RATIO)
            if by <= 0 and self.fty > 0: by = BRG_YLD_RATIO * self.fty; notes.append("Fbry = %.1f x Fty" % BRG_YLD_RATIO)
            if su <= 0 and self.ftu > 0: su = SHEAR_RATIO * self.ftu; notes.append("Fsu = %.1f x Ftu" % SHEAR_RATIO)
        return bu, by, su, self.ftu, notes


@dataclass
class Joint:
    jid: str
    eids: List[int]; etypes: List[str]; layers: List[LayerInfo]
    dia: Optional[float] = None; planes: int = 0; cls: str = ""; xyz: Optional[tuple] = None; pitch: Optional[float] = None
    src: Dict[str, str] = field(default_factory=dict); flags: List[str] = field(default_factory=list)

    @property
    def stack(self): return " | ".join("%s %s t=%s" % (l.kind or "?", l.name or l.pid, "%.3g" % l.t if l.t else "?") for l in self.layers)


def classify(n_layers):
    p = n_layers - 1
    return p, ("Unclassified" if p < 1 else "Single shear" if p == 1 else "Double shear" if p == 2 else "Multiple shear (%d planes)" % p)


def layup_text(plies, sym):
    ang = ["%g" % a for _, _, a in plies]
    return "[" + "/".join(ang) + "]" + ("s" if sym else "")


def layup_summary(text):
    """Ply count, % of 0 / +-45 / 90 / other plies and the 10 % rule (same rule as the Rivets tab)."""
    m = re.match(r"^\[(.*)\](\d*)(s|S)?$", text.strip().replace(" ", ""))
    if not m: return dict(n=0)
    seq = [float(x) for x in m.group(1).split("/") if x] * (int(m.group(2)) if m.group(2) else 1)
    seq = seq + seq[::-1] if m.group(3) else seq; n = len(seq)
    if not n: return dict(n=0)
    def cls(a):
        a = abs(((a + 90.0) % 180.0) - 90.0)
        return "p0" if a < 1e-6 else "p45" if abs(a - 45) < 1e-6 else "p90" if abs(a - 90) < 1e-6 else "other"
    c = Counter(cls(a) for a in seq); out = {k: 100.0 * c.get(k, 0) / n for k in ("p0", "p45", "p90", "other")}; out["n"] = n
    out["ten_percent_rule"] = float(all(out[k] >= 10.0 for k in ("p0", "p45", "p90"))); return out


class _UF:
    def __init__(self): self.p = {}
    def find(self, a):
        p = self.p; p.setdefault(a, a); r = a
        while p[r] != r: r = p[r]
        while p[a] != r: p[a], a = r, p[a]
        return r
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[max(ra, rb)] = min(ra, rb)


def _dist(a, b): return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _pt_seg(p, a, b):
    ab = [y - x for x, y in zip(a, b)]; ap = [y - x for x, y in zip(a, p)]; L2 = sum(x * x for x in ab)
    s = 0.0 if L2 == 0 else max(0.0, min(1.0, sum(x * y for x, y in zip(ap, ab)) / L2))
    return _dist(p, [x + s * y for x, y in zip(a, ab)])


# ====================== 2-5  RECOGNITION, CLASSIFICATION, MATERIAL, GEOMETRY ======================
class JointList(list):
    """list of Joint + the notes of the run (units guess, BDF warnings)."""
    units_note = ""; warnings = []


def recognize(model: BdfModel, len_mm=None) -> JointList:
    lf, sf, unit_note = guess_units(model)
    if len_mm: lf = len_mm
    # --- plates = connected shell meshes ; rigid groups = RBE2 / RBE3 connected node sets
    uf, ruf, node_shells = _UF(), _UF(), defaultdict(list)
    for eid, (pid, nds) in model.shells.items():
        for n in nds: node_shells[n].append(eid)
        for n in nds[1:]: uf.union(nds[0], n)
    for _, _, nds in model.rigid:
        for n in nds[1:]: ruf.union(nds[0], n)
    rmem = defaultdict(set)
    for _, _, nds in model.rigid:
        for n in nds: rmem[ruf.find(n)].add(n)
    plate_of = {eid: uf.find(nds[0]) for eid, (pid, nds) in model.shells.items()}
    plate_shells, by_pid = defaultdict(list), defaultdict(list)
    for eid, r in plate_of.items(): plate_shells[r].append(eid)
    for eid, (pid, _) in model.shells.items(): by_pid[pid].append(eid)
    number = {r: i + 1 for i, r in enumerate(sorted(plate_shells, key=lambda r: min(plate_shells[r])))}      # plate numbers 1, 2, ...
    cen = lambda e: tuple(sum(model.nodes[n][k] for n in model.shells[e][1]) / len(model.shells[e][1]) for k in range(3))
    # --- the two ends of every fastener element
    ends = []
    for eid, f in sorted(model.fasteners.items()):
        for which in (0, 1):
            g = f["ga"] if which == 0 else f["gb"]; info = dict(el=eid, which=which, nodes=set(), plate=None, pid=None, xyz=None, multi=False, note="")
            if f["etype"] == "CFAST":
                pt = model.nodes.get(g) or (model.nodes.get(f.get("gs")) if f.get("gs") else None) or f.get("xs")
                info["xyz"] = pt; sid = f["ida"] if which == 0 else f["idb"]
                cand = ([sid] if sid in model.shells else []) if f["ptype"] == "ELEM" else by_pid.get(sid, [])
                if cand and pt: e = min(cand, key=lambda x: _dist(cen(x), pt)); info.update(plate=plate_of[e], pid=model.shells[e][0])
                else: info["note"] = "CFAST patch %s not found" % sid
            else:
                info["xyz"] = model.nodes.get(g); rc = rmem.get(ruf.find(g), {g}) if g in ruf.p else {g}; info["nodes"] = set(rc)
                touched = {e for n in rc for e in node_shells.get(n, ())}
                if touched:
                    cnt = Counter(plate_of[e] for e in touched); info["plate"] = cnt.most_common(1)[0][0]; info["multi"] = len(cnt) > 1
                    info["pid"] = Counter(model.shells[e][0] for e in touched if plate_of[e] == info["plate"]).most_common(1)[0][0]
                else: info["note"] = "grid %s touches no shell" % g
            ends.append(info)
    # --- stations: ends that share nodes, or coincide on the same plate
    if model.nodes:
        lo = tuple(min(v[k] for v in model.nodes.values()) for k in range(3)); hi = tuple(max(v[k] for v in model.nodes.values()) for k in range(3)); diag = _dist(lo, hi)
    else: diag = 1.0
    q = max(diag * 1e-7, 1e-9); suf, seen_n, seen_c = _UF(), {}, {}
    for i, e in enumerate(ends):
        suf.find(i)
        for n in e["nodes"]:
            if n in seen_n: suf.union(i, seen_n[n])
            else: seen_n[n] = i
        if e["xyz"]:
            key = (e["plate"],) + tuple(round(c / q) for c in e["xyz"])
            if key in seen_c: suf.union(i, seen_c[key])
            else: seen_c[key] = i
    st_of = {i: suf.find(i) for i in range(len(ends))}
    st_ends, el_ends = defaultdict(list), defaultdict(dict)
    for i, e in enumerate(ends): st_ends[st_of[i]].append(i); el_ends[e["el"]][e["which"]] = i
    # --- joints = fasteners in series (elements linked through shared stations)
    euf = _UF()
    for eid in model.fasteners: euf.find(eid)
    for s, idx in st_ends.items():
        els = [ends[i]["el"] for i in idx]
        for e in els[1:]: euf.union(els[0], e)
    comps = defaultdict(list)
    for eid in model.fasteners: comps[euf.find(eid)].append(eid)
    free_cache, joints = {}, JointList()

    def free_edges(plate):
        if plate not in free_cache:
            cnt = Counter()
            for e in plate_shells[plate]:
                nds = model.shells[e][1]
                for a, b in zip(nds, nds[1:] + nds[:1]): cnt[(min(a, b), max(a, b))] += 1
            free_cache[plate] = [(model.nodes[a], model.nodes[b]) for (a, b), c in cnt.items() if c == 1 and a in model.nodes and b in model.nodes]
        return free_cache[plate]

    def bbox(plate):
        pts = [model.nodes[n] for e in plate_shells[plate] for n in model.shells[e][1] if n in model.nodes]
        return tuple((max(p[k] for p in pts) - min(p[k] for p in pts)) * lf for k in range(3)) if pts else None

    for els in comps.values():
        els = sorted(els); flags, seq, groups = [], None, []
        degs = Counter(); adj = defaultdict(list)
        for e in els:
            a, b = st_of[el_ends[e][0]], st_of[el_ends[e][1]]; adj[a].append((e, b)); adj[b].append((e, a)); degs[a] += 1; degs[b] += 1
        starts = [s for s, d in degs.items() if d == 1]
        if len(starts) == 2 and all(d <= 2 for d in degs.values()) and len(els) + 1 == len(degs):
            cur, prev_e, seq_st, seq_el = starts[0], None, [starts[0]], []
            while True:
                nxt = [(e, t) for e, t in adj[cur] if e != prev_e]
                if not nxt: break
                e, t = nxt[0]; seq_el.append(e); seq_st.append(t); prev_e, cur = e, t
            seq = (seq_st, seq_el)
        else:
            flags.append("fasteners are not a simple series stack: each element is listed as its own joint")
            groups = [([st_of[el_ends[e][0]], st_of[el_ends[e][1]]], [e]) for e in els]
        for seq_st, seq_el in ([seq] if seq else groups):
            layers = []
            for k, s in enumerate(seq_st):
                members = st_ends[s]; notes = [ends[i]["note"] for i in members if ends[i]["note"]]
                pl = Counter(ends[i]["plate"] for i in members if ends[i]["plate"] is not None); L = LayerInfo(k + 1)
                if pl:
                    L.plate = pl.most_common(1)[0][0]; L.pid = Counter(ends[i]["pid"] for i in members if ends[i]["plate"] == L.plate).most_common(1)[0][0]
                    if len(pl) > 1: L.flags.append("station touches %d different plates" % len(pl))
                    if any(ends[i]["multi"] for i in members): L.flags.append("end connects to more than one plate")
                else: L.flags.append("no plate found at this station" + ("; " + "; ".join(notes) if notes else ""))
                L.xyz = next((ends[i]["xyz"] for i in members if ends[i]["xyz"]), None)
                _fill_layer(L, model, lf, sf); layers.append(L)
            planes, cls = classify(len(layers))
            ds = {model.sect_dia.get(model.fasteners[e]["pid"]) for e in seq_el}; dia = next((d * lf for d in ds if d), None)
            jf = list(flags)
            if len({d for d in ds if d}) > 1: jf.append("elements of the stack have different section diameters")
            if any(a.plate is not None and a.plate == b.plate for a, b in zip(layers, layers[1:])): jf.append("two neighbouring layers are the SAME plate: check the model")
            jf += ["layer %d: %s" % (L.idx, x) for L in layers for x in L.flags if "station" in x or "no plate" in x or "more than one" in x]
            J = Joint("", list(seq_el), sorted({model.fasteners[e]["etype"] for e in seq_el}), layers, dia, planes, cls,
                      next((L.xyz for L in layers if L.xyz), None), None, flags=jf)
            J.src = dict(layers=INFERRED, planes=INFERRED, cls=INFERRED, dia=AUTO if dia else MISSING, pitch=INFERRED, hole=MISSING)
            for L in layers:                                 # plate geometry (INFERRED from the mesh)
                L.src["edge"] = MISSING
                if L.plate is not None:
                    L.bbox = bbox(L.plate)
                    if L.xyz:
                        excl = 0.6 * dia / lf if dia else 0.0
                        fe = [d for d in (_pt_seg(L.xyz, a, b) for a, b in free_edges(L.plate)) if d > excl]
                        if fe:
                            L.edge = min(fe) * lf; L.src["edge"] = INFERRED
                            L.flags.append("edge distance = nearest free mesh edge (inferred, a modelled hole ring is ignored)")
                    L.plate = number.get(L.plate)
            joints.append(J)
    joints.sort(key=lambda j: min(j.eids))
    for k, j in enumerate(joints): j.jid = "J%d" % (k + 1)
    for j in joints:                                         # pitch: nearest other joint that shares a plate (INFERRED)
        pl = {L.plate for L in j.layers if L.plate is not None}
        ds = [_dist(j.xyz, o.xyz) * lf for o in joints if o is not j and o.xyz and j.xyz and pl & {L.plate for L in o.layers if L.plate is not None}]
        if ds: j.pitch = min(ds)
        j.flags = list(dict.fromkeys(j.flags))
    joints.units_note, joints.warnings = unit_note, list(model.warnings)
    return joints


def _fill_layer(L, model, lf, sf):
    """Material recognition + thickness / layup from PSHELL / PCOMP (AUTO: read straight from the BDF)."""
    pid = L.pid
    if pid in model.pcomp and not model.pcomp[pid].get("partial"):
        pc = model.pcomp[pid]; pl = pc["plies"]; ts = [t for _, t, _ in pl if t]; mult = 2 if pc["sym"] else 1
        L.ptype, L.kind, L.n_plies = "PCOMP", "composite", len(pl) * mult
        if ts: L.t = sum(ts) * mult * lf; L.ply_t = (sum(ts) / len(ts)) * lf; L.src["t"] = AUTO; L.src["ply_t"] = AUTO
        if len({round(t, 9) for t in ts}) > 1: L.flags.append("ply thicknesses differ: ply t = mean")
        L.layup = layup_text(pl, pc["sym"]); L.src["layup"] = AUTO
        mids = sorted({mid for mid, _, _ in pl if mid is not None})
        L.material = ", ".join("%s %d" % (model.mats.get(m, {}).get("card", "MAT?"), m) for m in mids)
        E = [model.mats[m]["E"] for m in mids if m in model.mats and model.mats[m].get("E")]
        L.E_mpa = max(E) * sf if E else None; L.name = model.names.get(pid, "PCOMP %d" % pid)
    elif pid in model.pshell:
        ps = model.pshell[pid]; mat = model.mats.get(ps["mid"], {}); L.ptype = "PSHELL"
        L.kind = "composite" if mat.get("card") == "MAT8" else "metal" if mat.get("card") == "MAT1" else ""
        if ps["t"]: L.t = ps["t"] * lf; L.src["t"] = AUTO
        else: L.flags.append("PSHELL %d has no thickness" % pid)
        L.material = "%s %s" % (mat.get("card", "MAT?"), ps["mid"]); L.E_mpa = mat["E"] * sf if mat.get("E") else None
        L.name = model.names.get(pid, "PSHELL %d" % pid)
        if not L.kind: L.flags.append("material type not recognised (use MAT1 or MAT8)")
    else:
        L.flags.append("property %s not found (PSHELL / PCOMP)" % pid); L.name = "property %s" % pid
    L.src["kind"] = AUTO if L.kind else MISSING
    for k in ("ftu", "fty", "fbru", "fbry", "fsu", "width"): L.src[k] = MISSING
    return L


# ================================ 6  PLATE CHECKS ================================
def plate_check(P_lim, f, layer: LayerInfo, d_hole, kd=1.0, width=None, bypass=0.0):
    """Plate margins around one fastener for the load P_lim [N] this layer carries.  MS = allowable / applied - 1.
         bearing    : sigma = P*f / (Dh*t)                       vs Fbru*kd      (yield: P_lim vs Fbry, metal)
         shear-out  : P*f / (2*t*(e - Dh/2))                      vs Fsu          needs e
         net-section: (P*f + bypass*f) / ((w - Dh)*t)             vs Ftu          needs w (conservative: the full fastener load crosses the net section)
       Composite layers: only the laminate allowables YOU entered are used (no ply-by-ply criterion)."""
    bu, by, su, tu, notes = layer.allowables(); t = layer.t or 0.0; P = P_lim * f
    out = dict(sigma=None, ms_brg=None, ms_brg_y=None, ms_so=None, ms_net=None, governing="-", notes=list(notes))
    if t <= 0 or d_hole <= 0: out["notes"].append("thickness or hole diameter missing"); return out
    out["sigma"] = P / (d_hole * t)
    if bu > 0: out["ms_brg"] = bu * kd / out["sigma"] - 1 if out["sigma"] > 0 else math.inf
    else: out["notes"].append("bearing NOT checked: enter Fbru")
    if layer.kind == "metal" and by > 0: out["ms_brg_y"] = by / (P_lim / (d_hole * t)) - 1 if P_lim > 0 else math.inf
    e = layer.edge
    if e and su > 0:
        a = 2 * t * (e - d_hole / 2)
        if a > 0: out["ms_so"] = su * a / P - 1 if P > 0 else math.inf
        else: out["notes"].append("e <= Dh/2: shear-out not valid")
    else: out["notes"].append("shear-out NOT checked: needs e and Fsu")
    w = width or layer.width
    if w and tu > 0 and w > d_hole:
        out["ms_net"] = tu * (w - d_hole) * t / (P + bypass * f) - 1 if (P + bypass * f) > 0 else math.inf
    else: out["notes"].append("net-section NOT checked: needs plate width w and Ftu")
    if layer.kind == "composite" and layer.layup:
        s = layup_summary(layer.layup)
        if s.get("n") and not s.get("ten_percent_rule"): out["notes"].append("layup breaks the 10% rule: laminate allowables may not apply")
    vals = [(n, v) for n, v in (("bearing", out["ms_brg"]), ("bearing yield", out["ms_brg_y"]), ("shear-out", out["ms_so"]), ("net-section", out["ms_net"])) if v is not None]
    if vals:
        g = min(vals, key=lambda x: x[1]); out["governing"] = g[0] if not math.isinf(g[1]) else "-"
    return out


# ================================ 7  JOINT REPORT ================================
def eid_from_id(s):
    m = re.search(r"(\d+)\D*$", str(s)); return int(m.group(1)) if m else None


def joint_report(joints, loads, f=1.0, kd=1.0, clearance=0.0, width_from_pitch=False, bypass=0.0):
    """loads: list of dict(id, case, fx, fy, fz) (limit loads, N).  Layer load = sum of the shear resultants of the fastener
    elements next to the layer (end layers: one element, middle layers of a stack: two).  -> list of row dicts."""
    by = {}
    for L in loads:
        e = eid_from_id(L["id"])
        if e is not None: by[(e, L["case"])] = L
    rows = []
    for j in joints:
        for case in sorted({c for (e, c) in by if e in j.eids}):
            Ls = [by.get((e, case)) for e in j.eids]
            if any(x is None for x in Ls):
                rows.append(dict(joint=j.jid, case=case, fids="", layer=None, note="loads missing for some elements of this joint")); continue
            V = [math.hypot(x["fx"], x["fy"]) for x in Ls]
            for k, ly in enumerate(j.layers):
                P = (V[k - 1] if k >= 1 else 0.0) + (V[k] if k < len(V) else 0.0)
                dh = (j.dia + clearance) if j.dia else 0.0
                chk = plate_check(P, f, ly, dh, kd, j.pitch if width_from_pitch else None, bypass)
                rows.append(dict(joint=j.jid, case=case, fids=",".join(str(x["id"]) for x in Ls), layer=ly, P_lim=P, P_ult=P * f, d_hole=dh, **chk))
    return rows


# ================================ COMMAND LINE ================================
def _fmt(v, p="%.3g"): return "-" if v is None else p % v


def print_summary(joints, model=None):
    print("Units: %s" % getattr(joints, "units_note", ""))
    for w in getattr(joints, "warnings", []): print("WARNING:", w)
    print("%d joint(s)" % len(joints))
    for j in joints:
        print("\n%s  %s  elements %s (%s)  D=%s mm  planes=%d  pitch=%s mm" % (j.jid, j.cls, j.eids, "/".join(j.etypes), _fmt(j.dia), j.planes, _fmt(j.pitch)))
        for l in j.layers:
            print("   layer %d  plate %s  %-14s %-9s %-14s t=%s mm  layup=%s  e=%s mm [%s]  %s" % (l.idx, l.plate, l.name, l.kind or "?", l.material, _fmt(l.t), l.layup or "-", _fmt(l.edge), l.src.get("edge", "-"), "; ".join(l.flags)))
        for x in j.flags: print("   ! " + x)


if __name__ == "__main__":
    if len(sys.argv) < 2: print(__doc__); sys.exit(0)
    mdl = parse_bdf_model(sys.argv[1]); u = LENGTH_UNITS.get(sys.argv[2]) if len(sys.argv) > 2 else None
    print_summary(recognize(mdl, u), mdl)
