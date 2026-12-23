"""Laminate bearing check around rivets, with the laminate read by pyNastran.

This module answers one question and nothing else:

    does the COMPOSITE fail in bearing at the rivet hole?

    MS_bearing = Fbru_laminate / sigma_bearing - 1        sigma_bearing = P / (D * t)

where P is the force resultant the solver reported for the rivet, D is the rivet (hole) diameter
read from the rivet's own property card, and t is the laminate's bearing thickness.  No other
failure mode is evaluated here - rivet shear, rivet tension, rivet bending and the metal-side
bearing checks stay in RIVET_BOLT_COMB.analyze_rivet().

Why pyNastran and not the reader in RIVET_BOLT_COMB
---------------------------------------------------
The reader in the main file is hand-rolled and field-position based.  pyNastran applies the real
card semantics: blank ply MID / T repeating the previous ply, LAM=SYM / MEM / BEND expansion,
PCOMPG global ply IDs, SMEAR options, continuation lines in free / small / large field format, and
INCLUDE files.  For laminate cards that is a large difference, so the laminate stack here comes
from pyNastran's own PCOMP / PCOMPG objects.

What the BDF cannot give
------------------------
**No Nastran card carries a bearing allowable.**  MAT8 gives Xt, Xc, Yt, Yc and S; MAT1 gives E
and ST.  Fbru is not a material constant at all - it is a joint property that depends on the
fastener, the hole, e/D, w/D, clamp-up and environment.  So Fbru is an INPUT here, keyed by ply
MID (shared with the main tool's 'Bearing allowables by MID...' table) or given per laminate.
A laminate with no Fbru has its bearing check SKIPPED and is reported as such - UNLESS the caller
asks for the CLT estimate (analyse(..., estimate_fbru=True)): then the laminate's own first-ply
compressive strength S_xxC, computed from the ply stack and the MAT8 / MAT1 strengths by
src/LaminateStrength.py, is used instead, and every row says 'ESTIMATED'.  An entered Fbru always
wins over the estimate.

Units: model units in, millimetres and newtons out.  The caller passes the scale factors that the
Nastran import dialog already established (BdfData.units); nothing is guessed here.
"""
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import LaminateStrength as lstr

SHELL_CARDS = ("CQUAD4", "CQUAD8", "CQUADR", "CTRIA3", "CTRIA6", "CTRIAR")
LAMINATE_CARDS = ("PCOMP", "PCOMPG")
FASTENER_CARDS = ("CBAR", "CBEAM", "CBUSH", "CFAST", "CROD", "CONROD")

# Minimum acceptable margin, i.e. the project reference the PASS / FAIL verdict is taken against.
# 0.0 is the plain MS >= 0 rule, which is what this module uses on its own.  Inside the GUI the
# main file pushes its session-wide "Minimum MS (fail below)" value in through set_ms_min(), so the
# same margin cannot read PASS on the Rivets tab and FAIL here.
MS_MIN = 0.0


def set_ms_min(value):
    """Set the project reference the bearing verdict is judged against. -> the value applied."""
    global MS_MIN
    try:
        MS_MIN = max(0.0, float(str(value).strip().replace(",", ".")))
    except (ValueError, AttributeError, TypeError):
        pass
    return MS_MIN


# A ply whose in-plane stiffness is at or below this fraction of the stiffest ply in the model is
# treated as a core: it carries no fastener bearing, so it is excluded from the bearing thickness.
# [F-L01] CORE DETECTION - a ply with E1 <= 5 % of the stiffest ply is a core (carries no bearing)
CORE_E_RATIO = 0.05
# Fallback when no ply stiffness is available at all (every MID missing): a ply thicker than this
# many times the median ply is reported as a SUSPECTED core, but is still counted in t.
CORE_T_RATIO = 4.0
# How far I1 / I2 may stray from the solid-circle value A^2/(4*pi) and still count as a round bar.
# Keeps a spar or box section from being read as a rivet of the same cross-sectional area.
ROUND_TOL = 1.5


class LaminateError(Exception):
    """Raised when the model cannot be read or holds no laminate at all."""


def _numpy2_compat():
    """pyNastran 1.4.x calls numpy names that numpy 2 removed. Must run before importing pyNastran.

    The main file has the same helper; it is duplicated here so this module can be imported and
    used on its own (tests, CLI) without pulling in the GUI."""
    for old, new in (("in1d", "isin"), ("product", "prod"), ("cumproduct", "cumprod"), ("alltrue", "all"),
                     ("sometrue", "any"), ("row_stack", "vstack"), ("trapz", "trapezoid")):
        if not hasattr(np, old) and hasattr(np, new):
            setattr(np, old, getattr(np, new))
    for old, new in (("float_", np.float64), ("complex_", np.complex128), ("NaN", np.nan), ("Inf", np.inf),
                     ("string_", np.bytes_), ("unicode_", np.str_)):
        if not hasattr(np, old):
            setattr(np, old, new)


def _header_compat():
    """Work around a pyNastran 1.4.1 crash on the BDF's leading comment block.

    bdf_interface.utils._parse_pynastran_header treats ANY leading '$' comment that merely
    contains the substring 'pynastran' as a '$ pyNastran: key=value' directive and splits it on
    ':'.  A comment such as '$ written for src/PyNastranLaminate.py' has no colon, so the split
    raises ValueError and the whole model fails to read.  A comment is not a directive: this
    wrapper returns 'no key' for anything that is not the real marker form."""
    try:
        from pyNastran.bdf import bdf as _bdf
        from pyNastran.bdf.bdf_interface import utils as _utils
    except ImportError:
        return
    if getattr(_utils, "_bat_header_patched", False):
        return
    orig = _utils._parse_pynastran_header

    def safe(line):
        body = line[1:].lower().strip()
        if "pynastran" in body and ":" not in body:
            return None, None                    # an ordinary comment, not a directive
        try:
            return orig(line)
        except ValueError:
            return None, None
    safe.__doc__ = orig.__doc__
    _utils._parse_pynastran_header = safe
    _bdf._parse_pynastran_header = safe          # bdf.py imported it by name
    _utils._bat_header_patched = True


def read_model(path, xref=True):
    """BDF -> pyNastran BDF model. xref=True resolves element -> property -> material."""
    _numpy2_compat()
    try:
        from pyNastran.bdf.bdf import BDF
    except ImportError:
        raise LaminateError("Reading laminate cards needs pyNastran.\n\n"
                            "Install it with:  pip install --no-deps pyNastran==1.4.1")
    _header_compat()
    if not os.path.isfile(path):
        raise LaminateError("BDF not found: %s" % path)
    model = BDF(debug=None)
    try:
        model.read_bdf(path, xref=xref, punch=False, validate=False)
    except Exception as e:
        if not xref:                                  # already the lenient pass: give up
            raise LaminateError("pyNastran could not read this BDF:\n%s" % e)
        model = BDF(debug=None)                       # retry without cross-referencing
        try:
            model.read_bdf(path, xref=False, punch=False, validate=False)
        except Exception as e2:
            raise LaminateError("pyNastran could not read this BDF:\n%s" % e2)
    return model


# ----------------------------------------------------------------- laminate cards
@dataclass
class Ply:
    """One ply of a PCOMP / PCOMPG, as pyNastran expanded it (so a SYM laminate is already full)."""
    index: int                       # 1-based position through the thickness
    mid: Optional[int]
    t: float                         # model units
    theta: float                     # deg
    sout: str = "NO"
    mat_card: str = ""               # MAT8 / MAT1 / ''
    e1: Optional[float] = None       # in-plane stiffness used for the core test
    gid: Optional[int] = None        # PCOMPG global ply id
    is_core: bool = False
    strength_mat: Optional["lstr.PlyMaterial"] = None   # E1..S from the MAT8 / MAT1 card (model units),
                                                        # None when the card carries no strengths

    @property
    def label(self):
        return "ply %d: MID %s, t=%g, %g deg%s" % (
            self.index, self.mid if self.mid is not None else "?", self.t, self.theta,
            "  (CORE)" if self.is_core else "")


@dataclass
class LaminateCard:
    """A PCOMP / PCOMPG with its plies, the thickness that carries bearing, and the Fbru in force."""
    pid: int
    card: str
    plies: List[Ply] = field(default_factory=list)
    lam: str = ""                    # LAM option as written on the card ('', SYM, MEM, BEND, SMEAR...)
    name: str = ""                   # Patran Pset name, when the BDF comments carry one
    nsm: float = 0.0
    sb: Optional[float] = None       # bonding shear allowable on the card (not a bearing allowable)
    ft: str = ""                     # failure theory on the card (HILL / TSAI / HOFF / STRN)

    # ---- thicknesses (model units; scale with `len_scale` at report time)
    @property
    def t_total(self):
        return sum(p.t or 0.0 for p in self.plies)

    @property
    def t_core(self):
        return sum(p.t or 0.0 for p in self.plies if p.is_core)

    # [F-L02] BEARING THICKNESS - t = sum of the structural plies (cores excluded)
    @property
    def t_bearing(self):
        """Thickness that carries fastener bearing: the structural plies.

        A honeycomb or foam core has essentially no bearing strength, so a sandwich is checked on
        its face sheets.  When every ply looks like a core (nothing to compare against) the total
        is used instead and the caller is warned."""
        t = self.t_total - self.t_core
        return t if t > 0 else self.t_total

    @property
    def mids(self):
        return [p.mid for p in self.plies if p.mid is not None]

    @property
    def structural_mids(self):
        """MIDs of the load-bearing plies - the ones an Fbru has to be supplied for."""
        seen = []
        for p in self.plies:
            if not p.is_core and p.mid is not None and p.mid not in seen:
                seen.append(p.mid)
        return seen

    @property
    def layup(self):
        """'[45/0/0/0/45/45/0/45]' over the structural plies, cores dropped."""
        from_angles = ["%g" % p.theta for p in self.plies if not p.is_core]
        return "[%s]" % "/".join(from_angles) if from_angles else ""

    # [F-L05] LAMINATE STRENGTH from the ply stack - CLT first-ply failure (src/LaminateStrength.py)
    def strength(self, crit="Max stress", phi=None, len_scale=1.0, stress_scale=1.0):
        """Laminate strengths (S_xxT, S_xxC, S_yyT, S_xyS) of the STRUCTURAL plies, by classical
        laminate theory and first-ply failure.  phi=None: each strength at its worst in-plane
        direction.  Raises LaminateError when a structural ply's card carries no strengths."""
        plies, missing = [], []
        for p in self.plies:
            if p.is_core:
                continue
            if p.strength_mat is None:
                missing.append(p.mid)
                continue
            m = p.strength_mat; k = stress_scale
            pm = lstr.PlyMaterial(m.E1 * k, m.E2 * k, m.G12 * k, m.nu12, m.Xt * k, m.Xc * k, m.Yt * k,
                                  m.Yc * k, m.S * k, name=m.name, iso=m.iso)
            plies.append(lstr.StrengthPly(p.theta, p.t * len_scale, pm))
        if missing:
            raise LaminateError("PID %d %s: no strengths on the card of MID(s) %s - MAT8 needs Xt / Xc / Yt / "
                                "Yc / S (MAT1 needs ST and SS) to compute the laminate strength"
                                % (self.pid, self.card, ", ".join(str(m) for m in sorted(set(x for x in missing if x is not None))) or "?"))
        try:
            return lstr.laminate_strength(plies, crit=crit, phi=phi,
                                          excluded=sum(1 for p in self.plies if p.is_core))
        except lstr.StrengthError as e:
            raise LaminateError("PID %d %s: %s" % (self.pid, self.card, e))

    def describe(self, len_scale=1.0):
        return "PID %d %s%s: %d plies, t=%.3f mm (bearing t=%.3f mm%s)" % (
            self.pid, self.card, " '%s'" % self.name if self.name else "",
            len(self.plies), self.t_total * len_scale, self.t_bearing * len_scale,
            ", core %.3f mm excluded" % (self.t_core * len_scale) if self.t_core else "")


def _pset_names(model):
    """Patran writes '$ Pset: "R_Skin_2" will be imported as: "pcomp.8"' above the card."""
    import re
    out = {}
    pat = re.compile(r'\$\s*Pset:\s*"([^"]+)"\s*will be (?:imaged to|imported as)\s*:?\s*"?[a-z]*\.?(\d+)', re.I)
    for line in getattr(model, "reject_lines", []) or []:
        text = line if isinstance(line, str) else " ".join(map(str, line))
        m = pat.search(text)
        if m:
            out[int(m.group(2))] = m.group(1)
    return out


# [M-08] PLY STIFFNESS for the core test - MAT8 E1 / MAT1 E
def _ply_stiffness(mat):
    """In-plane stiffness of a ply material, for the core test. MAT8 -> E11, MAT1 -> E."""
    if mat is None:
        return None, ""
    card = getattr(mat, "type", "")
    for attr in ("e11", "e1", "e"):
        v = getattr(mat, attr, None)
        if v is not None:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v > 0:
                return v, card
    return None, card


def laminates(model) -> Dict[int, LaminateCard]:
    """Every PCOMP / PCOMPG in the model -> {pid: LaminateCard}, cores already flagged.

    pyNastran has already applied the card rules (blank MID/T repeat, LAM=SYM expansion, PCOMPG
    global ply ids), so the ply list here is the real stack through the thickness."""
    names = _pset_names(model)
    out: Dict[int, LaminateCard] = OrderedDict()
    for pid, prop in sorted(model.properties.items()):
        if getattr(prop, "type", "") not in LAMINATE_CARDS:
            continue
        lc = LaminateCard(pid=pid, card=prop.type, name=names.get(pid, ""),
                          lam=str(getattr(prop, "lam", "") or ""),
                          nsm=float(getattr(prop, "nsm", 0.0) or 0.0),
                          sb=getattr(prop, "sb", None), ft=str(getattr(prop, "ft", "") or ""))
        n = int(getattr(prop, "nplies", 0) or 0)
        gids = list(getattr(prop, "global_ply_ids", []) or []) if prop.type == "PCOMPG" else []
        for i in range(n):
            mid = prop.material_ids[i] if i < len(prop.material_ids) else None
            # Use the Thickness(i) / Theta(i) / Sout(i) accessors, never the raw .thetas / .souts
            # lists: on a LAM=SYM card those hold only the half-stack as written, while nplies is
            # the expanded count, so indexing them directly silently reads 0 deg for the mirrored
            # plies.  material_ids is already expanded, but go through Material(i) for the same reason.
            try:
                t = float(prop.Thickness(i))
            except Exception:
                t = 0.0
            try:
                theta = float(prop.Theta(i))
            except Exception:
                theta = float(prop.thetas[i]) if i < len(getattr(prop, "thetas", []) or []) else 0.0
            try:
                sout = str(prop.Sout(i))
            except Exception:
                sout = str(prop.souts[i]) if i < len(getattr(prop, "souts", []) or []) else "NO"
            mat = None
            try:
                mat = prop.Material(i)                       # xref'd
            except Exception:
                mat = model.materials.get(mid) if mid is not None else None
            e1, card = _ply_stiffness(mat)
            lc.plies.append(Ply(index=i + 1, mid=mid, t=t, theta=theta, sout=sout,
                                mat_card=card, e1=e1,
                                gid=gids[i] if i < len(gids) else None,
                                strength_mat=lstr.material_from_card(mat)))
        _flag_cores(lc)
        out[pid] = lc
    if not out:
        raise LaminateError("This BDF holds no PCOMP / PCOMPG card, so there is no laminate to check.")
    return out


def _flag_cores(lc: LaminateCard):
    """Mark the plies that are a core, so they stay out of the bearing thickness.

    Decided on ply stiffness, which is what actually matters: a honeycomb or foam ply is orders of
    magnitude softer than a structural ply (in the sample model the core MAT8 has E1 = 1e-7 against
    990370 for the fabric).  Thickness alone is never enough to call a ply a core, so when no
    stiffness is known nothing is excluded."""
    stiff = [p.e1 for p in lc.plies if p.e1]
    if not stiff:
        return
    top = max(stiff)
    for p in lc.plies:
        if p.e1 is not None and p.e1 <= CORE_E_RATIO * top:
            p.is_core = True


# ----------------------------------------------------------------- rivets
@dataclass
class Fastener:
    """A fastener-type element and the hole diameter its property card implies."""
    eid: int
    etype: str
    pid: Optional[int]
    dia: Optional[float]             # model units; None = the card gives no diameter
    nodes: Tuple[int, ...] = ()
    xyz: Optional[tuple] = None      # midpoint of its end GRIDs, basic frame
    dia_source: str = ""


def _rod_diameter(prop):
    """Hole diameter from a fastener property card, in model units, or None.

    PBARL ROD  : DIM1 is the RADIUS            -> D = 2 * DIM1
    PFAST      : D is the diameter field       -> D
    PBAR/PBEAM/PROD/PCOMP-less: equivalent round of the section area -> D = 2*sqrt(A/pi)
    Any other PBARL section (BOX, I, T, ...) is not a round fastener, so it yields no diameter:
    a box stringer modelled as a CBAR must not be mistaken for a rivet."""
    if prop is None:
        return None, ""
    card = getattr(prop, "type", "")
    if card == "PBARL":
        if str(getattr(prop, "Type", "")).upper() != "ROD":
            return None, "%s %s (not round)" % (card, getattr(prop, "Type", ""))
        dim = list(getattr(prop, "dim", []) or [])
        return (2.0 * float(dim[0]), "PBARL ROD DIM1 (radius)") if dim and float(dim[0]) > 0 else (None, card)
    if card == "PFAST":
        d = getattr(prop, "d", None)
        try:
            d = float(d)
        except (TypeError, ValueError):
            d = None
        return (d, "PFAST D") if d and d > 0 else (None, card)
    if card in ("PBAR", "PBEAM", "PROD", "PBEAML"):
        try:
            a = float(prop.Area())
        except Exception:
            a = None
        if not a or a <= 0:
            return None, card
        d = 2.0 * math.sqrt(a / math.pi)
        if card in ("PROD", "PBEAML"):
            return d, "equivalent round of %s area" % card   # PROD is a rod; PBEAML names its shape
        # D = 2*sqrt(A/pi) is only the real diameter of a SOLID ROUND bar, for which
        # I1 = I2 = A^2/(4*pi).  A section far from that is a spar, channel or box - converting its
        # area into a diameter would invent a fastener that is not in the model.
        i1, i2 = getattr(prop, "i1", None), getattr(prop, "i2", None)
        try:
            i1, i2 = float(np.atleast_1d(i1)[0]), float(np.atleast_1d(i2)[0])
        except (TypeError, ValueError, IndexError):
            return d, "equivalent round of %s area" % card   # no bending stiffness: nothing to check
        if i1 <= 0 or i2 <= 0:
            return d, "equivalent round of %s area" % card
        circ = a * a / (4.0 * math.pi)
        hi, lo = max(i1, i2) / circ, min(i1, i2) / circ
        if lo < 1.0 / ROUND_TOL or hi > ROUND_TOL:
            return None, ("%s section is not a round bar (I1=%.4g, I2=%.4g against %.4g for a solid circle "
                          "of area %.4g)" % (card, i1, i2, circ, a))
        return d, "equivalent round of %s area" % card
    if card == "PBUSH":
        return None, "PBUSH (carries no diameter)"
    return None, card


def _elem_xyz(model, nodes):
    pts = []
    for n in nodes:
        node = model.nodes.get(n)
        if node is None:
            continue
        try:
            pts.append(np.asarray(node.get_position(), float))
        except Exception:
            try:
                pts.append(np.asarray(node.xyz, float))
            except Exception:
                pass
    return tuple(np.mean(pts, axis=0)) if pts else None


def fasteners(model, require_diameter=True) -> Dict[int, Fastener]:
    """Fastener-type elements -> {eid: Fastener}.

    With require_diameter=True (the default) only elements whose property card gives a round
    diameter are returned, which is what keeps box-section CBAR stringers out of a rivet run."""
    out: Dict[int, Fastener] = OrderedDict()
    for eid, el in sorted(model.elements.items()):
        if getattr(el, "type", "") not in FASTENER_CARDS:
            continue
        try:
            pid = el.Pid()
        except Exception:
            pid = None
        prop = model.properties.get(pid) if pid is not None else None
        dia, src = _rod_diameter(prop)
        if require_diameter and not dia:
            continue
        try:
            nodes = tuple(int(n) for n in el.node_ids if n)
        except Exception:
            nodes = ()
        out[eid] = Fastener(eid=eid, etype=el.type, pid=pid, dia=dia, nodes=nodes,
                            xyz=_elem_xyz(model, nodes), dia_source=src)
    return out


def _node_to_shell(model):
    n2s: Dict[int, List[int]] = {}
    for eid, el in model.elements.items():
        if getattr(el, "type", "") not in SHELL_CARDS:
            continue
        try:
            for n in el.node_ids:
                if n:
                    n2s.setdefault(int(n), []).append(eid)
        except Exception:
            pass
    return n2s


def _rbe_links(model):
    """node <-> the nodes it is tied to by an RBE2 / RBE3, so a rivet on a spider still finds its plate."""
    links: Dict[int, set] = {}
    def tie(a, b):
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    for rid, r in getattr(model, "rigid_elements", {}).items():
        try:
            if r.type == "RBE2":
                ref = int(r.Gn())
                for g in r.Gmi if isinstance(getattr(r, "Gmi", None), (list, tuple)) else r.gmi:
                    tie(ref, int(g))
            elif r.type == "RBE3":
                ref = int(r.Gref() if callable(getattr(r, "Gref", None)) else r.refgrid)
                for g in r.Gijs if isinstance(getattr(r, "Gijs", None), (list, tuple)) else []:
                    for gg in (g if isinstance(g, (list, tuple)) else [g]):
                        if gg:
                            tie(ref, int(gg))
        except Exception:
            continue
    return links


def rivet_laminates(model, lams: Dict[int, LaminateCard], fast: Dict[int, Fastener],
                    radius_factor=3.0) -> Dict[int, dict]:
    """Which laminate each rivet bears against -> {eid: dict(pids, method, note)}.

    Tried in order, and the first that finds a laminate wins:
      1. 'shared GRID'  - a rivet end node is also a node of a laminate shell element
      2. 'RBE spider'   - that end node is tied by an RBE2 / RBE3 to such a node
      3. 'nearest'      - the closest laminate shell centroid within radius_factor * D

    Step 3 is a fallback for rivets that are tied to their plate by something this function does
    not follow; it is reported as such, because a distance match is a guess about intent.
    """
    n2s = _node_to_shell(model)
    links = _rbe_links(model)
    lam_pids = set(lams)

    def pids_at(nodes):
        got = []
        for n in nodes:
            for eid in n2s.get(int(n), []):
                try:
                    p = model.elements[eid].Pid()
                except Exception:
                    continue
                if p in lam_pids and p not in got:
                    got.append(p)
        return got

    # laminate shell centroids, for the distance fallback
    cent_eid, cent_xyz, cent_pid = [], [], []
    for eid, el in model.elements.items():
        if getattr(el, "type", "") not in SHELL_CARDS:
            continue
        try:
            if el.Pid() not in lam_pids:
                continue
            c = _elem_xyz(model, [int(n) for n in el.node_ids if n])
        except Exception:
            continue
        if c is not None:
            cent_eid.append(eid)
            cent_xyz.append(c)
            cent_pid.append(el.Pid())
    cent = np.asarray(cent_xyz, float).reshape(-1, 3)

    out: Dict[int, dict] = OrderedDict()
    for eid, f in fast.items():
        pids = pids_at(f.nodes)
        if pids:
            out[eid] = dict(pids=pids, method="shared GRID", note="")
            continue
        spider = set()
        for n in f.nodes:
            spider |= links.get(int(n), set())
        pids = pids_at(spider)
        if pids:
            out[eid] = dict(pids=pids, method="RBE spider", note="")
            continue
        if len(cent) and f.xyz is not None and f.dia:
            d = np.linalg.norm(cent - np.asarray(f.xyz, float), axis=1)
            lim = radius_factor * float(f.dia)
            near = np.flatnonzero(d <= lim)
            if len(near):
                order = near[np.argsort(d[near])]
                pids = []
                for i in order:
                    if cent_pid[i] not in pids:
                        pids.append(cent_pid[i])
                out[eid] = dict(pids=pids, method="nearest",
                                note="matched by distance (closest laminate shell %.3g away, limit %.3g)"
                                     % (float(d[order[0]]), lim))
                continue
        out[eid] = dict(pids=[], method="none",
                        note="no laminate found at this rivet (not on a laminate shell node, no RBE tie, "
                             "nothing within %g x D)" % radius_factor)
    return out


# ----------------------------------------------------------------- the bearing check
# [F-L03] COMPOSITE BEARING - sigma = P / (D * t), MS = Fbru / sigma - 1
def bearing_stress(p_resultant, dia, thickness):
    """sigma_bearing = P / (D * t).  Returns None when D or t is missing, so the check is skipped
    rather than divided by zero."""
    if not dia or not thickness or dia <= 0 or thickness <= 0:
        return None
    return float(p_resultant) / (float(dia) * float(thickness))


NEGLIGIBLE_STRESS = 1e-9   # [MPa]: at or below this the laminate carries no bearing load at all


def bearing_ms(fbru, sigma):
    """MS = Fbru / sigma - 1.

    None when there is nothing to divide: no allowable (never guessed) or no stress.
    math.inf when the rivet puts no bearing load into this laminate - that is not a margin and must
    not be judged as one, so the caller reports it as 'no load' rather than as a number.  A solver
    residual counts as no load too (see NEGLIGIBLE_STRESS); reporting a margin of 10^9 for it would
    only bury the laminates that do carry something."""
    if fbru is None or fbru <= 0 or sigma is None:
        return None
    if abs(sigma) <= NEGLIGIBLE_STRESS:
        return math.inf
    return float(fbru) / float(sigma) - 1.0


# ----------------------------------------------------------------- sizing (the inverse question)
@dataclass
class RivetSizing:
    """How many rivets of one diameter are needed to carry a total load into one laminate.

    This is the INVERSE of BearingResult: instead of checking the margin of a given rivet count,
    it solves for the rivet count that meets the margin.  `n` is the answer; the rest of the fields
    show the arithmetic that produced it, so the number can be checked by hand."""
    p_total: float          # N, the whole limit (unfactored) load into the laminate
    dia: float              # mm, the rivet diameter being sized
    thickness: float        # mm, the laminate's bearing thickness
    fbru: float             # MPa, the laminate bearing allowable (an input, never estimated)
    fos: float
    fitting_factor: float
    ms_min: float           # the project reference the achieved margin is solved to meet
    n: int                  # rivets required, rounded UP to a whole rivet
    p_per_rivet: float      # N, the FACTORED load each of the n rivets carries (even split)
    sigma: float            # MPa, bearing stress at this n
    ms: float               # achieved margin at this n: >= ms_min (up to rounding to a whole rivet),
                            # or math.inf when p_total is negligible (no load to size against)

    @property
    def n_exact(self):
        """The un-rounded rivet count: how many would land EXACTLY on ms_min, with no rivet to
        spare.  n - n_exact is the slack the rounding up to a whole rivet bought for free."""
        if self.p_total is None or self.p_total <= NEGLIGIBLE_STRESS:
            return 0.0
        p_factored = self.p_total * self.fos * self.fitting_factor
        p_allow_total = self.fbru * self.dia * self.thickness / (1.0 + self.ms_min)
        return p_factored / p_allow_total if p_allow_total > 0 else math.inf


# [F-L04] RIVET COUNT SIZING - N >= P * FOS * FF * (1 + MS_min) / (Fbru * D * t), rounded up
def required_rivet_count(p_total, dia, thickness, fbru, fos=1.5, fitting_factor=1.15, ms_min=None):
    """How many rivets of diameter `dia` [mm] are needed to carry a total limit load `p_total` [N]
    into a laminate of bearing thickness `thickness` [mm] and bearing allowable `fbru` [MPa],
    assuming the load splits EVENLY across them (the standard hand-calc assumption before any real
    rivet pattern or FE result exists to show otherwise).

    Inverts the one check this module makes for a single rivet:

        MS = Fbru / sigma - 1 >= ms_min,      sigma = P_per_rivet / (D * t)

    for N, with P_per_rivet = p_total * FOS * fitting_factor / N:

        N >= p_total * FOS * FF * (1 + ms_min) / (Fbru * D * t)

    N is rounded UP to the next whole rivet, so the achieved margin never falls short of ms_min
    just because of a fraction of a rivet - see RivetSizing.n_exact for the un-rounded value.

    Only the BEARING mode is sized here - not rivet shear, axial or bending.  A pattern sized by
    this alone can still shear the rivets off; check that separately (analyze_rivet in the main
    file) once a rivet material is chosen.

    Fbru is an INPUT, like everywhere else in this module - never estimated from Xt/Xc/ST, never
    guessed - so a non-positive one is refused rather than silently sized against zero."""
    if fbru is None or fbru <= 0:
        raise LaminateError("No Fbru entered for this laminate - rivets cannot be sized against a "
                            "bearing allowable that was never given (it is never estimated from "
                            "Xt / Xc / S or any other MAT8 / MAT1 field).")
    if dia is None or dia <= 0:
        raise LaminateError("Rivet diameter must be a positive number.")
    if thickness is None or thickness <= 0:
        raise LaminateError("Laminate bearing thickness must be a positive number.")
    if p_total is None or p_total < 0:
        raise LaminateError("Total load must be zero or positive.")
    m = MS_MIN if ms_min is None else max(0.0, float(ms_min))
    f = float(fos) * float(fitting_factor)
    p_factored = float(p_total) * f
    if p_factored <= NEGLIGIBLE_STRESS:
        # Nothing is applied: this check alone implies no rivets, which is not a real design answer
        # - a joint still needs rivets for other load cases, assembly and minimum edge / pitch
        # rules - so it is reported as n=0, ms=inf ('no load'), not as a false n=1.
        return RivetSizing(p_total=p_total or 0.0, dia=dia, thickness=thickness, fbru=fbru, fos=fos,
                           fitting_factor=fitting_factor, ms_min=m, n=0, p_per_rivet=0.0, sigma=0.0,
                           ms=math.inf)
    p_allow_one = fbru * dia * thickness / (1.0 + m)      # load ONE rivet may carry at this margin
    n = max(1, math.ceil(p_factored / p_allow_one * (1.0 - 1e-9)))   # tiny relative tolerance: a
                                                                      # count that lands exactly on N
                                                                      # must not round up to N+1
    p_per_rivet = p_factored / n
    sigma = bearing_stress(p_per_rivet, dia, thickness)
    return RivetSizing(p_total=p_total, dia=dia, thickness=thickness, fbru=fbru, fos=fos,
                       fitting_factor=fitting_factor, ms_min=m, n=n, p_per_rivet=p_per_rivet,
                       sigma=sigma, ms=bearing_ms(fbru, sigma))


def size_rivets_for_laminate(lc, dia, p_total, *, mid_allowables=None, per_pid_fbru=None,
                             len_scale=1.0, fos=1.5, fitting_factor=1.15, ms_min=None):
    """required_rivet_count(), but Fbru and the bearing thickness come from a LaminateCard the same
    way analyse() reads them - so sizing against a laminate already read from a BDF uses exactly
    the same allowable and the same core-excluded thickness as the per-rivet check does."""
    fbru, _, src = _laminate_fbru(lc, mid_allowables or {}, per_pid_fbru or {})
    if fbru is None:
        raise LaminateError("PID %d %s: %s" % (lc.pid, lc.card, src))
    return required_rivet_count(p_total, dia, lc.t_bearing * len_scale, fbru,
                                fos=fos, fitting_factor=fitting_factor, ms_min=ms_min)


@dataclass
class BearingResult:
    """One rivet / laminate / load-case combination."""
    rivet: int
    case: str
    pid: int
    laminate: str                    # 'PID 8 PCOMP'
    p_resultant: float               # N, already factored
    dia: float                       # mm
    t_bearing: float                 # mm
    sigma: Optional[float]           # MPa
    fbru: Optional[float]            # MPa
    ms: Optional[float]
    mid: Optional[int] = None
    fbru_source: str = ""
    method: str = ""
    note: str = ""
    layup: str = ""
    n_plies: int = 0
    t_total: float = 0.0
    t_core: float = 0.0

    @property
    def status(self):
        """SKIPPED / NO LOAD / PASS / FAIL, judged against the project reference MS_MIN.

        With a reference entered (MS_MIN > 0) the margin passes at or above it; with no reference
        the plain MS >= 0 rule applies.  This is the same rule the Rivets tab uses, so one margin
        cannot read PASS there and FAIL here.

        One deliberate difference from RIVET_BOLT_COMB.status_for_ms(): that function compares
        |MS|, because the rivet tables always display the margin as a positive number.  This table
        shows the SIGNED margin, so the comparison is signed too - otherwise an MS of -0.9 (the
        load is nearly twice the allowable) would clear a 0.5 reference."""
        if self.ms is None:
            return "SKIPPED"
        if math.isinf(self.ms):
            return "NO LOAD"
        return "PASS" if self.ms >= MS_MIN else "FAIL"


def _laminate_fbru(lc: LaminateCard, mid_allowables, per_pid, estimates=None):
    """Fbru for a laminate, and where it came from.

    Order: an Fbru entered for this PID wins; otherwise the lowest Fbru over the laminate's
    STRUCTURAL ply MIDs, which is the conservative reading of a mixed stack.  Cores are ignored -
    they are excluded from the bearing thickness, so their (zero) allowable must not govern.
    Last, when `estimates` {pid: LaminateStrength} holds this laminate, its CLT S_xxC.
    Returns (fbru, mid, source).  (None, None, reason) means the check is skipped."""
    if per_pid and lc.pid in per_pid and per_pid[lc.pid]:
        return float(per_pid[lc.pid]), None, "entered for PID %d" % lc.pid
    best, best_mid = None, None
    for mid in lc.structural_mids:
        v = (mid_allowables.get(mid) or {}).get("Fbru") if mid_allowables else None
        if v and float(v) > 0 and (best is None or float(v) < best):
            best, best_mid = float(v), mid
    if best is not None:
        return best, best_mid, "MID %d allowables table" % best_mid
    if estimates and estimates.get(lc.pid) is not None:
        ls = estimates[lc.pid]
        return ls.fbru_estimate, None, "ESTIMATED: laminate S_xxC (CLT %s, %s)" % (ls.crit, ls.direction)
    missing = ", ".join(str(m) for m in lc.structural_mids) or "none"
    return None, None, "no Fbru for MID(s) %s - bearing check skipped (Nastran carries no bearing allowable)" % missing


def analyse(model, loads, *, mid_allowables=None, per_pid_fbru=None, len_scale=1.0, force_scale=1.0,
            fos=1.5, fitting_factor=1.15, radius_factor=3.0, require_diameter=True,
            estimate_fbru=False, criterion="Max stress"):
    """Composite bearing margins for every rivet / load case.

    model   : pyNastran BDF (read_model)
    loads   : iterable of (eid, case, fx, fy) in MODEL force units - the rivet shear components the
              solver reported.  P = hypot(fx, fy); pass (eid, case, P, 0.0) if the resultant is
              already formed.
    mid_allowables : {mid: {'Fbru': MPa}} - the main tool's MID_ALLOWABLES table
    per_pid_fbru   : {pid: MPa} overriding the MID lookup for that laminate
    len_scale / force_scale : model units -> mm / N (from the import dialog's unit system)
    fos, fitting_factor     : applied to the resultant, as elsewhere in the tool
    estimate_fbru           : True = a laminate with no entered Fbru uses its CLT first-ply S_xxC
                              (worst in-plane direction), labelled ESTIMATED

    -> (results, laminates, warnings)
    """
    lams = laminates(model)
    fast = fasteners(model, require_diameter=require_diameter)
    if not fast:
        raise LaminateError(
            "No fastener element with a round diameter was found.\n\n"
            "Rivets are taken from CBAR / CBEAM / CBUSH / CFAST / CROD elements whose property card "
            "gives a diameter (PBARL ROD, PFAST D, or the equivalent round of a PBAR / PBEAM / PROD "
            "area).  A CBAR on a BOX / I / T section is a stiffener, not a rivet, and is left out.")
    att = rivet_laminates(model, lams, fast, radius_factor=radius_factor)
    f = float(fos) * float(fitting_factor)
    mid_allowables = mid_allowables or {}
    per_pid_fbru = per_pid_fbru or {}

    results: List[BearingResult] = []
    warn: List[str] = []
    seen_lam, no_lam, guessed = set(), [], []
    estimates = {}
    if estimate_fbru:
        for pid, lc in lams.items():
            try:
                estimates[pid] = lc.strength(criterion, None, len_scale, force_scale / len_scale ** 2)
            except LaminateError as e:
                warn.append(str(e))

    for eid, case, fx, fy in loads:
        fst = fast.get(eid)
        if fst is None:
            continue                                   # a load for an element that is not a rivet here
        a = att.get(eid) or dict(pids=[], method="none", note="")
        if not a["pids"]:
            no_lam.append(eid)
            continue
        if a["method"] == "nearest":
            guessed.append(eid)
        p = math.hypot(float(fx), float(fy)) * force_scale * f
        d_mm = float(fst.dia) * len_scale
        for pid in a["pids"]:
            lc = lams[pid]
            seen_lam.add(pid)
            t_mm = lc.t_bearing * len_scale
            sigma = bearing_stress(p, d_mm, t_mm)
            fbru, mid, src = _laminate_fbru(lc, mid_allowables, per_pid_fbru, estimates)
            results.append(BearingResult(
                rivet=eid, case=str(case), pid=pid,
                laminate="PID %d %s%s" % (pid, lc.card, " '%s'" % lc.name if lc.name else ""),
                p_resultant=p, dia=d_mm, t_bearing=t_mm, sigma=sigma, fbru=fbru,
                ms=bearing_ms(fbru, sigma), mid=mid, fbru_source=src,
                method=a["method"], note=a["note"], layup=lc.layup, n_plies=len(lc.plies),
                t_total=lc.t_total * len_scale, t_core=lc.t_core * len_scale))

    # ---- warnings the user has to see for the numbers to mean anything
    for pid in sorted(seen_lam):
        lc = lams[pid]
        fbru, _, src = _laminate_fbru(lc, mid_allowables, per_pid_fbru, estimates)
        if fbru is None:
            warn.append("PID %d %s: %s" % (pid, lc.card, src))
        elif src.startswith("ESTIMATED"):
            warn.append("PID %d %s: no Fbru entered - bearing allowable %s = %.1f MPa. A test bearing "
                        "allowable is usually higher (the hole is confined), so this is normally "
                        "conservative, but it is an estimate: enter Fbru when you have one."
                        % (pid, lc.card, src, fbru))
        if lc.t_core:
            warn.append("PID %d %s: %.3f mm of core excluded from the bearing thickness (%.3f mm of "
                        "%.3f mm carries bearing). A cored joint usually needs a potted insert check "
                        "instead." % (pid, lc.card, lc.t_core * len_scale, lc.t_bearing * len_scale,
                                      lc.t_total * len_scale))
        if lc.lam.upper() in ("MEM", "BEND", "SMEAR", "SMCORE"):
            warn.append("PID %d %s: LAM=%s, so the card models a reduced stiffness, not the full "
                        "stack - confirm the ply list is the real laid-up thickness."
                        % (pid, lc.card, lc.lam))
    if no_lam:
        warn.append("%d rivet(s) had no laminate at them and were left out of this check: %s%s. They "
                    "may bear on metal, or be tied to their plate in a way this search does not follow."
                    % (len(no_lam), ", ".join(str(x) for x in no_lam[:12]),
                       " ..." if len(no_lam) > 12 else ""))
    if guessed:
        warn.append("%d rivet(s) were matched to a laminate BY DISTANCE, not by connectivity: %s%s. "
                    "Check that each one really fastens the laminate it was given."
                    % (len(guessed), ", ".join(str(x) for x in guessed[:12]),
                       " ..." if len(guessed) > 12 else ""))
    return results, lams, warn


# ----------------------------------------------------------------- reporting
REPORT_H = ["Rivet", "Load case", "Laminate", "Plies", "Layup", "t total\n[mm]", "t bearing\n[mm]",
            "D [mm]", "P [N]", "sigma brg\n[MPa]", "Fbru\n[MPa]", "MS bearing", "Result", "Fbru source", "Match"]


def report_rows(results: Sequence[BearingResult]):
    def num(v, dec=3):
        return "" if v is None else ("%.*f" % (dec, v))
    rows = []
    for r in results:
        rows.append([str(r.rivet), r.case, r.laminate, str(r.n_plies), r.layup,
                     num(r.t_total), num(r.t_bearing), num(r.dia), num(r.p_resultant, 1),
                     num(r.sigma, 2), num(r.fbru, 1),
                     "" if r.ms is None else ("no load" if math.isinf(r.ms) else "%.3f" % r.ms),
                     r.status, r.fbru_source, r.method])
    return rows


def worst(results: Sequence[BearingResult]):
    """The governing row: the lowest real margin. None when nothing could be judged."""
    real = [r for r in results if r.ms is not None and not math.isinf(r.ms)]
    return min(real, key=lambda r: r.ms) if real else None


def write_csv(path, results: Sequence[BearingResult], lams=None, warnings=()):
    import csv as _csv
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = _csv.writer(fh)
        w.writerow(["# Composite bearing margins - MS = Fbru / (P / (D * t)) - 1"])
        w.writerow(["# Fbru is an INPUT: no Nastran card carries a bearing allowable."])
        w.writerow([])
        w.writerow([h.replace("\n", " ") for h in REPORT_H])
        for row in report_rows(results):
            w.writerow(row)
        if lams:
            w.writerow([])
            w.writerow(["# Laminate cards read by pyNastran"])
            w.writerow(["PID", "Card", "Name", "LAM", "Ply", "Global ply ID", "MID", "Mat card",
                        "t", "theta [deg]", "SOUT", "E1", "Core"])
            for pid, lc in sorted(lams.items()):
                for p in lc.plies:
                    w.writerow([pid, lc.card, lc.name, lc.lam, p.index,
                                "" if p.gid is None else p.gid,
                                "" if p.mid is None else p.mid, p.mat_card,
                                p.t, p.theta, p.sout,
                                "" if p.e1 is None else p.e1, "YES" if p.is_core else ""])
        if warnings:
            w.writerow([])
            w.writerow(["# Warnings"])
            for x in warnings:
                w.writerow([x])
    return path


def text_report(results, lams, warnings, len_scale=1.0):
    """Plain-text report, for --laminate_bearing on the command line."""
    out = ["", "=" * 110,
           " COMPOSITE BEARING MARGINS   MS = Fbru / sigma - 1,   sigma = P / (D x t)",
           "=" * 110,
           " Fbru is an input: no Nastran card carries a bearing allowable, so a laminate without",
           " one is reported SKIPPED rather than guessed.",
           " Verdict reference: %s." % ("MS >= %g (project minimum)" % MS_MIN if MS_MIN > 0 else "MS >= 0"),
           ""]
    out.append(" Laminate cards read by pyNastran:")
    for pid, lc in sorted(lams.items()):
        out.append("   " + lc.describe(len_scale))
        if lc.layup:
            out.append("     structural layup: " + lc.layup)
        for p in lc.plies:
            out.append("       " + p.label)
    out.append("")
    if not results:
        out.append(" No rivet / laminate pair produced a row.")
    else:
        hdr = ["Rivet", "Case", "Laminate", "t brg", "D", "P [N]", "sigma", "Fbru", "MS brg", "Result"]
        wid = [8, 10, 24, 8, 7, 11, 10, 8, 10, 8]
        out.append(" " + " ".join(h.ljust(w) for h, w in zip(hdr, wid)))
        out.append(" " + "-" * (sum(wid) + len(wid) - 1))
        for r in sorted(results, key=lambda r: (r.ms is None, math.inf if r.ms is None else r.ms)):
            cells = [str(r.rivet), r.case[:10], r.laminate[:24],
                     "%.3f" % r.t_bearing, "%.3f" % r.dia, "%.1f" % r.p_resultant,
                     "-" if r.sigma is None else "%.2f" % r.sigma,
                     "-" if r.fbru is None else "%.1f" % r.fbru,
                     "-" if r.ms is None else ("no load" if math.isinf(r.ms) else "%.3f" % r.ms),
                     r.status]
            out.append(" " + " ".join(c.ljust(w) for c, w in zip(cells, wid)))
        g = worst(results)
        out.append("")
        out.append(" Governing: rivet %s on %s, MS = %.3f (%s)" % (g.rivet, g.laminate, g.ms, g.status)
                   if g else " Governing: none - no margin could be computed.")
    if warnings:
        out.append("")
        out.append(" Warnings:")
        for x in warnings:
            out.append("   - " + x)
    out.append("=" * 110)
    return "\n".join(out)


def sizing_report(rs: RivetSizing):
    """Plain-text report for a RivetSizing result, for --rivets_needed and the GUI panel."""
    out = ["", "=" * 86,
          " RIVETS NEEDED - BEARING ONLY   N >= P x FOS x FF x (1+MS_min) / (Fbru x D x t)",
          "=" * 86,
          " Sizes the rivet COUNT for one failure mode only: laminate bearing. Rivet shear, axial",
          " and bending are not sized here - check them separately once a rivet material is chosen.",
          " Assumes the load splits evenly across the rivets.",
          ""]
    out.append(" Inputs:")
    out.append("   total limit load  P_total   = %.1f N" % rs.p_total)
    out.append("   rivet diameter     D         = %.3f mm" % rs.dia)
    out.append("   laminate bearing t t         = %.3f mm" % rs.thickness)
    out.append("   bearing allowable  Fbru      = %.1f MPa  (entered, not estimated)" % rs.fbru)
    out.append("   FOS x fitting factor         = %.3g x %.3g = %.4g" % (rs.fos, rs.fitting_factor, rs.fos * rs.fitting_factor))
    out.append("   project reference  MS_min    = %g" % rs.ms_min)
    out.append("")
    if rs.n == 0:
        out.append(" P_total is negligible: this check alone implies NO rivets, which is not a real design")
        out.append(" answer - a joint still needs rivets for other load cases, assembly, and minimum edge")
        out.append(" / pitch rules. Enter the load this pattern must actually carry.")
    else:
        out.append(" Result:")
        out.append("   rivets required    N         = %d   (exact: %.3f, rounded up)" % (rs.n, rs.n_exact))
        out.append("   load per rivet     P_rivet   = %.1f N   (factored, split evenly over N)" % rs.p_per_rivet)
        out.append("   bearing stress     sigma     = %.2f MPa" % rs.sigma)
        out.append("   achieved margin    MS        = %.3f  (>= %.3f by construction)" % (rs.ms, rs.ms_min))
        if rs.n == 1:
            out.append("")
            out.append(" N = 1: a single rivet already clears the margin. Verify a real joint rarely uses only")
            out.append(" one fastener - check edge distance, pitch and the other failure modes before finishing.")
    out.append("=" * 86)
    return "\n".join(out)
