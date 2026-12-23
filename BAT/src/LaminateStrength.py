"""Laminate strength from the ply stack (classical laminate theory, first-ply failure), and a
prediction of how many fasteners a composite joint needs to carry a given load.

Method: the user's composite-joint methodology (NASA TM-100281 failure modes), ported here:

  Laminate strengths, first-ply failure (max-stress or Tsai-Wu) for a unit in-plane stress state in
  a frame whose x axis is the fastener load direction:
      S_xxT  tension along the load          S_xxC  compression along the load
      S_yyT  tension across the load         S_xyS  in-plane shear
  Fastener modes, per fastener carrying P_i (strip width = pitch w, edge distance e, hole D, t):
      bearing             sigma = P_i / (D t)                     vs  Fbru (entered) or S_xxC
      net tension         sigma = P_i / ((w - D) t)               vs  S_xxT
      wedge split         sigma = 2 P_i / ((2e - D) t)            vs  S_yyT
      shear-out           tau   = P_i / (2 e_so t)                vs  S_xyS   (e_so = e - D/2 if e/D < 3)
      tension + shear-out F_ts  = t/2 [(w - D) S_xxT + 2 e S_xyS] vs  P_i
      fastener shear      tau   = P_i / (n_planes pi D^2 / 4)     vs  Fsu of the fastener
  Every margin is MS = allowable / applied - 1.  Each mode is linear in P_i, so the fastener count a
  mode needs is  N = ceil(P_total * FOS * FF * (1 + MS_min) / capacity_one_fastener),  and the joint
  needs the largest N over the modes (the governing mode).  The load is assumed to split EVENLY,
  over ONE row of fasteners (each in its own strip of one pitch) - for several rows the net section
  of the first row also carries the rows behind it, which this prediction does not model.

IMPORTANT - what an estimated bearing allowable is.  S_xxC is the laminate's first-ply-failure
compressive strength.  A bearing test value (ASTM D5961, CMH-17) is normally HIGHER - the material
around a hole is confined - so using S_xxC is usually conservative, but it is an estimate, not an
allowable: an entered Fbru always wins, and every result says which one it used.

Units: MPa, mm, N.  Strengths are returned in the units of the ply strengths given (MPa).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

CRITERIA = ("Max stress", "Tsai-Wu")
STRENGTH_KEYS = ("S_xxT", "S_xxC", "S_yyT", "S_xyS")
STRENGTH_NAMES = {"S_xxT": "tension along the load", "S_xxC": "compression along the load",
                  "S_yyT": "tension across the load", "S_xyS": "in-plane shear"}


class StrengthError(Exception):
    """The laminate strength cannot be computed (a ply has no strengths, no plies...)."""


@dataclass
class PlyMaterial:
    """Orthotropic ply (MAT8) or isotropic layer (MAT1).  Strengths are positive numbers [MPa]."""
    E1: float
    E2: float
    G12: float
    nu12: float
    Xt: float
    Xc: float
    Yt: float
    Yc: float
    S: float
    name: str = ""
    iso: bool = False


@dataclass
class StrengthPly:
    theta: float          # deg
    t: float              # mm
    mat: PlyMaterial


# ---------------------------------------------------------------- materials from pyNastran cards
# [M-10] PLY STRENGTHS from MAT8 (Xt Xc Yt Yc S) / MAT1 (ST SC SS)
def material_from_card(mat, stress_scale=1.0):
    """pyNastran MAT8 / MAT1 -> PlyMaterial, or None when the card carries no strengths.
    Nastran defaults are applied: a blank Xc is Xt, a blank Yc is Yt (MAT8); for MAT1 SC = ST and the
    shear strength must be given (SS)."""
    if mat is None:
        return None
    card = getattr(mat, "type", "")
    f = lambda v: float(v) if v not in (None, "") else 0.0
    if card == "MAT8":
        xt, xc, yt, yc, s = (f(getattr(mat, a, None)) for a in ("Xt", "Xc", "Yt", "Yc", "S"))
        xc, yc = xc or xt, yc or yt
        if not (xt > 0 and xc > 0 and yt > 0 and yc > 0 and s > 0):
            return None
        e1, e2 = f(getattr(mat, "e11", None)), f(getattr(mat, "e22", None))
        g12, nu = f(getattr(mat, "g12", None)), f(getattr(mat, "nu12", None))
        if not (e1 > 0 and e2 > 0 and g12 > 0):
            return None
        k = stress_scale
        return PlyMaterial(e1 * k, e2 * k, g12 * k, nu, xt * k, xc * k, yt * k, yc * k, s * k,
                           name="MID %s MAT8" % getattr(mat, "mid", "?"))
    if card == "MAT1":
        e, nu = f(getattr(mat, "e", None)), f(getattr(mat, "nu", None))
        st, sc, ss = f(getattr(mat, "St", None)), f(getattr(mat, "Sc", None)), f(getattr(mat, "Ss", None))
        sc = sc or st
        if not (e > 0 and st > 0 and ss > 0):
            return None
        k = stress_scale
        return PlyMaterial(e * k, e * k, e * k / (2 * (1 + nu)), nu, st * k, sc * k, st * k, sc * k, ss * k,
                           name="MID %s MAT1" % getattr(mat, "mid", "?"), iso=True)
    return None


# ---------------------------------------------------------------- classical laminate theory
def _q(m):
    nu21 = m.nu12 * m.E2 / m.E1
    den = 1 - m.nu12 * nu21
    return np.array([[m.E1 / den, m.nu12 * m.E2 / den, 0.0],
                     [m.nu12 * m.E2 / den, m.E2 / den, 0.0],
                     [0.0, 0.0, m.G12]])


def _t_stress(theta):
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    return np.array([[c * c, s * s, 2 * c * s],
                     [s * s, c * c, -2 * c * s],
                     [-c * s, c * s, c * c - s * s]])


def _qbar(Q, theta):
    T = _t_stress(theta)
    R = np.diag([1.0, 1.0, 2.0])
    return np.linalg.inv(T) @ Q @ R @ T @ np.linalg.inv(R)


# [F-L06] CLASSICAL LAMINATE THEORY - A matrix, Ex/Ey/Gxy, first-ply failure (max stress / Tsai-Wu)
class Laminate:
    """In-plane (membrane) laminate: A matrix, engineering constants and first-ply-failure strengths."""

    def __init__(self, plies: List[StrengthPly]):
        if not plies:
            raise StrengthError("no plies")
        self.plies = plies
        self.t = sum(p.t for p in plies)
        if self.t <= 0:
            raise StrengthError("laminate thickness is zero")
        self.A = np.zeros((3, 3))
        for p in plies:
            self.A += _qbar(_q(p.mat), p.theta) * p.t
        self.a = np.linalg.inv(self.A)
        self.Ex = 1 / (self.t * self.a[0, 0])
        self.Ey = 1 / (self.t * self.a[1, 1])
        self.Gxy = 1 / (self.t * self.a[2, 2])
        self.nuxy = -self.a[0, 1] / self.a[0, 0]
        self._cache = {}

    def first_ply_factor(self, nvec, crit="Max stress"):
        """Load factor at first ply failure for the running load nvec [N/mm] -> (factor, ply index)."""
        eps = self.a @ nvec
        lam, worst = math.inf, None
        for i, p in enumerate(self.plies):
            m = p.mat
            e12 = _t_stress(p.theta) @ (np.diag([1.0, 1.0, 0.5]) @ eps)
            e12[2] *= 2
            s1, s2, t12 = _q(m) @ e12
            if crit == "Tsai-Wu":
                F1, F2 = 1 / m.Xt - 1 / m.Xc, 1 / m.Yt - 1 / m.Yc
                F11, F22, F66 = 1 / (m.Xt * m.Xc), 1 / (m.Yt * m.Yc), 1 / m.S ** 2
                F12 = -0.5 * math.sqrt(F11 * F22)
                a = F11 * s1 ** 2 + F22 * s2 ** 2 + F66 * t12 ** 2 + 2 * F12 * s1 * s2
                b = F1 * s1 + F2 * s2
                if a > 1e-30:
                    L = (-b + math.sqrt(b * b + 4 * a)) / (2 * a)
                elif b > 1e-30:
                    L = 1 / b
                else:
                    L = math.inf
            else:
                L = math.inf
                for sv, pos, neg in ((s1, m.Xt, m.Xc), (s2, m.Yt, m.Yc), (t12, m.S, m.S)):
                    if sv > 1e-12:
                        L = min(L, pos / sv)
                    elif sv < -1e-12:
                        L = min(L, neg / -sv)
            if L < lam:
                lam, worst = L, i
        return lam, worst

    # [F-L07] LAMINATE STRENGTHS S_xxT, S_xxC, S_yyT, S_xyS along a load direction
    def strengths(self, phi=0.0, crit="Max stress"):
        """Laminate strengths [MPa] in a frame with x along phi [deg]."""
        key = (round(phi % 180.0, 3), crit)
        if key in self._cache:
            return self._cache[key]
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        uni = lambda cc, ss, cs: np.array([cc, ss, cs]) * self.t      # unit stress -> running load
        nx, ny = uni(c * c, s * s, c * s), uni(s * s, c * c, -c * s)
        nxy = uni(-2 * c * s, 2 * c * s, c * c - s * s)
        out = dict(S_xxT=self.first_ply_factor(nx, crit)[0],
                   S_xxC=self.first_ply_factor(-nx, crit)[0],
                   S_yyT=self.first_ply_factor(ny, crit)[0],
                   S_xyS=min(self.first_ply_factor(nxy, crit)[0], self.first_ply_factor(-nxy, crit)[0]))
        self._cache[key] = out
        return out

    def worst_strengths(self, crit="Max stress", step=5.0):
        """Each strength at its WORST in-plane direction (0..180 deg) -> (dict, dict of angles).
        Used when the fastener load direction relative to the laminate axes is not known: the
        envelope is conservative for every direction."""
        best = {k: (math.inf, 0.0) for k in STRENGTH_KEYS}
        n = int(round(180.0 / step))
        for i in range(n):
            phi = i * step
            for k, v in self.strengths(phi, crit).items():
                if v < best[k][0]:
                    best[k] = (v, phi)
        return {k: v[0] for k, v in best.items()}, {k: v[1] for k, v in best.items()}


@dataclass
class LaminateStrength:
    """Result of laminate_strength(): the numbers and how they were obtained."""
    S: Dict[str, float]              # S_xxT, S_xxC, S_yyT, S_xyS [MPa]
    angle: Dict[str, float]          # direction each strength was taken at [deg]
    t: float                         # thickness the strengths apply to [mm] (structural plies)
    Ex: float
    Ey: float
    Gxy: float
    crit: str
    direction: str                   # 'worst direction' or 'phi = 30 deg'
    n_plies: int
    excluded: int = 0                # core plies left out

    @property
    def fbru_estimate(self):
        """Bearing allowable estimate = S_xxC (first-ply compressive strength along the load)."""
        return self.S["S_xxC"]

    def describe(self):
        return ("CLT %s, %s: S_xxT %.0f  S_xxC %.0f  S_yyT %.0f  S_xyS %.0f MPa  (Ex %.0f MPa, t %.3f mm)"
                % (self.crit, self.direction, self.S["S_xxT"], self.S["S_xxC"], self.S["S_yyT"],
                   self.S["S_xyS"], self.Ex, self.t))


def laminate_strength(plies: List[StrengthPly], crit="Max stress", phi=None, excluded=0):
    """plies -> LaminateStrength.  phi=None: each strength at its worst direction (conservative)."""
    lam = Laminate(plies)
    if phi is None:
        S, ang = lam.worst_strengths(crit)
        direction = "worst direction"
    else:
        S = lam.strengths(phi, crit); ang = {k: float(phi) for k in STRENGTH_KEYS}
        direction = "load at %g deg" % phi
    return LaminateStrength(S=S, angle=ang, t=lam.t, Ex=lam.Ex, Ey=lam.Ey, Gxy=lam.Gxy, crit=crit,
                            direction=direction, n_plies=len(plies), excluded=excluded)


# ---------------------------------------------------------------- fastener-count prediction
@dataclass
class ModeResult:
    mode: str
    formula: str
    allowable: Optional[float]       # MPa (or N for tension + shear-out)
    capacity: Optional[float]        # N one fastener can carry in this mode at MS = 0
    n_needed: Optional[int]          # fasteners this mode alone needs (None = mode not checked)
    applied: Optional[float] = None  # at the chosen N: stress [MPa] (or force [N])
    ms: Optional[float] = None       # at the chosen N
    note: str = ""


@dataclass
class FastenerPrediction:
    n: int                           # fasteners required (largest over the modes)
    governing: str
    p_total: float
    p_factored: float
    p_per_fastener: float            # factored, at n
    dia: float
    t: float
    pitch: float
    edge: float
    fos: float
    ff: float
    ms_min: float
    modes: List[ModeResult] = field(default_factory=list)
    fbru_source: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def row_width(self):
        """Width of joint one single row of n fasteners needs: n strips of one pitch each."""
        return self.n * self.pitch


# [F-L08] FASTENERS NEEDED - 5 laminate modes + fastener shear, N = ceil(P*FOS*FF*(1+MS_min)/capacity)
def predict_fasteners(p_total, dia, t, strengths: Dict[str, float], *, fbru=None, fsu=None, n_planes=1,
                      pitch=None, edge=None, fos=1.5, ff=1.15, ms_min=0.0):
    """How many fasteners of diameter `dia` carry the total LIMIT load `p_total` [N] into a laminate of
    thickness `t` [mm] with laminate strengths `strengths` (S_xxT, S_xxC, S_yyT, S_xyS, MPa).

    fbru  : entered bearing allowable [MPa]; None -> S_xxC is used as the estimate (and said so)
    fsu   : fastener shear strength [MPa]; None -> the fastener itself is not sized
    pitch : fastener spacing = strip width per fastener [mm]   (default 4 D)
    edge  : edge distance from the hole centre, along the load [mm]   (default 3 D)
    """
    if not dia or dia <= 0 or not t or t <= 0:
        raise StrengthError("Fastener diameter and laminate thickness must be positive.")
    if p_total is None or p_total < 0:
        raise StrengthError("Total load must be zero or positive.")
    w = float(pitch) if pitch else 4.0 * dia
    e = float(edge) if edge else 3.0 * dia
    notes = []
    if w <= dia:
        raise StrengthError("Pitch %.3g mm must be larger than the hole diameter %.3g mm." % (w, dia))
    if 2 * e <= dia:
        raise StrengthError("Edge distance %.3g mm is less than half the hole diameter." % e)
    if w < 4 * dia:
        notes.append("pitch %.2g D is below the usual 4 D minimum for composites" % (w / dia))
    if e < 3 * dia:
        notes.append("edge distance %.2g D is below the usual 3 D minimum for composites" % (e / dia))
    S = strengths
    if fbru and fbru > 0:
        f_brg, src = float(fbru), "entered Fbru"
    else:
        f_brg, src = S["S_xxC"], "ESTIMATED = laminate S_xxC (CLT first-ply failure) - no Fbru entered"
    modes = [
        ModeResult("Bearing", "P/(D t)", f_brg, f_brg * dia * t, None),
        ModeResult("Net tension", "P/((w-D) t)", S["S_xxT"], S["S_xxT"] * (w - dia) * t, None),
        ModeResult("Wedge split", "2P/((2e-D) t)", S["S_yyT"], S["S_yyT"] * (2 * e - dia) * t / 2, None),
        # shear-out length: e - D/2 when e/D < 3 (the methodology's 'Auto' rule), else e
        ModeResult("Shear-out", "P/(2 e_so t), e_so=%s" % ("e-D/2" if e / dia < 3 else "e"), S["S_xyS"],
                   S["S_xyS"] * 2 * (e - dia / 2 if e / dia < 3 else e) * t, None),
        ModeResult("Tension + shear-out", "t/2 [(w-D) S_xxT + 2e S_xyS]", None,
                   t / 2 * ((w - dia) * S["S_xxT"] + 2 * e * S["S_xyS"]), None),
    ]
    if fsu and fsu > 0:
        a_sh = n_planes * math.pi * dia ** 2 / 4
        modes.append(ModeResult("Fastener shear", "P/(n_planes pi D^2/4)", float(fsu), float(fsu) * a_sh, None,
                                note="%d shear plane(s)" % n_planes))
    else:
        notes.append("fastener shear NOT sized - no fastener material (Fsu) given")
    f = float(fos) * float(ff)
    p_fac = float(p_total) * f
    m = max(0.0, float(ms_min or 0.0))
    for md in modes:
        md.n_needed = 0 if p_fac <= 1e-9 else max(1, math.ceil(p_fac * (1 + m) / md.capacity * (1 - 1e-9)))
    n = max(md.n_needed for md in modes)
    gov = max(modes, key=lambda md: (md.n_needed, -md.capacity)).mode if n else "-"
    p_i = p_fac / n if n else 0.0
    for md in modes:
        md.ms = (md.capacity / p_i - 1.0) if p_i > 0 else math.inf
        if md.mode == "Tension + shear-out":
            md.applied = p_i
        else:
            md.applied = md.allowable * p_i / md.capacity if md.allowable else None
    return FastenerPrediction(n=n, governing=gov, p_total=float(p_total), p_factored=p_fac, p_per_fastener=p_i,
                              dia=float(dia), t=float(t), pitch=w, edge=e, fos=float(fos), ff=float(ff), ms_min=m,
                              modes=modes, fbru_source=src, notes=notes)


def prediction_report(pr: FastenerPrediction, ls: Optional[LaminateStrength] = None):
    """Plain-text report, for the command line and the CSV / clipboard."""
    o = ["", "=" * 96, " FASTENERS NEEDED - composite joint, five laminate modes + fastener shear", "=" * 96]
    if ls is not None:
        o.append(" Laminate strength (" + ls.describe() + ")")
    o += [" Inputs:  P_total %.1f N   D %.3g mm   t %.3g mm   pitch %.3g mm (%.2g D)   edge %.3g mm (%.2g D)"
          % (pr.p_total, pr.dia, pr.t, pr.pitch, pr.pitch / pr.dia, pr.edge, pr.edge / pr.dia),
          "          FOS x FF = %.3g x %.3g    MS_min %g    bearing allowable: %s"
          % (pr.fos, pr.ff, pr.ms_min, pr.fbru_source), ""]
    o.append(" %-21s %-30s %10s %12s %9s %10s" % ("Mode", "Formula", "Allowable", "Cap./fast.", "N needed", "MS at N"))
    o.append(" " + "-" * 94)
    for md in pr.modes:
        o.append(" %-21s %-30s %10s %10.1f N %9s %10s" % (
            md.mode, md.formula, "-" if md.allowable is None else "%.1f MPa" % md.allowable, md.capacity,
            md.n_needed, "-" if md.ms is None or math.isinf(md.ms) else "%.3f" % md.ms))
    o.append("")
    if pr.n == 0:
        o.append(" Total load is negligible: no fastener count follows from it.")
    else:
        o.append(" RESULT: %d fastener(s), governed by %s.  Factored load per fastener %.1f N (even split)."
                 % (pr.n, pr.governing.upper(), pr.p_per_fastener))
        o.append("         One row of %d at pitch %.3g mm needs a joint width of about %.1f mm."
                 % (pr.n, pr.pitch, pr.row_width))
    for n in pr.notes:
        o.append(" NOTE: " + n)
    o.append(" Even load split assumed; laminate strengths are first-ply-failure estimates (CLT), not test allowables.")
    o.append("=" * 96)
    return "\n".join(o)
