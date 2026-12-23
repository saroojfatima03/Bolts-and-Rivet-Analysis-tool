"""Composite laminate analysis (classical laminate theory, CLT).

In-plane running loads and moments, thermal and moisture residual stresses, first-ply failure
(Tsai-Wu and maximum stress) and simply supported, specially orthotropic panel buckling under
Nx / Ny compression.

Needs only numpy (matplotlib for plot_laminate).  Units must be consistent; the BAT rivet tab
uses SI-mm: MPa, mm, N/mm, N-mm/mm.
"""
import math
import re

import numpy as np


class InputError(ValueError):
    pass


# Indicative ply properties [MPa, mm, 1/K]. Not certified allowables: verify against the material datasheet.
PLY_LIBRARY = {
    "T300/5208 carbon/epoxy": dict(E1=181000, E2=10300, G12=7170, nu12=0.28, tply=0.127,
                                   Xt=1500, Xc=1500, Yt=40, Yc=246, S=68,
                                   alpha1=0.02e-6, alpha2=22.5e-6, beta1=0.0, beta2=0.6),
    "AS4/3501-6 carbon/epoxy": dict(E1=142000, E2=10300, G12=7200, nu12=0.27, tply=0.13,
                                    Xt=2280, Xc=1440, Yt=57, Yc=228, S=71,
                                    alpha1=-0.9e-6, alpha2=27.0e-6, beta1=0.0, beta2=0.2),
    "IM7/8552 carbon/epoxy": dict(E1=161000, E2=11380, G12=5170, nu12=0.32, tply=0.131,
                                  Xt=2560, Xc=1590, Yt=73, Yc=185, S=90,
                                  alpha1=-0.1e-6, alpha2=31.0e-6, beta1=0.0, beta2=0.5),
    "E-glass/epoxy": dict(E1=38600, E2=8270, G12=4140, nu12=0.26, tply=0.125,
                          Xt=1062, Xc=610, Yt=31, Yc=118, S=72,
                          alpha1=8.6e-6, alpha2=22.1e-6, beta1=0.0, beta2=0.6),
    # CBD = carbon bi-directional (woven fabric): one "ply" is the whole woven layer, so E1 ~ E2 and
    # the 0/90 fibres are already in it.  A fabric layer is usually written as a single 0 ply.
    "CBD carbon fabric 3k plain weave/epoxy": dict(E1=70000, E2=68000, G12=5000, nu12=0.05, tply=0.22,
                                                   Xt=860, Xc=720, Yt=840, Yc=700, S=105,
                                                   alpha1=2.1e-6, alpha2=2.3e-6, beta1=0.0, beta2=0.1),
    "CBD carbon fabric 5HS/epoxy": dict(E1=63000, E2=61000, G12=4600, nu12=0.06, tply=0.28,
                                        Xt=800, Xc=680, Yt=780, Yc=660, S=98,
                                        alpha1=2.4e-6, alpha2=2.6e-6, beta1=0.0, beta2=0.1),
    "UD carbon tape T700/epoxy": dict(E1=135000, E2=8900, G12=4900, nu12=0.30, tply=0.25,
                                      Xt=2200, Xc=1200, Yt=50, Yc=200, S=80,
                                      alpha1=-0.3e-6, alpha2=28.0e-6, beta1=0.0, beta2=0.4),
    "UD carbon tape M21/T800/epoxy": dict(E1=154000, E2=8500, G12=4200, nu12=0.35, tply=0.184,
                                          Xt=2720, Xc=1480, Yt=64, Yc=232, S=96,
                                          alpha1=-0.2e-6, alpha2=30.0e-6, beta1=0.0, beta2=0.4),
}
# Honeycomb and foam cores are NOT laminate plies: they carry no in-plane load and no fastener
# bearing.  They belong in the layer table as a core layer with its own (very low) allowables -
# see CORE_LIBRARY in the tool - and must never be given a layup or counted as bearing material.
PLY_KEYS = ("E1", "E2", "G12", "nu12", "Xt", "Xc", "Yt", "Yc", "S", "alpha1", "alpha2", "beta1", "beta2")


def _num(q):
    try:
        return float(q)
    except ValueError:
        return float('nan')


def parse_layup(s):
    """'[0/45/-45/90]2s', '[0/+-45/90]s', '0/90/90/0', '[0_2/90]s'  ->  array of ply angles (deg)."""
    s0 = str(s).strip().replace(' ', '').replace('±', '+-')
    bad = InputError('Layup "%s" not understood.  Example: [0/45/-45/90]s' % s0)
    m = re.match(r'^\[([^\]]*)\](\d*)([sS]?)$', s0)
    if m:
        tk = [m.group(1), m.group(2), m.group(3)]
    else:
        m = re.match(r'^([^\[\]]*?)([sS]?)$', s0)
        tk = [m.group(1), '', m.group(2)] if m else ['', '', '']
    ang = []
    for q in re.split(r'[/,]+', tk[0]):
        nrep = 1
        u = re.match(r'^(.*)_(\d+)$', q)
        if u:
            q, nrep = u.group(1), int(u.group(2))
        if q.startswith('+-') or q.startswith('-+'):
            v = _num(q[2:])
            vv = [v, -v] if q.startswith('+-') else [-v, v]
        else:
            vv = [_num(q)]
        if not q or any(math.isnan(x) for x in vv):
            raise bad
        ang += vv * nrep
    if tk[1]:
        ang = ang * int(tk[1])
    if tk[2]:
        ang = ang + ang[::-1]
    if not ang or len(ang) > 400:
        raise bad
    return np.array(ang, dtype=float)


def laminate(layup, E1, E2, G12, nu12, tply, Xt, Xc, Yt, Yc, S,
             Nx=0.0, Ny=0.0, Nxy=0.0, Mx=0.0, My=0.0, Mxy=0.0,
             dT=0.0, alpha1=0.0, alpha2=0.0, dC=0.0, beta1=0.0, beta2=0.0,
             a=None, b=None, FSu=1.5):
    """Run the laminate analysis.

    layup            layup string, plies listed from z = -h/2 upward
    E1, E2, G12      ply moduli (stress units, e.g. psi or MPa)
    nu12, tply       major Poisson ratio, cured ply thickness (a number, or a list with one value per ply)
    Xt Xc Yt Yc S    ply strengths (positive numbers, stress units)
    N*, M*           running loads / moments at limit (tension positive)
    dT, alpha1/2     temperature change and ply expansion coefficients (1/deg, not 1e-6/deg)
    dC, beta1/2      moisture change as a fraction (0.01 = 1 %), ply swelling coefficients
    a, b             panel length along x and width along y (for buckling; None skips it)
    FSu              ultimate factor of safety

    Returns a dict with ABD matrices, strains/curvatures, per-ply strength ratios,
    effective moduli, buckling load factor and margins of safety (MS = R / FSu - 1).
    """
    al = np.array([alpha1, alpha2, 0.0])
    be = np.array([beta1, beta2, 0.0])
    tp = np.atleast_1d(np.asarray(tply, dtype=float))         # one thickness, or one per ply (e.g. from a PCOMP)
    if min(E1, E2, G12, float(tp.min())) <= 0:
        raise InputError('E1, E2, G12 and the ply thickness must be positive.')
    if min(Xt, Xc, Yt, Yc, S) <= 0:
        raise InputError('Ply strengths Xt, Xc, Yt, Yc and S must be positive.')
    if nu12 >= math.sqrt(E1 / E2):
        raise InputError('Poisson ratio nu12 is too large for E1 and E2.')
    if all(x == 0 for x in (Nx, Ny, Nxy, Mx, My, Mxy)):
        raise InputError('Enter at least one running load or moment.')

    ang = parse_layup(layup)
    n = ang.size
    if tp.size == 1:
        tp = np.full(n, tp[0])
    elif tp.size != n:
        raise InputError('%d ply thicknesses given for %d plies.' % (tp.size, n))
    h = float(tp.sum())

    # ply stiffness in material axes
    n21 = nu12 * E2 / E1
    dn = 1 - nu12 * n21
    Q = np.array([[E1 / dn, nu12 * E2 / dn, 0],
                  [nu12 * E2 / dn, E2 / dn, 0],
                  [0, 0, G12]])

    # ABD and residual (thermal + moisture) force / moment resultants
    z = np.concatenate([[0.0], np.cumsum(tp)]) - h / 2
    A = np.zeros((3, 3)); B = np.zeros((3, 3)); D = np.zeros((3, 3))
    NR = np.zeros(3); MR = np.zeros(3)
    Tm = []
    free = al * dT + be * dC                                  # free strain, material axes
    for k in range(n):
        c, s = math.cos(math.radians(ang[k])), math.sin(math.radians(ang[k]))
        Te = np.array([[c ** 2, s ** 2, s * c],
                       [s ** 2, c ** 2, -s * c],
                       [-2 * s * c, 2 * s * c, c ** 2 - s ** 2]])   # strain, x-y to 1-2
        Tm.append(Te)
        Qb = Te.T @ Q @ Te
        ef = np.linalg.solve(Te, free)                        # free strain in x-y
        A += Qb * (z[k + 1] - z[k])
        B += Qb * (z[k + 1] ** 2 - z[k] ** 2) / 2
        D += Qb * (z[k + 1] ** 3 - z[k] ** 3) / 3
        NR += Qb @ ef * (z[k + 1] - z[k])
        MR += Qb @ ef * (z[k + 1] ** 2 - z[k] ** 2) / 2
    ABD = np.block([[A, B], [B, D]])
    em = np.linalg.solve(ABD, np.array([Nx, Ny, Nxy, Mx, My, Mxy]))   # mechanical
    er = np.linalg.solve(ABD, np.concatenate([NR, MR]))               # residual

    # Tsai-Wu coefficients
    F1, F2 = 1 / Xt - 1 / Xc, 1 / Yt - 1 / Yc
    F11, F22, F66 = 1 / (Xt * Xc), 1 / (Yt * Yc), 1 / S ** 2
    F12 = -0.5 * math.sqrt(F11 * F22)
    Fq = np.array([[F11, F12, 0], [F12, F22, 0], [0, 0, F66]])
    Fl = np.array([F1, F2, 0.0])

    # first-ply failure: strength ratio R on the mechanical load, residual held fixed,
    # checked at the bottom and top surface of every ply
    Rtw = np.full(n, np.inf)
    Rms = np.full(n, np.inf)
    mode = [''] * n
    md = ['fiber', 'transverse', 'shear']
    lim = np.array([[Xt, Yt, S], [Xc, Yc, S]])
    for k in range(n):
        Te = Tm[k]
        for zz in (z[k], z[k + 1]):
            sm = Q @ (Te @ (em[:3] + zz * em[3:]))            # mechanical ply stress, 1-2
            sr = Q @ (Te @ (er[:3] + zz * er[3:]) - free)     # residual ply stress, 1-2
            # Tsai-Wu: aa R^2 + bq R + cq = 0
            aa = sm @ Fq @ sm
            bq = 2 * sm @ Fq @ sr + Fl @ sm
            cq = sr @ Fq @ sr + Fl @ sr - 1
            if cq >= 0:
                Rq = 0.0
            elif aa > 0:
                Rq = (-bq + math.sqrt(bq ** 2 - 4 * aa * cq)) / (2 * aa)
            elif bq > 0:
                Rq = -cq / bq
            else:
                Rq = math.inf
            Rtw[k] = min(Rtw[k], Rq)
            # maximum stress
            rr = np.full(3, np.inf)
            for j in range(3):
                if j == 2:
                    rr[j] = (S - np.sign(sm[2]) * sr[2]) / max(abs(sm[2]), np.finfo(float).eps)
                elif sm[j] > 0:
                    rr[j] = (lim[0, j] - sr[j]) / sm[j]
                elif sm[j] < 0:
                    rr[j] = (-lim[1, j] - sr[j]) / sm[j]
            rr = np.maximum(rr, 0)
            j = int(np.argmin(rr))
            if rr[j] < Rms[k]:
                Rms[k] = rr[j]
                mode[k] = md[j] + (' compr.' if j < 2 and sm[j] < 0 else '')
    kt, km = int(np.argmin(Rtw)), int(np.argmin(Rms))
    Rt, Rm = Rtw[kt], Rms[km]

    # panel buckling, simply supported, specially orthotropic, compression Nx, Ny
    lam = math.inf
    if a and b and (Nx < 0 or Ny < 0):
        for mm in range(1, 13):
            for nn in range(1, 13):
                den = (mm / a) ** 2 * (-Nx) + (nn / b) ** 2 * (-Ny)
                if den <= 0:
                    continue
                num = math.pi ** 2 * (D[0, 0] * (mm / a) ** 4
                                      + 2 * (D[0, 1] + 2 * D[2, 2]) * (mm / a) ** 2 * (nn / b) ** 2
                                      + D[1, 1] * (nn / b) ** 4)
                lam = min(lam, num / den)
    msb = lam / FSu - 1 if math.isfinite(lam) else math.nan

    ai = np.linalg.inv(A)
    return {
        'ang': ang, 'h': h, 'z': z, 'A': A, 'B': B, 'D': D, 'ABD': ABD,
        'strain0': em[:3], 'curvature': em[3:], 'residual_strain0': er[:3], 'residual_curvature': er[3:],
        'Ex': 1 / (h * ai[0, 0]), 'Ey': 1 / (h * ai[1, 1]), 'Gxy': 1 / (h * ai[2, 2]),
        'nuxy': -ai[0, 1] / ai[0, 0],
        'Rtw': Rtw, 'Rms': Rms, 'mode': mode,
        'critical_tsai_wu': (kt + 1, ang[kt], Rt), 'critical_max_stress': (km + 1, ang[km], mode[km], Rm),
        'buckling_factor': lam, 'FSu': FSu,
        'MS_tsai_wu': Rt / FSu - 1, 'MS_max_stress': Rm / FSu - 1, 'MS_buckling': msb,
        'unsymmetric': bool(np.any(np.abs(B) > 1e-9 * np.max(np.abs(A)) * h)),
    }


def laminate_strength_dir(layup, E1, E2, G12, nu12, tply, Xt, Xc, Yt, Yc, S, theta=0.0, compressive=True,
                          degrade=0.01, **_):
    """Uniaxial laminate strength (stress, e.g. MPa) along `theta` (deg from the laminate x axis), by progressive
    ply discount: a ply that fails in the matrix (transverse / shear, max stress) keeps 1 % of E2 and G12;
    the first FIBRE failure is the laminate ultimate.  Returns (strength, ply index, ply angle)."""
    ang = parse_layup(layup); n = ang.size
    tp = np.atleast_1d(np.asarray(tply, dtype=float))
    tp = np.full(n, tp[0]) if tp.size == 1 else tp
    if tp.size != n:
        raise InputError('%d ply thicknesses given for %d plies.' % (tp.size, n))
    h = float(tp.sum()); z = np.concatenate([[0.0], np.cumsum(tp)]) - h / 2
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    N = (-1.0 if compressive else 1.0) * np.array([c * c, s * s, c * s, 0.0, 0.0, 0.0])   # unit stress resultant along theta
    Tm = []
    for a in ang:
        cc, ss = math.cos(math.radians(a)), math.sin(math.radians(a))
        Tm.append(np.array([[cc ** 2, ss ** 2, ss * cc], [ss ** 2, cc ** 2, -ss * cc], [-2 * ss * cc, 2 * ss * cc, cc ** 2 - ss ** 2]]))
    cracked = np.zeros(n, bool); R = math.inf; Rmax = 0.0
    for _it in range(n + 1):
        A = np.zeros((3, 3)); B = np.zeros((3, 3)); D = np.zeros((3, 3)); Qs = []
        for k in range(n):
            f = degrade if cracked[k] else 1.0
            e2, g12, nu = E2 * f, G12 * f, nu12 * f
            dn = 1 - nu * nu * e2 / E1
            Q = np.array([[E1 / dn, nu * e2 / dn, 0], [nu * e2 / dn, e2 / dn, 0], [0, 0, g12]]); Qs.append(Q)
            Qb = Tm[k].T @ Q @ Tm[k]
            A += Qb * (z[k + 1] - z[k]); B += Qb * (z[k + 1] ** 2 - z[k] ** 2) / 2; D += Qb * (z[k + 1] ** 3 - z[k] ** 3) / 3
        e = np.linalg.solve(np.block([[A, B], [B, D]]), N)
        best = (math.inf, None, None)
        for k in range(n):
            for zz in (z[k], z[k + 1]):
                sg = Qs[k] @ (Tm[k] @ (e[:3] + zz * e[3:]))
                cand = [(Xc / -sg[0] if sg[0] < 0 else Xt / sg[0] if sg[0] > 0 else math.inf, 'fiber')]
                if not cracked[k]:
                    cand.append((Yc / -sg[1] if sg[1] < 0 else Yt / sg[1] if sg[1] > 0 else math.inf, 'matrix'))
                    cand.append((S / abs(sg[2]) if sg[2] else math.inf, 'matrix'))
                for r_, md in cand:
                    if r_ < best[0]: best = (r_, k, md)
        R, k, md = best
        if k is None or md == 'fiber':
            R = max(R, Rmax); break                # a cascade at a lower load fails at the load that started it
        cracked[k] = True; Rmax = max(Rmax, R)
        if cracked.all():                            # no intact ply left: matrix-dominated failure
            R = Rmax; break
    return (R / h if math.isfinite(R) else math.inf), k, (float(ang[k]) if k is not None else None)


def bearing_estimate(layup, ply, tply, theta=None, k_bru=1.5, k_bry=0.75):
    """Estimated laminate bearing allowables (same stress units as the ply data).
       Fbru = k_bru x laminate compression strength along the bearing direction (fibre failure, ply discount);
       Fbry = k_bry x Fbru (2 % offset bearing yield).  theta=None -> worst direction 0..180 deg (step 7.5).
    Indicative only: k_bru, k_bry must be calibrated against bearing tests (e.g. ASTM D5961) of the laminate."""
    dirs = [theta] if theta is not None else [7.5 * i for i in range(24)]
    best = None
    for th in dirs:
        fc = laminate_strength_dir(layup, tply=tply, theta=th, **{k: ply[k] for k in ('E1', 'E2', 'G12', 'nu12', 'Xt', 'Xc', 'Yt', 'Yc', 'S')})[0]
        if best is None or fc < best[0]: best = (fc, th)
    fc, th = best
    return dict(Fcu=fc, theta=th, Fbru=k_bru * fc, Fbry=k_bry * k_bru * fc)


def plot_laminate(r, ax=None, title=None):
    """Bar chart of per-ply strength ratios."""
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.gca()
    npl = r['ang'].size
    cap = 5 * r['FSu']
    x = np.arange(1, npl + 1)
    w = 0.4
    b1 = ax.bar(x - w / 2, np.minimum(r['Rtw'], cap), w, color='#0072BD')
    b2 = ax.bar(x + w / 2, np.minimum(r['Rms'], cap), w, color='#D95319')
    ln = ax.axhline(r['FSu'], linestyle='-.', color='#A2142F', linewidth=1.5)
    if npl <= 32:
        ax.set_xticks(x)
        ax.set_xticklabels(['%g' % a for a in r['ang']], fontsize=8 if npl > 16 else 10)
    ax.set_xlim(0.4, npl + 0.6)
    ax.set_ylim(0, 1.1 * cap)
    ax.set_xlabel('Ply angle (deg), bottom to top')
    ax.set_ylabel('Strength ratio R at limit')
    ax.set_title(title or r'First-Ply Strength Ratios (capped at 5 FS$_u$)')
    ax.legend([b1, b2, ln], ['Tsai-Wu', 'Max stress', r'FS$_u$'], loc='upper right')
    return ax


if __name__ == '__main__':
    # T300/5208 carbon/epoxy, English units (psi, in, lbf/in)
    r = laminate('[0/45/-45/90]2s', E1=26.25e6, E2=1.49e6, G12=1.04e6, nu12=0.28, tply=0.005,
                 Xt=217.6e3, Xc=217.6e3, Yt=5.8e3, Yc=35.7e3, S=9.86e3,
                 Nx=1500, Nxy=300, dT=0, alpha1=0.011e-6, alpha2=12.5e-6, beta2=0.6,
                 a=20, b=6, FSu=1.5)
    print('Plies / h          : %d / %.4g in' % (r['ang'].size, r['h']))
    print('Ex / Ey / Gxy (msi): %.3g / %.3g / %.3g' % (r['Ex'] / 1e6, r['Ey'] / 1e6, r['Gxy'] / 1e6))
    print('nu xy              : %.3f' % r['nuxy'])
    print('Strain ex/ey/gxy   : %.0f / %.0f / %.0f microstrain' % tuple(r['strain0'] * 1e6))
    print('Critical Tsai-Wu   : ply %d (%g deg) R %.3g' % r['critical_tsai_wu'])
    print('Critical max stress: ply %d (%g deg) %s, R %.3g' % r['critical_max_stress'])
    print('MS Tsai-Wu / max stress / buckling: %.3f / %.3f / %s'
          % (r['MS_tsai_wu'], r['MS_max_stress'], r['MS_buckling']))
