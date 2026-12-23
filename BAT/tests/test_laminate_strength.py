"""Checks for src/LaminateStrength.py (CLT first-ply-failure laminate strength + fastener-count
prediction) and its use by src/PyNastranLaminate.py.

Reference values come from hand calculation and from the user's composite-joint methodology code
(identical results for these laminates, verified when the module was ported).

Run from BAT/BAT:   ../../.venv/Scripts/python.exe tests/test_laminate_strength.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.dirname(HERE)
sys.path.insert(0, HOME); os.chdir(HOME)

from src import LaminateStrength as LS      # noqa: E402
import src.PyNastranLaminate as pnl         # noqa: E402

fails = []
def check(name, got, want, tol=1e-6):
    ok = (got == want) if isinstance(want, (str, bool)) or want is None else abs(got - want) <= tol * max(1.0, abs(want))
    print("%-4s %-60s got %s  want %s" % ("ok" if ok else "FAIL", name, got, want))
    if not ok: fails.append(name)


# ---- CBD woven fabric, the methodology's own example material (E1 = E2): [0_6]s, 0.30 mm plies
CBD = LS.PlyMaterial(58000, 58000, 4000, 0.05, 600, 550, 600, 550, 90, name="CBD_woven")
lam = LS.Laminate([LS.StrengthPly(0.0, 0.30, CBD) for _ in range(12)])
s0 = lam.strengths(0.0)
check("CBD [0_6]s  t", lam.t, 3.6)
check("CBD [0_6]s  Ex = E1 (all plies 0 deg)", lam.Ex, 58000.0, 1e-9)
check("CBD [0_6]s  S_xxT = Xt", s0["S_xxT"], 600.0)
check("CBD [0_6]s  S_xxC = Xc", s0["S_xxC"], 550.0)
check("CBD [0_6]s  S_yyT = Yt", s0["S_yyT"], 600.0)
check("CBD [0_6]s  S_xyS = S", s0["S_xyS"], 90.0)
check("CBD [0_6]s  S_xxC at 30 deg, max stress (methodology 207.85)", lam.strengths(30.0)["S_xxC"], 207.846, 1e-5)
check("CBD [0_6]s  S_xxC at 30 deg, Tsai-Wu (methodology 199.07)", lam.strengths(30.0, "Tsai-Wu")["S_xxC"], 199.07, 1e-4)
worst, ang = lam.worst_strengths()
check("CBD worst direction S_xxC <= every direction", worst["S_xxC"] <= min(lam.strengths(a)["S_xxC"] for a in range(0, 180, 15)) + 1e-9, True)

# ---- isotropic layer: strengths equal the material's own, in every direction
AL = LS.PlyMaterial(71000, 71000, 71000 / 2.66, 0.33, 524, 517, 524, 517, 317, iso=True)
li = LS.Laminate([LS.StrengthPly(0.0, 2.0, AL)])
for phi in (0, 90):
    s = li.strengths(phi)
    check("isotropic S_xxT at %d deg = Ftu" % phi, s["S_xxT"], 524.0)
    check("isotropic S_xyS at %d deg = Fsu" % phi, s["S_xyS"], 317.0)
# Max stress works in the layer's own axes, so off-axis it is NOT invariant even for an isotropic
# layer: uniaxial sigma at 37 deg -> sigma1 = s c^2, sigma2 = s s^2, tau12 = s s c, and the lowest
# of Xt/c^2, Yt/s^2, S/(s c) governs.  Same behaviour as the methodology code.
c, sn = math.cos(math.radians(37)), math.sin(math.radians(37))
check("isotropic S_xxT at 37 deg = min(Xt/c^2, Yt/s^2, S/(s c))", li.strengths(37)["S_xxT"],
      min(524 / c ** 2, 524 / sn ** 2, 317 / (sn * c)))

# ---- T300 quasi-isotropic [0/45/-45/90]2s (methodology: S_xxC 465.90 max stress, 460.06 Tsai-Wu)
T300 = LS.PlyMaterial(135000, 10000, 5000, 0.30, 1500, 1200, 50, 250, 70)
qi = LS.Laminate([LS.StrengthPly(a, 0.125, T300) for a in [0, 45, -45, 90] * 2 + [90, -45, 45, 0] * 2])
check("T300 QI S_xxC max stress", qi.strengths(0)["S_xxC"], 465.90, 2e-5)
check("T300 QI S_xxC Tsai-Wu", qi.strengths(0, "Tsai-Wu")["S_xxC"], 460.06, 2e-5)

# ---- prediction, by hand: P 5000 N, FOS 1.5 x FF 1.15 -> 8625 N factored; D 4.8, t 2, pitch 4D, edge 3D
S = dict(S_xxT=337.2, S_xxC=543.1, S_yyT=337.2, S_xyS=335.0)
pr = LS.predict_fasteners(5000, 4.8, 2.0, S, fsu=283, fos=1.5, ff=1.15)
m = {x.mode: x for x in pr.modes}
check("factored load", pr.p_factored, 8625.0)
check("bearing capacity = S_xxC D t", m["Bearing"].capacity, 543.1 * 4.8 * 2)
check("net tension capacity = S_xxT (w-D) t", m["Net tension"].capacity, 337.2 * (19.2 - 4.8) * 2)
check("wedge capacity = S_yyT (2e-D) t / 2", m["Wedge split"].capacity, 337.2 * (28.8 - 4.8) * 2 / 2)
check("shear-out capacity = S_xyS 2 e t (e/D = 3)", m["Shear-out"].capacity, 335.0 * 2 * 14.4 * 2)
check("tension+shear-out = t/2[(w-D)S_xxT + 2e S_xyS]", m["Tension + shear-out"].capacity, 1.0 * (14.4 * 337.2 + 28.8 * 335.0))
check("fastener shear capacity = Fsu pi D^2/4", m["Fastener shear"].capacity, 283 * math.pi * 4.8 ** 2 / 4)
check("bearing alone needs ceil(8625/5213.76) = 2", m["Bearing"].n_needed, 2, 0)
check("fastener shear needs ceil(8625/5121.0) = 2", m["Fastener shear"].n_needed, 2, 0)
check("N = 2", pr.n, 2, 0)
check("governing = fastener shear (2, lower capacity than bearing)", pr.governing, "Fastener shear")
check("MS bearing at N = 5213.76/4312.5 - 1", m["Bearing"].ms, 543.1 * 4.8 * 2 / 4312.5 - 1)
check("estimate source stated", pr.fbru_source.startswith("ESTIMATED"), True)
pr2 = LS.predict_fasteners(5000, 4.8, 2.0, S, fbru=900, fos=1.5, ff=1.15)
check("entered Fbru wins over S_xxC", {x.mode: x for x in pr2.modes}["Bearing"].allowable, 900.0)
check("no Fsu -> fastener not sized, said so", any("fastener shear NOT sized" in n for n in pr2.notes), True)
check("shear-out e_so = e - D/2 when e/D < 3",
      {x.mode: x for x in LS.predict_fasteners(5000, 4.8, 2.0, S, edge=9.6).modes}["Shear-out"].capacity,
      335.0 * 2 * (9.6 - 2.4) * 2)
check("MS_min 0.5 raises the count", LS.predict_fasteners(5000, 4.8, 2.0, S, fsu=283, ms_min=0.5).n, 3, 0)
check("zero load -> n = 0, not 1", LS.predict_fasteners(0, 4.8, 2.0, S).n, 0, 0)
try:
    LS.predict_fasteners(5000, 4.8, 2.0, S, pitch=4.0); check("pitch <= D refused", False, True)
except LS.StrengthError:
    check("pitch <= D refused", True, True)

# ---- from the BDF: composite_lap_joint.bdf, MAT8 MID 10 carries Xt 2100 Xc 1400 Yt 55 Yc 220 S 90
model = pnl.read_model("tests/composite_lap_joint.bdf")
lams = pnl.laminates(model)
p200 = lams[200].strength("Max stress", 0.0)
mat = LS.PlyMaterial(130000, 9000, 5000, 0.3, 2100, 1400, 55, 220, 90)
direct = LS.laminate_strength([LS.StrengthPly(p.theta, p.t, mat) for p in lams[200].plies], phi=0.0)
for k in LS.STRENGTH_KEYS:
    check("PID 200 %s from the BDF = direct CLT" % k, p200.S[k], direct.S[k])
loads = [(1001, "LC", 2500.0, 600.0)]
r_off, _, _ = pnl.analyse(model, loads)
check("estimate OFF (default): bearing still SKIPPED", all(r.status == "SKIPPED" for r in r_off), True)
r_on, lc_, w_on = pnl.analyse(model, loads, estimate_fbru=True)
check("estimate ON: every row has an Fbru", all(r.fbru for r in r_on), True)
check("estimate ON: source says ESTIMATED", all(r.fbru_source.startswith("ESTIMATED") for r in r_on), True)
check("estimate ON: Fbru = worst-direction S_xxC",
      {r.pid: r.fbru for r in r_on}[200], lams[200].strength("Max stress", None).S["S_xxC"])
r_ent, _, _ = pnl.analyse(model, loads, mid_allowables={10: dict(Fbru=700.0)}, estimate_fbru=True)
check("entered Fbru beats the estimate", all(r.fbru == 700.0 for r in r_ent), True)

print("\n%d failure(s)" % len(fails) if fails else "\nall %s checks passed" % "laminate strength")
sys.exit(1 if fails else 0)
