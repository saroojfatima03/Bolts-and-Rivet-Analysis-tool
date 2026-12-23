"""Tests for src/PyNastranLaminate.py - the composite bearing check.

Run:  python tests/test_laminate_bearing.py        (from the BAT home directory)

Every expected number below is worked out by hand in the test itself, so a failure says which
step of the chain moved: the laminate read out of the card, the bearing thickness, the hole
diameter, the bearing stress, or the margin.
"""
import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))

import src.PyNastranLaminate as pnl

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "composite_lap_joint.bdf")

PASS, FAIL = [], []


def check(label, got, want, tol=1e-9):
    """Floats compare within tol (inf included); everything else by equality."""
    if isinstance(want, float) and not math.isinf(want):
        ok = isinstance(got, (int, float)) and not isinstance(got, bool) and abs(got - want) <= tol
    else:
        ok = got == want
    (PASS if ok else FAIL).append(label)
    print("   %-62s %-22s %s" % (label, _fmt(got), "OK" if ok else "FAIL  (expected %s)" % _fmt(want)))


def _fmt(v):
    return ("%.6g" % v) if isinstance(v, float) else repr(v)


def test_laminate_cards():
    """The PCOMP stacks, as pyNastran expands them."""
    print("\n-- laminate cards read by pyNastran")
    model = pnl.read_model(FIXTURE)
    lams = pnl.laminates(model)

    check("PCOMP count", len(lams), 2)
    skin, doubler = lams[100], lams[200]

    # PCOMP 100 is written as LAM=SYM with 4 plies of 0.25 at [0/45/-45/90], so the real stack is
    # 8 plies and the mirrored half must come back as 90/-45/45/0 - not as zeros.
    check("PID 100 plies (SYM expanded)", len(skin.plies), 8)
    check("PID 100 layup", skin.layup, "[0/45/-45/90/90/-45/45/0]")
    check("PID 100 total t", skin.t_total, 8 * 0.25)
    check("PID 100 bearing t", skin.t_bearing, 2.0)
    check("PID 100 core t", skin.t_core, 0.0)
    check("PID 100 structural MIDs", skin.structural_mids, [10])

    check("PID 200 plies (SYM expanded)", len(doubler.plies), 4)
    check("PID 200 layup", doubler.layup, "[0/90/90/0]")
    check("PID 200 bearing t", doubler.t_bearing, 1.0)

    # The ply material is a MAT8 and its strengths are read, but note what is NOT there: no Fbru.
    mat = model.materials[10]
    check("MAT8 Xt", float(mat.Xt), 2100.0)
    check("MAT8 S", float(mat.S), 90.0)
    check("MAT8 has no bearing field", hasattr(mat, "Fbru"), False)
    return model, lams


def test_rivets(model):
    """Rivet diameter from the property card, and the plates each rivet bears against."""
    print("\n-- rivets")
    fast = pnl.fasteners(model)
    check("rivets found", len(fast), 4)
    # PBARL ROD DIM1 is the RADIUS, so a DIM1 of 2.0 is a 4 mm hole.
    check("rivet 1001 diameter", fast[1001].dia, 4.0)
    check("rivet 1001 D source", fast[1001].dia_source, "PBARL ROD DIM1 (radius)")

    lams = pnl.laminates(model)
    att = pnl.rivet_laminates(model, lams, fast)
    check("rivet 1001 laminates", sorted(att[1001]["pids"]), [100, 200])
    # The rivet end GRIDs are nodes of the shells, so this must be connectivity - never a guess.
    check("rivet 1001 match method", att[1001]["method"], "shared GRID")
    check("all 4 rivets matched by connectivity",
          all(a["method"] == "shared GRID" for a in att.values()), True)
    return fast


def test_bearing_math():
    """sigma = P / (D*t) and MS = Fbru/sigma - 1, on numbers that can be checked by hand."""
    print("\n-- bearing arithmetic")
    # D = 4 mm, t = 2 mm, P = 1725 N  ->  sigma = 1725 / 8 = 215.625 MPa
    check("sigma = P/(D*t)", pnl.bearing_stress(1725.0, 4.0, 2.0), 215.625)
    # Fbru = 700 MPa  ->  MS = 700/215.625 - 1 = 2.246376...
    check("MS = Fbru/sigma - 1", pnl.bearing_ms(700.0, 215.625), 700.0 / 215.625 - 1.0, 1e-12)

    # the three ways a margin is absent, each distinct from a real margin of 0
    check("no allowable -> skipped", pnl.bearing_ms(None, 215.625), None)
    check("zero allowable -> skipped", pnl.bearing_ms(0.0, 215.625), None)
    check("no thickness -> no stress", pnl.bearing_stress(1725.0, 4.0, 0.0), None)
    check("no diameter -> no stress", pnl.bearing_stress(1725.0, 0.0, 2.0), None)
    check("no load -> inf, not a margin", pnl.bearing_ms(700.0, 0.0), math.inf)
    # A mode the fastener does not carry gets NO margin - a solver residual is not a load either,
    # so it must not come back as a huge number that buries the modes that do carry something.
    check("residual stress counts as no load", pnl.bearing_ms(700.0, 1e-12), math.inf)
    check("a real stress still gives a margin", pnl.bearing_ms(700.0, 1e-3) > 1e5, True)


def test_end_to_end(model):
    """The whole chain, with FOS and fitting factor, on the fixture."""
    print("\n-- end to end")
    fos, ff = 1.5, 1.15
    f = fos * ff                                   # 1.725
    fbru = 700.0                                   # entered, NOT read from the BDF

    loads = [(1001, "LC1", 1000.0, 0.0)]           # 1000 N limit shear on one rivet
    res, lams, warn = pnl.analyse(
        model, loads, mid_allowables={10: dict(Fbru=fbru)},
        fos=fos, fitting_factor=ff)

    check("rows (1 rivet x 2 laminates)", len(res), 2)
    by_pid = {r.pid: r for r in res}

    p_ult = 1000.0 * f                             # 1725 N
    check("factored resultant P", by_pid[100].p_resultant, p_ult)

    # skin: 2 mm of laminate, 4 mm hole
    sig_skin = p_ult / (4.0 * 2.0)                 # 215.625 MPa
    check("skin sigma", by_pid[100].sigma, sig_skin)
    check("skin MS", by_pid[100].ms, fbru / sig_skin - 1.0, 1e-12)
    check("skin result", by_pid[100].status, "PASS")

    # doubler: half the thickness, so twice the bearing stress
    sig_dbl = p_ult / (4.0 * 1.0)                  # 431.25 MPa
    check("doubler sigma", by_pid[200].sigma, sig_dbl)
    check("doubler MS", by_pid[200].ms, fbru / sig_dbl - 1.0, 1e-12)
    check("doubler governs (thinner part)", pnl.worst(res).pid, 200)

    # a load big enough to fail the doubler: 3000 N -> sigma = 5175/4 = 1293.75 > 700
    res2, _, _ = pnl.analyse(model, [(1001, "LC2", 3000.0, 0.0)],
                             mid_allowables={10: dict(Fbru=fbru)}, fos=fos, fitting_factor=ff)
    d2 = {r.pid: r for r in res2}
    check("overloaded doubler sigma", d2[200].sigma, 3000.0 * f / 4.0)
    check("overloaded doubler MS < 0", d2[200].ms < 0, True)
    check("overloaded doubler result", d2[200].status, "FAIL")

    # Fx and Fy combine as a resultant, not component-wise
    res3, _, _ = pnl.analyse(model, [(1001, "LC3", 300.0, 400.0)],
                             mid_allowables={10: dict(Fbru=fbru)}, fos=fos, fitting_factor=ff)
    check("resultant of (300,400) = 500", {r.pid: r for r in res3}[200].p_resultant, 500.0 * f)


def test_no_allowable_is_skipped(model):
    """With no Fbru the row must be SKIPPED and warned about - never estimated."""
    print("\n-- a missing allowable is never guessed")
    res, lams, warn = pnl.analyse(model, [(1001, "LC1", 1000.0, 0.0)], mid_allowables={})
    check("rows still produced", len(res), 2)
    check("MS is None", res[0].ms is None, True)
    check("status SKIPPED", res[0].status, "SKIPPED")
    check("stress still reported", res[0].sigma is not None, True)
    check("warned about the missing Fbru",
          any("no Fbru" in w for w in warn), True)
    check("worst() has nothing to judge", pnl.worst(res), None)

    # a per-PID override is honoured over the MID table
    res2, _, _ = pnl.analyse(model, [(1001, "LC1", 1000.0, 0.0)],
                             mid_allowables={10: dict(Fbru=700.0)}, per_pid_fbru={200: 400.0})
    d = {r.pid: r for r in res2}
    check("per-PID Fbru wins", d[200].fbru, 400.0)
    check("other PID keeps the MID value", d[100].fbru, 700.0)


def test_core_excluded():
    """On the real wing model the honeycomb plies must not count as bearing thickness."""
    print("\n-- sandwich: core carries no bearing")
    real = os.path.join(HERE, os.pardir, os.pardir, os.pardir, "test file",
                        "TEST  DATA FOR BOLTS TOOL", "R_AC_SIII_1.bdf")
    real = os.path.abspath(real)
    if not os.path.isfile(real):
        print("   (skipped: %s not present)" % real)
        return
    lams = pnl.laminates(pnl.read_model(real))
    # PID 1: 12 x 0.3 fabric plies + 2 x 4.0 core plies = 11.6 mm, of which 3.6 mm bears.
    check("PID 1 total t", lams[1].t_total, 11.6, 1e-9)
    check("PID 1 core t", lams[1].t_core, 8.0, 1e-9)
    check("PID 1 bearing t", lams[1].t_bearing, 3.6, 1e-9)
    check("PID 1 core plies flagged", [p.index for p in lams[1].plies if p.is_core], [7, 8])
    check("PID 1 structural MIDs exclude the core", lams[1].structural_mids, [54])
    # PID 2 is a solid laminate: nothing to exclude.
    check("PID 2 has no core", lams[2].t_core, 0.0)


def test_header_robustness():
    """A leading '$' comment that mentions pyNastran must not stop the model being read.

    pyNastran 1.4.1 treats any such comment as a '$ pyNastran: key=value' directive and splits it
    on ':'; the fixture's first line has no colon, so without the patch in _header_compat() the
    whole read raises ValueError."""
    print("\n-- leading-comment robustness")
    with open(FIXTURE) as fh:
        first = fh.readline()
    check("fixture's first comment mentions pyNastran", "pynastran" in first.lower(), True)
    check("and has no colon", ":" not in first, True)
    check("model reads anyway", pnl.read_model(FIXTURE) is not None, True)


def test_sizing():
    """required_rivet_count() - the inverse question: how many rivets does a load need?"""
    print("\n-- rivet sizing (bearing only)")
    D, t, Fbru, FOS, FF = 4.0, 2.0, 700.0, 1.5, 1.15

    # worked by hand: n_exact = P*FOS*FF / (Fbru*D*t), n = ceil(n_exact)
    rs = pnl.required_rivet_count(5000.0, D, t, Fbru, fos=FOS, fitting_factor=FF)
    n_exact = 5000.0 * FOS * FF / (Fbru * D * t)
    check("n_exact matches hand calc", rs.n_exact, n_exact, 1e-9)
    check("n is n_exact rounded up", rs.n, math.ceil(n_exact))
    check("p_per_rivet = P*f/n", rs.p_per_rivet, 5000.0 * FOS * FF / rs.n, 1e-9)
    check("sigma = p_per_rivet/(D*t)", rs.sigma, rs.p_per_rivet / (D * t), 1e-9)
    check("achieved MS = Fbru/sigma - 1", rs.ms, Fbru / rs.sigma - 1.0, 1e-9)
    check("achieved MS meets the reference (MS_min=0)", rs.ms >= 0, True)

    # exact boundary: a load that lands EXACTLY on a whole rivet count must not round up an extra one
    p_exact3 = 3.0 * Fbru * D * t / (FOS * FF)
    rs3 = pnl.required_rivet_count(p_exact3, D, t, Fbru, fos=FOS, fitting_factor=FF)
    check("exact boundary -> n=3, not 4", rs3.n, 3)
    check("exact boundary -> n_exact=3.0", rs3.n_exact, 3.0, 1e-6)

    # nothing applied -> n=0 and ms=inf ('no load'), never a false n=1
    rs0 = pnl.required_rivet_count(0.0, D, t, Fbru)
    check("P=0 -> n=0 (no false minimum)", rs0.n, 0)
    check("P=0 -> ms is inf (no load, not a margin)", rs0.ms, math.inf)

    # a project reference (MS_min) must raise the required count, and the achieved MS must clear it
    pnl.set_ms_min(0.5)
    rs_ref = pnl.required_rivet_count(5000.0, D, t, Fbru)
    pnl.set_ms_min(0.0)
    rs_base = pnl.required_rivet_count(5000.0, D, t, Fbru)
    check("MS_min=0.5 needs at least as many rivets as MS_min=0", rs_ref.n >= rs_base.n, True)
    check("MS_min=0.5 -> achieved MS clears 0.5", rs_ref.ms >= 0.5 - 1e-9, True)

    # Fbru is an input, never estimated - a missing or non-positive one must raise, not size silently
    for bad in ((5000.0, D, t, 0.0), (5000.0, D, t, -1.0)):
        try:
            pnl.required_rivet_count(*bad)
            check("non-positive Fbru raises", False, True)
        except pnl.LaminateError:
            check("non-positive Fbru raises", True, True)
    for bad in ((5000.0, 0.0, t, Fbru), (5000.0, D, 0.0, Fbru)):
        try:
            pnl.required_rivet_count(*bad)
            check("non-positive D/t raises", False, True)
        except pnl.LaminateError:
            check("non-positive D/t raises", True, True)

    # sizing straight from a laminate card must match calling required_rivet_count with its own
    # t_bearing and the looked-up Fbru - the LaminateCard path is a convenience, not a different sum
    model = pnl.read_model(FIXTURE)
    lc200 = pnl.laminates(model)[200]              # the thin doubler, 1.0 mm bearing t
    rs_lam = pnl.size_rivets_for_laminate(lc200, dia=D, p_total=5000.0, mid_allowables={10: dict(Fbru=Fbru)})
    rs_direct = pnl.required_rivet_count(5000.0, D, lc200.t_bearing, Fbru)
    check("size_rivets_for_laminate matches required_rivet_count", rs_lam.n, rs_direct.n)
    check("  same achieved MS too", rs_lam.ms, rs_direct.ms, 1e-9)
    try:
        pnl.size_rivets_for_laminate(lc200, dia=D, p_total=5000.0, mid_allowables={})
        check("missing Fbru on the laminate path raises", False, True)
    except pnl.LaminateError:
        check("missing Fbru on the laminate path raises", True, True)


def test_roundness_guard():
    """RIVET_BOLT_COMB.parse_bdf must refuse a diameter for a non-round PBAR/PBEAM section instead
    of turning its cross-sectional area into an invented rivet diameter."""
    print("\n-- roundness guard (beam sections are not rivets)")
    import RIVET_BOLT_COMB as m

    real_dir = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir, "test file"))
    beams = os.path.join(real_dir, "TEST  DATA FOR BOLTS TOOL", "S3_ROM.bdf")
    rivets = os.path.join(real_dir, "riveted_lap_joint.bdf")
    if not os.path.isfile(beams) or not os.path.isfile(rivets):
        print("   (skipped: test file/ models not present)")
        return

    b = m.parse_bdf(beams)
    n_dia = sum(1 for e in b.elems.values() if e.get("dia"))
    check("S3_ROM: every PBEAM section refused (none is round)", n_dia, 0)
    check("S3_ROM: non_round records every PID", len(b.non_round) > 0, True)

    b2 = m.parse_bdf(rivets)
    n_dia2 = sum(1 for e in b2.elems.values() if e.get("dia"))
    check("riveted_lap_joint: real PBAR rivets still accepted", n_dia2, len(b2.elems))
    check("riveted_lap_joint: nothing refused", len(b2.non_round), 0)


def main():
    print("#\n# src/PyNastranLaminate.py - composite bearing check\n#")
    model, _ = test_laminate_cards()
    test_rivets(model)
    test_bearing_math()
    test_end_to_end(model)
    test_no_allowable_is_skipped(model)
    test_core_excluded()
    test_header_robustness()
    test_sizing()
    test_roundness_guard()

    print("\n" + "=" * 90)
    print("%d checks passed, %d failed" % (len(PASS), len(FAIL)))
    if FAIL:
        for x in FAIL:
            print("   FAILED: " + x)
    print("=" * 90)

    # Show the report the CLI prints, so the formatting is exercised too.
    res, lams, warn = pnl.analyse(model, [(1001, "LC1", 1000.0, 0.0), (1002, "LC1", 2500.0, 600.0)],
                                  mid_allowables={10: dict(Fbru=700.0)})
    print(pnl.text_report(res, lams, warn))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
