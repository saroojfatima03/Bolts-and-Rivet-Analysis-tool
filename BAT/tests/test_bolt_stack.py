"""Checks for src/BoltStack.py - metal clamped parts found straight from a BDF.

Run from BAT/BAT:   ../../.venv/Scripts/python.exe tests/test_bolt_stack.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.dirname(HERE)
sys.path.insert(0, HOME); os.chdir(HOME)
sys.argv = sys.argv[:1]

import RIVET_BOLT_COMB as R                                   # noqa: E402
from src import BoltStack as BS                               # noqa: E402
from src.functions.MaterialManager import MaterialManager     # noqa: E402
from make_metal_bolt_stack import main as make_fixture        # noqa: E402  (tests/ is on sys.path as the script dir)

fails = []
def check(name, cond, info=""):
    print("%-4s %s%s" % ("ok" if cond else "FAIL", name, "  (%s)" % info if info and not cond else ""))
    if not cond: fails.append(name)


DB = list(MaterialManager("db/materials.mat").materials)

# --- name matching: by name only, never a temperature / test variant
check("AL7075-T7351 -> AL7075", BS.match_material("AL7075-T7351", DB) == "AL7075", BS.match_material("AL7075-T7351", DB))
check("Titan -> Titan", BS.match_material("Titan", DB) == "Titan")
check("1.4401 stainless -> 1.4401", BS.match_material("1.4401 stainless", DB) == "1.4401")
check("unknown name -> ''", BS.match_material("mat1.57", DB) == "")
check("A286 not the 975K variant", BS.match_material("A286", DB) == "A286")

# --- the fixture: 3 bolts through Al / Ti / steel + one in-plane stiffener
m = R.parse_bdf(make_fixture())
stacks, summary = BS.find_stacks(m, db_names=DB)
print("    ", summary)
check("one distinct stack", len(stacks) == 1, len(stacks))
s = stacks[0]
check("3 bolts grouped", s.n_bolts == 3, s.n_bolts)
check("D = 6 mm from PBARL ROD", abs((s.dia_mm or 0) - 6.0) < 1e-9, s.dia_mm)
check("3 layers", len(s.layers) == 3, s.describe())
check("ordered along the bolt", [l.pid for l in s.layers] in ([1, 2, 3], [3, 2, 1]), [l.pid for l in s.layers])
check("thicknesses 3/2/4", sorted(l.t_mm for l in s.layers) == [2.0, 3.0, 4.0], [l.t_mm for l in s.layers])
check("all metal", all(l.metal for l in s.layers))
check("matched by node", s.methods == ["node"], s.methods)
check("materials matched", {l.pid: l.bat_material for l in s.layers} == {1: "AL7075", 2: "Titan", 3: "1.4401"},
      {l.pid: l.bat_material for l in s.layers})
check("usable", s.usable and s.status == "OK", s.status)
check("no gap warning (plates touch)", not s.warnings, s.warnings)
check("in-plane stiffener refused", "1 element(s) lying in the plate plane" in summary, summary)

# --- filters
st2, _ = BS.find_stacks(m, eids={9001, 9002}, db_names=DB)
check("element filter -> 1 bolt", len(st2) == 1 and st2[0].n_bolts == 1)
st3, _ = BS.find_stacks(m, pids={11}, db_names=DB)
check("PID filter to the stiffener only -> nothing", st3 == [])

# --- a composite stack is reported but not usable
mc = R.parse_bdf("tests/composite_lap_joint.bdf")
sc, _ = BS.find_stacks(mc, db_names=DB)
check("composite stack found", len(sc) == 1 and len(sc[0].layers) == 2)
check("composite stack not usable", not sc[0].usable and sc[0].status == "contains a non-metal layer", sc[0].status)

print("\n%d failure(s)" % len(fails) if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
