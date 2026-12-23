"""Write tests/composite_lap_joint.bdf - a 4-rivet composite doubler joint.

Small-field (8 column) BDF, built here rather than typed so the columns cannot drift.
Geometry: a 3x3 grid skin (PCOMP 100, 8 plies) with a doubler (PCOMP 200, 4 plies) 2.5 mm above
it, joined by 4 CBAR rivets (PBARL ROD, DIM1 = 2.0 -> D = 4.0 mm) at the corner GRIDs, so the
rivets share nodes with the laminate shells and are found by connectivity, not by distance.
"""
import os

F = 8


def card(*fields):
    """Fields -> one small-field line (+ continuations), 9 fields per line."""
    out, fs = [], [str(x) if x is not None else "" for x in fields]
    head, rest = fs[0], fs[1:]
    line = head.ljust(F)
    for i, v in enumerate(rest):
        if i and i % 8 == 0:
            out.append(line.rstrip())
            line = " " * F
        line += v.ljust(F)
    out.append(line.rstrip())
    return out


lines = [
    "$ Composite doubler lap joint - fixture for src/PyNastranLaminate.py",
    "$ 4 CBAR rivets (D = 4.0 mm) through two PCOMP laminates.",
    "$ Units: mm, N, MPa.  No solver results here: the bearing check is fed loads by the caller.",
    "SOL 101",
    "CEND",
    "TITLE = COMPOSITE DOUBLER LAP JOINT",
    "SUBCASE 1",
    "  LABEL = SHEAR TRANSFER",
    "  SPC = 1",
    "  LOAD = 1",
    "  FORCE(PRINT,SORT1) = ALL",
    "BEGIN BULK",
]

# ---- nodes: skin at z=0, doubler at z=2.5
S, D = 20.0, 2.5
skin, doubler = {}, {}
n = 1
for j in range(3):
    for i in range(3):
        skin[(i, j)] = n
        lines += card("GRID", n, "", i * S, j * S, 0.0)
        n += 1
n = 101
for j in range(3):
    for i in range(3):
        doubler[(i, j)] = n
        lines += card("GRID", n, "", i * S, j * S, D)
        n += 1

# ---- shells
eid = 1
for j in range(2):
    for i in range(2):
        lines += card("CQUAD4", eid, 100, skin[(i, j)], skin[(i + 1, j)], skin[(i + 1, j + 1)], skin[(i, j + 1)])
        eid += 1
eid = 11
for j in range(2):
    for i in range(2):
        lines += card("CQUAD4", eid, 200, doubler[(i, j)], doubler[(i + 1, j)],
                      doubler[(i + 1, j + 1)], doubler[(i, j + 1)])
        eid += 1

# ---- rivets at the four corners: skin node -> doubler node (shared GRIDs both ends)
for k, (i, j) in enumerate([(0, 0), (2, 0), (0, 2), (2, 2)]):
    lines += card("CBAR", 1001 + k, 300, skin[(i, j)], doubler[(i, j)], 1.0, 0.0, 0.0)

# ---- laminates.  LAM=SYM, so half the stack is listed and pyNastran mirrors it.
# PCOMP 100: [0/45/-45/90]s  -> 8 plies x 0.25 = 2.0 mm
lines += card("PCOMP", 100, None, None, None, "HILL", None, None, "SYM",
              10, 0.25, 0.0, "YES", 10, 0.25, 45.0, "YES",
              10, 0.25, -45.0, "YES", 10, 0.25, 90.0, "YES")
# PCOMP 200: [0/90]s -> 4 plies x 0.25 = 1.0 mm
lines += card("PCOMP", 200, None, None, None, "HILL", None, None, "SYM",
              10, 0.25, 0.0, "YES", 10, 0.25, 90.0, "YES")

# ---- rivet section: ROD, DIM1 is the RADIUS -> D = 4.0 mm
lines += card("PBARL", 300, 20, None, "ROD")
lines += card("", 2.0)

# ---- materials
# MAT8: carbon/epoxy UD ply.
#   line 1: MID E1 E2 NU12 G12 G1Z G2Z RHO
#   line 2: A1 A2 TREF Xt Xc Yt Yc S      <- the three thermal fields come FIRST
lines += card("MAT8", 10, "130000.", "9000.", 0.3, "5000.", "4200.", "3500.", "1.57-9",
              None, None, None, "2100.", "1400.", "55.", "220.", "90.")
lines += card("MAT1", 20, "71000.", None, 0.33, "2.78-9")

# ---- a token constraint / load so the deck is a runnable SOL 101
for (i, j) in [(0, 0), (0, 1), (0, 2)]:
    lines += card("SPC1", 1, 123456, skin[(i, j)])
lines += card("FORCE", 1, doubler[(2, 1)], None, 1000.0, 1.0, 0.0, 0.0)
lines.append("ENDDATA")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "composite_lap_joint.bdf")
with open(out, "w", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("written:", out, len(lines), "lines")
