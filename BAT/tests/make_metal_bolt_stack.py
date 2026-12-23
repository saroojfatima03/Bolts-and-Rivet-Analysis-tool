"""Write tests/metal_bolt_stack.bdf - fixture for src/BoltStack.py (tests/test_bolt_stack.py).

Three flat shell plates stacked along +Z, mid-surfaces spaced so the plates touch:
    PID 1  PSHELL t=3.0  MAT1 'AL7075-T7351'          z = 0.0
    PID 2  PSHELL t=2.0  MAT1 'Titan'                 z = 2.5   (3/2 + 2/2)
    PID 3  PSHELL t=4.0  MAT1 '1.4401 stainless'      z = 5.5   (2/2 + 4/2)
Three bolts in a row at x = 0, 20, 40 (y = 0), each two collinear CBARs (plate 1 -> 2 -> 3),
PBARL ROD radius 3.0 -> D = 6 mm.  Plus one CBAR lying IN plate 1 along X (PBARL ROD too): a
stiffener, which the finder must refuse as a bolt.

Run:  python tests/make_metal_bolt_stack.py
"""
import os

PLATES = [(1, 3.0, 0.0, "AL7075-T7351", 71000.0), (2, 2.0, 2.5, "Titan", 110000.0), (3, 4.0, 5.5, "1.4401 stainless", 200000.0)]
XS, YS = [-10, 0, 10, 20, 30, 40, 50], [-10, 0, 10]


def nid(plate, i, j): return plate * 1000 + i * 10 + j


def main(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_bolt_stack.bdf")):
    L = ["$ metal bolt stack fixture - written by tests/make_metal_bolt_stack.py", "BEGIN BULK"]
    for mid, (_, _, _, name, E) in enumerate(PLATES, 1):
        L += ["$ Material Record : %s" % name, "MAT1,%d,%g,,0.33" % (mid, E)]
    L.append("MAT1,9,110000.,,0.3")                                # bolt material
    for pid, t, _, _, _ in PLATES: L.append("PSHELL,%d,%d,%g,%d" % (pid, pid, t, pid))
    L += ["PBARL,10,9,,ROD", ",3.0", "PBARL,11,9,,ROD", ",3.0"]
    eid = 1
    for pid, _, z, _, _ in PLATES:
        for i, x in enumerate(XS):
            for j, y in enumerate(YS): L.append("GRID,%d,,%g,%g,%g" % (nid(pid, i, j), x, y, z))
        for i in range(len(XS) - 1):
            for j in range(len(YS) - 1):
                L.append("CQUAD4,%d,%d,%d,%d,%d,%d" % (pid * 100 + eid, pid, nid(pid, i, j), nid(pid, i + 1, j),
                                                       nid(pid, i + 1, j + 1), nid(pid, i, j + 1)))
                eid += 1
    e = 9001
    for i, x in enumerate(XS):
        if x not in (0, 20, 40): continue
        for a, b in ((1, 2), (2, 3)):
            L.append("CBAR,%d,10,%d,%d,1.,0.,0." % (e, nid(a, i, 1), nid(b, i, 1))); e += 1
    L.append("CBAR,9101,11,%d,%d,0.,0.,1." % (nid(1, 0, 2), nid(1, 1, 2)))      # in-plane stiffener
    L.append("ENDDATA")
    with open(path, "w") as fh: fh.write("\n".join(L) + "\n")
    return path


if __name__ == "__main__":
    print("wrote", main())
