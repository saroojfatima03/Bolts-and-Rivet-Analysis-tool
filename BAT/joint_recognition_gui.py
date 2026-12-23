"""GUI for joint_recognition.py - read a BDF, see what the recogniser made of it, and run the plate checks.

    python joint_recognition_gui.py [model.bdf]

Nothing is computed here: every number comes from joint_recognition. The GUI exists so the three
things the BDF cannot give - allowables, hole diameter and plate width - can be typed in, and so
the AUTO / INFERRED / MISSING provenance of everything else is visible while you check it.
"""
import os
import sys
import csv
import math
import importlib.util

from PyQt5 import QtCore, QtGui
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFileDialog, QMessageBox

APP = "Joint recognition - check"
OK_BG, WARN_BG, FAIL_BG, NA_BG = "#e7f6ec", "#fef3c7", "#fde8e8", "#f3f4f6"
MODULE = "joint_recognition.py"


# --------------------------------------------------------------------------- module loading
def load_module(explicit=None):
    """Import joint_recognition from the path given, from next to this file, or from Downloads."""
    here = os.path.dirname(os.path.abspath(__file__))
    tries = [explicit] if explicit else []
    tries += [os.path.join(here, MODULE),
              os.path.join(os.path.expanduser("~"), "Downloads", MODULE),
              os.path.join(os.getcwd(), MODULE)]
    for p in tries:
        if p and os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("joint_recognition", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.__file__ = p
            return mod
    raise ImportError("%s not found. Looked in:\n  %s" % (MODULE, "\n  ".join(t for t in tries if t)))


# --------------------------------------------------------------------------- small helpers
def _le(text="", tip="", width=0):
    w = W.QLineEdit(str(text)); w.setToolTip(tip)
    if width: w.setMaximumWidth(width)
    return w


def _num(t, d=0.0):
    try: return float(str(t).strip().replace(",", "."))
    except (ValueError, AttributeError): return d


def _fmt(v, p="%.4g"):
    if v is None: return "-"
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)): return "-"
    return p % v


def _item(text, align=Qt.AlignCenter, bg=None, tip="", editable=False):
    it = W.QTableWidgetItem(str(text)); it.setTextAlignment(align)
    if bg: it.setBackground(QtGui.QColor(bg))
    if tip: it.setToolTip(tip)
    if not editable: it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def _table(headers, stretch_last=True):
    t = W.QTableWidget(0, len(headers)); t.setHorizontalHeaderLabels(headers)
    t.setAlternatingRowColors(True); t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    t.horizontalHeader().setStretchLastSection(stretch_last)
    t.verticalHeader().setDefaultSectionSize(24)
    return t


def ms_bg(v):
    if v is None: return NA_BG
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)): return NA_BG
    return FAIL_BG if v < 0 else WARN_BG if v < 0.25 else OK_BG


# --------------------------------------------------------------------------- main window
class Main(W.QMainWindow):
    ALLOW_H = ["PID", "Name", "Kind", "Material", "t [mm]", "Ftu [MPa]", "Fty [MPa]",
               "Fbru [MPa]", "Fbry [MPa]", "Fsu [MPa]", "Width w [mm]"]
    LOAD_H = ["Fastener ID", "Case", "Fx [N]", "Fy [N]", "Fz [N]"]
    JOINT_H = ["Joint", "Classification", "Elements", "Type", "D [mm]", "Planes", "Pitch [mm]", "Layers", "Stack", "Flags"]
    LAYER_H = ["#", "Plate", "PID", "Name", "Kind", "Material", "E [MPa]", "t [mm]", "Layup",
               "Ply t [mm]", "Plies", "Edge e [mm]", "e source", "Flags"]
    RES_H = ["Joint", "Case", "Fastener IDs", "Layer", "Kind", "P limit [N]", "P ult [N]", "Dh [mm]",
             "Bearing stress [MPa]", "MS bearing", "MS brg yield", "MS shear-out", "MS net-section",
             "Governing", "Notes"]

    def __init__(self, jr, bdf=None):
        super().__init__()
        self.jr, self.model, self.joints, self.rows = jr, None, [], []
        self.setWindowTitle("%s  -  %s" % (APP, os.path.basename(jr.__file__)))
        self.resize(1500, 900)
        self._build()
        self.statusBar().showMessage("Module: %s" % jr.__file__)
        if bdf: self.le_bdf.setText(bdf); self._read()

    # ---- layout
    def _build(self):
        central = W.QWidget(); self.setCentralWidget(central)
        v = W.QVBoxLayout(central)
        top = W.QHBoxLayout(); v.addLayout(top)
        top.addWidget(W.QLabel("BDF:"))
        self.le_bdf = _le("", "The Nastran model to recognise.")
        top.addWidget(self.le_bdf, 1)
        b = W.QPushButton("Browse..."); b.clicked.connect(self._browse); top.addWidget(b)
        top.addWidget(W.QLabel("Units:"))
        self.cb_units = W.QComboBox(); self.cb_units.addItems(["Auto (from max E)", "mm", "m", "in", "ft"])
        self.cb_units.setToolTip("Length unit of the model. Auto guesses it from the largest Young's modulus.")
        top.addWidget(self.cb_units)
        r = W.QPushButton("Read + recognise"); r.setDefault(True)
        r.setStyleSheet("font-weight:bold;"); r.clicked.connect(self._read); top.addWidget(r)
        self.lb = W.QLabel("Choose a BDF and press Read + recognise.")
        self.lb.setWordWrap(True); self.lb.setFrameShape(W.QFrame.StyledPanel)
        self.lb.setStyleSheet("padding:6px; background:%s;" % NA_BG)
        v.addWidget(self.lb)
        self.tabs = W.QTabWidget(); v.addWidget(self.tabs, 1)
        self.tabs.addTab(self._tab_joints(), "1  Joints")
        self.tabs.addTab(self._tab_allow(), "2  Allowables (per PID)")
        self.tabs.addTab(self._tab_loads(), "3  Fastener loads")
        self.tabs.addTab(self._tab_results(), "4  Plate checks")

    def _tab_joints(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        sp = W.QSplitter(Qt.Vertical); v.addWidget(sp, 1)
        self.tbl_j = _table(self.JOINT_H); self.tbl_j.itemSelectionChanged.connect(self._show_layers)
        up = W.QWidget(); uv = W.QVBoxLayout(up); uv.setContentsMargins(0, 0, 0, 0)
        uv.addWidget(W.QLabel("Joints found (a joint = the fastener elements in series through one stack):"))
        uv.addWidget(self.tbl_j, 1); sp.addWidget(up)
        self.tbl_l = _table(self.LAYER_H)
        dn = W.QWidget(); dv = W.QVBoxLayout(dn); dv.setContentsMargins(0, 0, 0, 0)
        self.lb_j = W.QLabel("Layers of the selected joint:")
        dv.addWidget(self.lb_j); dv.addWidget(self.tbl_l, 1); sp.addWidget(dn)
        sp.setSizes([480, 320])
        b = W.QHBoxLayout(); v.addLayout(b)
        x = W.QPushButton("Export joints CSV..."); x.clicked.connect(lambda: self._export(self.tbl_j, self.JOINT_H, "joints.csv"))
        b.addWidget(x); b.addStretch()
        return w

    def _tab_allow(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        v.addWidget(W.QLabel(
            "The BDF has no allowables, no drilled hole diameter and no plate width - type them here, per property.\n"
            "Metal layers: a blank Fbru / Fbry / Fsu is derived from Ftu / Fty by the screening ratios in the module "
            "(Fbru = 1.4 x Ftu, Fbry = 1.3 x Fty, Fsu = 0.6 x Ftu).  Composite layers: only what you enter is used."))
        self.tbl_a = _table(self.ALLOW_H, stretch_last=False); v.addWidget(self.tbl_a, 1)
        b = W.QHBoxLayout(); v.addLayout(b)
        for txt, cb in (("Load CSV...", self._load_allow), ("Save CSV...", self._save_allow)):
            x = W.QPushButton(txt); x.clicked.connect(cb); b.addWidget(x)
        b.addStretch()
        return w

    def _tab_loads(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        v.addWidget(W.QLabel("Limit loads per fastener element and load case. Fx / Fy give the shear resultant; Fz is not used "
                             "by the plate checks. The ID may carry a prefix - the trailing number is matched to the element."))
        self.tbl_f = _table(self.LOAD_H, stretch_last=False); v.addWidget(self.tbl_f, 1)
        b = W.QHBoxLayout(); v.addLayout(b)
        for txt, cb in (("Add row", self._add_load), ("Remove selected", self._del_load),
                        ("Import CSV...", self._load_loads), ("Fill every fastener with...", self._fill_loads),
                        ("Clear", lambda: self.tbl_f.setRowCount(0))):
            x = W.QPushButton(txt); x.clicked.connect(cb); b.addWidget(x)
        b.addStretch()
        return w

    def _tab_results(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        g = W.QGroupBox("Check settings"); f = W.QHBoxLayout(g)
        self.le_f = _le("1.725", "Load factor applied to the limit loads: FOS x fitting factor.", 80)
        self.le_kd = _le("1.0", "Knockdown on the ultimate bearing allowable (hole / environment).", 80)
        self.le_cl = _le("0.0", "Hole clearance added to the section diameter: Dh = D + clearance.", 80)
        self.le_by = _le("0.0", "Bypass load [N] added to the net-section check.", 90)
        self.chk_w = W.QCheckBox("Use the pitch as the plate width w")
        self.chk_w.setToolTip("Net-section needs a width. With this ticked the inferred pitch is used when no width is entered.")
        for lab, wd in (("Load factor f", self.le_f), ("Bearing knockdown kd", self.le_kd),
                        ("Hole clearance [mm]", self.le_cl), ("Bypass [N]", self.le_by)):
            f.addWidget(W.QLabel(lab)); f.addWidget(wd)
        f.addWidget(self.chk_w); f.addStretch()
        run = W.QPushButton("Run plate checks"); run.setStyleSheet("font-weight:bold;")
        run.clicked.connect(self._run); f.addWidget(run)
        v.addWidget(g)
        self.lb_r = W.QLabel("No results yet."); self.lb_r.setWordWrap(True)
        self.lb_r.setFrameShape(W.QFrame.StyledPanel); self.lb_r.setStyleSheet("padding:6px; background:%s;" % NA_BG)
        v.addWidget(self.lb_r)
        self.tbl_r = _table(self.RES_H); v.addWidget(self.tbl_r, 1)
        b = W.QHBoxLayout(); v.addLayout(b)
        x = W.QPushButton("Export results CSV..."); x.clicked.connect(lambda: self._export(self.tbl_r, self.RES_H, "plate_checks.csv"))
        b.addWidget(x); b.addStretch()
        return w

    # ---- read the model
    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Nastran model", os.path.dirname(self.le_bdf.text()),
                                           "Nastran (*.bdf *.dat *.nas *.blk);;All files (*)")
        if p: self.le_bdf.setText(p); self._read()

    def _read(self):
        p = self.le_bdf.text().strip()
        if not os.path.isfile(p):
            return self._banner("Choose a .bdf file first.", FAIL_BG)
        QtWidgets_busy = QtGui.QCursor(Qt.WaitCursor); self.setCursor(QtWidgets_busy)
        try:
            self.model = self.jr.parse_bdf_model(p)
            lf = self.jr.LENGTH_UNITS.get(self.cb_units.currentText())
            self.joints = self.jr.recognize(self.model, lf)
        except Exception as e:
            self.unsetCursor()
            return self._banner("Could not read the model: %s" % e, FAIL_BG)
        self.unsetCursor()
        m, j = self.model, self.joints
        cls = {}
        for x in j: cls[x.cls] = cls.get(x.cls, 0) + 1
        txt = ["%s" % getattr(j, "units_note", ""),
               "%d node(s), %d shell(s), %d fastener element(s), %d rigid element(s), %d property/ies, %d material(s)."
               % (len(m.nodes), len(m.shells), len(m.fasteners), len(m.rigid), len(m.pshell) + len(m.pcomp), len(m.mats)),
               "%d joint(s): %s" % (len(j), ", ".join("%d x %s" % (n, k) for k, n in sorted(cls.items())) or "none")]
        warns = list(getattr(j, "warnings", []))
        flagged = sum(1 for x in j if x.flags)
        if flagged: warns.append("%d joint(s) carry a flag - see the Flags column." % flagged)
        if warns: txt.append("WARNING: " + "   |   ".join(warns[:4]) + (" ..." if len(warns) > 4 else ""))
        self._banner("\n".join(txt), FAIL_BG if not j else (WARN_BG if warns else OK_BG))
        self._fill_joints(); self._fill_allow()
        self.tabs.setCurrentIndex(0)

    def _banner(self, text, bg):
        self.lb.setText(text); self.lb.setStyleSheet("padding:6px; background:%s;" % bg)

    # ---- joints / layers
    def _fill_joints(self):
        t = self.tbl_j; t.setRowCount(len(self.joints))
        for r, j in enumerate(self.joints):
            eids = ",".join(str(e) for e in j.eids[:6]) + (" ..." if len(j.eids) > 6 else "")
            vals = [j.jid, j.cls, eids, "/".join(j.etypes), _fmt(j.dia), j.planes, _fmt(j.pitch),
                    len(j.layers), j.stack, "; ".join(j.flags)]
            for c, val in enumerate(vals):
                bg = WARN_BG if (c == 9 and j.flags) else None
                tip = "\n".join(j.flags) if c == 9 else ("source: %s" % j.src.get({4: "dia", 5: "planes", 6: "pitch"}[c])
                                                         if c in (4, 5, 6) else "")
                t.setItem(r, c, _item(val, Qt.AlignLeft | Qt.AlignVCenter if c in (1, 2, 8, 9) else Qt.AlignCenter, bg, tip))
        t.resizeColumnsToContents()
        if self.joints: t.selectRow(0)
        else: self.tbl_l.setRowCount(0)

    def _sel_joint(self):
        r = self.tbl_j.currentRow()
        return self.joints[r] if 0 <= r < len(self.joints) else None

    def _show_layers(self):
        j = self._sel_joint(); t = self.tbl_l
        if j is None: t.setRowCount(0); return
        self.lb_j.setText("Layers of %s  -  %s, %d shear plane(s), elements %s"
                          % (j.jid, j.cls, j.planes, ", ".join(str(e) for e in j.eids)))
        t.setRowCount(len(j.layers))
        for r, l in enumerate(j.layers):
            vals = [l.idx, l.plate if l.plate is not None else "-", l.pid if l.pid is not None else "-", l.name,
                    l.kind or "?", l.material, _fmt(l.E_mpa), _fmt(l.t), l.layup or "-", _fmt(l.ply_t),
                    l.n_plies or "-", _fmt(l.edge), l.src.get("edge", "-"), "; ".join(l.flags)]
            for c, val in enumerate(vals):
                bg = None
                if c == 4: bg = OK_BG if l.kind else WARN_BG
                if c == 13 and l.flags: bg = WARN_BG
                if c == 11: bg = NA_BG if l.edge is None else None
                t.setItem(r, c, _item(val, Qt.AlignLeft | Qt.AlignVCenter if c in (3, 5, 8, 13) else Qt.AlignCenter,
                                      bg, "\n".join(l.flags) if c == 13 else ""))
        t.resizeColumnsToContents()

    # ---- allowables per PID
    def _pids(self):
        """Every property used by a recognised layer, with one representative layer."""
        out = {}
        for j in self.joints:
            for l in j.layers:
                if l.pid is not None and l.pid not in out: out[l.pid] = l
        return out

    def _fill_allow(self):
        keep = self._read_allow()
        pids = self._pids(); t = self.tbl_a; t.setRowCount(len(pids))
        for r, (pid, l) in enumerate(sorted(pids.items())):
            a = keep.get(pid, {})
            fixed = [pid, l.name, l.kind or "?", l.material, _fmt(l.t)]
            for c, val in enumerate(fixed): t.setItem(r, c, _item(val, Qt.AlignLeft | Qt.AlignVCenter if c in (1, 3) else Qt.AlignCenter))
            for c, key in enumerate(("ftu", "fty", "fbru", "fbry", "fsu", "width"), start=5):
                t.setItem(r, c, _item(a.get(key, ""), Qt.AlignCenter, editable=True))
        t.resizeColumnsToContents()

    def _read_allow(self):
        t, out = self.tbl_a, {}
        for r in range(t.rowCount()):
            g = lambda c: (t.item(r, c).text().strip() if t.item(r, c) else "")
            if not g(0).lstrip("-").isdigit(): continue
            out[int(g(0))] = {k: g(c) for c, k in enumerate(("ftu", "fty", "fbru", "fbry", "fsu", "width"), start=5)}
        return out

    def _apply_allow(self):
        """Write the typed allowables into every LayerInfo that uses that PID."""
        a = self._read_allow(); n = 0
        for j in self.joints:
            for l in j.layers:
                d = a.get(l.pid)
                if not d: continue
                for k in ("ftu", "fty", "fbru", "fbry", "fsu"):
                    if d.get(k): setattr(l, k, _num(d[k])); l.src[k] = self.jr.MANUAL; n += 1
                if d.get("width"): l.width = _num(d["width"]); l.src["width"] = self.jr.MANUAL
        return n

    def _load_allow(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load allowables", "", "CSV (*.csv)")
        if not p: return
        got = {}
        try:
            with open(p, newline="", encoding="utf-8-sig") as fh:
                for row in csv.reader(fh):
                    if not row or not str(row[0]).strip().lstrip("-").isdigit(): continue
                    g = lambda i: (row[i].strip() if len(row) > i else "")
                    got[int(row[0])] = dict(zip(("ftu", "fty", "fbru", "fbry", "fsu", "width"), [g(i) for i in range(5, 11)]))
        except (OSError, ValueError) as e:
            return QMessageBox.warning(self, APP, "Could not read %s:\n%s" % (p, e))
        t = self.tbl_a
        for r in range(t.rowCount()):
            pid = int(t.item(r, 0).text())
            if pid not in got: continue
            for c, k in enumerate(("ftu", "fty", "fbru", "fbry", "fsu", "width"), start=5):
                t.item(r, c).setText(got[pid].get(k, ""))
        self.statusBar().showMessage("Allowables loaded for %d property/ies." % len(got))

    def _save_allow(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save allowables", "allowables.csv", "CSV (*.csv)")
        if p: self._export(self.tbl_a, self.ALLOW_H, p, ask=False)

    # ---- loads
    def _add_load(self, vals=None):
        t = self.tbl_f; r = t.rowCount(); t.insertRow(r)
        for c, v in enumerate(list(vals or ["", "LC1", "0", "0", "0"])[:5]):
            t.setItem(r, c, _item(v, Qt.AlignCenter, editable=True))
        return r

    def _del_load(self):
        for r in sorted({i.row() for i in self.tbl_f.selectedIndexes()}, reverse=True): self.tbl_f.removeRow(r)

    def _fill_loads(self):
        """One row per fastener element of every joint, so the checks can be exercised at once."""
        if not self.joints: return QMessageBox.information(self, APP, "Read a model first.")
        fx, ok = W.QInputDialog.getDouble(self, APP, "Fx [N] for every fastener element:", 1000.0, -1e9, 1e9, 2)
        if not ok: return
        case, ok = W.QInputDialog.getText(self, APP, "Load case name:", text="LC1")
        if not ok: return
        self.tbl_f.setRowCount(0)
        for j in self.joints:
            for e in j.eids: self._add_load([str(e), case or "LC1", "%g" % fx, "0", "0"])
        self.statusBar().showMessage("%d load row(s) created." % self.tbl_f.rowCount())

    def _load_loads(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import loads", "", "CSV (*.csv *.txt);;All files (*)")
        if not p: return
        try:
            with open(p, newline="", encoding="utf-8-sig") as fh: rows = [r for r in csv.reader(fh) if r]
        except OSError as e:
            return QMessageBox.warning(self, APP, str(e))
        if rows and not _num(rows[0][2] if len(rows[0]) > 2 else "x", None) == _num(rows[0][2] if len(rows[0]) > 2 else "x", None):
            rows = rows[1:]
        self.tbl_f.setRowCount(0)
        for r in rows:
            if len(r) >= 3: self._add_load(r)
        self.statusBar().showMessage("%d load row(s) imported." % self.tbl_f.rowCount())

    def _loads(self):
        t, out = self.tbl_f, []
        for r in range(t.rowCount()):
            g = lambda c: (t.item(r, c).text().strip() if t.item(r, c) else "")
            if not g(0): continue
            out.append(dict(id=g(0), case=g(1) or "LC1", fx=_num(g(2)), fy=_num(g(3)), fz=_num(g(4))))
        return out

    # ---- run
    def _run(self):
        if not self.joints: return QMessageBox.information(self, APP, "Read a model first.")
        loads = self._loads()
        if not loads: return QMessageBox.information(self, APP, "Enter fastener loads on tab 3 first.")
        n = self._apply_allow()
        try:
            self.rows = self.jr.joint_report(self.joints, loads, f=_num(self.le_f.text(), 1.0),
                                             kd=_num(self.le_kd.text(), 1.0), clearance=_num(self.le_cl.text()),
                                             width_from_pitch=self.chk_w.isChecked(), bypass=_num(self.le_by.text()))
        except Exception as e:
            return QMessageBox.warning(self, APP, "The report failed: %s" % e)
        self._fill_results(n)
        self.tabs.setCurrentIndex(3)

    def _fill_results(self, n_allow):
        t = self.tbl_r; t.setRowCount(len(self.rows))
        worst, nchk, skipped = None, 0, 0
        for r, row in enumerate(self.rows):
            l = row.get("layer")
            if l is None:
                t.setItem(r, 0, _item(row.get("joint", "-"))); t.setItem(r, 1, _item(row.get("case", "-")))
                t.setItem(r, len(self.RES_H) - 1, _item(row.get("note", ""), Qt.AlignLeft | Qt.AlignVCenter, WARN_BG))
                for c in range(2, len(self.RES_H) - 1): t.setItem(r, c, _item("-"))
                skipped += 1
                continue
            ms = [row.get("ms_brg"), row.get("ms_brg_y"), row.get("ms_so"), row.get("ms_net")]
            real = [v for v in ms if v is not None and not (isinstance(v, float) and (math.isinf(v) or math.isnan(v)))]
            if real:
                nchk += 1
                worst = min(real) if worst is None else min(worst, min(real))
            vals = [row["joint"], row["case"], row["fids"], "%d  %s" % (l.idx, l.name), l.kind or "?",
                    _fmt(row["P_lim"], "%.1f"), _fmt(row["P_ult"], "%.1f"), _fmt(row["d_hole"]),
                    _fmt(row.get("sigma"), "%.1f"), _fmt(ms[0]), _fmt(ms[1]), _fmt(ms[2]), _fmt(ms[3]),
                    row.get("governing", "-"), "; ".join(row.get("notes", []))]
            for c, val in enumerate(vals):
                bg = ms_bg(ms[c - 9]) if 9 <= c <= 12 else (WARN_BG if c == 14 and row.get("notes") else None)
                t.setItem(r, c, _item(val, Qt.AlignLeft | Qt.AlignVCenter if c in (2, 3, 13, 14) else Qt.AlignCenter,
                                      bg, "\n".join(row.get("notes", [])) if c == 14 else ""))
        t.resizeColumnsToContents()
        msg = ["%d result row(s); %d allowable value(s) applied from tab 2." % (len(self.rows), n_allow)]
        if nchk: msg.append("Worst margin over every check performed: MS = %s." % _fmt(worst))
        else: msg.append("No margin could be computed - enter allowables on tab 2 (and a hole diameter / width where needed).")
        if skipped: msg.append("%d joint/case row(s) had no load for some element." % skipped)
        self.lb_r.setText("  ".join(msg))
        self.lb_r.setStyleSheet("padding:6px; background:%s;" % (FAIL_BG if (worst is not None and worst < 0)
                                                                 else OK_BG if nchk else WARN_BG))

    # ---- export
    def _export(self, table, headers, name, ask=True):
        p = name
        if ask:
            p, _ = QFileDialog.getSaveFileName(self, "Export", name, "CSV (*.csv)")
            if not p: return
        try:
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh); w.writerow(headers)
                for r in range(table.rowCount()):
                    w.writerow([table.item(r, c).text() if table.item(r, c) else "" for c in range(len(headers))])
        except OSError as e:
            return QMessageBox.warning(self, APP, str(e))
        self.statusBar().showMessage("Written: %s" % p)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mod_path = next((a for a in argv if a.lower().endswith(".py")), None)
    bdf = next((a for a in argv if not a.lower().endswith(".py")), None)
    app = W.QApplication(sys.argv)
    try:
        jr = load_module(mod_path)
    except ImportError as e:
        p, _ = QFileDialog.getOpenFileName(None, "Where is joint_recognition.py?", "", "Python (*.py)")
        if not p:
            QMessageBox.critical(None, APP, str(e)); return 1
        jr = load_module(p)
    win = Main(jr, bdf); win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
