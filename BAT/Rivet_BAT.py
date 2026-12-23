"""
rivet_analysis_app.py - Rivet joint analysis for composite / metal joints.
Stand-alone (single file). Run in VS Code:  pip install PyQt5 openpyxl
then press Run, or:  python rivet_analysis_app.py


Units: N, mm, MPa.  Loads are the in-plane shear components (and optional
moments) acting on each rivet, taken from the Nastran RESULTS (.f06/.op2/xdb
element forces), not from the BDF input deck.

Checks per rivet and load case
  1. rivet shear            (per shear plane, P/n)
  2. rivet shear + bending  (interaction 1/sqrt(Rs^2+Rb^2) - 1)
  3. bearing, every layer   (ultimate, sigma = P*fraction / (D_hole * t_eff))
  4. bearing yield, metal   (limit load, factor 1.0)  [only if Fbry given]
  5. geometry warnings      (e/D, s/D, 10% rule for composites)

Allowables in RIVET_MATERIALS are typical/illustrative placeholders. VERIFY
them against MMPDS / the rivet specification before any real use.
Composite bearing allowables cannot be computed from the layup, E or density:
enter the B-basis value from CMH-17 or coupon tests (ASTM D5961) for your
layup, environment, D/t and e/D. If left blank, the composite bearing check
is skipped for that layer (reported as "-"), never silently assumed to pass.
"""
import csv
import sys
import math
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

INF = float("inf")

# Ftu, Fty, Fsu in MPa, E in MPa.  Fsu for aluminium = driven-rivet shear
# strength (MIL-HDBK-5 / MMPDS rivet table).  VERIFY BEFORE USE.
RIVET_MATERIALS: Dict[str, Dict[str, float]] = {
    "Al 2117-T4 (AD)":   dict(Ftu=296.0, Fty=165.0, Fsu=179.0, E=71000.0),
    "Al 2017-T4 (D)":    dict(Ftu=427.0, Fty=275.0, Fsu=207.0, E=72500.0),
    "Al 2024-T31 (DD)":  dict(Ftu=440.0, Fty=275.0, Fsu=283.0, E=73100.0),
    "Al 5056-H32 (B)":   dict(Ftu=290.0, Fty=200.0, Fsu=186.0, E=71000.0),
    "Al 7050-T73 (E)":   dict(Ftu=476.0, Fty=400.0, Fsu=283.0, E=71700.0),
    "Steel A-286":       dict(Ftu=896.0, Fty=620.0, Fsu=655.0, E=201000.0),
    "Steel low-alloy (generic)": dict(Ftu=862.0, Fty=724.0, Fsu=517.0, E=200000.0),
}

# Typical screening values for commonly used layer metals. Strength varies
# with product form and temper; verify these before using them for design.
LAYER_METALS = {
    "Aluminum 2024-T3": dict(Ftu=483, Fty=345, E=73100, density=2780, nu=0.33),
    "Aluminum 6061-T6": dict(Ftu=310, Fty=276, E=68900, density=2700, nu=0.33),
    "Aluminum 7075-T6": dict(Ftu=572, Fty=503, E=71700, density=2810, nu=0.33),
    "Aluminum 5052-H32": dict(Ftu=228, Fty=193, E=70300, density=2680, nu=0.33),
    "Titanium Ti-6Al-4V": dict(Ftu=950, Fty=880, E=114000, density=4430, nu=0.34),
    "Steel 4130": dict(Ftu=670, Fty=435, E=205000, density=7850, nu=0.29),
    "Stainless 304": dict(Ftu=515, Fty=205, E=193000, density=8000, nu=0.29),
    "Steel 17-4PH H900": dict(Ftu=1310, Fty=1170, E=197000, density=7800, nu=0.27),
}


# --------------------------------------------------------------------------
# Composite layup helper
# --------------------------------------------------------------------------
def parse_layup(text: str) -> List[float]:
    """'[0/45/-45/90]2s' -> list of ply angles. Accepts '+-45'/'±45'."""
    s = text.strip().replace("±", "+-").replace(" ", "")
    if not s:
        return []
    m = re.match(r"^\[(.*)\](\d*)(s|S)?$", s)
    if m:
        body, rep, sym = m.group(1), m.group(2), m.group(3)
    else:
        body, rep, sym = s, "", None
    seq: List[float] = []
    for tok in body.split("/"):
        if not tok:
            continue
        if tok.startswith("+-"):
            a = float(tok[2:])
            seq += [a, -a]
        else:
            seq.append(float(tok))
    seq = seq * (int(rep) if rep else 1)
    if sym:
        seq = seq + seq[::-1]
    return seq


def layup_summary(text: str) -> Dict[str, float]:
    """Ply count and % of 0 / +-45 / 90 / other plies, plus the 10 % rule."""
    plies = parse_layup(text)
    n = len(plies)
    if n == 0:
        return dict(n=0)
    cnt = dict(p0=0, p45=0, p90=0, other=0)
    for a in plies:
        a = ((a + 90.0) % 180.0) - 90.0          # normalise to [-90, 90)
        if abs(a) < 1e-6:
            cnt["p0"] += 1
        elif abs(abs(a) - 45.0) < 1e-6:
            cnt["p45"] += 1
        elif abs(abs(a) - 90.0) < 1e-6:
            cnt["p90"] += 1
        else:
            cnt["other"] += 1
    out = {k: 100.0 * v / n for k, v in cnt.items()}
    out["n"] = n
    out["ten_percent_rule"] = float(
        all(out[k] >= 10.0 for k in ("p0", "p45", "p90")))
    return out


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Layer:
    name: str
    kind: str                     # "composite" or "metal"
    thickness: float              # mm
    csk_depth: float = 0.0        # mm, countersink depth removed from bearing t
    bearing_ult: float = 0.0      # MPa allowable (B-basis / Fbru)
    bearing_yield: float = 0.0    # MPa, metal Fbry (0 = skip limit check)
    load_fraction: float = 1.0    # fraction of rivet load borne by this layer
    layup: str = ""


def default_fractions(n_planes: int) -> List[float]:
    """Layer bearing fraction = (number of adjacent shear planes)/n_planes.
    single [1,1]; double [.5,1,.5]; triple [1/3,2/3,2/3,1/3]."""
    n_layers = n_planes + 1
    out = []
    for i in range(n_layers):
        adj = (1 if i > 0 else 0) + (1 if i < n_layers - 1 else 0)
        out.append(adj / n_planes)
    return out


@dataclass
class JointConfig:
    n_planes: int                      # 1 single, 2 double, 3 triple shear
    layers: List[Layer]                # n_planes + 1 layers
    d_rivet: float                     # mm, driven diameter (shear area)
    d_hole: float                      # mm (bearing)
    rivet_mat: Dict[str, float]        # Ftu, Fty, Fsu
    ecc_mode: str = "concentric"       # concentric | analytical | user
    fos: float = 1.5
    ff: float = 1.15
    loads_are_ultimate: bool = False
    bearing_knockdown: float = 1.0     # extra factor on bearing allowables
    edge_dist: float = 0.0             # mm (0 = not checked)
    pitch: float = 0.0                 # mm (0 = not checked)
    min_e_d_comp: float = 3.0
    min_e_d_metal: float = 2.0
    min_s_d: float = 4.0


@dataclass
class RivetLoad:
    rivet_id: str
    case: str
    fx: float
    fy: float
    mx: float = 0.0
    my: float = 0.0


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def _ms(allow: float, applied: float) -> float:
    if applied <= 0.0:
        return INF
    return allow / applied - 1.0


def joint_warnings(cfg: JointConfig) -> List[str]:
    w = []
    if len(cfg.layers) != cfg.n_planes + 1:
        w.append("Number of layers does not match number of shear planes.")
    d = cfg.d_hole
    if cfg.edge_dist > 0:
        has_comp = any(l.kind == "composite" for l in cfg.layers)
        has_metal = any(l.kind == "metal" for l in cfg.layers)
        need = max(cfg.min_e_d_comp if has_comp else 0,
                   cfg.min_e_d_metal if has_metal else 0)
        if cfg.edge_dist / d < need:
            w.append("e/D = %.2f is below %.1f: bearing allowables may not "
                     "apply, check shear-out/cleavage." % (cfg.edge_dist / d, need))
    if cfg.pitch > 0 and cfg.pitch / d < cfg.min_s_d:
        w.append("s/D = %.2f is below %.1f." % (cfg.pitch / d, cfg.min_s_d))
    for l in cfg.layers:
        if l.kind == "composite" and l.layup:
            s = layup_summary(l.layup)
            if s.get("n", 0) and not s.get("ten_percent_rule", 1.0):
                w.append("%s: layup violates the 10%% rule (0/+-45/90); "
                         "quasi-isotropic bearing allowables do not apply." % l.name)
        if l.kind == "composite" and l.bearing_ult <= 0:
            w.append("%s: composite bearing check skipped (no allowable entered)." % l.name)
        if l.thickness - l.csk_depth <= 0:
            w.append("%s: countersink depth >= thickness." % l.name)
    return w


def analyze_rivet(cfg: JointConfig, ld: RivetLoad) -> Dict:
    f = 1.0 if cfg.loads_are_ultimate else cfg.fos * cfg.ff
    n = cfg.n_planes
    D, Dh = cfg.d_rivet, cfg.d_hole
    A = math.pi * D ** 2 / 4.0

    ps = math.hypot(ld.fx, ld.fy)                 # limit resultant shear
    p_ult = ps * f
    p_plane = p_ult / n                           # shear per plane
    tau = p_plane / A
    p_allow = cfg.rivet_mat["Fsu"] * A

    # --- bending moment on the rivet ---
    if cfg.ecc_mode == "concentric":
        m_ult = 0.0
    elif cfg.ecc_mode == "user":
        m_ult = math.hypot(ld.mx, ld.my) * f
    else:  # analytical eccentricity, worst shear plane
        arms = [(a.thickness + b.thickness) / 2.0
                for a, b in zip(cfg.layers, cfg.layers[1:])]
        m_ult = p_plane * max(arms, default=0.0)
    m_allow = cfg.rivet_mat["Ftu"] * math.pi * D ** 3 / 32.0
    sigma_b = 32.0 * m_ult / (math.pi * D ** 3)

    ms_shear = _ms(p_allow, p_plane)
    rs = p_plane / p_allow if p_allow else INF
    rb = m_ult / m_allow if m_allow else INF
    r = math.sqrt(rs ** 2 + rb ** 2)
    ms_int = INF if r == 0 else 1.0 / r - 1.0

    # --- bearing, every layer ---
    brg = []
    for l in cfg.layers:
        t_eff = l.thickness - l.csk_depth
        if t_eff <= 0:
            brg.append((l.name, INF, INF, INF)); continue
        sig = p_ult * l.load_fraction / (Dh * t_eff)
        ms_u = _ms(l.bearing_ult * cfg.bearing_knockdown, sig) if l.bearing_ult > 0 else INF
        ms_y = INF
        if l.kind == "metal" and l.bearing_yield > 0:
            sig_lim = ps * l.load_fraction / (Dh * t_eff)
            ms_y = _ms(l.bearing_yield, sig_lim)
        brg.append((l.name, sig, ms_u, ms_y))

    modes = [("Rivet shear", ms_shear), ("Rivet shear+bending", ms_int)]
    modes += [("Bearing " + b[0], b[2]) for b in brg]
    modes += [("Brg yield " + b[0], b[3]) for b in brg]
    gov, ms_min = min(modes, key=lambda x: x[1])

    return dict(rivet=ld.rivet_id, case=ld.case, Ps=ps, P_ult=p_ult,
                tau=tau, M_ult=m_ult, sigma_b=sigma_b,
                ms_shear=ms_shear, ms_int=ms_int, bearing=brg,
                ms_brg=min((b[2] for b in brg), default=INF),
                ms_brg_y=min((b[3] for b in brg), default=INF),
                ms_min=ms_min, governing=gov)


def analyze(cfg: JointConfig, loads: List[RivetLoad]) -> Tuple[List[Dict], List[str]]:
    res = [analyze_rivet(cfg, l) for l in loads]
    res.sort(key=lambda r: r["ms_min"])
    return res, joint_warnings(cfg)


# ======================================================================
# GUI
# ======================================================================
from PyQt5 import QtWidgets, QtGui, QtCore
from PyQt5.QtCore import Qt, pyqtSignal

LOAD_HEADERS = ["Rivet ID", "Load case", "Fx [N]", "Fy [N]",
                "Mx [N.mm]", "My [N.mm]"]
LAYER_HEADERS = ["Layer / material", "Type", "Layup (composite)", "Ply t [mm]",
                 "Thickness [mm]", "Csk depth [mm]", "E [MPa]", "Density [kg/m3]",
                 "Poisson ratio", "Ftu [MPa]", "Fty [MPa]", "Brg ult [MPa]",
                 "Brg yield [MPa]", "Load fraction"]
RESULT_HEADERS = ["Rivet", "Case", "Ps limit [N]", "P ult [N]",
                  "Shear tau [MPa]", "M ult [N.mm]", "MS shear",
                  "MS shear+bend", "MS bearing", "MS brg yield",
                  "MS min", "Governing"]
JOINT_TYPES = [("Single shear (2 layers)", 1), ("Double shear (3 layers)", 2),
               ("Triple shear (4 layers)", 3)]
ECC_MODES = [("Concentric (no moment)", "concentric"),
             ("Eccentric - analytical moment M = P(t1+t2)/2", "analytical"),
             ("Eccentric - use Mx, My from table", "user")]

LAYER_ROW_HEIGHT = 30
LAYER_TABLE_MAX_VISIBLE_ROWS = 6


class PasteTable(QtWidgets.QTableWidget):
    """Table that emits pasteRequested on Ctrl+V."""
    pasteRequested = pyqtSignal()

    def keyPressEvent(self, ev):
        if ev.matches(QtGui.QKeySequence.Paste):
            self.pasteRequested.emit()
            return
        super().keyPressEvent(ev)


class LoadChart(QtWidgets.QWidget):
    """Small dependency-free bar chart of resultant load by rivet."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = []
        self.setMinimumHeight(220)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                            QtWidgets.QSizePolicy.Fixed)

    def set_results(self, results):
        self.values = [("%s / %s" % (r["rivet"], r["case"]), r["Ps"])
                       for r in results]
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.drawText(8, 18, "Limit resultant load by rivet (N)")
        vals = self.values
        if not vals:
            p.drawText(8, 45, "Run an analysis to view load distribution.")
            return
        left, right, top, bottom = 58, self.width() - 12, 30, self.height() - 42
        vmax = max(v for _, v in vals) or 1
        p.setPen(QtGui.QPen(QtGui.QColor(100, 100, 100)))
        p.drawLine(left, top, left, bottom)
        p.drawLine(left, bottom, right, bottom)
        step = max(1, (right - left) // len(vals))
        bw = max(4, int(step * .65))
        for i, (label, value) in enumerate(vals):
            x = left + i * step + (step - bw) // 2
            h = int((bottom - top) * value / vmax)
            p.fillRect(x, bottom - h, bw, h, QtGui.QColor(57, 126, 190))
            p.setPen(QtGui.QColor(30, 30, 30))
            p.drawText(x - 5, bottom + 15, label[:12])
            p.drawText(x - 5, max(top + 12, bottom - h - 3), "%.0f" % value)


def _num(text, default=0.0):
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        return default


def _is_num(text):
    try:
        float(str(text).strip().replace(",", "."))
        return True
    except ValueError:
        return False


class RivetTab(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._results = []
        self._build_ui()
        self._on_joint_changed()
        self._on_material_changed()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # Everything lives in a scrollable content widget, so nothing ever
        # gets squeezed below its natural size (that squeeze is what caused
        # widgets to overlap). The outer layout of the tab is just the
        # scroll area.
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        outer.addWidget(scroll)
        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        root = QtWidgets.QVBoxLayout(content)

        # ---- rivet + joint inputs
        top = QtWidgets.QHBoxLayout()
        root.addLayout(top)

        gb = QtWidgets.QGroupBox("Rivet")
        gb.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        fl = QtWidgets.QFormLayout(gb)
        self.cb_mat = QtWidgets.QComboBox()
        self.cb_mat.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cb_mat.addItems(list(RIVET_MATERIALS.keys()) + ["Custom"])
        self.cb_mat.currentIndexChanged.connect(self._on_material_changed)
        self.le_d = QtWidgets.QLineEdit("4.76")
        self.le_dh = QtWidgets.QLineEdit("4.76")
        self.le_ftu = QtWidgets.QLineEdit()
        self.le_fty = QtWidgets.QLineEdit()
        self.le_fsu = QtWidgets.QLineEdit()
        self.le_e = QtWidgets.QLineEdit()
        for w in (self.le_d, self.le_dh, self.le_ftu, self.le_fty,
                  self.le_fsu, self.le_e):
            w.setValidator(QtGui.QDoubleValidator())
        fl.addRow("Material", self.cb_mat)
        fl.addRow("Driven diameter D [mm] (shear)", self.le_d)
        fl.addRow("Hole diameter [mm] (bearing)", self.le_dh)
        fl.addRow("Ftu [MPa]", self.le_ftu)
        fl.addRow("Fty [MPa]", self.le_fty)
        fl.addRow("Fsu [MPa]", self.le_fsu)
        fl.addRow("E [MPa]", self.le_e)
        top.addWidget(gb, 1)

        gj = QtWidgets.QGroupBox("Joint")
        gj.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        fj = QtWidgets.QFormLayout(gj)
        self.cb_joint = QtWidgets.QComboBox()
        self.cb_joint.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cb_joint.addItems([j[0] for j in JOINT_TYPES])
        self.cb_joint.currentIndexChanged.connect(self._on_joint_changed)
        self.cb_ecc = QtWidgets.QComboBox()
        self.cb_ecc.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cb_ecc.addItems([e[0] for e in ECC_MODES])
        self.le_fos = QtWidgets.QLineEdit("1.5")
        self.le_ff = QtWidgets.QLineEdit("1.15")
        self.chk_ult = QtWidgets.QCheckBox("Loads are already ultimate "
                                           "(no factors applied)")
        self.le_kd = QtWidgets.QLineEdit("1.0")
        self.le_edge = QtWidgets.QLineEdit("0")
        self.le_pitch = QtWidgets.QLineEdit("0")
        for w in (self.le_fos, self.le_ff, self.le_kd, self.le_edge,
                  self.le_pitch):
            w.setValidator(QtGui.QDoubleValidator())
        fj.addRow("Joint type", self.cb_joint)
        fj.addRow("Load path", self.cb_ecc)
        fj.addRow("Factor of safety", self.le_fos)
        fj.addRow("Fitting factor", self.le_ff)
        fj.addRow("", self.chk_ult)
        fj.addRow("Bearing allowable knockdown", self.le_kd)
        fj.addRow("Edge distance e [mm] (0 = skip)", self.le_edge)
        fj.addRow("Pitch s [mm] (0 = skip)", self.le_pitch)
        top.addWidget(gj, 1)

        # ---- layers
        gl = QtWidgets.QGroupBox("Layers through the rivet (composite and/or metal)")
        gl.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        vl = QtWidgets.QVBoxLayout(gl)
        self.tbl_layers = QtWidgets.QTableWidget(0, len(LAYER_HEADERS))
        self.tbl_layers.setHorizontalHeaderLabels(LAYER_HEADERS)
        # The layer editor has many engineering fields. Give columns fixed,
        # generous widths and let the table scroll horizontally, rather than
        # squeezing every column and dropdown into the window width.
        self.tbl_layers.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Interactive)
        for col, width in enumerate([160, 100, 150, 80, 100, 95, 90, 105,
                                     90, 85, 85, 95, 100, 100]):
            self.tbl_layers.setColumnWidth(col, width)
        self.tbl_layers.verticalHeader().setDefaultSectionSize(LAYER_ROW_HEIGHT)
        self.tbl_layers.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.tbl_layers.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        # Fixed vertical size policy: the table's own height is driven
        # explicitly by _update_layer_table_height() (below), and it never
        # gets stretched or squeezed by the surrounding layout.
        self.tbl_layers.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                       QtWidgets.QSizePolicy.Fixed)
        self.tbl_layers.setAlternatingRowColors(True)
        vl.addWidget(self.tbl_layers)
        layer_buttons = QtWidgets.QHBoxLayout()
        b_layer_add = QtWidgets.QPushButton("Add layer")
        b_layer_remove = QtWidgets.QPushButton("Remove selected layer")
        layer_buttons.addWidget(b_layer_add)
        layer_buttons.addWidget(b_layer_remove)
        layer_buttons.addStretch()
        vl.addLayout(layer_buttons)
        b_layer_add.clicked.connect(self._add_layer)
        b_layer_remove.clicked.connect(self._remove_layer)
        self.tbl_layers.itemChanged.connect(self._layer_name_changed)
        self.lb_layup = QtWidgets.QLabel(
            "Layup format: [0/45/-45/90]2s, [0/+-45/90]s or 0/45/-45/90. "
            "If a layup and ply thickness are given, thickness = plies x ply t. "
            "Composite E and density are optional descriptive inputs. Composite "
            "bearing is only checked when a measured/design Brg ult is entered. "
            "For metal presets, set Type to Metal, then enter the exact material "
            "name (for example Aluminum 6061-T6) to fill typical properties.")
        self.lb_layup.setWordWrap(True)
        vl.addWidget(self.lb_layup)
        root.addWidget(gl)

        # ---- loads
        gload = QtWidgets.QGroupBox("Rivet loads (limit, from Nastran results)")
        vg = QtWidgets.QVBoxLayout(gload)
        bl = QtWidgets.QHBoxLayout()
        b_paste = QtWidgets.QPushButton("Paste from Excel")
        b_import = QtWidgets.QPushButton("Import CSV / XLSX")
        b_add = QtWidgets.QPushButton("Add row")
        b_clear = QtWidgets.QPushButton("Clear")
        self.chk_over = QtWidgets.QCheckBox("overwrite")
        self.chk_over.setChecked(True)
        for b in (b_paste, b_import, b_add, b_clear):
            bl.addWidget(b)
        bl.addWidget(self.chk_over)
        bl.addStretch()
        vg.addLayout(bl)
        self.tbl_loads = PasteTable(0, len(LOAD_HEADERS))
        self.tbl_loads.setHorizontalHeaderLabels(LOAD_HEADERS)
        self.tbl_loads.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch)
        self.tbl_loads.setMinimumHeight(160)
        self.tbl_loads.pasteRequested.connect(self._paste)
        vg.addWidget(self.tbl_loads)
        b_paste.clicked.connect(self._paste)
        b_import.clicked.connect(self._import_file)
        b_add.clicked.connect(lambda: self._add_load_row())
        b_clear.clicked.connect(lambda: self.tbl_loads.setRowCount(0))
        root.addWidget(gload)

        # ---- run + results
        br = QtWidgets.QHBoxLayout()
        b_run = QtWidgets.QPushButton("Run rivet analysis")
        b_exp = QtWidgets.QPushButton("Export results (CSV)")
        b_run.clicked.connect(self.run_analysis)
        b_exp.clicked.connect(self._export)
        br.addWidget(b_run)
        br.addWidget(b_exp)
        br.addStretch()
        root.addLayout(br)
        self.lb_summary = QtWidgets.QLabel("")
        self.lb_summary.setWordWrap(True)
        root.addWidget(self.lb_summary)
        self.tbl_res = QtWidgets.QTableWidget(0, len(RESULT_HEADERS))
        self.tbl_res.setHorizontalHeaderLabels(RESULT_HEADERS)
        self.tbl_res.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch)
        self.tbl_res.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl_res.setMinimumHeight(180)
        self.tbl_res.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                    QtWidgets.QSizePolicy.Fixed)
        root.addWidget(self.tbl_res)
        self.chart = LoadChart()
        root.addWidget(self.chart)
        root.addStretch()

    # ------------------------------------------------------------ handlers
    def _update_layer_table_height(self):
        """Size the layers table to fit its rows (up to a cap), so it never
        overlaps the buttons/label below it and never gets squeezed by the
        surrounding layout."""
        rows = self.tbl_layers.rowCount()
        header_h = self.tbl_layers.horizontalHeader().height()
        visible_rows = max(1, min(rows, LAYER_TABLE_MAX_VISIBLE_ROWS))
        h = header_h + visible_rows * LAYER_ROW_HEIGHT + 6
        self.tbl_layers.setFixedHeight(h)

    def reset(self):
        """Back to defaults (called from BAT menu File -> New)."""
        self.cb_mat.setCurrentIndex(0)
        self.le_d.setText("4.76")
        self.le_dh.setText("4.76")
        self.cb_joint.setCurrentIndex(0)
        self.cb_ecc.setCurrentIndex(0)
        self.le_fos.setText("1.5")
        self.le_ff.setText("1.15")
        self.chk_ult.setChecked(False)
        self.le_kd.setText("1.0")
        self.le_edge.setText("0")
        self.le_pitch.setText("0")
        self.tbl_layers.setRowCount(0)
        self._on_joint_changed()
        self.tbl_loads.setRowCount(0)
        self.tbl_res.setRowCount(0)
        self.chart.set_results([])
        self.lb_summary.setText("")
        self._results = []

    def _on_material_changed(self):
        name = self.cb_mat.currentText()
        props = RIVET_MATERIALS.get(name)
        editable = props is None
        for w in (self.le_ftu, self.le_fty, self.le_fsu, self.le_e):
            w.setReadOnly(not editable)
        if props:
            self.le_ftu.setText("%.0f" % props["Ftu"])
            self.le_fty.setText("%.0f" % props["Fty"])
            self.le_fsu.setText("%.0f" % props["Fsu"])
            self.le_e.setText("%.0f" % props["E"])

    def _on_joint_changed(self):
        n = JOINT_TYPES[self.cb_joint.currentIndex()][1]
        fr = default_fractions(n)
        old = self.tbl_layers.rowCount()
        self.tbl_layers.setRowCount(n + 1)
        for i in range(n + 1):
            if i >= old:
                self.tbl_layers.setItem(i, 0, QtWidgets.QTableWidgetItem("Layer %d" % (i + 1)))
                cb = QtWidgets.QComboBox()
                cb.addItems(["Composite", "Metal"])
                cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
                self.tbl_layers.setCellWidget(i, 1, cb)
                for c, txt in ((2, ""), (3, "0.125"), (4, "3.0"), (5, "0"),
                               (6, ""), (7, ""), (8, "0.30"), (9, ""), (10, ""), (11, ""), (12, "")):
                    self.tbl_layers.setItem(i, c, QtWidgets.QTableWidgetItem(txt))
            # default fractions follow the joint type (user may overwrite after)
            self.tbl_layers.setItem(i, 13, QtWidgets.QTableWidgetItem("%.4g" % fr[i]))
        self._update_layer_table_height()

    def _add_layer(self):
        r = self.tbl_layers.rowCount()
        self.tbl_layers.insertRow(r)
        self.tbl_layers.setItem(r, 0, QtWidgets.QTableWidgetItem("Layer %d" % (r + 1)))
        cb = QtWidgets.QComboBox()
        cb.addItems(["Composite", "Metal"])
        cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.tbl_layers.setCellWidget(r, 1, cb)
        for c, value in enumerate(["", "0.125", "3.0", "0", "", "", "0.30", "", "", "", "", "1.0"], 2):
            self.tbl_layers.setItem(r, c, QtWidgets.QTableWidgetItem(value))
        self._update_layer_table_height()

    def _remove_layer(self):
        for r in sorted({ix.row() for ix in self.tbl_layers.selectedIndexes()}, reverse=True):
            self.tbl_layers.removeRow(r)
        self._update_layer_table_height()

    def _layer_name_changed(self, item):
        if item.column() != 0:
            return
        row = item.row()
        cb = self.tbl_layers.cellWidget(row, 1)
        props = LAYER_METALS.get(item.text().strip()) if cb and cb.currentText() == "Metal" else None
        if props:
            self.tbl_layers.blockSignals(True)
            for c, key in ((6, "E"), (7, "density"), (8, "nu"), (9, "Ftu"), (10, "Fty")):
                self.tbl_layers.item(row, c).setText(str(props[key]))
            self.tbl_layers.blockSignals(False)

    def _add_load_row(self, values=None):
        r = self.tbl_loads.rowCount()
        self.tbl_loads.insertRow(r)
        values = values or [""] * len(LOAD_HEADERS)
        for c, v in enumerate(values[:len(LOAD_HEADERS)]):
            self.tbl_loads.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))

    def _fill_loads(self, rows):
        """rows: list of lists of strings. Skips a header row, pads columns."""
        if rows and len(rows[0]) >= 4 and not _is_num(rows[0][2]):
            rows = rows[1:]
        if self.chk_over.isChecked():
            self.tbl_loads.setRowCount(0)
        existing = {(self.tbl_loads.item(r, 0).text(), self.tbl_loads.item(r, 1).text())
                    for r in range(self.tbl_loads.rowCount())
                    if self.tbl_loads.item(r, 0) and self.tbl_loads.item(r, 1)}
        skipped = 0
        for row in rows:
            if len(row) < 4 or not _is_num(row[2]) or not _is_num(row[3]):
                skipped += 1
                continue
            row = (list(row) + ["0", "0"])[:6]
            key = (row[0], row[1])
            if key in existing:              # double-entry check
                skipped += 1
                continue
            existing.add(key)
            self._add_load_row([("0" if v.strip() == "" and c >= 4 else v.strip())
                                for c, v in enumerate(row)])
        if skipped:
            QtWidgets.QMessageBox.information(
                self, "Rivet loads", "%d row(s) skipped (bad numbers, header "
                "or duplicate rivet ID + load case)." % skipped)

    def _paste(self):
        text = QtWidgets.QApplication.clipboard().text()
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            if "\t" in line:
                rows.append(line.split("\t"))
            else:
                rows.append(line.replace(";", ",").split(","))
        self._fill_loads(rows)

    def _import_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import rivet loads", "", "Tables (*.csv *.txt *.xlsx)")
        if not path:
            return
        rows = []
        try:
            if path.lower().endswith(".xlsx"):
                import openpyxl
                ws = openpyxl.load_workbook(path, data_only=True).active
                for r in ws.iter_rows(values_only=True):
                    rows.append(["" if v is None else str(v) for v in r])
            else:
                with open(path, newline="") as fh:
                    sample = fh.read(2048)
                    fh.seek(0)
                    try:
                        dialect = csv.Sniffer().sniff(sample, ",;\t")
                    except csv.Error:
                        dialect = csv.excel
                    rows = [r for r in csv.reader(fh, dialect) if r]
        except ImportError:
            QtWidgets.QMessageBox.warning(self, "Import", "Reading .xlsx needs "
                                          "openpyxl (pip install openpyxl).")
            return
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Import", str(e))
            return
        self._fill_loads(rows)

    # -------------------------------------------------------------- analysis
    def _read_layers(self):
        layers = []
        for i in range(self.tbl_layers.rowCount()):
            g = lambda c: (self.tbl_layers.item(i, c).text()
                           if self.tbl_layers.item(i, c) else "")
            kind = self.tbl_layers.cellWidget(i, 1).currentText().lower()
            layup, ply_t, t = g(2), _num(g(3)), _num(g(4))
            if kind == "composite" and layup.strip():
                n = len(parse_layup(layup))
                if n and ply_t > 0:
                    t = n * ply_t
                    self.tbl_layers.item(i, 4).setText("%.4g" % t)
            layers.append(Layer(
                name=g(0) or "Layer %d" % (i + 1), kind=kind, thickness=t,
                csk_depth=_num(g(5)), bearing_ult=_num(g(11)),
                bearing_yield=_num(g(12)), load_fraction=_num(g(13), 1.0),
                layup=layup))
        return layers

    def _read_loads(self):
        out = []
        for r in range(self.tbl_loads.rowCount()):
            g = lambda c: (self.tbl_loads.item(r, c).text()
                           if self.tbl_loads.item(r, c) else "")
            if not g(0) and not g(2):
                continue
            out.append(RivetLoad(g(0) or "R%d" % (r + 1), g(1) or "LC1",
                                    _num(g(2)), _num(g(3)),
                                    _num(g(4)), _num(g(5))))
        return out

    def run_analysis(self):
        n = JOINT_TYPES[self.cb_joint.currentIndex()][1]
        d = _num(self.le_d.text())
        dh = _num(self.le_dh.text()) or d
        if d <= 0:
            QtWidgets.QMessageBox.warning(self, "Rivets", "Enter a rivet diameter.")
            return
        loads = self._read_loads()
        if not loads:
            QtWidgets.QMessageBox.warning(self, "Rivets", "No rivet loads entered.")
            return
        cfg = JointConfig(
            n_planes=n, layers=self._read_layers(), d_rivet=d, d_hole=dh,
            rivet_mat=dict(Ftu=_num(self.le_ftu.text()), Fty=_num(self.le_fty.text()),
                           Fsu=_num(self.le_fsu.text())),
            ecc_mode=ECC_MODES[self.cb_ecc.currentIndex()][1],
            fos=_num(self.le_fos.text(), 1.5), ff=_num(self.le_ff.text(), 1.15),
            loads_are_ultimate=self.chk_ult.isChecked(),
            bearing_knockdown=_num(self.le_kd.text(), 1.0),
            edge_dist=_num(self.le_edge.text()), pitch=_num(self.le_pitch.text()))
        self._results, warns = analyze(cfg, loads)
        self._show_results(warns)

    def _show_results(self, warns):
        fmt = lambda v: "-" if math.isinf(v) else "%.3f" % v
        self.tbl_res.setRowCount(len(self._results))
        for r, x in enumerate(self._results):
            vals = [x["rivet"], x["case"], "%.1f" % x["Ps"], "%.1f" % x["P_ult"],
                    "%.1f" % x["tau"], "%.1f" % x["M_ult"], fmt(x["ms_shear"]),
                    fmt(x["ms_int"]), fmt(x["ms_brg"]), fmt(x["ms_brg_y"]),
                    fmt(x["ms_min"]), x["governing"]]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if x["ms_min"] < 0:
                    it.setBackground(QtGui.QColor(255, 200, 200))
                self.tbl_res.setItem(r, c, it)
        crit = self._results[0]
        self.chart.set_results(self._results)
        msg = ("Critical rivet: %s, load case %s, MS = %s, governing: %s. "
               "%d of %d rivet/case results have MS < 0." % (
                   crit["rivet"], crit["case"], fmt(crit["ms_min"]),
                   crit["governing"],
                   sum(1 for x in self._results if x["ms_min"] < 0),
                   len(self._results)))
        if warns:
            msg += "\nWarnings:\n- " + "\n- ".join(warns)
        self.lb_summary.setText(msg)

    def _export(self):
        if not self._results:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export results", "rivet_results.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(RESULT_HEADERS)
            for r in range(self.tbl_res.rowCount()):
                w.writerow([self.tbl_res.item(r, c).text()
                            for c in range(self.tbl_res.columnCount())])


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = RivetTab()
    w.setWindowTitle("Rivet Analysis Tool")
    w.resize(1300, 950)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
