"""RIVET_BOLT_COMB.py - Bolt Analysis Tool + Rivets + Nastran import, in ONE file.
Run:  python RIVET_BOLT_COMB.py   (GUI)     python RIVET_BOLT_COMB.py --cli -i my.inp   (bolt analysis, no GUI)
Needs src/, db/ and config/bat.ini next to it.  Nastran case control: FORCE(PRINT,SORT1)=ALL.
Rivet material allowables are indicative placeholders: validate against certified data before design use.

=====================================================================================================
 WHERE TO FIND FORMULAS AND MATERIAL PROPERTIES
 Press Ctrl+F (one file) or Ctrl+Shift+F (whole folder) and search for the tag, e.g.  [F-B05]
 Search "[F-" for every formula, "[M-" for every material / property source.
=====================================================================================================
 MATERIAL PROPERTIES AND DATABASES
   db/materials.mat  E, sig_u, sig_y, CTE of bolt and clamped-part materials   (text file - edit to add materials)
   db/*.bolt         bolt geometry: d, pitch, d2, d3, As, head diameter          (text file)
   db/*.wshr         washer / shim dimensions                                    (text file)
   [M-01]  RIVET_BOLT_COMB.py         rivet Ftu / Fsu allowables (RIVET_MATERIALS)
   [M-02]  RIVET_BOLT_COMB.py         laminate bearing allowables Fbru per BDF material ID
   [M-03]  RIVET_BOLT_COMB.py         MAT1 / MAT8 cards read from the BDF, converted to MPa
   [M-04]  RIVET_BOLT_COMB.py         model unit detection (mm/N/MPa or m/N/Pa ...)
   [M-05]  src/BoltAnalysisBase.py    bolt + bolt material picked for the analysis
   [M-06]  src/functions/Material.py  how a materials.mat line becomes E, sig_u, sig_y, alpha
   [M-07]  src/functions/Bolt.py      bolt areas A1, A3, stress diameter d_s, thread slope
   [M-08]  src/PyNastranLaminate.py   ply stiffness used for the core test
   [M-09]  src/BoltStack.py           BDF material name -> materials.mat entry
   [M-10]  src/LaminateStrength.py    ply strengths Xt Xc Yt Yc S from MAT8 / MAT1

 BOLT FORMULAS  (ECSS-E-HB-32-23A, the only bolt method the GUI runs)
   [F-B01] src/Ecss.py   clamped length l_K, bolt compliance delta_b
   [F-B02] src/Ecss.py   clamped-part compliance delta_c (cone / sleeve), A_sub
   [F-B03] src/Ecss.py   load factor Phi, Phi_n
   [F-B04] src/Ecss.py   embedding preload loss F_Z
   [F-B05] src/Ecss.py   preload from tightening torque (thread + head friction)
   [F-B05a] src/BoltAnalysisBase.py   prevailing torque M_p
   [F-B06] src/Ecss.py   service preload F_V
   [F-B07] src/Ecss.py   stresses after tightening, utilization
   [F-B08] src/Ecss.py   gapping limit
   [F-B09] src/Ecss.py   per load case FA, FQ, FPA, FSA, required clamp force
   [F-B10] src/Ecss.py   slippage margin
   [F-B11] src/Ecss.py   gapping margin
   [F-B12] src/Ecss.py   yield / ultimate margins
   [F-B13] src/Ecss.py   global slippage margin
   [F-B14] src/BoltAnalysisBase.py   thermal preload change
   [F-B15] src/BoltAnalysisBase.py   pressure under bolt head / washer
   [F-B16] src/BoltAnalysisBase.py   pass / fail rule and printing of margins
   [F-B17] src/BoltAnalysisBase.py   plausibility warnings

 RIVET FORMULAS  (this file, section RIVET ENGINE)
   [F-R01] rivet diameter from the BDF property card + roundness test
   [F-R02] MS = allowable / applied - 1, 'no load' threshold
   [F-R03] shear  Fsu*pi*D^2/4 vs Ps*factors/planes | axial  Ftu*pi*D^2/4 vs |Fz|*factors
           bending  Ftu*pi*D^3/32 vs hypot(Mx,My)*factors          (factors = FOS * fitting factor)
   [F-R04] pass / fail rule (signed MS vs Minimum MS)

 COMPOSITE BEARING  (src/PyNastranLaminate.py)
   [F-L01] core detection      [F-L02] bearing thickness      [F-L03] sigma = P/(D*t), MS = Fbru/sigma - 1
   [F-L04] number of rivets needed (bearing only)      [F-L05] laminate strength of a PCOMP card
 LAMINATE STRENGTH AND FASTENER PREDICTION  (src/LaminateStrength.py)
   [F-L06] classical laminate theory, first-ply failure   [F-L07] S_xxT / S_xxC / S_yyT / S_xyS
   [F-L08] fasteners needed: bearing, net tension, wedge split, shear-out, tension+shear-out, fastener shear
   [M-10]  ply strengths read from MAT8 / MAT1

 CLAMPED PARTS FROM A BDF  (src/BoltStack.py)
   [F-S01] PSOLID plate thickness      [F-S02] plate layer from PSHELL / MAT1

 FILE SECTIONS (search the banner text, e.g. "== RIVET ENGINE")
   THEME | NASTRAN / PATRAN READER | NASTRAN IMPORT DIALOG | RIVET ENGINE | MAIN WINDOW | ENTRY POINT
====================================================================================================="""
import os, sys, csv, math, re, argparse, logging, configparser, webbrowser
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from string import Template
from typing import Dict, List, Optional, Tuple, Set, Iterable
import numpy as np
from PyQt5 import QtWidgets, uic, QtCore, QtGui
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QApplication
from PyQt5.QtCore import Qt, pyqtSignal
import src.EsaPss as esapss
import src.Ecss as ecss
import src.BoltAnalysisBase as bab
import src.TorqueTable as torque_table
import src.ThreadPullOut as thread_pull_out
import src.PyNastranLaminate as pnl
import src.LaminateStrength as lstr
import src.functions.InputFileParser as fp
import src.functions.MaterialManager as mat
import src.functions.BoltManager as bm
import src.functions.exceptions as ex
from src.gui.GuiInputHandler import GuiInputHandler
from src.gui.FlangeGuiWindow import FlangeWindow, NumericDelegate, NumericDelegatePositive
from src.gui.BoltInfoWindow import BoltInfoWindow
from src.gui.MatInfoWindow import MatInfoWindow
from src.gui.TorqueInfoWindow import TorqueInfoWindow
from src.gui.ImageInfoWindow import ImageInfoWindow

__version__ = "0.9.3"
W = QtWidgets

# ============================== THEME ==============================
_KEYS = ("bg card input alt border border_strong text muted primary primary_hover hover pressed sel "
         "header header_text ok ok_bg ok_text warn warn_bg warn_text fail fail_bg fail_text").split()
LIGHT = dict(zip(_KEYS, "#F3F5F9 #FFFFFF #FFFFFF #F7F9FC #D8DEE9 #B4BDCC #1F2937 #6B7280 #2563EB #1D4ED8 "
                 "#EAF0FB #D6E2F8 #CFE0FF #E8EDF5 #334155 #16A34A #E7F6EC #14532D #D97706 #FEF3C7 #78350F "
                 "#DC2626 #FDE8E8 #7F1D1D".split()))
DARK = dict(zip(_KEYS, "#171B22 #212631 #1B1F28 #242A36 #323A49 #4A5568 #E5E9F0 #9AA5B8 #4C8DF6 #6AA0F8 "
                "#2B3342 #344056 #2F4A78 #2A3140 #CBD5E1 #34D399 #153324 #A7F3D0 #FBBF24 #3A2D10 #FDE68A "
                "#F87171 #3F1A1D #FECACA".split()))
_MODE, _PAL, WARN_MS = "light", LIGHT, 0.25
_QSS = Template(r"""
* { font-family: Arial, Helvetica, sans-serif; font-size: ${fs}pt; }
QTextEdit, QPlainTextEdit, QLabel[mono="true"] { font-family: Consolas, "Courier New", monospace; }
QMainWindow, QDialog { background: $bg; } QWidget { color: $text; }
QScrollArea { border: none; background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }
QTabWidget::pane { border: 1px solid $border; border-radius: 10px; background: $card; top: -1px; }
QTabBar::tab { background: transparent; color: $muted; padding: 10px 26px; min-width: 90px; margin: 3px 3px 0 0;
  border: 1px solid transparent; border-top-left-radius: 8px; border-top-right-radius: 8px; }
QTabBar::tab:hover { background: $hover; color: $text; }
QTabBar::tab:selected { background: $card; color: $primary; border: 1px solid $border; border-top: 3px solid $primary; border-bottom-color: $card; }
QTabBar::tab:disabled { color: $border_strong; }
QGroupBox { background: $card; border: 1px solid $border; border-radius: 10px; margin-top: 16px; padding: 18px 12px 12px 12px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 14px; padding: 0 7px; color: $primary; background: $card; font-weight: 700; }
QLabel[hint="true"] { color: $muted; }
QLabel#banner { background: $card; border: 1px solid $border; border-left: 5px solid $border_strong; border-radius: 8px; padding: 8px 12px; }
QLabel#banner[state="ok"] { background: $ok_bg; border-color: $ok; color: $ok_text; }
QLabel#banner[state="warn"] { background: $warn_bg; border-color: $warn; color: $warn_text; }
QLabel#banner[state="fail"] { background: $fail_bg; border-color: $fail; color: $fail_text; }
QPushButton { background: $card; border: 1px solid $border_strong; border-radius: 7px; padding: 7px 15px; min-height: 18px; }
QPushButton:hover { background: $hover; border-color: $primary; } QPushButton:pressed { background: $pressed; }
QPushButton:disabled { color: $muted; background: $bg; border-color: $border; }
QPushButton[role="primary"] { background: $primary; color: white; border: 1px solid $primary; font-weight: 700; }
QPushButton[role="primary"]:hover { background: $primary_hover; } QPushButton[role="primary"]:disabled { background: $border_strong; color: $card; }
QPushButton[role="danger"] { color: $fail; border-color: $fail; } QPushButton[role="danger"]:hover { background: $fail_bg; }
QToolButton { border: 1px solid transparent; border-radius: 4px; padding: 2px 4px; } QToolButton:hover { background: $hover; border-color: $border; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit { background: $input; border: 1px solid $border_strong;
  border-radius: 7px; padding: 5px 8px; selection-background-color: $primary; selection-color: white; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QTextEdit:focus { border: 1px solid $primary; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled { background: $bg; color: $muted; border-color: $border; }
QComboBox QAbstractItemView { background: $input; color: $text; border: 1px solid $border_strong; selection-background-color: $primary; selection-color: white; }
QCheckBox, QRadioButton { spacing: 7px; } QCheckBox:disabled, QRadioButton:disabled { color: $muted; }
QTableWidget, QTableView { background: $input; alternate-background-color: $alt; gridline-color: $border; border: 1px solid $border;
  border-radius: 8px; selection-background-color: $sel; selection-color: $text; outline: 0; }
QHeaderView::section { background: $header; color: $header_text; padding: 5px 4px; border: none; border-right: 1px solid $border;
  border-bottom: 1px solid $border; font-weight: 700; } QTableCornerButton::section { background: $header; border: none; }
QMenuBar, QStatusBar, QToolBar { background: $card; border: none; } QMenuBar { border-bottom: 1px solid $border; padding: 3px 6px; }
QStatusBar { border-top: 1px solid $border; color: $muted; } QToolBar { border-bottom: 1px solid $border; spacing: 8px; padding: 6px 10px; }
QMenuBar::item { padding: 7px 12px; border-radius: 6px; background: transparent; } QMenuBar::item:selected { background: $hover; }
QMenu { background: $card; border: 1px solid $border; padding: 4px; } QMenu::item { padding: 6px 26px; border-radius: 4px; }
QMenu::item:selected { background: $primary; color: white; }
QLineEdit[missing="true"] { background: $warn_bg; border: 1px solid $warn; }
QToolBar QToolButton { padding: 7px 12px; border-radius: 7px; } QToolBar::separator { background: $border; width: 1px; margin: 5px 4px; }
QToolTip { background: $card; color: $text; border: 1px solid $border_strong; padding: 5px 7px; }
QScrollBar:vertical { background: transparent; width: 12px; } QScrollBar:horizontal { background: transparent; height: 12px; }
QScrollBar::handle { background: $border_strong; border-radius: 5px; margin: 2px; min-height: 28px; min-width: 28px; }
QScrollBar::handle:hover { background: $muted; } QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
""")


def current_palette(): return _PAL
def current_mode(): return _MODE


MS_MIN = 0.0   # project reference: an MS below this value is reported as a failure (0 = MS >= 0 holds)
_MS_MIN_FIELDS = []   # every line edit that shows MS_MIN; they are kept in step with each other


def set_ms_min(value, default=0.0):
    """Set the minimum acceptable MS for the whole session (rivet AND bolt results).
    Each design project sets its own reference, e.g. 0.5 or 1.0; 0 means the plain MS >= 0 rule.
    Every bound field is updated, so the Bolts tab, the Rivets tab and the Nastran import dialog
    always show and use the same value.  Returns the value actually applied."""
    global MS_MIN
    try: v = float(str(value).strip().replace(",", "."))
    except (ValueError, AttributeError, TypeError): v = default
    MS_MIN = max(0.0, v)
    bab.set_mos_min(MS_MIN)                 # keep the printed bolt report on the same reference
    pnl.set_ms_min(MS_MIN)                  # and the composite bearing check
    txt = "%g" % MS_MIN
    for le in list(_MS_MIN_FIELDS):
        try:
            if le.text() != txt:
                le.blockSignals(True); le.setText(txt); le.blockSignals(False)
        except RuntimeError:                # the widget was destroyed with its window
            _MS_MIN_FIELDS.remove(le)
    try: QtCore.QSettings("BAT", "BoltAnalysisTool").setValue("ms_min", MS_MIN)
    except Exception: pass
    return MS_MIN


MS_MIN_TIP = ("Minimum MS your design project accepts. Every margin below this value is reported as FAIL (red) - in the bolt "
              "report and in the rivet results.\n"
              "0 = the plain rule, i.e. only an exhausted margin (MS < 0) fails.\n"
              "Typical project references: 0 (MS ≥ 0), 0.5, 1.0. The computed margins do not change - only the pass / fail criterion "
              "moves.\nThe same value appears on the Bolts tab, the Rivets tab and in the Nastran import dialog; it is remembered between "
              "sessions and saved with the rivet setup.")


def register_ms_min_field(le):
    """Bind a line edit to the session MS reference: it writes on edit and follows every other copy."""
    le.setText("%g" % MS_MIN); le.setValidator(QtGui.QDoubleValidator(0.0, 1e6, 3))
    le.editingFinished.connect(lambda: set_ms_min(le.text()))
    _MS_MIN_FIELDS.append(le)
    return le


def load_saved_ms_min():
    """Restore the reference the user last entered (QSettings), so it survives a restart."""
    try: set_ms_min(QtCore.QSettings("BAT", "BoltAnalysisTool").value("ms_min", 0.0))
    except Exception: pass
    return MS_MIN


def ms_min_note():
    """One line describing the rule in force, for banners and reports."""
    return ("Minimum MS = %.3g: a result PASSES when the MS shown is %.3g or more (green), and FAILS below it (red)."
            % (MS_MIN, MS_MIN)) if MS_MIN > 0 else \
        "Minimum MS = 0: a result PASSES when MS >= 0 and FAILS below it (red)."


class _NoLoad(float):
    """A margin that does not exist because NOTHING IS APPLIED in that mode.

    It is a float that is infinite, so every rule that already ignores an infinite margin keeps
    ignoring it: it stays out of MS min, out of the governing mode and out of the PASS / FAIL
    verdict.  Its cell is left EMPTY - a rivet that carries no axial force has no axial margin, and
    there is nothing to print for it."""
    __slots__ = ()


NO_LOAD = _NoLoad("inf")


def no_load(ms):
    """True when this margin is absent because no load was applied (as opposed to not checked)."""
    return isinstance(ms, _NoLoad)


# [F-R04] RIVET PASS / FAIL RULE - signed MS against the Minimum MS
def status_for_ms(ms):
    """MS -> fail / warn / ok / na (None, inf or nan: the check produced no margin).

    The SIGNED margin is judged.  With a reference entered (MS_MIN > 0) it passes at or above the
    reference and fails below it; with none, MS < 0 fails and the 0 .. 0.25 band is flagged amber
    as a thin margin.  (This used to compare |MS|, so a margin of -0.999 - the applied load
    1000x the allowable - passed a 0.5 reference.  A negative margin always fails now, the same
    rule the composite bearing check and the bolt report use.)"""
    if ms is None or math.isinf(ms) or math.isnan(ms): return "na"
    if MS_MIN > 0: return "fail" if ms < MS_MIN else "ok"
    return "fail" if ms < 0 else "warn" if ms < WARN_MS else "ok"


def ms_tip(ms):
    """Cell tooltip: the computed margin and what the pass / fail rule makes of it."""
    if no_load(ms):
        return ("This rivet carries no load in this mode, so no margin was calculated and the cell is left empty.\n"
                "It takes no part in MS min, the governing mode or the PASS / FAIL verdict - the rivet is judged on "
                "the modes that actually carry load.")
    if ms is None or math.isinf(ms) or math.isnan(ms): return "Not checked - no margin was produced."
    extra = ("\nComputed MS = %.4f: the applied load is %.1f%% ABOVE the allowable." % (ms, abs(ms) * 100)) if ms < 0 \
        else "\nComputed MS = %.4f." % ms
    return ms_min_note() + extra


def ms_verdict(ms):
    """Verdict of one margin against the project reference: PASS, FAIL, or '-' if nothing was checked."""
    st = status_for_ms(ms)
    return "-" if st == "na" else "FAIL" if st == "fail" else "PASS"


def ms_passes(ms):
    """True only when this margin meets the reference (an unchecked mode, MS = inf, is not a failure)."""
    return status_for_ms(ms) != "fail"


def ms_rank(ms):
    """Sort key that orders margins the way the pass / fail rule judges them (the signed MS), so the
    worst mode by this key is always the one that decides the row."""
    if ms is None or math.isnan(ms): return INF
    return ms


def worst_mode(modes):
    """-> (name, MS) of the failure mode that governs the row under the rule in force.
    A row FAILS if any one of its checks fails, and that check is exactly this one."""
    checked = [(n, v) for n, v in modes if v is not None and not math.isinf(v) and not math.isnan(v)]
    if checked: return min(checked, key=lambda nv: ms_rank(nv[1]))
    # Nothing could be judged.  Say so as 0 when that is because no load was applied, and as '-'
    # when the checks were skipped (no allowable, no diameter, no thickness).
    return ("-", NO_LOAD if any(no_load(v) for _, v in modes) else INF)


MS_FAIL_MARK = " FAIL"   # the MS shown is below the minimum MS; set to "" for the bare number
MS_BIG = 999.0           # above this the margin is printed as "> 999": the member is barely loaded


def ms_text(ms, dec=3):
    """Margin of safety for display, SIGNED: a negative MS means the applied load exceeds the
    allowable, and is what the pass / fail rule judges.  (Printing the magnitude made -0.995 read
    as 0.995.)  At or above the minimum MS the cell is green, below it red and marked FAIL.

    A mode with nothing applied is left EMPTY, not printed as 0.000: the rivet carries no load in
    that mode, so no margin exists for it.  Printing 0.000 made an absent check look like a margin
    of exactly zero, i.e. a fastener on the point of failing."""
    if no_load(ms): return ""                           # nothing applied: no margin to show
    if ms is None or math.isinf(ms) or math.isnan(ms): return "-"
    if ms > MS_BIG: return "> %g" % MS_BIG              # barely loaded: the exact figure is noise
    return "%.*f%s" % (dec, ms, MS_FAIL_MARK if status_for_ms(ms) == "fail" else "")


def status_colors(state):
    """-> (background, text, accent)."""
    p = _PAL
    return (p[state + "_bg"], p[state + "_text"], p[state]) if state in ("ok", "warn", "fail") \
        else (p["card"], p["muted"], p["border_strong"])


def set_state(w, state):
    w.setProperty("state", state); st = w.style(); st.unpolish(w); st.polish(w); w.update()


def load_saved_theme():
    try:
        s = QtCore.QSettings("BAT", "BoltAnalysisTool")
        return ("dark" if str(s.value("theme", "light")) == "dark" else "light"), max(8, min(16, int(s.value("font_pt", 10))))
    except Exception:
        return "light", 10


def apply_theme(app, mode="light", pt=10, save=True):
    global _MODE, _PAL
    _MODE, _PAL = ("dark", DARK) if mode == "dark" else ("light", LIGHT)
    p, P, C = _PAL, QtGui.QPalette, QtGui.QColor
    app.setStyle("Fusion")
    pal = P()
    for role, k in ((P.Window, "bg"), (P.WindowText, "text"), (P.Base, "input"), (P.AlternateBase, "alt"), (P.Text, "text"),
                    (P.Button, "card"), (P.ButtonText, "text"), (P.ToolTipBase, "card"), (P.ToolTipText, "text"),
                    (P.Highlight, "primary"), (P.PlaceholderText, "muted")):
        pal.setColor(role, C(p[k]))
    pal.setColor(P.HighlightedText, C("white"))
    for role in (P.WindowText, P.Text, P.ButtonText): pal.setColor(P.Disabled, role, C(p["muted"]))
    app.setPalette(pal); app.setFont(QtGui.QFont("Arial", int(pt))); app.setStyleSheet(_QSS.substitute(p, fs=pt))
    if save:
        try:
            s = QtCore.QSettings("BAT", "BoltAnalysisTool"); s.setValue("theme", _MODE); s.setValue("font_pt", int(pt))
        except Exception:
            pass


def fit_to_screen(win, w, h, min_w=700, min_h=500, frac=0.92):
    """Size a window to at most `frac` of the available screen (taskbar excluded) and centre it."""
    scr = (win.screen() if hasattr(win, "screen") else None) or QApplication.primaryScreen()
    ag = scr.availableGeometry()
    w, h = min(w, int(ag.width() * frac)), min(h, int(ag.height() * frac))
    win.setMinimumSize(min(min_w, w), min(min_h, h))
    win.resize(w, h)
    win.move(ag.x() + (ag.width() - w) // 2, ag.y() + (ag.height() - h) // 2)


class WheelGuard(QtCore.QObject):
    """A mouse wheel must never change a combo box or a spin box.

    Qt delivers a wheel event to whatever happens to sit under the pointer, so scrolling a long
    form past 'Material' or 'Ply material' silently selects a different material - and nothing on
    screen says so.  In an analysis tool that is a wrong answer, not an annoyance.

    So the wheel is taken away from those widgets and handed to the scroll area behind them: the
    page scrolls, the value stays put.  If the nearest scroll area cannot scroll any further the
    event is offered to the next one out, which is what Qt would have done by itself.  Clicking,
    the arrow keys and the wheel inside an OPEN dropdown list all keep working - the popup list is
    a separate widget and is not touched.
    """
    TARGETS = (W.QComboBox, W.QAbstractSpinBox)

    def eventFilter(self, obj, ev):
        if ev.type() != QtCore.QEvent.Wheel or not isinstance(obj, self.TARGETS): return False
        w = obj.parentWidget()
        while w is not None:                      # hand the scroll outwards until something takes it
            if isinstance(w, W.QAbstractScrollArea) and w.viewport() is not None:
                ev.setAccepted(False); QtCore.QCoreApplication.sendEvent(w.viewport(), ev)
                if ev.isAccepted(): break
            w = w.parentWidget()
        return True                               # the combo / spin box never sees it


def install_wheel_guard(app):
    """One filter for the whole application, so it covers every combo and spin box there is:
    the rivet tab, the bolt inputs loaded from bat_gui.ui, the dialogs, and the ones built into
    table cells.  Parented to `app`, which keeps it alive for the life of the program."""
    app.installEventFilter(WheelGuard(app))


class UndoStack:
    """Snapshot undo / redo for one tab. get_state() -> comparable snapshot, set_state(snapshot) restores it.
    commit() records the current state as a new step if it differs from the last one."""
    def __init__(self, get_state, set_state, limit=60):
        self.get, self.set, self.limit = get_state, set_state, limit
        self.done, self.undone, self.restoring = [], [], False

    def reset(self):
        self.done, self.undone = [self._snap()], []

    def _snap(self):
        import copy
        return copy.deepcopy(self.get())

    def commit(self):
        if self.restoring: return False
        s = self._snap()
        if self.done and s == self.done[-1]: return False
        self.done.append(s); self.undone.clear()
        if len(self.done) > self.limit: del self.done[0]
        return True

    def _restore(self, s):
        import copy
        self.restoring = True
        try: self.set(copy.deepcopy(s))
        finally: self.restoring = False
        self.done[-1] = self._snap()                             # what the restore really produced = the current step

    def undo(self):
        self.commit()                                            # a pending (unrecorded) change is a step of its own
        if len(self.done) < 2: return False
        self.undone.append(self.done.pop()); self._restore(self.done[-1]); return True

    def redo(self):
        self.commit()
        if not self.undone: return False
        self.done.append(self.undone.pop()); self._restore(self.done[-1]); return True

    def can_undo(self): return len(self.done) > 1
    def can_redo(self): return bool(self.undone)


class ColumnFitter(QtCore.QObject):
    """Keeps a table's columns filling the visible width without cutting text: every column first gets the width its
    header and (visible) cells need (at least `min_px`), the spare width is then shared in proportion to `weights`.
    If even the needed widths do not fit, the table scrolls sideways. Refits on resize and whenever the data change."""
    PAD = 18

    def __init__(self, table, weights=None, min_px=64):
        super().__init__(table); self.t, self.weights, self.min_px = table, list(weights or []), min_px
        h = table.horizontalHeader(); h.setSectionResizeMode(W.QHeaderView.Interactive); h.setStretchLastSection(False)
        h.setMinimumSectionSize(min(min_px, 40)); h.setDefaultAlignment(Qt.AlignCenter); h.setSectionsClickable(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded); table.viewport().installEventFilter(self)
        self._timer = QtCore.QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(0); self._timer.timeout.connect(self.fit)
        m = table.model()
        for sig in (m.rowsInserted, m.rowsRemoved, m.columnsInserted, m.columnsRemoved, m.modelReset, m.dataChanged, m.headerDataChanged):
            sig.connect(lambda *_: self._timer.start())
        self._timer.start()

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Resize: self._timer.start()
        return False

    def fit(self):
        t, n = self.t, self.t.columnCount()
        if not n: return
        h, fm = t.horizontalHeader(), QtGui.QFontMetrics(t.horizontalHeader().font())
        need = []
        for c in range(n):
            hi = t.horizontalHeaderItem(c)
            head = max((fm.horizontalAdvance(s) for s in (hi.text() if hi else "").split("\n")), default=0) * 1.12 + self.PAD
            need.append(int(max(self.min_px, head, h.sectionSizeHint(c), t.sizeHintForColumn(c) + self.PAD)))
        w = (self.weights + [1.0] * n)[:n]; extra = t.viewport().width() - sum(need)
        if extra > 0: need = [need[c] + int(extra * w[c] / sum(w)) for c in range(n)]
        for c in range(n): t.setColumnWidth(c, need[c])


class CenterDelegate(W.QStyledItemDelegate):
    """Centre the cell text (numbers under centred headers)."""
    def initStyleOption(self, opt, idx):
        super().initStyleOption(opt, idx); opt.displayAlignment = Qt.AlignCenter


class ReflowPanel(W.QWidget):
    """Cards (group boxes) shown side by side in 3, 2 or 1 columns. It uses the plan with the most columns whose
    cards still fit the visible width of `viewport` (e.g. a scroll area's viewport), so nothing is squeezed or cut.
    plans = [[[card keys of column 1], [column 2], ...], ...]  most columns first.
    Cards in `stretch` take the spare height of their column (e.g. the loads table)."""
    GAP, HYST = 14, 24

    def __init__(self, cards, plans, viewport, margins=0, stretch=(), parent=None):
        super().__init__(parent); self.cards, self.plans, self.stretch, self._mode = cards, plans, set(stretch), None
        self.viewport, self.margins = viewport, margins
        self._row = W.QHBoxLayout(self); self._row.setContentsMargins(0, 0, 0, 0); self._row.setSpacing(self.GAP)
        self._cols = [W.QVBoxLayout() for _ in range(max(len(p) for p in plans))]
        for v in self._cols: v.setSpacing(self.GAP); self._row.addLayout(v)
        self._apply(len(plans) - 1); viewport.installEventFilter(self)

    def _needed(self, plan):
        return sum(max(self.cards[k].minimumSizeHint().width() for k in col) for col in plan if col) + self.GAP * (len(plan) - 1)

    def _pick(self, width):
        for i, plan in enumerate(self.plans):
            if self._needed(plan) + (self.HYST if self._mode is not None and i < self._mode else 0) <= width: return i
        return len(self.plans) - 1

    def eventFilter(self, obj, ev):
        if obj is self.viewport and ev.type() == QtCore.QEvent.Resize: self._apply(self._pick(ev.size().width() - self.margins))
        return False

    def _apply(self, mode):
        if mode == self._mode: return
        self._mode, cols = mode, self.plans[mode]
        for v in self._cols:
            while v.count(): v.takeAt(0)
        for i, v in enumerate(self._cols):
            keys = cols[i] if i < len(cols) else []
            for k in keys: v.addWidget(self.cards[k], 1 if k in self.stretch else 0)
            if keys and not any(k in self.stretch for k in keys): v.addStretch(1)
            self._row.setStretch(i, 1 if keys else 0)


# ====================== NASTRAN / PATRAN READER ======================
SUPPORTED = ("CBUSH", "CFAST", "CBAR", "CBEAM")
_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")
_ALPHA = re.compile(r"[A-CF-Za-cf-z]")
_INT = re.compile(r"^[-+]?\d+$")
_SUBCASE_HDR = re.compile(r"\bSUBCASE\s+(\d+)\s*$")              # page-header label line: '0 <label> ...  SUBCASE n'
_FORCE_HDR = re.compile(r"FORCESIN\w+?ELEMENTS\((C[A-Z0-9]+)\)")
_ECHO_HDR = re.compile(r"BULKDATA(?:DECK)?ECHO")
_ECHO = re.compile(r"^\s{0,40}\d+-(.*)$")                          # sorted bulk-data echo: '   12-        CBAR    ...'
_REGION = re.compile(r"\$\s*Elements and Element Properties for region\s*:\s*(.+)", re.I)
# Patran <= 2012: 'will be imaged to a PBUSH 10'   Patran 2014+: 'will be imported as: "pbush.10"'
_PSET = re.compile(r'\$\s*Pset:\s*"([^"]+)"\s*will be (?:imaged to|imported as)\s*:?\s*"?[^"\d]*?(\d+)', re.I)
_SHORT = re.compile(r"^([+-]?\d*\.?\d*)([+-]\d+)$")


class ParseCancelled(Exception):
    pass


def _f(t): return float(t.replace("D", "E").replace("d", "e"))
def _maxabs(v): return max(v, key=abs)
def _int(s):
    try: return int(float(s))
    except (ValueError, TypeError): return None


def _real(s):
    """Nastran real ('2.38', '1.-3') -> float or None."""
    s = (s or "").strip().replace("D", "E").replace("d", "e")
    try: return float(s)
    except ValueError:
        m = _SHORT.match(s)
        return float(m.group(1) + "E" + m.group(2)) if m and m.group(1) not in ("", "+", "-") else None


def _count(items, key):
    c: Dict[str, int] = {}
    for i in items: c[key(i)] = c.get(key(i), 0) + 1
    return c


def _types(c): return ", ".join("%s %d" % kv for kv in sorted(c.items()))


def _is_title(line):
    """F06 table titles are letter-spaced ('F O R C E S   I N ...'); data / column-header lines are not."""
    s = line[1:].lstrip()
    return len(s) > 4 and s[0].isalpha() and s[1] == " " and s[2].isalpha() and s[3] == " "


UNIT_SYSTEMS = [   # (name, model length -> mm, model force -> N); the tool works in N, mm, MPa
    ("mm / N / MPa  (also mm / tonne / s)", 1.0, 1.0),
    ("m / N / Pa  (SI)", 1000.0, 1.0),
    ("m / kN / kPa", 1000.0, 1000.0),
    ("mm / kN / GPa", 1.0, 1000.0),
    ("in / lbf / psi", 25.4, 4.448222),
    ("in / kip / ksi", 25.4, 4448.222),
    ("ft / lbf / psf", 304.8, 4.448222)]


def unit_system(i, E=None):
    name, ln, fc = UNIT_SYSTEMS[i]; return dict(name=name, len=ln, force=fc, E=E)


# [M-04] MODEL UNITS - detects mm/N/MPa vs m/N/Pa from the Young's moduli in the BDF
def guess_units(e_values):
    """Unit system GUESSED from the largest Young's modulus in the model (usually a metal). The import dialog
    lets the user override it (m/kN/kPa looks like psi, in/kip/ksi looks like MPa)."""
    E = max((e for e in e_values if e and e > 0), default=None)
    if E is None: return None
    if E >= 1e9: return unit_system(1, E)        # Pa
    if E >= 3e6: return unit_system(4, E)        # psi
    if E >= 5e2: return unit_system(0, E)        # MPa
    return None


@dataclass
class ElementForce:
    eid: int; etype: str; kind: str; subcase: int; raw: Tuple[float, ...]
    pid: Optional[int] = None; nodes: tuple = (); group: str = ""; pset: str = ""; dia: Optional[float] = None

    def resolve(self, axis="X", flip=False):
        """-> (axial, shear1, shear2, moment1, moment2, torque). CBUSH/CFAST: `axis` = local axis along the
        fastener; CBAR/CBEAM: fixed by Nastran (axis ignored), moments = larger end value."""
        if self.kind == "bush":
            fx, fy, fz, mx, my, mz = self.raw
            ax, s1, s2, m1, m2, t = {"X": (fx, fy, fz, my, mz, mx), "Y": (fy, fx, fz, mx, mz, my)}.get(axis, (fz, fx, fy, mx, my, mz))
        else:
            ax, s1, s2, m1, m2, t = self.raw
        return (-ax if flip else ax), s1, s2, m1, m2, t


@dataclass
class BdfData:
    path: str; elems: Dict[int, dict]; pid_names: Dict[int, str] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict); groups: List[str] = field(default_factory=list)
    units: Optional[dict] = None
    materials: Dict[int, dict] = field(default_factory=dict)
    properties: Dict[int, dict] = field(default_factory=dict)
    element_materials: Dict[int, List[int]] = field(default_factory=dict)
    element_properties: Dict[int, int] = field(default_factory=dict)
    fastener_grip_mm: Dict[int, float] = field(default_factory=dict)
    fastener_materials: Dict[int, List[int]] = field(default_factory=dict)
    solid_counts: Dict[str, int] = field(default_factory=dict)
    node_xyz: Dict[int, tuple] = field(default_factory=dict)
    rbe_links: Dict[int, set] = field(default_factory=dict)          # RBE2 / RBE3: node <-> spider nodes
    plate_nodes: Dict[int, tuple] = field(default_factory=dict)      # shell / solid element -> its (corner) nodes
    non_round: Dict[int, str] = field(default_factory=dict)          # PID -> why its section gives no rivet diameter

    @property
    def len_mm(self): return self.units["len"] if self.units else 1.0

    def describe(self):
        n = sum(1 for e in self.elems.values() if e.get("dia"))
        nr = len({e["pid"] for e in self.elems.values() if e.get("pid") in self.non_round})
        return "%d fastener-type elements (%s)%s%s%s%s" % (
            len(self.elems), _types(self.counts) or "none", " | %d Patran region(s)" % len(self.groups) if self.groups else "",
            " | %d Pset name(s)" % len(self.pid_names) if self.pid_names else "",
            " | section diameter known for %d" % n if n else "",
            " | %d section(s) refused as not round" % nr if nr else "")

    def non_round_note(self, eids=None):
        """Why some elements carry no diameter: their section is not a round bar. -> text or ''."""
        used = {}
        for eid, e in self.elems.items():
            pid = e.get("pid")
            if pid in self.non_round and (eids is None or eid in eids):
                used.setdefault(pid, []).append(eid)
        if not used:
            return ""
        lines = []
        for pid, es in sorted(used.items()):
            nm = self.pid_names.get(pid) or ""
            lines.append("  PID %d%s - %d element(s), e.g. %s: %s" % (
                pid, " '%s'" % nm if nm else "", len(es),
                ", ".join(str(x) for x in sorted(es)[:5]), self.non_round[pid]))
        return ("%d property section(s) gave no rivet diameter because they are not round bars, so every rivet "
                "check on their elements is skipped. D = 2*sqrt(A/pi) only describes a SOLID ROUND bar; for a "
                "spar, channel or box section it would invent a fastener that is not there. Model the fastener "
                "with PBARL ROD or PFAST if these really are rivets.\n%s" % (len(used), "\n".join(lines)))


@dataclass
class F06Data:
    path: str; forces: List[ElementForce]; subcases: Dict[int, dict] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict); model: Optional[BdfData] = None   # model = bulk-data echo, if any

    def describe(self):
        scs = sorted({e.subcase for e in self.forces})
        return "%d records, %d elements (%s) | %d subcase(s): %s" % (
            len(self.forces), len({e.eid for e in self.forces}), _types(self.counts), len(scs),
            ", ".join(map(str, scs[:12])) + (" ..." if len(scs) > 12 else ""))


def parse_f06(path, want_echo=True, progress=None) -> F06Data:
    """Element forces of CBUSH / CFAST / CBAR / CBEAM for all subcases (+ the sorted bulk-data echo, if printed).
    progress(fraction) is called every 50000 lines; return False from it to cancel."""
    out, beam, subcases, echo = {}, {}, {}, []
    section, sc, cur, prev, in_echo, eoff = None, 1, None, "", False, None
    size, done, n = max(1, os.path.getsize(path)), 0, 0
    with open(path, "r", errors="replace", buffering=1 << 20) as fh:
        for line in fh:
            n += 1; done += len(line)
            if progress is not None and not n % 50000 and progress(done / size) is False:
                raise ParseCancelled("Reading cancelled by the user.")
            if len(line) < 9: continue
            if in_echo:
                m = _ECHO.match(line)
                if m:
                    if want_echo:
                        body = m.group(1)
                        if eoff is None and body.strip()[:1].isalpha(): eoff = len(body) - len(body.lstrip())
                        card = body[eoff:] if eoff is not None else body.lstrip()
                        if card.strip().upper().startswith("ENDDATA"): in_echo = False
                        else: echo.append(card.rstrip())
                    continue
            if line[0] == "0" and "SUBCASE" in line:                       # page header (not the case-control echo)
                m = _SUBCASE_HDR.search(line)
                if m:
                    sc = int(m.group(1)); info = subcases.setdefault(sc, dict(label="", subtitle=""))
                    if not info["label"]: info["label"] = " ".join(line[1:m.start()].split())      # first page may be blank:
                    if not info["subtitle"] and "PAGE" not in prev.upper():                        # fill from later headers
                        info["subtitle"] = " ".join(prev[1:].split())
                    prev = line; continue
            if _is_title(line):
                c = "".join(line.split()).upper(); h = _FORCE_HDR.search(c)
                in_echo = bool(_ECHO_HDR.search(c))
                section, cur = (h.group(1) if h and h.group(1) in SUPPORTED else None), None
                prev = line; continue
            if section is None or _ALPHA.search(line):
                prev = line; continue
            toks = _NUM.findall(line[1:])
            k = len(toks)
            if section in ("CBUSH", "CFAST"):
                if k == 7 and _INT.match(toks[0]):
                    out[(int(toks[0]), sc)] = ElementForce(int(toks[0]), section, "bush", sc, tuple(_f(t) for t in toks[1:]))
            elif section == "CBAR":
                if k == 9 and _INT.match(toks[0]):
                    m1a, m2a, m1b, m2b, v1, v2, fax, tq = (_f(t) for t in toks[1:])
                    out[(int(toks[0]), sc)] = ElementForce(int(toks[0]), "CBAR", "bar", sc,
                                                           (fax, v1, v2, _maxabs((m1a, m1b)), _maxabs((m2a, m2b)), tq))
            elif section == "CBEAM":
                # layouts seen: 'eid' alone then 'grid dist 7 values' | '0 grid dist 7 values' | 'eid grid dist 7 values'
                if k == 1 and _INT.match(toks[0]) and int(toks[0]) > 0:
                    cur = (int(toks[0]), sc); beam.setdefault(cur, [])
                elif k == 10 and _INT.match(toks[0]) and _INT.match(toks[1]):
                    if int(toks[0]) > 0: cur = (int(toks[0]), sc); beam.setdefault(cur, [])
                    if cur: beam[cur].append([_f(t) for t in toks[3:]])
                elif k == 9 and cur and _INT.match(toks[0]):
                    beam[cur].append([_f(t) for t in toks[2:]])
    for (eid, s), rows in beam.items():
        if not rows: continue
        col = lambda i: _maxabs([r[i] for r in rows])
        out[(eid, s)] = ElementForce(eid, "CBEAM", "bar", s, (col(4), col(2), col(3), col(0), col(1), col(5)))
    if not out:
        raise ValueError("No CBUSH/CFAST/CBAR/CBEAM element forces found.\nAdd FORCE(PRINT,SORT1)=ALL to the case control.")
    fl = sorted(out.values(), key=lambda e: (e.subcase, e.eid))
    model = _model_from_lines(echo, path) if (echo and want_echo) else None
    if model and not model.elems: model = None
    return F06Data(path, fl, subcases, _count(fl, lambda e: e.etype), model)


def _numpy2_compat():
    """pyNastran 1.4.x still calls numpy names that numpy 2 removed."""
    import numpy as np
    for old, new in (("in1d", "isin"), ("product", "prod"), ("cumproduct", "cumprod"), ("alltrue", "all"),
                     ("sometrue", "any"), ("row_stack", "vstack"), ("trapz", "trapezoid")):
        if not hasattr(np, old) and hasattr(np, new): setattr(np, old, getattr(np, new))
    for old, new in (("float_", np.float64), ("complex_", np.complex128), ("NaN", np.nan), ("Inf", np.inf),
                     ("string_", np.bytes_), ("unicode_", np.str_)):
        if not hasattr(np, old): setattr(np, old, new)


def parse_op2(path, progress=None) -> F06Data:
    try:
        _numpy2_compat()
        from pyNastran.op2.op2 import read_op2
    except ImportError: raise ImportError("Reading .op2 needs pyNastran (pip install pyNastran), or import the .f06.")
    model, out, subcases = read_op2(path, build_dataframe=False, debug=None), [], {}

    def table(attr):                     # pyNastran >= 1.4: model.op2_results.force.<attr>; older: model.<attr>
        for get in (lambda: getattr(model.op2_results.force, attr), lambda: getattr(model, attr)):
            try:
                d = get()
                if d: return d
            except Exception:
                pass
        return {}

    for attr, et, kind in (("cbush_force", "CBUSH", "bush"), ("cfast_force", "CFAST", "bush"), ("cbar_force", "CBAR", "bar"),
                           ("cbeam_force", "CBEAM", "beam")):
        for key, obj in table(attr).items():
            sc = int(key[0] if isinstance(key, tuple) else key)
            subcases.setdefault(sc, dict(label=str(getattr(obj, "label", "") or "").strip(),
                                         subtitle=str(getattr(obj, "subtitle", "") or "").strip()))
            data = obj.data[0]
            if kind == "beam":            # rows per (element, station): sd, bm1, bm2, shear1, shear2, axial, torque, warping
                rows = {}
                for (eid, _nid), v in zip(obj.element_node, data): rows.setdefault(int(eid), []).append([float(x) for x in v])
                for eid, rr in rows.items():
                    col = lambda i: _maxabs([r[i] for r in rr])
                    out.append(ElementForce(eid, et, "bar", sc, (col(5), col(3), col(4), col(1), col(2), col(6))))
                continue
            for i, eid in enumerate(obj.element):
                v = [float(x) for x in data[i]]
                raw = tuple(v[:6]) if kind == "bush" else (v[6], v[4], v[5], _maxabs((v[0], v[2])), _maxabs((v[1], v[3])), v[7])
                out.append(ElementForce(int(eid), et, kind, sc, raw))
    if not out: raise ValueError("No CBUSH/CFAST/CBAR/CBEAM forces in the op2 (case control needs FORCE=ALL).")
    out.sort(key=lambda e: (e.subcase, e.eid))
    return F06Data(path, out, subcases, _count(out, lambda e: e.etype))


def _split_card(line):
    """One bulk-data line (free / fixed 8 / large 16) -> (name or marker, fields)."""
    if "," in line:                                   # free field: pad / cut to 8 so continuations stay aligned
        f = [x.strip() for x in line.split(",")]; return f[0].rstrip("*").upper(), (f[1:9] + [""] * 8)[:8]
    raw = line[:8].strip(); w, n = (16, 4) if raw.endswith("*") or raw.startswith("*") else (8, 8)
    return raw.rstrip("*").upper(), [line[8 + i * w: 8 + (i + 1) * w].strip() for i in range(n)]


def _parse_bulk(lines, path) -> BdfData:
    """Read fastener elements, solid/shell material assignments, material names and CBAR grip lengths."""
    elems, names, props, region, e_mod = {}, {}, {}, "", []
    materials, properties, element_materials, element_properties = {}, {}, {}, {}
    node_xyz, material_name = {}, ""
    grid_raw, coord_cards = {}, {}          # GRID with its CP, and the CORD2R/C/S definitions
    solid_counts = Counter(); rbe_links, plate_nodes, non_round = {}, {}, {}
    i = 0
    while i < len(lines):
        line = lines[i]; i += 1
        if line.startswith("$"):
            m = _REGION.search(line); region = m.group(1).strip() if m else region
            m = _PSET.search(line)
            if m: names[int(m.group(2))] = m.group(1)
            mm = re.search(r"\$\s*Material Record\s*:\s*(.+)", line, re.I)
            if mm: material_name = mm.group(1).strip()
            continue
        if not line or not line[0].isalpha(): continue
        name, fl = _split_card(line.split("$")[0])
        cont = []
        # MAT cards must retain their continuation fields: MAT1 ST/SC/SS are commonly on the continuation.
        if name in ("PBARL", "PBAR", "PBEAM", "PROD", "PFAST", "PCOMP", "PCOMPG", "PCOMPLS", "MAT1", "MAT8", "MAT2", "MAT9", "RBE2", "RBE3"):
            while i < len(lines) and lines[i] and not lines[i][0].isalpha() and not lines[i].startswith("$"):
                cont.extend(_split_card(lines[i].split("$")[0])[1]); i += 1
            fl = fl + cont
        if name in ("MAT1", "MAT8", "MAT2", "MAT9") and fl:
            mid = _int(fl[0])
            if mid is not None:
                materials[mid] = {"card": name, "fields": fl, "name": material_name or ("MID %d" % mid)}
                e_mod.append(_real(fl[1]) if len(fl)>1 else None)
            material_name = ""
        elif name in ("PSHELL", "PSOLID", "PCOMP", "PCOMPG", "PCOMPLS") and fl:
            pid = _int(fl[0]); mids=[]; extra = {}
            if pid is not None:
                if name == "PSHELL":
                    mids = [_int(fl[j]) for j in (1,3,5) if len(fl)>j and _int(fl[j])]; extra["t"] = _real(fl[2]) if len(fl)>2 else None
                elif name == "PSOLID": mids = [_int(fl[1])] if len(fl)>1 and _int(fl[1]) else []
                else:
                    extra["plies"], extra["lam"] = _composite_plies(name, fl)
                    mids = [p[0] for p in extra["plies"] if p[0]]
                properties[pid] = {"card":name, "mids":list(dict.fromkeys(mids)), "fields":fl, **extra}
        elif name == "RBE2" and len(fl) > 3:
            gn = _int(fl[1])                                        # independent node -> dependent nodes (stop at ALPHA, a real)
            for x in fl[3:]:
                if _INT.match(x or "") and gn: rbe_links.setdefault(gn, set()).add(int(x)); rbe_links.setdefault(int(x), set()).add(gn)
        elif name == "RBE3" and len(fl) > 4:
            ref = _int(fl[2]); after_wt = None                      # WT1 C1 G1,1 G1,2 ... WT2 C2 ...  (UM / ALPHA end the list)
            for x in fl[4:]:
                xu = (x or "").upper()
                if xu in ("UM", "ALPHA", "TEMP"): break
                if not x: continue
                if not _INT.match(x): after_wt = 0; continue        # a weight (real)
                if after_wt == 0: after_wt = 1; continue            # the component code after a weight
                if after_wt == 1 and ref: rbe_links.setdefault(ref, set()).add(int(x)); rbe_links.setdefault(int(x), set()).add(ref)
        elif name in ("PBARL", "PBAR", "PBEAM", "PROD", "PFAST"):
            pid, dia, why = _int(fl[0]) if fl else None, None, ""
            if name == "PBARL":
                if len(fl)>3 and fl[3].upper()=="ROD":
                    r = _real(cont[0]) if cont else None
                    dia = 2*r if r else None
                else:
                    why = "PBARL %s is not a round section" % (fl[3] if len(fl)>3 else "?")
            elif name == "PFAST":
                d = _real(fl[1]) if len(fl)>1 else None; dia = d if d and d>0 else None
            elif len(fl)>2:
                dia, why = _equiv_round_dia(name, fl)
            if pid is not None:
                props[pid]=dia
                if why: non_round[pid] = why
                if name in ("PBARL","PBAR","PBEAM","PROD") and len(fl)>1 and _int(fl[1]):
                    properties[pid] = {"card":name,"mids":[_int(fl[1])],"fields":fl}
        elif name == "GRID" and len(fl)>=5:
            nid = _int(fl[0])
            if nid is not None:
                # GRID fields are NID, CP, X1, X2, X3. CP is usually blank, but when it is not the
                # coordinates are in THAT frame and have to be taken to basic before any distance
                # between a rivet and an element means anything.
                xyz = [_real(fl[j]) if len(fl)>j else None for j in (2,3,4)]
                if all(v is not None for v in xyz):
                    node_xyz[nid] = tuple(xyz); grid_raw[nid] = (_int(fl[1]) or 0, tuple(xyz))
        elif name in ("CORD2R", "CORD2C", "CORD2S") and len(fl) >= 11:
            cid = _int(fl[0])
            vals = [_real(fl[j]) for j in range(2, 11)]
            if cid is not None and all(v is not None for v in vals):
                coord_cards[cid] = (name[-1], _int(fl[1]) or 0, vals[0:3], vals[3:6], vals[6:9])
        elif name in SUPPORTED and len(fl)>=4 and _int(fl[0]) is not None:
            eid, pid = _int(fl[0]), _int(fl[1])
            nodes = tuple(_int(x) for x in (fl[6:8] if name=="CFAST" and len(fl)>7 else [] if name=="CFAST" else fl[2:4]))
            elems[eid] = dict(etype=name,pid=pid or eid,nodes=nodes,group=region,dia=None)
            if name == "CFAST": elems[eid]["cfast"] = ((fl[2] or "").upper(), _int(fl[3]), _int(fl[4]))   # TYPE (PROP / ELEM), IDA, IDB
        elif name in ("CQUAD4","CQUAD8","CTRIA3","CTRIA6","CTETRA","CHEXA","CPENTA","CPYRAM") and len(fl)>=2:
            eid,pid=_int(fl[0]),_int(fl[1])
            if eid is not None and pid is not None:
                element_properties[eid] = pid
                plate_nodes[eid] = tuple(n for n in (_int(x) for x in fl[2:8]) if n)     # first-line nodes (corners)
                element_materials[eid] = properties.get(pid,{}).get("mids",[])
                if name in ("CTETRA","CHEXA","CPENTA","CPYRAM"): solid_counts[name] += 1
                else: solid_counts[name] += 1
    # Resolve element material IDs after all properties have been read (BDF order is not guaranteed).
    for eid, pid in element_properties.items():
        element_materials[eid] = properties.get(pid,{}).get("mids",[])
    for e in elems.values(): e["dia"] = props.get(e["pid"])
    units = guess_units(e_mod)
    len_mm = units["len"] if units else 1.0
    fastener_grip_mm, fastener_materials = {}, {}
    for eid, e in elems.items():
        if e.get("etype") in ("CBAR", "CBEAM"):
            mids=properties.get(e.get("pid"),{}).get("mids",[])
            if mids: fastener_materials[eid]=list(mids)
            if len(e.get("nodes",())) >= 2:
                a, b = e["nodes"][:2]
                if a in node_xyz and b in node_xyz:
                    fastener_grip_mm[eid] = math.dist(node_xyz[a], node_xyz[b]) * len_mm
    # [M-03] BDF MATERIAL CARDS - MAT1 / MAT8: E, G, nu and strengths converted to MPa
    # Convert MAT1 strength limits into MPa using the model's inferred force/length units.
    stress_to_mpa = (units["force"] / (units["len"] ** 2)) if units else 1.0
    for mid, matdata in materials.items():
        f = matdata.get("fields", []); card = matdata.get("card")
        matdata["E_MPa"] = (_real(f[1]) * stress_to_mpa) if len(f)>1 and _real(f[1]) is not None else None
        matdata["G_MPa"] = (_real(f[2]) * stress_to_mpa) if len(f)>2 and _real(f[2]) is not None else None
        matdata["nu"] = _real(f[3]) if len(f)>3 else None
        if card == "MAT1":
            # MAT1 fields 9/10/11 (0-based 8/9/10): tensile, compressive and shear stress limits.
            matdata["ST_MPa"] = (_real(f[8]) * stress_to_mpa) if len(f)>8 and _real(f[8]) is not None else None
            matdata["Fty_MPa"] = None  # MAT1 does not define a yield stress separately.
            matdata["Fsu_MPa"] = (_real(f[10]) * stress_to_mpa) if len(f)>10 and _real(f[10]) is not None else None
            matdata["SC_MPa"] = (_real(f[9]) * stress_to_mpa) if len(f)>9 and _real(f[9]) is not None else None
        elif card == "MAT8":
            # Directional lamina strengths; retained as metadata, not collapsed into isotropic allowables.
            for key, idx in (("Xt_MPa",11),("Xc_MPa",12),("Yt_MPa",13),("Yc_MPa",14),("S_MPa",15)):
                matdata[key] = (_real(f[idx]) * stress_to_mpa) if len(f)>idx and _real(f[idx]) is not None else None
    if coord_cards and any(cp for cp, _ in grid_raw.values()):
        node_xyz.update(_to_basic(grid_raw, coord_cards))
    return BdfData(path=path, elems=elems, pid_names=names,
                   counts=_count(elems.values(),lambda e:e["etype"]),
                   groups=sorted({e["group"] for e in elems.values() if e["group"]}), units=units,
                   materials=materials, properties=properties, element_materials=element_materials,
                   element_properties=element_properties, fastener_grip_mm=fastener_grip_mm,
                   fastener_materials=fastener_materials, solid_counts=dict(solid_counts),
                   node_xyz=node_xyz, rbe_links=rbe_links, plate_nodes=plate_nodes, non_round=non_round)


def _coord_frame(cid, cards, cache):
    """CORD2R / CORD2C / CORD2S -> (origin, 3x3 rows = the frame's unit vectors in BASIC).
    A card may be defined in another frame (RID), so this resolves recursively."""
    if cid in cache: return cache[cid]
    cache[cid] = (np.zeros(3), np.eye(3))                 # guards a cyclic RID
    kind, rid, a, b, c = cards[cid]
    A, B, C = (np.array(v, float) for v in (a, b, c))
    if rid and rid in cards:                              # the three points are given in frame RID
        o, R = _coord_frame(rid, cards, cache)
        A, B, C = (o + R.T @ v for v in (A, B, C))
    k = B - A; nk = np.linalg.norm(k)
    k = k / nk if nk > 1e-12 else np.array([0.0, 0.0, 1.0])
    j = np.cross(k, C - A); nj = np.linalg.norm(j)
    j = j / nj if nj > 1e-12 else np.array([0.0, 1.0, 0.0])
    cache[cid] = (A, np.vstack([np.cross(j, k), j, k]))   # rows: e1, e2, e3 of the frame
    return cache[cid]


def _to_basic(grid_raw, cards):
    """{nid: (cp, xyz)} -> {nid: xyz in basic} for every node whose CP is a known CORD2 card."""
    out, cache = {}, {}
    for nid, (cp, xyz) in grid_raw.items():
        if not cp or cp not in cards: continue
        kind = cards[cp][0]
        o, R = _coord_frame(cp, cards, cache)
        v = np.array(xyz, float)
        if kind == "C":                                   # cylindrical: r, theta[deg], z
            th = math.radians(v[1]); v = np.array([v[0] * math.cos(th), v[0] * math.sin(th), v[2]])
        elif kind == "S":                                 # spherical: r, theta[deg], phi[deg]
            th, ph = math.radians(v[1]), math.radians(v[2])
            v = np.array([v[0] * math.sin(th) * math.cos(ph), v[0] * math.sin(th) * math.sin(ph), v[0] * math.cos(th)])
        out[nid] = tuple(o + R.T @ v)
    return out


# [F-R01] RIVET DIAMETER FROM THE BDF - PBARL ROD D = 2*DIM1, PFAST D, PBAR/PBEAM/PROD D = 2*sqrt(A/pi) + roundness test
ROUND_TOL = 1.5     # how far I1 / I2 may stray from the solid-circle value and still be a round bar


def _equiv_round_dia(card, fl):
    """Rivet diameter from a PBAR / PBEAM / PROD section -> (diameter, reason it was refused).

    D = 2*sqrt(A/pi) is the 'equivalent round section', and it is only the real diameter when the
    section IS a solid round bar.  A solid circle satisfies I1 = I2 = A^2/(4*pi) exactly, so that
    is the test: a section whose second moments are far from it is a channel, a box, a spar - not a
    fastener - and converting its area into a diameter invents a rivet that does not exist.
    (Seen for real: an airframe deck of 217 PBEAM wing, fuselage and boom sections, every one of
    which the old rule turned into a 33-57 mm 'rivet'.)

    PROD carries only A and J, so there is nothing to test and nothing to contradict: a PROD is a
    rod by definition and is accepted.  Returns (None, reason) when the section is refused."""
    a = _real(fl[2]) if len(fl) > 2 else None
    if not a or a <= 0:
        return None, ""
    d = 2 * math.sqrt(a / math.pi)
    if card == "PROD":
        return d, ""
    i1, i2 = (_real(fl[3]) if len(fl) > 3 else None), (_real(fl[4]) if len(fl) > 4 else None)
    if i1 is None or i2 is None or i1 <= 0 or i2 <= 0:
        return d, ""                               # no bending stiffness given: nothing to check
    circ = a * a / (4 * math.pi)                   # I of the solid circle of the same area
    hi, lo = max(i1, i2) / circ, min(i1, i2) / circ
    if lo < 1.0 / ROUND_TOL or hi > ROUND_TOL:
        return None, ("%s section is not a round bar (I1=%.4g, I2=%.4g against %.4g for a solid "
                      "circle of area %.4g: off by %.3gx)" % (card, i1, i2, circ, a, max(hi, 1.0 / lo)))
    return d, ""


def _composite_plies(card, fl):
    """PCOMP / PCOMPG / PCOMPLS fields -> ([(mid, t, theta), ...] in model units, LAM option).
    Blank MID / T repeat the previous ply (Nastran rule); LAM=SYM lists one half only.
    PCOMPLS: T is a RELATIVE thickness (fraction of the solid thickness)."""
    plies, mid, t = [], None, None
    def add(m, tt, th):
        nonlocal mid, t
        if not (m or tt or th): return
        mid = _int(m) if m else mid; t = _real(tt) if tt else t
        plies.append((mid, t, _real(th) if th else 0.0))
    if card == "PCOMP":
        for j in range(8, len(fl) - 2, 4): add(fl[j], fl[j + 1], fl[j + 2])
    elif card == "PCOMPG":
        for j in range(8, len(fl) - 3, 8): add(fl[j + 1], fl[j + 2], fl[j + 3])
    else:                                                   # PCOMPLS: skip the C8 / C20 behaviour rows
        for j in range(8, len(fl), 8):
            row = (fl[j:j + 8] + [""] * 8)[:8]
            if row[0].upper() in ("C8", "C20", "CHEXA", "CPENTA", "CTETRA"): continue
            for k in (0, 4): add(row[k + 1], row[k + 2], row[k + 3])
    lam = (fl[7] if card != "PCOMPLS" and len(fl) > 7 else "").upper()
    if lam == "SYM": plies = plies + plies[::-1]
    return plies, lam


def parse_bdf(path) -> BdfData:
    """Read BDF geometry/material cards and derive CBAR/CBEAM grip lengths from endpoint coordinates."""
    with open(path, errors="replace", buffering=1 << 20) as fh:
        lines = [l.rstrip("\r\n") for l in fh]
    return _parse_bulk(lines, path)


def _model_from_lines(lines, path) -> BdfData:
    """Model from the sorted bulk-data echo of an F06 (ECHO=SORT): no Patran comments, but elements, PIDs, diameters."""
    return _parse_bulk(lines, path + " (bulk-data echo)")


def attach_model_info(forces, bdf) -> int:
    """Copy PID / region / diameter onto each force record; returns the number of distinct elements linked."""
    linked = set()
    for ef in forces:
        info = bdf.elems.get(ef.eid) if bdf else None
        ef.pid, ef.nodes, ef.group, ef.dia = (info["pid"], info["nodes"], info["group"], info["dia"]) if info else (None, (), "", None)
        ef.pset = bdf.pid_names.get(ef.pid, "") if info else ""
        if info: linked.add(ef.eid)
    return len(linked)


def parse_id_ranges(text) -> Optional[Set[int]]:
    """'1001-1050, 2001 3001 THRU 3005' -> set; blank -> None (= all)."""
    text = re.sub(r"(?i)\s+thru\s+", "-", text.strip())
    if not text: return None
    ids: Set[int] = set()
    for tok in filter(None, re.split(r"[,\s;]+", text)):
        m = re.match(r"^(\d+)\s*[-:]\s*(\d+)$", tok)
        if m: a, b = int(m.group(1)), int(m.group(2)); ids.update(range(min(a, b), max(a, b) + 1))
        else: ids.add(int(tok))
    return ids


def select_forces(forces, eids=None, pids=None, group="", subcases=None, etype=None):
    g = group.lower()
    return [e for e in forces if (not etype or e.etype == etype) and (eids is None or e.eid in eids)
            and (pids is None or (e.pid is not None and e.pid in pids)) and (subcases is None or e.subcase in subcases)
            and (not g or g in (e.group + " " + e.pset).lower())]


def worst_per_element(forces, axis="X", flip=False):
    best = {}
    for e in forces:
        ax, s1, s2, *_ = e.resolve(axis, flip); sc = abs(ax) + math.hypot(s1, s2)
        if e.eid not in best or sc > best[e.eid][0]: best[e.eid] = (sc, e)
    return sorted((b[1] for b in best.values()), key=lambda e: e.eid)


def read_results(path, want_echo=True, progress=None):
    if path.lower().endswith(".op2"):
        return parse_op2(path, progress)
    return parse_f06(path, want_echo=want_echo, progress=progress)


# ===================== NASTRAN IMPORT DIALOG (BDF step -> F06 step) =====================
_FH = ["Element", "Type", "PID", "Region / Pset", "Subcase", "Axial", "Shear 1", "Shear 2", "Moment 1", "Moment 2"]
_BH = ["Element", "Type", "PID", "Region / Pset", "Section dia. [mm]", "Nodes"]
_SESSION = {"bdf": None, "res": None}            # files stay loaded between dialog openings
_g = lambda v: "%.6g" % v


class NastranImportDialog(W.QDialog):
    MAXROWS = 2000

    def __init__(self, target="bolt", parent=None, start_dir=""):
        super().__init__(parent)
        self.target, self.start_dir, self.result_rows, self.run_after, self.summary = target, start_dir or "", [], False, ""
        self._n_unloaded = 0                      # records dropped because the fastener carries no load
        self._bdf, self._res = _SESSION["bdf"], _SESSION["res"]
        self._forces = self._res.forces if self._res else []
        self.setWindowTitle("Import %s loads from Nastran / Patran" % target)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint)
        fit_to_screen(self, 1560, 720, min_w=900, min_h=420)          # wide and short: everything + Import / Cancel visible at once
        self._build()
        if self._bdf: self.le_bdf.setText(self._bdf.path); self._status(self.lb_bdf, self._bdf.describe() + "  (kept)", "ok"); self._completer()
        if self._res: self.le_res.setText(self._res.path); self._status(self.lb_res, self._res.describe() + "  (kept)", "ok")
        self.cb_units.blockSignals(True); self.cb_units.setCurrentIndex(_SESSION.get("units", 0)); self.cb_units.blockSignals(False)
        self._update_units()
        self._refresh()

    def _mdl(self):
        """Model info: the BDF if one was read, else the bulk-data echo found in the F06 (if any)."""
        return self._bdf or (self._res.model if self._res is not None else None)

    # ---- unit system: 0 = auto-detect, 1..n = UNIT_SYSTEMS, n+1 = custom scales
    def _is_custom(self): return self.cb_units.currentIndex() == len(UNIT_SYSTEMS) + 1

    def _detected(self):
        m = self._mdl(); return m.units if m else None

    def _effective_units(self):
        i = self.cb_units.currentIndex()
        if i == 0: return self._detected()
        return unit_system(i - 1) if i <= len(UNIT_SYSTEMS) else None

    def _len_mm(self):
        u = self._detected() if self._is_custom() else self._effective_units()
        return u["len"] if u else 1.0

    def _update_units(self):
        """Apply the selected (or detected) unit system to the force / moment scales and show it in the banner."""
        i, det, u, custom = self.cb_units.currentIndex(), self._detected(), self._effective_units(), self._is_custom()
        for le in (self.le_fs, self.le_ms): le.setReadOnly(not (custom or u is None))   # editable only if custom / unknown
        if u: self.le_fs.setText("%g" % u["force"]); self.le_ms.setText("%g" % (u["force"] * u["len"]))
        _SESSION["units"] = i
        det_txt = ("%s (max E = %.3g)" % (det["name"], det["E"])) if det else "not detected"
        mismatch = bool(det and u and i and not custom and det["name"] != u["name"])
        if i == 0: txt = "Auto: %s" % det_txt + ("" if det else " - select the model unit system, or Custom and type the scales")
        elif custom: txt = "Custom scales (materials suggest: %s)" % det_txt
        else: txt = "Selected: %s" % u["name"] + (" - WARNING: the materials suggest %s" % det["name"] if mismatch else "")
        txt += "   |   force x%s, moment x%s  ->  N, N.mm" % (self.le_fs.text(), self.le_ms.text())
        self.lb_units.setText(txt); set_state(self.lb_units, "warn" if mismatch or (i == 0 and not det) else "ok")
        return txt

    def _units_changed(self): self._update_units(); self._refresh()

    def _step(self, title, ph, browse, read, label):
        g = W.QGroupBox(title); v = W.QVBoxLayout(g); row = W.QHBoxLayout()
        le = W.QLineEdit(); le.setPlaceholderText(ph); b = W.QPushButton("Browse..."); r = W.QPushButton(label)
        r.setProperty("role", "primary"); b.clicked.connect(browse); r.clicked.connect(read)
        for w, s in ((le, 1), (b, 0), (r, 0)): row.addWidget(w, s)
        lb = W.QLabel("Not loaded."); lb.setObjectName("banner"); lb.setWordWrap(True)
        v.addLayout(row); v.addWidget(lb); return g, le, lb

    def _build(self):
        """Horizontal layout: [step 1 | step 2] on top, [step 3 | step 4 | preview] in the middle, one bottom row
        with the info, the options and Import / Cancel - all visible without scrolling."""
        dlg = W.QVBoxLayout(self); dlg.setSpacing(8)
        sa = W.QScrollArea(); sa.setWidgetResizable(True); sa.setFrameShape(W.QFrame.NoFrame)   # scroll bars only on a small screen
        body = W.QWidget(); sa.setWidget(body); dlg.addWidget(sa, 1)
        outer = W.QVBoxLayout(body); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(8)
        top = W.QHBoxLayout(); outer.addLayout(top)
        g, self.le_bdf, self.lb_bdf = self._step("Step 1   Nastran model (.bdf)",
                                                 "model.bdf (optional - PID / region filters, fastener diameters)", self._browse_bdf, self._load_bdf, "Read BDF")
        g.setToolTip("Elements, property IDs, Patran regions and fastener diameters")
        top.addWidget(g, 1)
        g, self.le_res, self.lb_res = self._step("Step 2   Nastran results (.f06 / .op2)",
                                                 "results.f06 (needs FORCE(PRINT,SORT1)=ALL)", self._browse_res, self._load_res, "Read results")
        g.setToolTip("Element forces of all subcases")
        top.addWidget(g, 1)
        mid = W.QHBoxLayout(); outer.addLayout(mid, 1); sl = mid                 # columns: step 3 | step 4 | preview
        g3 = W.QGroupBox("Step 3   Convert forces"); f3 = W.QFormLayout(g3)
        self.cb_axis = W.QComboBox(); self.cb_axis.addItems(["X", "Y", "Z"])
        self.cb_axis.setToolTip("CBUSH/CFAST: element-local axis along the fastener (ignored for CBAR/CBEAM)")
        self.chk_flip = W.QCheckBox("Flip axial sign (tension positive)")
        self.le_fs, self.le_ms = W.QLineEdit("1.0"), W.QLineEdit("1.0")
        for w in (self.le_fs, self.le_ms): w.setValidator(QtGui.QDoubleValidator())
        self.cb_units = W.QComboBox(); self.cb_units.addItems(["Auto-detect (from material E in BDF / F06)"] + [u[0] for u in UNIT_SYSTEMS]
                                                              + ["Custom (type the scales)"])
        self.cb_units.setToolTip("Unit system of the Nastran model. Loads are converted to N and N.mm, diameters to mm.")
        self.cb_units.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon); self.cb_units.setMinimumContentsLength(20)
        self.cb_units.view().setMinimumWidth(self.cb_units.view().sizeHintForColumn(0) + 30)     # full names in the drop-down
        self.cb_units.currentIndexChanged.connect(self._units_changed)
        self.lb_units = W.QLabel(""); self.lb_units.setObjectName("banner"); self.lb_units.setWordWrap(True)
        self.lb_units.setMinimumHeight(3 * self.lb_units.fontMetrics().lineSpacing() + 22)      # form layouts do not grow wrapped labels
        self.le_prefix = W.QLineEdit("B" if self.target == "bolt" else "R")
        self.cb_case = W.QComboBox(); self.cb_case.addItems(["SC<number>", "SC<number>_<F06 label / subtitle>"])
        self.chk_worst = W.QCheckBox("Only worst subcase per element")
        rows = [("Model units", self.cb_units), ("", self.lb_units), ("Fastener axis (CBUSH/CFAST)", self.cb_axis), ("", self.chk_flip),
                ("Force scale (-> N)", self.le_fs),
                ("Moment scale (-> N.mm)", self.le_ms), ("ID prefix", self.le_prefix), ("Load-case name", self.cb_case)]
        if self.target == "bolt":
            self.le_tmpl = W.QLineEdit("{label}_{case}")
            self.le_tmpl.setToolTip("Bolt-ID / Load-Case text. Fields: {label} {case} {eid} {sc}")
            rows.append(("Bolt-ID / Load-Case format", self.le_tmpl))
        self.cb_case.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon); self.cb_case.setMinimumContentsLength(12)
        self.cb_case.view().setMinimumWidth(self.cb_case.view().sizeHintForColumn(0) + 30)
        self.cb_units.setMinimumContentsLength(14)
        naming = [r for r in rows if r[1] in (self.le_prefix, self.cb_case)]
        rows.append(("", self.chk_worst))
        for r in rows:                                            # units + conversion here; naming rows go to step 4 (balanced heights)
            if r in naming: continue
            if r[0]: f3.addRow(*r)
            else: f3.addRow(r[1])                                 # banner / check box: spans label + field column
        sl.addWidget(g3, 4)                                     # no AlignTop: the wrapped units banner keeps its full height
        g4 = W.QGroupBox("Step 4   Select fasteners (blank = all)"); f4 = W.QFormLayout(g4)
        self.chk_bdf = W.QCheckBox("Only elements defined in the BDF")
        self.cb_type = W.QComboBox(); self.cb_type.addItems(["All"] + list(SUPPORTED))
        self.le_eid, self.le_pid, self.le_group, self.le_sc = (W.QLineEdit() for _ in range(4))
        for w, t in ((self.le_eid, "e.g. 1001-1050, 2001"), (self.le_pid, "property IDs (needs BDF)"),
                     (self.le_group, "Patran region / pset contains... (needs BDF)"), (self.le_sc, "e.g. 1-5, 10")): w.setPlaceholderText(t)
        self.chk_unloaded = W.QCheckBox("Skip fasteners that carry no load"); self.chk_unloaded.setChecked(True)
        self.chk_unloaded.setToolTip("Drop every record whose forces and moments are all zero, so unloaded fasteners are never imported.\n"
                                     "A record is kept when the force resultant sqrt(Fx²+Fy²+Fz²) or the moment resultant "
                                     "sqrt(Mx²+My²) is above the tolerance below (both after unit scaling).")
        self.le_tol = W.QLineEdit("1e-6"); self.le_tol.setValidator(QtGui.QDoubleValidator())
        self.le_tol.setToolTip("Below this the fastener counts as unloaded. In N for forces and N·mm for moments, after scaling.\n"
                               "1e-6 removes only numerical zeros; raise it (e.g. 1.0) to also drop fasteners carrying a negligible load.")
        for r in (("", self.chk_bdf), ("Element type", self.cb_type), ("Element IDs", self.le_eid), ("Property IDs", self.le_pid),
                  ("Region / pset", self.le_group), ("Subcases", self.le_sc), ("", self.chk_unloaded),
                  ("Zero-load tolerance [N / N·mm]", self.le_tol)) + tuple(naming):
            if r[0]: f4.addRow(*r)
            else: f4.addRow(r[1])
        sl.addWidget(g4, 3)
        for w in (self.le_fs, self.le_ms, self.le_prefix, self.le_eid, self.le_pid, self.le_group, self.le_sc, self.le_tol):
            w.editingFinished.connect(self._refresh)
        for w in (self.cb_axis, self.cb_type, self.cb_case): w.currentIndexChanged.connect(self._refresh)
        for w in (self.chk_flip, self.chk_worst, self.chk_bdf, self.chk_unloaded): w.stateChanged.connect(self._refresh)
        gp = W.QGroupBox("Preview of the records to import"); pl = W.QVBoxLayout(gp)
        self.tbl = W.QTableWidget(0, len(_FH)); self.tbl.setEditTriggers(W.QAbstractItemView.NoEditTriggers); self.tbl.setAlternatingRowColors(True)
        self._fit_tbl = ColumnFitter(self.tbl, (1, 1, 1, 2, 1, 1, 1, 1, 1, 1), min_px=60); self.tbl.setMinimumHeight(160); pl.addWidget(self.tbl, 1)
        self.lb_info = W.QLabel("Read the BDF (step 1), then the F06 (step 2)."); self.lb_info.setProperty("hint", True)
        self.lb_info.setWordWrap(True); pl.addWidget(self.lb_info)
        mid.addWidget(gp, 5)
        # bottom row: options left, Import / Cancel right - always on screen
        bot = W.QHBoxLayout(); dlg.addLayout(bot)                # outside the scroll area: always visible
        self.chk_run = W.QCheckBox("Run the analysis right after import")
        self.le_msmin = register_ms_min_field(W.QLineEdit())
        self.le_msmin.setMinimumWidth(70); self.le_msmin.setMaximumWidth(80); self.le_msmin.setAlignment(Qt.AlignCenter)
        self.le_msmin.setToolTip(MS_MIN_TIP)
        lb_msmin = W.QLabel("Minimum MS (fail below):"); lb_msmin.setBuddy(self.le_msmin)
        lb_msmin.setToolTip(self.le_msmin.toolTip())
        bot.addWidget(self.chk_run); bot.addStretch()
        bot.addWidget(lb_msmin); bot.addWidget(self.le_msmin); bot.addSpacing(18)
        self.btn_import = W.QPushButton("Import"); self.btn_import.setProperty("role", "primary"); self.btn_import.setEnabled(False)
        self.btn_import.setMinimumWidth(130); self.btn_import.setAutoDefault(False); self.btn_import.clicked.connect(self._accept)
        cancel = W.QPushButton("Cancel"); cancel.setMinimumWidth(110); cancel.setAutoDefault(False); cancel.clicked.connect(self.reject)
        bot.addWidget(self.btn_import); bot.addWidget(cancel)

    @staticmethod
    def _status(lb, text, state): lb.setText(text); set_state(lb, state)

    def _completer(self):
        if self._bdf and self._bdf.groups:
            c = W.QCompleter(self._bdf.groups, self.le_group); c.setCaseSensitivity(Qt.CaseInsensitive)
            c.setFilterMode(Qt.MatchContains); self.le_group.setCompleter(c)

    def _browse(self, le, title, filt, load):
        p, _ = QFileDialog.getOpenFileName(self, title, self.start_dir, filt)
        if p: le.setText(p); load()

    def _browse_bdf(self): self._browse(self.le_bdf, "Nastran model", "Nastran model (*.bdf *.dat *.nas *.blk);;All files (*)", self._load_bdf)
    def _browse_res(self): self._browse(self.le_res, "Nastran results", "Nastran results (*.f06 *.op2 *.out *.txt);;All files (*)", self._load_res)

    def _load_bdf(self):
        p = self.le_bdf.text().strip()
        if not os.path.isfile(p): return self._status(self.lb_bdf, "Choose a .bdf file first.", "warn")
        try: self._bdf = parse_bdf(p)
        except Exception as e: self._bdf = None; return self._status(self.lb_bdf, "Could not read the BDF: %s" % e, "fail")
        _SESSION["bdf"] = self._bdf
        u = self._bdf.units; self._update_units()
        units = (" | materials suggest units %s (max E = %.3g)" % (u["name"], u["E"])) if u else " | units not detected (no MAT cards) - select them in step 3"
        self._status(self.lb_bdf, "BDF read: " + self._bdf.describe() + units if self._bdf.elems else
                     "Read OK, but no CBUSH / CFAST / CBAR / CBEAM cards found.", "ok" if self._bdf.elems else "warn")
        self._completer()
        if self._forces:                                           # F06 was read first -> link now
            n = attach_model_info(self._forces, self._bdf)
            self._status(self.lb_res, self._res.describe() + " | %d of %d element(s) linked to the BDF" % (
                n, len({e.eid for e in self._forces})), "ok" if n else "warn")
        self.chk_bdf.setChecked(bool(self._bdf.elems)); self._refresh()

    def _load_res(self):
        p = self.le_res.text().strip()
        if not os.path.isfile(p):
            return self._status(self.lb_res, "Choose a results file (.f06 / .op2) first.", "warn")
        size_mb = os.path.getsize(p) / 1e6
        prog = W.QProgressDialog("Reading %s (%.0f MB) ..." % (os.path.basename(p), size_mb), "Cancel", 0, 100, self)
        prog.setWindowModality(Qt.WindowModal); prog.setMinimumDuration(0); prog.setValue(0); prog.show(); QApplication.processEvents()

        def progress(frac):
            prog.setValue(min(99, int(frac * 100))); QApplication.processEvents()
            return not prog.wasCanceled()
        try:
            self._res = read_results(p, want_echo=not bool(self._bdf), progress=progress)
        except ParseCancelled as e:
            prog.close(); self._status(self.lb_res, str(e), "warn")
            self._res, self._forces = _SESSION["res"], (_SESSION["res"].forces if _SESSION["res"] else [])
            return self._refresh()
        except Exception as e:
            prog.close(); self._res, self._forces = None, []
            self._status(self.lb_res, "Could not read the results: %s" % e, "fail")
            return self._refresh()
        prog.close()
        self._forces, _SESSION["res"] = self._res.forces, self._res
        msg, state = "Results read: " + self._res.describe(), "ok"
        mdl = self._mdl()
        if mdl:
            n, ne = attach_model_info(self._forces, mdl), len({e.eid for e in self._forces})
            msg += " | %d of %d element(s) linked to the %s" % (n, ne, "BDF" if self._bdf else "bulk-data echo found in the F06")
            if not n: msg, state = msg + " - none match: same model?", "warn"
            if not self._bdf: msg += " (%s)" % mdl.describe()
        else:
            msg += " | no BDF loaded and no bulk-data echo in the F06: PID / region / material info unavailable"
        if not self._bdf: self._update_units()                     # units may come from the F06 bulk-data echo
        self._completer(); self._status(self.lb_res, msg, state); self._refresh()

    # ---- selection / preview
    def _scales(self):
        def g(le):
            try: return float(le.text().replace(",", "."))
            except ValueError: return 1.0
        return g(self.le_fs), g(self.le_ms)

    def _ids(self): return parse_id_ranges(self.le_eid.text()), parse_id_ranges(self.le_pid.text()), parse_id_ranges(self.le_sc.text())
    def _etype(self): return None if self.cb_type.currentIndex() == 0 else self.cb_type.currentText()

    def _is_loaded(self, e, tol, axis, flip, fs, ms):
        """True when this record carries load: force resultant or moment resultant above `tol`
        (in N / N.mm, i.e. after the unit scaling), so numerical zeros count as unloaded."""
        ax, s1, s2, m1, m2, _ = e.resolve(axis, flip)
        return (math.sqrt((s1 * fs) ** 2 + (s2 * fs) ** 2 + (ax * fs) ** 2) > tol
                or math.hypot(m1 * ms, m2 * ms) > tol)

    def _drop_unloaded(self, sel):
        """Remove the fasteners that carry no load. -> (kept records, number dropped)"""
        if not self.chk_unloaded.isChecked(): return sel, 0
        tol, fs, ms = abs(_num(self.le_tol.text(), 1e-6)), *self._scales()
        axis, flip = self.cb_axis.currentText(), self.chk_flip.isChecked()
        keep = [e for e in sel if self._is_loaded(e, tol, axis, flip, fs, ms)]
        return keep, len(sel) - len(keep)

    def _selection(self):
        try: eids, pids, scs = self._ids()
        except ValueError: self.lb_info.setText("Cannot read an ID list - use numbers, commas, ranges like 1001-1050."); return None
        base = [e for e in self._forces if e.pid is not None] if self._bdf and self.chk_bdf.isChecked() else self._forces
        sel = select_forces(base, eids, pids, self.le_group.text().strip(), scs, self._etype())
        if self.chk_worst.isChecked(): sel = worst_per_element(sel, self.cb_axis.currentText(), self.chk_flip.isChecked())
        sel, self._n_unloaded = self._drop_unloaded(sel)
        return sel

    def _bdf_selection(self):
        try: eids, pids, _ = self._ids()
        except ValueError: return []
        g, et = self.le_group.text().strip().lower(), self._etype()
        return [(i, e) for i, e in sorted(self._bdf.elems.items()) if (not et or e["etype"] == et) and (eids is None or i in eids)
                and (pids is None or e["pid"] in pids) and (not g or g in (e["group"] + " " + self._bdf.pid_names.get(e["pid"], "")).lower())]

    def _fill(self, headers, rows):
        self.tbl.setColumnCount(len(headers)); self.tbl.setHorizontalHeaderLabels(headers); self.tbl.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, v in enumerate(vals): self.tbl.setItem(r, c, W.QTableWidgetItem(str(v)))

    def _refresh(self):
        self.tbl.setRowCount(0); self.chk_bdf.setEnabled(self._bdf is not None); self.btn_import.setEnabled(bool(self._forces))
        if not self._forces:
            if self._bdf and self._bdf.elems:
                sel = self._bdf_selection()
                self._fill(_BH, [[i, e["etype"], e["pid"], e["group"] or self._bdf.pid_names.get(e["pid"], ""),
                                  "%.3f" % (e["dia"] * self._len_mm()) if e["dia"] else "", "-".join(str(x) for x in e["nodes"] if x is not None)]
                                 for i, e in sel[:self.MAXROWS]])
                self.lb_info.setText("%d of %d BDF element(s) match. Now read the results file (step 2)." % (len(sel), len(self._bdf.elems)))
            return
        sel = self._selection()
        if sel is None: return
        fs, ms, ax_, fl = *self._scales(), self.cb_axis.currentText(), self.chk_flip.isChecked()
        rows = []
        for e in sel[:self.MAXROWS]:
            ax, s1, s2, m1, m2, _ = e.resolve(ax_, fl)
            rows.append([e.eid, e.etype, "" if e.pid is None else e.pid, e.group or e.pset, e.subcase,
                         _g(ax * fs), _g(s1 * fs), _g(s2 * fs), _g(m1 * ms), _g(m2 * ms)])
        self._fill(_FH, rows)
        self.lb_info.setText("%d of %d record(s) selected%s%s." % (
            len(sel), len(self._forces),
            "; %d unloaded fastener record(s) skipped" % self._n_unloaded if self._n_unloaded else "",
            " (preview: first %d)" % self.MAXROWS if len(sel) > self.MAXROWS else ""))

    # ---- import
    def _case(self, e):
        if self.cb_case.currentIndex() == 1 and self._res:
            i = self._res.subcases.get(e.subcase) or {}
            n = re.sub(r"[^A-Za-z0-9_.-]+", "_", i.get("label") or i.get("subtitle") or "").strip("_")[:24]
            if n: return "SC%d_%s" % (e.subcase, n)
        return "SC%d" % e.subcase

    def _make_rows(self, sel):
        fs, ms = self._scales(); axis, flip = self.cb_axis.currentText(), self.chk_flip.isChecked()
        rows, notes = [], []
        for e in sel:
            ax, s1, s2, m1, m2, _ = e.resolve(axis, flip); label, case = "%s%d" % (self.le_prefix.text(), e.eid), self._case(e)
            if self.target == "bolt":
                try: rid = self.le_tmpl.text().format(label=label, case=case, eid=e.eid, sc=e.subcase)
                except (KeyError, IndexError, ValueError): rid = "%s_%s" % (label, case)
                rows.append([rid.replace(",", "_"), _g(ax * fs), _g(s1 * fs), _g(s2 * fs)])      # BAT input uses ',' separator
            else:                                                       # Rivet: id, case, Fx(shear1), Fy(shear2), Mx, My, Fz(axial)
                rows.append([label, case, _g(s1 * fs), _g(s2 * fs), _g(m1 * ms), _g(m2 * ms), _g(ax * fs)])
        lm = self._len_mm()
        dias = sorted({round(e.dia * lm, 3) for e in sel if e.dia})
        if dias: notes.append("Section diameter of the selected elements: %s mm (equivalent round section%s). This is the rivet "
                              "diameter D the analysis uses - it is read per element from the BDF property card, not entered." % (
                                  ", ".join("%g" % d for d in dias[:6]), ", converted from model units" if lm != 1.0 else ""))
        if self.target == "rivet":
            notes.append("Rivet columns: Fx = shear 1, Fy = shear 2, Mx / My = moment 1 / 2 (larger end for CBAR/CBEAM), "
                         "Axial Fz = axial force. Set 'Load path' to 'use Mx, My from table' to get the bending margin.")
        if any(e.kind == "bush" for e in sel):
            notes.append("CBUSH/CFAST forces are in the element coordinate system - verify the axis (%s) and tension sign." % axis)
        if self._n_unloaded:
            notes.append("%d record(s) of unloaded fasteners were skipped (all forces and moments below %g N / N.mm) and are "
                         "not part of this import. Clear 'Skip fasteners that carry no load' in step 4 to keep them."
                         % (self._n_unloaded, abs(_num(self.le_tol.text(), 1e-6))))
        u = self._effective_units()
        src = "custom scales" if self._is_custom() else ("auto-detected " if self.cb_units.currentIndex() == 0 else "selected ") + u["name"] if u else "not detected"
        notes.append("Model units: %s; scales used: force x%g, moment x%g -> N / N.mm." % (src, fs, ms))
        return rows, "\n".join(notes)

    def _accept(self):
        sel = self._selection() if self._forces else None
        if not self._forces: return W.QMessageBox.warning(self, "Nastran import", "Read the results file (step 2) first.")
        if not sel:
            return W.QMessageBox.warning(self, "Nastran import", (
                "Every selected fastener carries no load, so there is nothing to import.\n\nClear 'Skip fasteners that carry "
                "no load' in step 4 to import them anyway, or lower the zero-load tolerance (%g N / N.mm)."
                % abs(_num(self.le_tol.text(), 1e-6))) if self._n_unloaded else "No elements match the selection.")
        blank = not (self.cb_type.currentIndex() or self.le_eid.text().strip() or self.le_pid.text().strip() or self.le_group.text().strip()
                     or self.le_sc.text().strip() or (self._bdf and self.chk_bdf.isChecked()))
        if blank and len(sel) > 200 and W.QMessageBox.question(
                self, "Nastran import", "No filter set: %d records (bolts AND rivets) will be imported. Continue?" % len(sel)) != W.QMessageBox.Yes:
            return
        self.result_rows, self.summary = self._make_rows(sel); self.run_after = self.chk_run.isChecked()
        set_ms_min(self.le_msmin.text())                  # project MS reference set in this dialog
        self.model, self.selected_eids = self._mdl(), {e.eid for e in sel}
        self.accept()


# =========================== RIVET ENGINE ===========================
INF = float("inf")
# [M-01] RIVET MATERIAL ALLOWABLES - Ftu / Fsu [MPa] (placeholders: validate against certified data)
RIVET_MATERIALS = {   # placeholders: Ftu, Fsu [MPa]  (Fsu = driven-rivet shear strength)
    "Al 2117-T4 (AD)": (296, 179), "Al 2017-T4 (D)": (427, 207), "Al 2024-T31 (DD)": (440, 283),
    "Al 5056-H32 (B)": (290, 186), "Al 7050-T73 (E)": (476, 283), "Steel A-286": (896, 655),
    "Steel low-alloy (generic)": (862, 517), "Al 7075-T6": (572, 330)}
RIVET_MATERIALS = {k: dict(zip(("Ftu", "Fsu"), map(float, v))) for k, v in RIVET_MATERIALS.items()}


# Bearing allowables remembered per BDF material ID, so a value entered for a MID in one composite
# bearing dialog session is offered again the next time that MID turns up (LaminateBearingDialog).
# [M-02] LAMINATE BEARING ALLOWABLES - Fbru per BDF material ID (entered in the GUI or --fbru)
MID_ALLOWABLES = {}          # {mid: dict(Fbru, Fbry, source, name)}


@dataclass
class JointConfig:
    """Joint-level inputs.  The rivet diameter is NOT here: it belongs to each rivet and is read
    from that element's BDF property card (see RivetLoad.dia)."""
    n_planes: int; rivet_mat: dict
    fos: float = 1.5; ff: float = 1.15


@dataclass
class RivetLoad:
    rivet_id: str; case: str; fx: float; fy: float; mx: float = 0.0; my: float = 0.0; fz: float = 0.0   # fz = axial
    dia: float = 0.0                       # [mm] from the BDF property card (PBARL ROD / PFAST / equiv. round of A)


# [F-R02] MARGIN OF SAFETY - MS = allowable / applied - 1, and the 'no load' threshold
NEGLIGIBLE_LOAD = 0.05   # [N] / [N.mm]: at or below this a mode carries nothing at all - matches the
                         # "%.1f" the results table rounds Axial / Ps / M_ult to, so a load that displays
                         # as 0.0 is treated as 0.0, not divided into a meaningless 'MS > 999'


def _ms(allow, applied):
    """Margin of safety = allowable / applied - 1.

    A mode the rivet does not carry has NO MARGIN: there is nothing to divide, so none is computed
    and the cell is left empty rather than filled with a number that cannot mean anything.  That
    covers an exact zero and a solver residual alike.  NEGLIGIBLE_LOAD sets where 'nothing' ends -
    at the table's own display precision, so a load shown as 0.0 never gets a finite margin."""
    return NO_LOAD if abs(applied) <= NEGLIGIBLE_LOAD else allow / applied - 1.0


def joint_warnings(c: JointConfig):
    """Warnings for the rivet material as a whole (no allowable -> that check is skipped for every rivet)."""
    w = []
    if not (c.rivet_mat.get("Fsu") or 0) > 0: w.append("Rivet shear check skipped (no Fsu supplied).")
    if not (c.rivet_mat.get("Ftu") or 0) > 0: w.append("Rivet axial and bending checks skipped (no rivet Ftu supplied).")
    return w


# [F-R03] RIVET SHEAR / AXIAL / BENDING - A = pi*D^2/4, shear Fsu*A, axial Ftu*A, bending Ftu*pi*D^3/32
def analyze_rivet(c: JointConfig, ld: RivetLoad):
    """Simple checks, each  MS = allowable / applied - 1 :
         shear   : resultant Ps = sqrt(Fx^2+Fy^2); P = Ps*f / planes;  allowable = Fsu * A
         axial   : Fa = |Fz| * f;                                       allowable = Ftu * A
         bending : M = sqrt(Mx^2+My^2) * f;                             allowable = Ftu * pi * D^3 / 32
       f = FOS * fitting factor.  D is this rivet's own diameter, taken from its BDF property card;
       with no diameter there is no area and no section modulus, so every rivet check is skipped."""
    f = c.fos * c.ff
    D = ld.dia                                                     # [mm] from the BDF
    A = math.pi * D ** 2 / 4                                       # rivet shear / tension area
    ftu, fsu = c.rivet_mat.get("Ftu") or 0, c.rivet_mat.get("Fsu") or 0

    ps = math.hypot(ld.fx, ld.fy)                                  # limit resultant shear
    p_ult = ps * f
    p_pl = p_ult / c.n_planes                                      # ultimate shear per plane
    ms_shear = _ms(fsu * A, p_pl) if (fsu > 0 and D > 0) else None

    f_ax = abs(ld.fz) * f
    ms_axial = _ms(ftu * A, f_ax) if (ftu > 0 and D > 0) else None

    m_ult = math.hypot(ld.mx, ld.my) * f
    ms_bend = _ms(ftu * math.pi * D ** 3 / 32, m_ult) if (ftu > 0 and D > 0) else None

    modes = [(n, v) for n, v in (("Rivet shear", ms_shear), ("Rivet axial", ms_axial), ("Rivet bending", ms_bend)) if v is not None]
    gov, ms_min = worst_mode(modes)                                # the rivet is only as good as its worst check
    if math.isinf(ms_min): gov = "-"
    return dict(rivet=ld.rivet_id, case=ld.case, Ps=ps, axial=ld.fz, P_ult=p_ult, tau=(p_pl / A) if A > 0 else 0.0, M_ult=m_ult,
                ms_shear=ms_shear, ms_axial=ms_axial, ms_bend=ms_bend,
                ms_min=ms_min, governing=gov, modes=modes)


def analyze(c, loads):
    res = sorted((analyze_rivet(c, l) for l in loads), key=lambda r: ms_rank(r["ms_min"]))
    return res, joint_warnings(c)


LOAD_H = ["Rivet / CBAR ID", "Load case", "Fx [N]", "Fy [N]", "Mx [N·mm]", "My [N·mm]", "Fz [N]", "BDF grip\n[mm]", "BDF dia D\n[mm]"]
LD_GRIP, LD_DIA = 7, 8          # both read-only: taken from the BDF, never typed
RES_H = ["Rivet", "Case", "Ps limit [N]", "Axial [N]", "P ult [N]", "Shear tau [MPa]", "M ult [N.mm]", "MS shear", "MS axial",
         "MS bending", "MS min", "Governing", "Result"]
RES_HD = ["Rivet", "Case", "Ps limit\n[N]", "Axial\n[N]", "P ult\n[N]", "Shear τ\n[MPa]", "M ult\n[N·mm]", "MS\nshear",
          "MS\naxial", "MS\nbending", "MS\nmin", "Governing", "Result"]   # on-screen headers
RES_VERDICT = len(RES_H) - 1        # PASS / FAIL of the rivet against the minimum-MS reference
MS_COLS = {7: "ms_shear", 8: "ms_axial", 9: "ms_bend", 10: "ms_min"}
RES_MSMIN = 10                      # the bold "MS min" column
RIVET_SETUP_SUFFIX = "_rivet.json"


def _num(t, d=0.0):
    try: return float(str(t).strip().replace(",", "."))
    except ValueError: return d


def _is_num(t):
    try: float(str(t).strip().replace(",", ".")); return True
    except ValueError: return False


def _le(text="", tip=""):
    w = W.QLineEdit(text); w.setValidator(QtGui.QDoubleValidator()); w.setToolTip(tip); return w


def _combo(items, **kw):
    c = W.QComboBox(); c.setSizeAdjustPolicy(W.QComboBox.AdjustToContents); c.addItems(items); return c


def _group(title, rows):
    g = W.QGroupBox(title); g.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Maximum); f = W.QFormLayout(g)
    for r in rows: f.addRow(*r)
    return g


class WrapLabel(W.QLabel):
    """A word-wrapped QLabel that always reports its OWN correct height to the layout.

    Plain QLabel.sizeHint() with wordWrap=True is only right once Qt has resolved
    heightForWidth() against this label's REAL width - and in a QGroupBox nested inside a
    QVBoxLayout, that resolution can lag the first layout pass, so the label bakes in a too-short
    height and whatever is added after it in the same layout starts too soon, clipping or
    overlapping the wrapped text (seen for real in the Composite Bearing dialog's hint and
    "Rivets needed" panels).  Keeping setMinimumHeight() in step with the actual wrapped height on
    every resize means the layout can never under-allocate for it."""
    def __init__(self, text="", hint=True, parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        if hint:
            self.setProperty("hint", True)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.setMinimumHeight(self.heightForWidth(max(1, self.width())))


def _vgroup(title, widgets, grow=True):
    """Group box holding widgets stacked vertically.

    Unlike _group / _grid_group this takes bare widgets rather than label pairs, and does not cap
    the box height, so a table or tree inside it can take the space the layout gives it.  The
    `grow=False` case uses Preferred rather than Maximum: Maximum forbids the box from ever
    growing past the sizeHint Qt computed on the FIRST layout pass, which is exactly the wrong
    height for a WrapLabel before its real width is known - see WrapLabel's docstring."""
    g = W.QGroupBox(title)
    if not grow:
        g.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Preferred)
    box = W.QVBoxLayout(g)
    for i, w in enumerate(widgets):
        box.addWidget(w, 1 if (grow and i == len(widgets) - 1) else 0)
    return g


def _grid_group(title, pairs, cols=2):
    """Group box with label / field pairs laid out in `cols` columns."""
    g = W.QGroupBox(title); g.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Maximum); gl = W.QGridLayout(g)
    for i, (lab, w) in enumerate(pairs):
        r, c = divmod(i, cols)
        if lab: gl.addWidget(W.QLabel(lab), r, 2 * c); gl.addWidget(w, r, 2 * c + 1)
        else: gl.addWidget(w, r, 2 * c, 1, 2)                   # no label: field spans both cells
    for c in range(cols): gl.setColumnStretch(2 * c + 1, 1)
    return g


class PasteTable(W.QTableWidget):
    pasteRequested = pyqtSignal()

    def keyPressEvent(self, ev):
        if ev.matches(QtGui.QKeySequence.Paste): self.pasteRequested.emit()
        else: super().keyPressEvent(ev)


class LaminateBearingDialog(W.QDialog):
    """Composite bearing margin at the rivet holes, with the laminate read by pyNastran.

    The check:  MS = Fbru / (P / (D * t)) - 1, with Fbru entered or, when blank, the laminate's own
    CLT first-ply compressive strength S_xxC (marked ESTIMATED).  Also: the laminate strength table,
    and a prediction of how many fasteners a total load needs (src/LaminateStrength.py).

    The laminate stack, the bearing thickness and the hole diameter all come out of the BDF through
    src/PyNastranLaminate.py, which applies the real PCOMP / PCOMPG card semantics (blank MID / T
    repeating the previous ply, LAM=SYM expansion, PCOMPG global ply ids) rather than reading the
    fields by position.  Fbru does NOT come out of the BDF - no Nastran card has a bearing
    allowable - so it is entered here per ply material, and a laminate without one is reported
    SKIPPED rather than guessed."""

    RES_H = pnl.REPORT_H
    STR_H = ["Laminate", "Layup (structural)", "t [mm]", "Ex [MPa]", "S_xxT", "S_xxC = Fbru est.", "S_yyT", "S_xyS", "Note"]
    PRED_H = ["Mode", "Formula", "Allowable", "Capacity / fastener", "N needed", "MS at N"]

    def __init__(self, parent=None, start_dir="", loads=None):
        super().__init__(parent)
        self.setWindowTitle("Composite bearing MOS from the laminate cards (pyNastran)")
        fit_to_screen(self, 1280, 760, min_w=860, min_h=520)
        self._dir = start_dir or os.getcwd()
        self._model = None
        self._lams = {}
        self._results, self._warns = [], []
        self._tab_loads = list(loads or [])        # (eid, case, fx, fy) from the Rivets tab

        # This dialog grew past what a 1280x760 window can show without squeezing every group box
        # below its content's real height (the exact bug this whole panel was built to fix for the
        # labels - see WrapLabel). A scroll area is the established fix elsewhere in this file
        # (RivetTab._build, FlangeWindow): the content gets the height it actually needs, and a
        # small screen gets a scrollbar instead of unreadable, overlapping widgets. The button row
        # stays outside it, so Run / Export / Close are always visible without scrolling down.
        outer = W.QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0)
        sc = W.QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(W.QFrame.NoFrame)
        outer.addWidget(sc, 1)
        content = W.QWidget(); sc.setWidget(content)
        v = W.QVBoxLayout(content)
        hint = WrapLabel(
            "Bearing margin of the COMPOSITE at each rivet hole:  MS = Fbru / sigma - 1,  "
            "sigma = P / (D x t).\n"
            "P is the rivet shear resultant x FOS x fitting factor, D is the hole diameter from the "
            "rivet's own property card, and t is the laminate's bearing thickness (core plies excluded - "
            "a core carries no bearing).  Nothing else is checked here: rivet shear, tension and bending "
            "stay on the Rivets tab.")
        v.addWidget(hint)

        # ---- 1) the model
        r1 = W.QHBoxLayout()
        self.le_bdf = _le(tip="BDF holding the PCOMP / PCOMPG cards and the rivet elements")
        b_browse = W.QPushButton("Browse BDF...")
        b_browse.clicked.connect(self._browse)
        r1.addWidget(W.QLabel("BDF:")); r1.addWidget(self.le_bdf, 1); r1.addWidget(b_browse)
        v.addLayout(r1)
        self.lb_bdf = WrapLabel("", hint=False); self.lb_bdf.setObjectName("banner")
        v.addWidget(self.lb_bdf)

        # ---- 2) the laminates found, ply by ply
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabels(["Laminate / ply", "MID", "Mat card", "t [mm]", "theta [deg]", "SOUT", "Note"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(150)
        th = self.tree.header()
        for c in range(6):                          # every column but the last gets just what its content needs
            th.setSectionResizeMode(c, W.QHeaderView.ResizeToContents)
        th.setSectionResizeMode(6, W.QHeaderView.Stretch)      # "Note" takes whatever is left
        th.setMinimumSectionSize(50)
        v.addWidget(_vgroup("Laminate cards read from the BDF", [self.tree]), 1)

        # ---- 2b) laminate strength from the ply stack (CLT, first-ply failure)
        st_row = W.QHBoxLayout()
        self.cb_crit = _combo(list(lstr.CRITERIA)); self.cb_crit.setToolTip("Ply failure criterion for first-ply failure")
        self.cb_dir = _combo(["Worst in-plane direction", "Load along laminate 0 deg", "Load at angle:"])
        self.cb_dir.setToolTip("Direction of the fastener load in the laminate axes. When it is not known, "
                               "'worst direction' takes each strength at its lowest over 0-180 deg (conservative).")
        self.le_phi = _le("0", "Load direction [deg] from the laminate 0 deg axis"); self.le_phi.setMaximumWidth(70)
        for w in (self.cb_crit, self.cb_dir): w.currentIndexChanged.connect(self._calc_strength)
        self.le_phi.editingFinished.connect(self._calc_strength)
        for lab, w in (("Criterion:", self.cb_crit), ("Direction:", self.cb_dir), ("", self.le_phi)):
            if lab: st_row.addWidget(W.QLabel(lab))
            st_row.addWidget(w)
        st_row.addStretch(1)
        st_wrap = W.QWidget(); st_wrap.setLayout(st_row); st_row.setContentsMargins(0, 0, 0, 0)
        self.tbl_str = W.QTableWidget(0, len(self.STR_H)); self.tbl_str.setHorizontalHeaderLabels(self.STR_H)
        self.tbl_str.setAlternatingRowColors(True); self.tbl_str.setMinimumHeight(110)
        self.tbl_str.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self._fit_str = ColumnFitter(self.tbl_str, (1.3, 1.6, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9, 2.2), min_px=64)
        st_hint = WrapLabel(
            "Strength of each laminate computed from its own plies: classical laminate theory with the MAT8 "
            "Xt / Xc / Yt / Yc / S (MAT1 ST / SS) of every structural ply, first-ply failure. S_xxC is the "
            "laminate's compressive strength along the load and is the BEARING ESTIMATE used when no Fbru is "
            "entered below. A test bearing allowable is usually higher, so the estimate is normally conservative.")
        v.addWidget(_vgroup("Laminate strength (CLT, first-ply failure)", [st_hint, st_wrap, self.tbl_str], grow=False))

        # ---- 3) the Fbru the check divides by
        self.tbl_fbru = W.QTableWidget(0, 4)
        self.tbl_fbru.setHorizontalHeaderLabels(["MID", "Material card", "Used by PID(s)", "Fbru [MPa]"])
        self.tbl_fbru.setAlternatingRowColors(True)
        self.tbl_fbru.setMinimumHeight(110)
        self._fit_fbru = ColumnFitter(self.tbl_fbru, (0.6, 1.0, 1.4, 1.0), min_px=80)
        fb_hint = WrapLabel(
            "Fbru is an INPUT. MAT8 gives Xt / Xc / Yt / Yc / S and MAT1 gives E and ST; neither is a "
            "bearing allowable, and bearing depends on the fastener, the hole, e/D and the environment. "
            "Enter the value your allowables source gives (e.g. ASTM D5961 / CMH-17 B-basis); an entered value "
            "always wins. A blank row uses the laminate's CLT S_xxC above (marked ESTIMATED) when the box is "
            "ticked, and is SKIPPED when it is not.")
        self.ck_est = W.QCheckBox("Blank Fbru: use the laminate strength S_xxC (CLT estimate)")
        self.ck_est.setChecked(True)
        v.addWidget(_vgroup("Laminate bearing strength Fbru, per ply material", [fb_hint, self.ck_est, self.tbl_fbru], grow=False))

        # ---- 3b) prediction: how many fasteners does a NEW load need
        siz_box = W.QGroupBox("Fasteners needed - prediction for a total load (rivets or bolts)")
        siz_box.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Preferred)
        siz_v = W.QVBoxLayout(siz_box)
        siz_v.addWidget(WrapLabel(
            "How many fasteners of one diameter carry this total load into the laminate? Every laminate mode "
            "of the methodology is sized - bearing, net tension, wedge split, shear-out, tension + shear-out - "
            "plus fastener shear when a fastener material is chosen. Each mode gives the count it needs; the "
            "joint needs the largest (the governing mode). The load is split evenly over one row of fasteners, "
            "each in a strip of one pitch. FOS and fitting factor are the ones in the load row below."))
        r2a = W.QHBoxLayout()
        self.cb_siz_lam = _combo(["(type t and strengths by hand)"])
        self.cb_siz_lam.currentIndexChanged.connect(self._siz_lam_changed)
        r2a.addWidget(W.QLabel("Laminate:")); r2a.addWidget(self.cb_siz_lam, 1)
        siz_v.addLayout(r2a)
        self.le_siz_p = _le("", "Total LIMIT load the joint must carry [N] (FOS and fitting factor are applied)")
        self.le_siz_d = _le("4.8", "Fastener (hole) diameter D [mm]")
        self.le_siz_t = _le("", "Laminate thickness t [mm] - filled from the laminate (structural plies)")
        self.le_siz_w = _le("", "Pitch = spacing between fasteners [mm]; blank = 4 D")
        self.le_siz_e = _le("", "Edge distance from the hole centre to the edge, along the load [mm]; blank = 3 D")
        self.cb_siz_mat = _combo(["(no fastener check)"] + list(RIVET_MATERIALS) + ["Other / bolt: type Fsu"])
        self.cb_siz_mat.currentIndexChanged.connect(self._siz_mat_changed)
        self.le_siz_fsu = _le("", "Fastener shear strength Fsu [MPa]")
        self.sp_siz_planes = W.QSpinBox(); self.sp_siz_planes.setRange(1, 4); self.sp_siz_planes.setToolTip("Shear planes of the fastener")
        self.le_siz_fbru = _le("", "Bearing allowable Fbru [MPa]; blank = laminate S_xxC (CLT estimate)")
        self.le_s = {k: _le("", "%s - %s [MPa], from CLT; editable" % (k, lstr.STRENGTH_NAMES[k])) for k in lstr.STRENGTH_KEYS}
        siz_v.addWidget(_grid_group("", [
            ("Total load P [N]:", self.le_siz_p), ("Diameter D [mm]:", self.le_siz_d),
            ("Thickness t [mm]:", self.le_siz_t), ("Pitch [mm]:", self.le_siz_w),
            ("Edge dist. e [mm]:", self.le_siz_e), ("Fbru [MPa]:", self.le_siz_fbru),
            ("Fastener material:", self.cb_siz_mat), ("Fsu [MPa]:", self.le_siz_fsu),
            ("Shear planes:", self.sp_siz_planes), ("S_xxT [MPa]:", self.le_s["S_xxT"]),
            ("S_xxC [MPa]:", self.le_s["S_xxC"]), ("S_yyT [MPa]:", self.le_s["S_yyT"]),
            ("S_xyS [MPa]:", self.le_s["S_xyS"])], cols=4))
        r2b = W.QHBoxLayout(); r2b.addStretch(1)
        btn_size = W.QPushButton("Predict fasteners needed"); btn_size.setProperty("cls", "primary")
        btn_size.clicked.connect(self._size_rivets); r2b.addWidget(btn_size)
        siz_v.addLayout(r2b)
        self.tbl_pred = W.QTableWidget(0, len(self.PRED_H)); self.tbl_pred.setHorizontalHeaderLabels(self.PRED_H)
        self.tbl_pred.setAlternatingRowColors(True); self.tbl_pred.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.tbl_pred.verticalHeader().setVisible(False); self.tbl_pred.setMinimumHeight(170)
        self._fit_pred = ColumnFitter(self.tbl_pred, (1.4, 2.2, 1.0, 1.1, 0.8, 0.8), min_px=64)
        siz_v.addWidget(self.tbl_pred)
        self.lb_siz = WrapLabel("", hint=False); self.lb_siz.setObjectName("banner")
        siz_v.addWidget(self.lb_siz)
        self._siz_mat_changed()
        v.addWidget(siz_box)

        # ---- 4) loads and factors
        r2 = W.QHBoxLayout()
        self.cb_src = _combo(["Rivets tab load table (%d row(s))" % len(self._tab_loads),
                              "A single typed shear force"],
                             tip="Where the rivet shear resultant P comes from")
        if not self._tab_loads:
            self.cb_src.setCurrentIndex(1)
        self.cb_src.currentIndexChanged.connect(self._src_changed)
        self.le_fx = _le("1000", "Fx [N] on every rivet - only used for the typed-force option")
        self.le_fy = _le("0", "Fy [N] on every rivet - only used for the typed-force option")
        self.le_fos = _le("1.5", "Factor of safety, applied to the resultant")
        self.le_ff = _le("1.15", "Fitting factor, applied to the resultant")
        for lab, w in (("Loads from:", self.cb_src), ("Fx [N]:", self.le_fx), ("Fy [N]:", self.le_fy),
                       ("FOS:", self.le_fos), ("Fitting factor:", self.le_ff)):
            r2.addWidget(W.QLabel(lab)); r2.addWidget(w, 2 if w is self.cb_src else 1)
        r2.addStretch(1)
        v.addLayout(r2)

        # ---- 5) results
        self.tbl_res = W.QTableWidget(0, len(self.RES_H))
        self.tbl_res.setHorizontalHeaderLabels(self.RES_H)
        self.tbl_res.setAlternatingRowColors(True)
        self._fit_res = ColumnFitter(self.tbl_res, (0.7, 0.8, 1.6, 0.6, 1.6, 0.8, 0.9, 0.7, 0.9, 1.0, 0.8, 1.0, 0.8, 1.8, 0.9), min_px=62)
        v.addWidget(_vgroup("Composite bearing margins", [self.tbl_res]), 2)
        self.lb_sum = WrapLabel("", hint=False); self.lb_sum.setObjectName("banner")
        v.addWidget(self.lb_sum)

        # ---- buttons
        r3 = W.QHBoxLayout(); r3.addStretch(1)
        for txt, cb, prop in (("Run bearing check", self.run, "primary"),
                              ("Export CSV...", self.export_csv, ""),
                              ("Close", self.accept, "")):
            b = W.QPushButton(txt); b.clicked.connect(cb)
            if prop: b.setProperty("cls", prop)
            r3.addWidget(b)
        v.addLayout(r3)

        self._src_changed()
        if _SESSION.get("bdf") is not None and getattr(_SESSION["bdf"], "path", ""):
            self.le_bdf.setText(_SESSION["bdf"].path)      # the BDF already imported this session
            self._load()

    # ----------------------------------------------------------------- model
    def _src_changed(self, *_):
        typed = self.cb_src.currentIndex() == 1
        for w in (self.le_fx, self.le_fy):
            w.setEnabled(typed)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open BDF", self._dir, "Nastran BDF (*.bdf *.dat *.nas);;All files (*)")
        if p:
            self.le_bdf.setText(p); self._dir = os.path.dirname(p); self._load()

    def _load(self):
        path = self.le_bdf.text().strip()
        if not path:
            return
        self.tree.clear(); self.tbl_fbru.setRowCount(0)
        self._model, self._lams = None, {}
        try:
            model = pnl.read_model(path)
            lams = pnl.laminates(model)
        except pnl.LaminateError as e:
            self.lb_bdf.setText(str(e)); set_state(self.lb_bdf, "fail"); return
        except Exception as e:
            self.lb_bdf.setText("pyNastran could not read this BDF: %s" % e)
            set_state(self.lb_bdf, "fail"); return
        self._model, self._lams = model, lams
        fast = pnl.fasteners(model)
        att = pnl.rivet_laminates(model, lams, fast) if fast else {}
        on_lam = sum(1 for a in att.values() if a["pids"])
        set_state(self.lb_bdf, "ok" if on_lam else "warn")
        self.lb_bdf.setText("%d laminate card(s), %d rivet element(s) with a diameter, %d of them on a laminate.%s"
                            % (len(lams), len(fast), on_lam,
                               "  No rivet bears on a laminate - check that the rivets are CBAR / CBUSH / CFAST "
                               "elements on a round section." if not on_lam else ""))
        self._fill_tree(lams)
        self._fill_fbru(lams)

    def _fill_tree(self, lams):
        self.cb_siz_lam.blockSignals(True)
        self.cb_siz_lam.clear(); self.cb_siz_lam.addItem("(type t and strengths by hand)", None)
        for pid, lc in sorted(lams.items()):
            top = W.QTreeWidgetItem([lc.describe(), "", "", "%.3f" % lc.t_total, "", "",
                                     ("LAM=%s  " % lc.lam if lc.lam else "") + (lc.layup or "")])
            for p in lc.plies:
                top.addChild(W.QTreeWidgetItem([
                    "ply %d" % p.index, "" if p.mid is None else str(p.mid), p.mat_card,
                    "%.4g" % p.t, "%g" % p.theta, p.sout,
                    "CORE - excluded from the bearing thickness" if p.is_core else ""]))
            self.tree.addTopLevelItem(top); top.setExpanded(len(lc.plies) <= 16)
            self.cb_siz_lam.addItem("PID %d %s%s" % (pid, lc.card, " '%s'" % lc.name if lc.name else ""), pid)
        # columns 0-5 are ResizeToContents and column 6 is Stretch (set once in __init__), so they
        # stay correctly sized as rows are added - no manual resize needed, and none is safe to call
        # on a Stretch column anyway.
        self.cb_siz_lam.blockSignals(False)
        self._calc_strength()
        self._siz_lam_changed()

    def _fill_fbru(self, lams):
        """One row per STRUCTURAL ply material, pre-filled from the shared MID allowables table."""
        used = {}
        for pid, lc in sorted(lams.items()):
            for mid in lc.structural_mids:
                used.setdefault(mid, {"pids": [], "card": ""})
                used[mid]["pids"].append(pid)
                for p in lc.plies:
                    if p.mid == mid and p.mat_card:
                        used[mid]["card"] = p.mat_card
        t = self.tbl_fbru; t.setRowCount(0)
        for mid, info in sorted(used.items()):
            r = t.rowCount(); t.insertRow(r)
            prev = (MID_ALLOWABLES.get(mid) or {}).get("Fbru")
            for c, txt in ((0, str(mid)), (1, info["card"]), (2, ", ".join(str(p) for p in info["pids"])),
                           (3, "" if prev is None else "%g" % prev)):
                it = W.QTableWidgetItem(txt)
                if c != 3:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                t.setItem(r, c, it)
        t.setItemDelegateForColumn(3, NumericDelegatePositive(t))

    def _fbru_entered(self):
        out = {}
        for r in range(self.tbl_fbru.rowCount()):
            mid = _int((self.tbl_fbru.item(r, 0) or W.QTableWidgetItem("")).text())
            txt = (self.tbl_fbru.item(r, 3) or W.QTableWidgetItem("")).text().strip()
            if mid is not None and txt:
                v = _real(txt)
                if v and v > 0:
                    out[mid] = dict(Fbru=v)
        return out

    # ----------------------------------------------------------------- sizing (how many rivets?)
    def _strength_opts(self):
        i = self.cb_dir.currentIndex()
        phi = None if i == 0 else 0.0 if i == 1 else _num(self.le_phi.text())
        return self.cb_crit.currentText(), phi

    def _calc_strength(self, *_):
        """Laminate strength of every PCOMP from its plies -> the strength table and self._strength."""
        self.le_phi.setEnabled(self.cb_dir.currentIndex() == 2)
        crit, phi = self._strength_opts()
        self._strength = {}
        t = self.tbl_str; t.setRowCount(0)
        for pid, lc in sorted(self._lams.items()):
            r = t.rowCount(); t.insertRow(r)
            try:
                ls = lc.strength(crit, phi)
                self._strength[pid] = ls
                vals = ["%.4g" % ls.t, "%.0f" % ls.Ex] + ["%.1f" % ls.S[k] for k in lstr.STRENGTH_KEYS]
                note = ls.direction + (" ; worst angles " + ", ".join("%s %g" % (k[2:], ls.angle[k]) for k in lstr.STRENGTH_KEYS)
                                       if phi is None else "") + ("; %d core ply(s) excluded" % ls.excluded if ls.excluded else "")
            except pnl.LaminateError as e:
                vals, note = ["%.4g" % lc.t_bearing, "-", "-", "-", "-", "-"], str(e).split(": ", 1)[-1]
            row = ["PID %d %s%s" % (pid, lc.card, " '%s'" % lc.name if lc.name else ""), lc.layup] + vals + [note]
            for c, txt in enumerate(row):
                it = W.QTableWidgetItem(txt); it.setToolTip(txt); t.setItem(r, c, it)
        self._siz_lam_changed()

    def _siz_mat_changed(self, *_):
        name = self.cb_siz_mat.currentText()
        if name in RIVET_MATERIALS:
            self.le_siz_fsu.setText("%g" % RIVET_MATERIALS[name]["Fsu"])
        elif name.startswith("(no"):
            self.le_siz_fsu.setText("")
        self.le_siz_fsu.setEnabled(not name.startswith("(no"))

    def _siz_lam_changed(self, *_):
        """A laminate was picked: prefill t, the laminate strengths and an entered Fbru (all stay editable)."""
        pid = self.cb_siz_lam.currentData()
        if pid is None or pid not in self._lams:
            return
        lc = self._lams[pid]
        self.le_siz_t.setText("%.4g" % lc.t_bearing)
        ls = getattr(self, "_strength", {}).get(pid)
        for k in lstr.STRENGTH_KEYS:
            self.le_s[k].setText("%.6g" % ls.S[k] if ls else "")
        mids = self._fbru_entered()
        vals = [mids[m]["Fbru"] for m in lc.structural_mids if m in mids]
        self.le_siz_fbru.setText("%.6g" % min(vals) if vals else "")

    def _size_rivets(self):
        """Predict the fastener count for the typed total load over all laminate modes + fastener shear."""
        S = {k: _num(self.le_s[k].text()) for k in lstr.STRENGTH_KEYS}
        missing = [k for k, v in S.items() if not v or v <= 0]
        fb = _num(self.le_siz_fbru.text())
        if missing:
            self.lb_siz.setText("Laminate strength %s missing - pick a laminate whose ply cards carry strengths, "
                                "or type the values." % ", ".join(missing))
            set_state(self.lb_siz, "fail"); return
        fsu = _num(self.le_siz_fsu.text()) if self.le_siz_fsu.isEnabled() else None
        try:
            pr = lstr.predict_fasteners(
                _num(self.le_siz_p.text()), _num(self.le_siz_d.text()), _num(self.le_siz_t.text()), S,
                fbru=fb if fb > 0 else None, fsu=fsu if fsu and fsu > 0 else None,
                n_planes=self.sp_siz_planes.value(), pitch=_num(self.le_siz_w.text()) or None,
                edge=_num(self.le_siz_e.text()) or None, fos=_num(self.le_fos.text(), 1.5),
                ff=_num(self.le_ff.text(), 1.15), ms_min=MS_MIN)
        except lstr.StrengthError as e:
            self.lb_siz.setText(str(e)); set_state(self.lb_siz, "fail"); return
        self._prediction = pr
        t = self.tbl_pred; t.setRowCount(0)
        for md in pr.modes:
            r = t.rowCount(); t.insertRow(r)
            row = [md.mode, md.formula, "-" if md.allowable is None else "%.1f MPa" % md.allowable,
                   "%.1f N" % md.capacity, str(md.n_needed),
                   "-" if md.ms is None or math.isinf(md.ms) else "%.3f" % md.ms]
            gov = md.mode == pr.governing and pr.n > 0
            for c, txt in enumerate(row):
                it = W.QTableWidgetItem(txt + ("  <- governs" if gov and c == 4 else ""))
                if gov:
                    f = it.font(); f.setBold(True); it.setFont(f)
                t.setItem(r, c, it)
        if pr.n == 0:
            self.lb_siz.setText("Total load is negligible - no fastener count follows from it."); set_state(self.lb_siz, "warn"); return
        self.lb_siz.setText(
            "%d fastener(s) needed - governed by %s. D %.3g mm, t %.3g mm, pitch %.3g mm, edge %.3g mm: %.1f N per "
            "fastener (factored, even split); one row needs about %.0f mm of joint width.\nBearing allowable: %s.%s"
            % (pr.n, pr.governing, pr.dia, pr.t, pr.pitch, pr.edge, pr.p_per_fastener, pr.row_width, pr.fbru_source,
               "".join("\nNote: " + n for n in pr.notes)))
        set_state(self.lb_siz, "warn" if pr.notes or "ESTIMATED" in pr.fbru_source else "ok")

    # ----------------------------------------------------------------- run
    def run(self):
        if self._model is None:
            self._load()
        if self._model is None:
            return W.QMessageBox.warning(self, "Composite bearing", "Load a BDF with a PCOMP / PCOMPG card first.")
        if self.cb_src.currentIndex() == 0 and self._tab_loads:
            loads = self._tab_loads
        else:
            fx, fy = _num(self.le_fx.text()), _num(self.le_fy.text())
            fast = pnl.fasteners(self._model)
            loads = [(eid, "typed", fx, fy) for eid in fast]
            if not loads:
                return W.QMessageBox.warning(self, "Composite bearing",
                                             "No rivet element with a diameter was found in this BDF.")
        mids = self._fbru_entered()
        # keep what was typed here in the table the rest of the tool shares
        for mid, d in mids.items():
            MID_ALLOWABLES.setdefault(mid, {}).update(Fbru=d["Fbru"], source=MID_ALLOWABLES.get(mid, {}).get("source", "laminate bearing dialog"))
        try:
            res, lams, warn = pnl.analyse(self._model, loads, mid_allowables=mids,
                                          fos=_num(self.le_fos.text(), 1.5),
                                          fitting_factor=_num(self.le_ff.text(), 1.15),
                                          estimate_fbru=self.ck_est.isChecked(),
                                          criterion=self.cb_crit.currentText())
        except pnl.LaminateError as e:
            return W.QMessageBox.warning(self, "Composite bearing", str(e))
        self._results, self._warns, self._lams = res, warn, lams      # lams go into the CSV export
        self._show()

    def _show(self):
        rows = pnl.report_rows(self._results)
        t = self.tbl_res; t.setRowCount(0)
        fail = skipped = 0
        for r, (row, res) in enumerate(zip(rows, self._results)):
            t.insertRow(r)
            for c, txt in enumerate(row):
                it = W.QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                t.setItem(r, c, it)
            state = {"FAIL": "fail", "PASS": "ok", "SKIPPED": "warn", "NO LOAD": "warn"}[res.status]
            for c in range(t.columnCount()):
                it = t.item(r, c)
                if it is not None:
                    it.setBackground(QtGui.QColor(_PAL["%s_bg" % state] if state in ("ok", "warn", "fail") else _PAL["card"]))
                    it.setForeground(QtGui.QColor(_PAL["%s_text" % state] if state in ("ok", "warn", "fail") else _PAL["text"]))
            if res.note:
                for c in range(t.columnCount()):
                    if t.item(r, c) is not None:
                        t.item(r, c).setToolTip(res.note)
            fail += res.status == "FAIL"
            skipped += res.status == "SKIPPED"
        g = pnl.worst(self._results)
        parts = ["%d row(s)" % len(self._results)]
        if g is not None:
            parts.append("governing: rivet %s on %s, MS = %.3f (%s)" % (g.rivet, g.laminate, g.ms, g.status))
        if fail:
            parts.append("%d FAIL" % fail)
        if skipped:
            parts.append("%d skipped for want of an Fbru" % skipped)
        est = sum(1 for r in self._results if r.fbru_source.startswith("ESTIMATED"))
        if est:
            parts.append("%d row(s) use the CLT S_xxC estimate as Fbru" % est)
        self.lb_sum.setText(".  ".join(parts) + ("\n" + "\n".join("- " + w for w in self._warns) if self._warns else ""))
        set_state(self.lb_sum, "fail" if fail else "warn" if (skipped or self._warns) else "ok")

    def export_csv(self):
        if not self._results:
            return W.QMessageBox.information(self, "Composite bearing", "Run the check first.")
        p, _ = QFileDialog.getSaveFileName(self, "Export composite bearing margins",
                                           os.path.join(self._dir, "composite_bearing.csv"), "CSV (*.csv)")
        if not p:
            return
        try:
            pnl.write_csv(p, self._results, self._lams, self._warns)
        except OSError as e:
            return W.QMessageBox.warning(self, "Composite bearing", str(e))
        self.lb_sum.setText("Written to %s" % p); set_state(self.lb_sum, "ok")


def _id_set(text):
    """'1, 5-9, 12 THRU 14' -> {1, 5, 6, 7, 8, 9, 12, 13, 14}; blank -> None (= no filter)."""
    t = re.sub(r"\s*(?:-|THRU|thru|Thru)\s*", "-", (text or "").strip())
    out = set()
    for tok in re.split(r"[,\s;]+", t):
        if not tok: continue
        a, _, b = tok.partition("-")
        if a.isdigit() and b.isdigit(): out.update(range(int(a), int(b) + 1))
        elif a.isdigit() and not b: out.add(int(a))
        else: raise ValueError("'%s' is not an ID or an ID range" % tok)
    return out or None


class BoltStackDialog(W.QDialog):
    """Find the METAL plates each bolt clamps in a BDF and put one stack into the Clamped Parts table.

    PSHELL thickness comes from the card, PSOLID thickness is measured along the bolt axis; the BDF
    material is matched to materials.mat by NAME only, and anything unmatched is left for the user to
    pick.  Composite layers are reported but a stack holding one cannot be applied (metal only)."""
    S_H = ["Bolts", "Example element IDs", "D [mm]", "Layers along the bolt", "Total t [mm]", "Match", "Status"]
    L_H = ["Layer", "PID", "Pset name", "Card", "t [mm]", "BDF material", "E [MPa]", "BAT material", "Match", "Note"]

    def __init__(self, parent, db_names, start_dir="", apply_cb=None):
        super().__init__(parent)
        self.setWindowTitle("Clamped parts from BDF - metal plates")
        self.db_names, self._dir, self.apply_cb = list(db_names), start_dir, apply_cb
        self.model, self.stacks = None, []
        fit_to_screen(self, 1150, 760, min_w=760, min_h=520)
        v = W.QVBoxLayout(self)
        intro = WrapLabel(
            "Reads the fastener elements (CBAR / CBEAM / CBUSH / CFAST) and the plates attached to them, directly or "
            "through RBE2 / RBE3 spiders. PSHELL thickness is read from the card; PSOLID thickness is measured along the "
            "bolt axis. Bolts that clamp the same plates are grouped. Metal plates (MAT1) only: a stack with a composite "
            "layer is listed but cannot be applied. Elements lying in the plate plane (beams, stiffeners) are ignored.")
        v.addWidget(intro)
        row = W.QHBoxLayout()
        self.ed_path = W.QLineEdit(); self.ed_path.setPlaceholderText("model.bdf")
        b_browse = W.QPushButton("Browse..."); b_browse.clicked.connect(self._browse)
        self.b_find = W.QPushButton("Find bolts"); self.b_find.setProperty("role", "primary"); self.b_find.clicked.connect(self._find)
        row.addWidget(self.ed_path, 1); row.addWidget(b_browse); row.addWidget(self.b_find); v.addLayout(row)
        self.cb_group = W.QComboBox(); self.cb_group.addItem("All regions")
        self.ed_pids = W.QLineEdit(); self.ed_pids.setPlaceholderText("all  (e.g. 10, 12-15)")
        self.ed_eids = W.QLineEdit(); self.ed_eids.setPlaceholderText("all  (e.g. 9001-9010)")
        for w in (self.ed_pids, self.ed_eids): w.returnPressed.connect(self._find)
        v.addWidget(_grid_group("Search only in", [("Patran region:", self.cb_group), ("Fastener PIDs:", self.ed_pids),
                                                   ("Fastener element IDs:", self.ed_eids)], cols=3))
        self.lb_sum = WrapLabel("Choose a BDF and press Find bolts.", hint=False); self.lb_sum.setObjectName("banner")
        v.addWidget(self.lb_sum)
        split = W.QSplitter(Qt.Vertical)
        self.tbl_s = W.QTableWidget(0, len(self.S_H)); self.tbl_s.setHorizontalHeaderLabels(self.S_H)
        self.tbl_l = W.QTableWidget(0, len(self.L_H)); self.tbl_l.setHorizontalHeaderLabels(self.L_H)
        for t in (self.tbl_s, self.tbl_l):
            t.setAlternatingRowColors(True); t.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
            t.setSelectionBehavior(W.QAbstractItemView.SelectRows); t.verticalHeader().setVisible(False)
        self.tbl_s.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self._fit_s = ColumnFitter(self.tbl_s, (0.6, 1.4, 0.7, 3.2, 0.9, 0.9, 1.6), min_px=60)
        self._fit_l = ColumnFitter(self.tbl_l, (0.6, 0.6, 1.2, 0.8, 0.7, 1.4, 0.9, 1.4, 0.8, 2.4), min_px=50)
        self.tbl_s.itemSelectionChanged.connect(self._show_layers)
        split.addWidget(_vgroup("Bolt stacks found", [self.tbl_s]))
        split.addWidget(_vgroup("Layers of the selected stack (top to bottom along the bolt)", [self.tbl_l]))
        v.addWidget(split, 1)
        self.lb_note = WrapLabel("", hint=False); self.lb_note.setObjectName("banner"); self.lb_note.hide(); v.addWidget(self.lb_note)
        btns = W.QHBoxLayout(); btns.addStretch(1)
        self.b_apply = W.QPushButton("Fill Clamped Parts"); self.b_apply.setProperty("role", "primary"); self.b_apply.setEnabled(False)
        self.b_apply.setToolTip("Replace CP(1)... in the Clamped Parts table with these layers (the shim row CP(0) is kept)")
        self.b_apply.clicked.connect(self._apply)
        b_close = W.QPushButton("Close"); b_close.clicked.connect(self.close)
        btns.addWidget(self.b_apply); btns.addWidget(b_close); v.addLayout(btns)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open BDF", self.ed_path.text() or self._dir,
                                           "Nastran bulk data (*.bdf *.dat *.nas *.blk);;All files (*)")
        if p:
            self.ed_path.setText(p); self.model = None; self._find()

    def _find(self):
        p = self.ed_path.text().strip()
        if not p: return self._browse()
        try:
            pids, eids = _id_set(self.ed_pids.text()), _id_set(self.ed_eids.text())
        except ValueError as e:
            return W.QMessageBox.warning(self, "Clamped parts from BDF", str(e))
        from src import BoltStack as bstack
        W.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if self.model is None or self.model.path != p:
                self.lb_sum.setText("Reading %s ..." % os.path.basename(p)); W.QApplication.processEvents()
                self.model = parse_bdf(p)
                keep = self.cb_group.currentText(); self.cb_group.blockSignals(True); self.cb_group.clear()
                self.cb_group.addItems(["All regions"] + list(self.model.groups)); self._sel_text(self.cb_group, keep)
                self.cb_group.blockSignals(False)
            grp = self.cb_group.currentText() if self.cb_group.currentIndex() > 0 else None
            self.stacks, summary = bstack.find_stacks(self.model, eids=eids, pids=pids, group=grp, db_names=self.db_names)
        except Exception as e:
            self.model = None
            return W.QMessageBox.warning(self, "Clamped parts from BDF", "Could not read the BDF:\n%s" % e)
        finally:
            W.QApplication.restoreOverrideCursor()
        self.lb_sum.setText(summary + ("" if self.stacks else "\nNo bolts with plates attached were found."))
        set_state(self.lb_sum, "ok" if any(s.usable for s in self.stacks) else "warn")
        t = self.tbl_s; t.setRowCount(0)
        for s in self.stacks:
            r = t.rowCount(); t.insertRow(r)
            vals = [s.n_bolts, ", ".join(map(str, s.eids[:6])) + (" ..." if s.n_bolts > 6 else ""),
                    "%.3g" % s.dia_mm if s.dia_mm else "-", s.describe() or "-",
                    "%.4g" % s.total_t if s.total_t else "-", ", ".join(s.methods) or "-", s.status]
            for c, val in enumerate(vals):
                it = W.QTableWidgetItem(str(val)); t.setItem(r, c, it)
                if c == len(vals) - 1:
                    it.setForeground(QtGui.QColor("#2e7d32" if s.usable and "distance" not in s.methods else
                                                  "#b26a00" if s.usable else "#c62828"))
        self.tbl_l.setRowCount(0); self.b_apply.setEnabled(False); self.lb_note.hide()
        if self.stacks: t.selectRow(0)

    @staticmethod
    def _sel_text(combo, text):
        i = combo.findText(text); combo.setCurrentIndex(i if i >= 0 else 0)

    def _current(self):
        rows = self.tbl_s.selectionModel().selectedRows() if self.tbl_s.selectionModel() else []
        return self.stacks[rows[0].row()] if rows and rows[0].row() < len(self.stacks) else None

    def _show_layers(self):
        s = self._current(); t = self.tbl_l; t.setRowCount(0)
        if s is None: self.b_apply.setEnabled(False); return
        for i, L in enumerate(s.layers):
            t.insertRow(i)
            vals = ["CP(%d)" % (i + 1), L.pid, L.pset or "-", L.card, "%.4g" % L.t_mm if L.t_mm else "?",
                    L.mat_name, "%.6g" % L.E_MPa if L.E_MPa else "-", None, L.method, L.note or ""]
            for c, val in enumerate(vals):
                if val is None: continue
                t.setItem(i, c, W.QTableWidgetItem(str(val)))
            if L.metal:
                cb = W.QComboBox(); cb.addItems(["(pick)"] + self.db_names)
                self._sel_text(cb, L.bat_material or "(pick)")
                cb.setToolTip("materials.mat entry used for this clamped part. Pre-selected only when the BDF material "
                              "NAME matches one; E and the strengths are never guessed from the MAT1 values.")
                cb.currentTextChanged.connect(lambda txt, L=L: setattr(L, "bat_material", "" if txt == "(pick)" else txt))
                t.setCellWidget(i, 7, cb)
            else:
                t.setItem(i, 7, W.QTableWidgetItem("- (not metal)"))
        notes = list(s.warnings)
        if "distance" in s.methods:
            notes.append("At least one plate was matched by DISTANCE (the bolt end touches no element): this is a guess "
                         "about which plate the bolt passes through - check it in the model.")
        if s.layers and not all(L.metal for L in s.layers):
            notes.append("This stack has a non-metal layer (composite or orthotropic material). Only metal clamped parts "
                         "are supported here for now.")
        self.lb_note.setText("\n".join("- " + n for n in notes)); self.lb_note.setVisible(bool(notes))
        set_state(self.lb_note, "warn")
        self.b_apply.setEnabled(s.usable and self.apply_cb is not None)

    def _apply(self):
        s = self._current()
        if s is None or not s.usable: return
        missing = ["CP(%d) PID %d '%s'" % (i + 1, L.pid, L.mat_name) for i, L in enumerate(s.layers) if not L.bat_material]
        if missing:
            return W.QMessageBox.warning(
                self, "Clamped parts from BDF",
                "Pick a BAT material for:\n  " + "\n  ".join(missing) +
                "\n\nThe BDF material name did not match an entry in materials.mat, and its stiffness and "
                "strengths are not guessed from the MAT1 card. Add the material to db/materials.mat if it is missing.")
        self.apply_cb(s)
        self.close()


class RivetTab(W.QWidget):
    ROW_H, MAX_ROWS = 30, 6

    def __init__(self):
        super().__init__(); self._results, self._warns = [], []
        self._build(); self._mat_changed()

    def _build(self):
        outer = W.QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0); sc = W.QScrollArea(); sc.setWidgetResizable(True); outer.addWidget(sc)
        content = W.QWidget(); sc.setWidget(content); root = W.QVBoxLayout(content)
        # Everything else this tab used to ask for comes from the model: the rivet diameter from each
        # element's BDF property card, and the forces and moments from the F06 / OP2.  Only what a
        # model cannot carry is still entered.
        self.cb_mat = _combo(list(RIVET_MATERIALS)); self.cb_mat.currentIndexChanged.connect(self._mat_changed)
        self.cb_mat.setToolTip("Rivet material. It supplies Ftu (axial + bending) and Fsu (shear); no Nastran card carries "
                               "driven-rivet allowables, so they come from this library.\nThe rivet diameter is NOT entered "
                               "here - each rivet uses the D on its own BDF property card, shown in table 2.")
        self.lb_mat = W.QLabel(""); self.lb_mat.setProperty("hint", True)
        self.le_fos = _le("1.5", "Factor of safety on the limit loads: f = FOS x fitting factor")
        self.le_ff = _le("1.15", "Fitting factor: f = FOS x fitting factor")
        self.sp_planes = W.QSpinBox(); self.sp_planes.setRange(1, 10); self.sp_planes.setValue(1)
        self.sp_planes.setToolTip("Shear planes sharing the resultant shear load: 1 for a single-shear (lap) joint, "
                                  "2 for a double-shear joint, and so on.")
        top = W.QHBoxLayout(); root.addLayout(top)
        top.addWidget(_group("1  Rivet", [("Material", self.cb_mat), ("", self.lb_mat)]), 1, Qt.AlignTop)
        top.addWidget(_group("Factors", [("Factor of safety", self.le_fos), ("Fitting factor", self.le_ff),
                                         ("Shear planes", self.sp_planes)]), 1, Qt.AlignTop)
        top.addStretch(2)
        gload = W.QGroupBox("2  Rivet loads (limit loads; enter manually or import)"); vg = W.QVBoxLayout(gload); bl = W.QHBoxLayout()
        self.chk_over = W.QCheckBox("overwrite"); self.chk_over.setChecked(True)
        for txt, cb, role in (("Import Nastran (BDF + F06)", self._import_nastran, "primary"), ("Paste from Excel", self._paste, ""),
                              ("Import CSV / XLSX", self._import_file, ""), ("Import BDF grip + diameters...", self._import_bdf_materials, ""),
                              ("Add row", lambda: self._add_load_row(), ""),
                              ("Clear", lambda: self.tbl_loads.setRowCount(0), "danger")):
            b = W.QPushButton(txt); b.clicked.connect(cb)
            if role: b.setProperty("role", role)
            bl.addWidget(b)
        bl.addWidget(self.chk_over); bl.addStretch(); vg.addLayout(bl)
        self.lb_import = WrapLabel("", hint=False); self.lb_import.setObjectName("banner"); self.lb_import.hide()
        vg.addWidget(self.lb_import)
        tl = self.tbl_loads = PasteTable(0, len(LOAD_H)); tl.setHorizontalHeaderLabels(LOAD_H); tl.setMinimumHeight(160); tl.setAlternatingRowColors(True)
        tl.horizontalHeader().setMinimumHeight(46); self._fit_loads = ColumnFitter(tl, (1.5, 1.6, 1, 1, 1, 1, 1, 1, 1), min_px=80)
        self._center_loads = CenterDelegate(tl)
        for c in range(2, len(LOAD_H)): tl.setItemDelegateForColumn(c, self._center_loads)
        tl.setToolTip("Enter one rivet and load case per row. Forces are in N; moments are in N·mm. Use 0 for components that are not applied.")
        for c, text in enumerate(("Unique fastener / CBAR element ID", "Load case / condition", "X shear force [N]", "Y shear force [N]", "X bending moment [N·mm]", "Y bending moment [N·mm]", "Axial force [N]", "Total CBAR/CBEAM endpoint spacing from BDF, converted to mm; not an individual ply thickness", "Rivet diameter read from this element's BDF property card (PBARL ROD, PFAST, or the equivalent round section of a PBAR/PBEAM/PROD area). Read-only - it is the D used for the shear area and bending.")):
            tl.horizontalHeaderItem(c).setToolTip(text)
        tl.pasteRequested.connect(self._paste)
        tl.itemChanged.connect(self._validate_load); vg.addWidget(tl); root.addWidget(gload)
        br = W.QHBoxLayout()
        for txt, cb, role in (("Run rivet analysis", self.run_analysis, "primary"), ("Export results (CSV)", self._export, ""),
                              ("Save rivet setup...", self._save_setup_dialog, ""), ("Load rivet setup...", self._load_setup_dialog, "")):
            b = W.QPushButton(txt); b.clicked.connect(cb); b.setMinimumHeight(36)
            if role: b.setProperty("role", role)
            br.addWidget(b)
        br.addStretch(); root.addLayout(br)
        self.lb_summary = W.QLabel(""); self.lb_summary.setObjectName("banner"); self.lb_summary.setWordWrap(True); self.lb_summary.hide(); root.addWidget(self.lb_summary)
        r = self.tbl_res = W.QTableWidget(0, len(RES_H)); r.setHorizontalHeaderLabels(RES_HD); r.setAlternatingRowColors(True); r.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        r.horizontalHeader().setMinimumHeight(46)
        self._fit_res = ColumnFitter(r, (1.2, 1.6, 1, 1, 1, 1, 1, 1, 1, 1, 1.8, 0.9), min_px=64)
        r.setMinimumHeight(240); r.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        root.addWidget(r); root.addStretch()

    # ---- handlers
    def _validate_load(self, it):
        if it.column() < 2: return
        bad = it.text().strip() != "" and not _is_num(it.text()); self.tbl_loads.blockSignals(True)
        it.setBackground(QtGui.QColor(current_palette()["warn_bg"]) if bad else QtGui.QBrush()); it.setToolTip("Not a number" if bad else "")
        self.tbl_loads.blockSignals(False)

    def refresh_theme(self):
        if self._results: self._show(self._warns)

    def reset(self):
        # the Minimum MS is a standing project setting, not a geometry input: a reset / New project
        # must NOT silently drop it back to 0, or every negative margin starts reading as a failure
        for w, v in ((self.le_fos, "1.5"), (self.le_ff, "1.15")): w.setText(v)
        self.sp_planes.setValue(1)
        self.cb_mat.setCurrentIndex(0)
        self._mat_changed()
        self.tbl_loads.setRowCount(0); self.tbl_res.setRowCount(0); self.lb_summary.hide(); self._results, self._warns = [], []
        self.lb_import.hide()

    def _rivet_mat(self):
        """Ftu / Fsu [MPa] of the selected rivet material."""
        return dict(RIVET_MATERIALS.get(self.cb_mat.currentText()) or {})

    def _mat_changed(self):
        p = self._rivet_mat()
        self.lb_mat.setText(("Ftu %g MPa (axial + bending)    Fsu %g MPa (shear)" % (p["Ftu"], p["Fsu"])) if p else
                            "No allowables for this material - the rivet checks will be skipped.")

    def _register_bdf_model(self, model, path, len_mm=None):
        """Keep the per-element grip length and section diameter the BDF carries.  `len_mm` overrides
        the model's own unit guess, because the import dialog lets the user pick the units."""
        self._bdf_grip_by_eid = dict(model.fastener_grip_mm)
        if len_mm: self._bdf_len_mm = len_mm
        lm = len_mm or getattr(self, "_bdf_len_mm", None) or (model.len_mm or 1.0)
        # Rivet diameter per element: no joint-level D is entered any more, so this IS the analysis diameter.
        self._bdf_dia_by_eid = {eid: e["dia"] * lm for eid, e in model.elems.items() if e.get("dia")}
        self._bdf_model = model

    def _import_bdf_materials(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import BDF grip lengths and diameters", "", "Nastran bulk data (*.bdf *.dat *.nas *.blk);;All files (*)")
        if not path: return
        try: model = parse_bdf(path)
        except Exception as exc: return QMessageBox.warning(self, "BDF grip + diameters", "Could not read BDF: %s" % exc)
        self._bdf_len_mm = None                 # this BDF brings its own units; drop any import-dialog override
        self._register_bdf_model(model, path)
        for r in range(self.tbl_loads.rowCount()): self._apply_grip_to_load_row(r)
        lengths = list(model.fastener_grip_mm.values())
        grip_text = ("%d CBAR/CBEAM grip length(s): %.3f to %.3f mm (median %.3f mm)" % (
            len(lengths), min(lengths), max(lengths), sorted(lengths)[len(lengths) // 2])) if lengths else \
            "No CBAR/CBEAM endpoint lengths could be derived (check GRID coordinates)."
        dias = list(self._bdf_dia_by_eid.values())
        dia_text = ("%d element(s) with a round section: D = %.3f to %.3f mm" % (len(dias), min(dias), max(dias))) \
            if dias else "No round-section diameters found."
        QMessageBox.information(self, "BDF grip lengths and diameters",
                                "%s\n%s\n\nApplied to the matching rows already in table 2 (by element ID)." % (grip_text, dia_text))

    def _apply_grip_to_load_row(self, row):
        """Write the two read-only BDF cells of a load row: the total grip and the rivet diameter D."""
        t = self.tbl_loads
        item = t.item(row, 0)
        if not item: return
        mm = re.search(r"(\d+)\s*$", item.text().strip()); eid = int(mm.group(1)) if mm else None   # 'R1001' (import prefix) or '1001'
        cells = ((LD_GRIP, getattr(self, "_bdf_grip_by_eid", {}).get(eid), "%.4f",
                "Derived from distance between CBAR/CBEAM end GRID points in the BDF; converted to mm. Total grip, not individual layer thickness."),
               (LD_DIA, getattr(self, "_bdf_dia_by_eid", {}).get(eid), "%.4g",
                "Rivet diameter D of this element, read from its BDF property card and converted to mm. It is the D used for the "
                "shear area and the bending section modulus. Not editable: change the property card, not this cell."))
        t.blockSignals(True)
        for c, v, fmt, tip in cells:
            if v is None: continue
            if t.item(row, c) is None: t.setItem(row, c, W.QTableWidgetItem(""))
            t.item(row, c).setText(fmt % v)
            t.item(row, c).setFlags(t.item(row, c).flags() & ~Qt.ItemIsEditable)
            t.item(row, c).setToolTip(tip)
        t.blockSignals(False)

    def _add_load_row(self, vals=None):
        t = self.tbl_loads; r = t.rowCount(); t.insertRow(r)
        for c, v in enumerate((list(vals or []) + [""] * len(LOAD_H))[:len(LOAD_H)]): t.setItem(r, c, W.QTableWidgetItem(str(v)))
        self._apply_grip_to_load_row(r)

    def _fill_loads(self, rows):
        t = self.tbl_loads
        if rows and len(rows[0]) >= 4 and not _is_num(rows[0][2]): rows = rows[1:]
        if self.chk_over.isChecked(): t.setRowCount(0)
        seen = {(t.item(r, 0).text(), t.item(r, 1).text()) for r in range(t.rowCount()) if t.item(r, 0) and t.item(r, 1)}
        skipped = 0; t.setUpdatesEnabled(False); t.blockSignals(True)
        for row in rows:
            if len(row) < 4 or not _is_num(row[2]) or not _is_num(row[3]) or (row[0], row[1]) in seen: skipped += 1; continue
            seen.add((row[0], row[1])); row = (list(row) + [""] * len(LOAD_H))[:len(LOAD_H)]
            cleaned = [("0" if str(v).strip() == "" and 4 <= c <= 6 else str(v).strip()) for c, v in enumerate(row)]
            self._add_load_row(cleaned)
        t.blockSignals(False); t.setUpdatesEnabled(True)
        if skipped: W.QMessageBox.information(self, "Rivet loads", "%d row(s) skipped (bad numbers, header or duplicate ID + case)." % skipped)

    def _paste(self):
        self._fill_loads([l.split("\t") if "\t" in l else l.replace(";", ",").split(",")
                          for l in QApplication.clipboard().text().splitlines() if l.strip()])

    def _import_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import rivet loads", "", "Tables (*.csv *.txt *.xlsx)")
        if not p: return
        try:
            if p.lower().endswith(".xlsx"):
                import openpyxl
                rows = [["" if v is None else str(v) for v in r] for r in openpyxl.load_workbook(p, data_only=True).active.iter_rows(values_only=True)]
            else:
                with open(p, newline="") as fh:
                    s = fh.read(2048); fh.seek(0)
                    try: d = csv.Sniffer().sniff(s, ",;\t")
                    except csv.Error: d = csv.excel
                    rows = [r for r in csv.reader(fh, d) if r]
        except ImportError: return W.QMessageBox.warning(self, "Import", "Reading .xlsx needs openpyxl (pip install openpyxl).")
        except OSError as e: return W.QMessageBox.warning(self, "Import", str(e))
        self._fill_loads(rows)

    def _import_nastran(self):
        d = NastranImportDialog("rivet", self)
        if d.exec_() != W.QDialog.Accepted: return
        if d.model is not None:                           # diameters and grips arrive with the model, before the rows
            self._register_bdf_model(d.model, d.model.path, d._len_mm())
        self._fill_loads(d.result_rows)
        if d.summary: self.lb_import.setText(d.summary); self.lb_import.show()
        else: self.lb_import.hide()
        if d.run_after: self.run_analysis()

    def _txt(self, t, r, c):
        i = t.item(r, c); return i.text() if i else ""

    # ---- minimum acceptable MS (project reference)
    # It is a session-wide setting, entered on the Bolts tab and in the Nastran import dialog.  This
    # tab only follows it: the rule in force is restated in the summary under the results table.
    def _ms_min_changed(self):
        """Re-flag the margins already on screen; the analysis itself does not have to be re-run."""
        if self._results: self._show(self._warns)

    def run_analysis(self):
        tl = self.tbl_loads
        loads = [RivetLoad(self._txt(tl, r, 0) or "R%d" % (r + 1), self._txt(tl, r, 1) or "LC1",
                           *(_num(self._txt(tl, r, c)) for c in range(2, 7)), dia=_num(self._txt(tl, r, LD_DIA)))
                 for r in range(tl.rowCount()) if self._txt(tl, r, 0) or self._txt(tl, r, 2)]
        if not loads: return W.QMessageBox.warning(self, "Rivets", "No rivet loads entered.")
        warns = []
        no_dia = sorted({l.rivet_id for l in loads if l.dia <= 0})
        if no_dia:
            warns.append("%d rivet(s) carry no diameter from the BDF, so their shear, axial and bending checks were "
                         "SKIPPED: %s%s. A diameter is read from PBARL ROD, PFAST, or the equivalent round section of a "
                         "PBAR / PBEAM / PROD area - rows typed in by hand, or elements whose property card has none, have no D. "
                         "Re-import with the BDF read in step 1, or give those elements a property card with a section."
                         % (len(no_dia), ", ".join(no_dia[:8]), " ..." if len(no_dia) > 8 else ""))
        # ... and say WHICH of those were refused because the section is not a round bar, so a spar
        # or box section is never silently turned into a rivet of equivalent area.
        bdf_model = getattr(self, "_bdf_model", None)
        if bdf_model is not None and getattr(bdf_model, "non_round", None):
            note = bdf_model.non_round_note()
            if note: warns.append(note)
        cfg = JointConfig(self.sp_planes.value(), self._rivet_mat(), _num(self.le_fos.text(), 1.5), _num(self.le_ff.text(), 1.15))
        res, w = analyze(cfg, loads)
        self._results = res; warns += w
        self._show(warns)

    def _show(self, warns):
        self._warns = warns; fmt = ms_text; t = self.tbl_res
        for x in self._results:                   # re-rank: the governing check depends on the Minimum MS in force
            x["governing"], x["ms_min"] = worst_mode(x["modes"])
            if math.isinf(x["ms_min"]): x["governing"] = "-"
        self._results.sort(key=lambda x: ms_rank(x["ms_min"]))
        t.setRowCount(len(self._results))
        for r, x in enumerate(self._results):
            vals = [x["rivet"], x["case"], "%.1f" % x["Ps"], "%.1f" % x["axial"], "%.1f" % x["P_ult"], "%.1f" % x["tau"], "%.1f" % x["M_ult"],
                    *(fmt(x[MS_COLS[c]]) for c in sorted(MS_COLS)), x["governing"], ms_verdict(x["ms_min"])]
            for c, v in enumerate(vals):
                it = W.QTableWidgetItem(v)
                if 2 <= c <= RES_MSMIN or c == RES_VERDICT: it.setTextAlignment(Qt.AlignCenter)
                if c in MS_COLS or c == RES_VERDICT:
                    v = x["ms_min" if c == RES_VERDICT else MS_COLS[c]]
                    bg, fg, _ = status_colors(status_for_ms(v))
                    it.setBackground(QtGui.QColor(bg)); it.setForeground(QtGui.QColor(fg))
                    if c in (RES_MSMIN, RES_VERDICT): f = it.font(); f.setBold(True); it.setFont(f)
                    it.setToolTip(ms_tip(v))
                t.setItem(r, c, it)
        lines, worst = [], []
        if self._results:
            crit = self._results[0]; n = len(self._results); ok = sum(ms_passes(x["ms_min"]) for x in self._results)
            worst.append(crit["ms_min"])
            lines.append("Critical rivet: %s | case %s | MS = %s | governing: %s\n%d of %d rivet/case results PASS, %d FAIL." % (
                crit["rivet"], crit["case"], fmt(crit["ms_min"]), crit["governing"], ok, n, n - ok))
        msg = "\n".join(lines) or "No results."
        if self._results: msg += "\n" + ms_min_note()
        if warns: msg += "\nWarnings:\n- " + "\n- ".join(warns)
        st = status_for_ms(min(worst, default=INF)); st = "warn" if st == "ok" and warns else "ok" if st == "na" else st
        self.lb_summary.setText(msg); self.lb_summary.show(); set_state(self.lb_summary, st)

    def _export(self):
        if not self._results: return W.QMessageBox.information(self, "Export", "Run the analysis first.")
        p, _ = QFileDialog.getSaveFileName(self, "Export results", "rivet_results.csv", "CSV (*.csv)")
        if p:
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                if self._results:
                    w.writerow(RES_H)
                    for r in range(self.tbl_res.rowCount()): w.writerow([self.tbl_res.item(r, c).text() for c in range(len(RES_H))])

    # ---- save / load the rivet setup (JSON; written next to the .inp on File > Save)
    def to_dict(self):
        tl = self.tbl_loads
        return dict(version=4, material=self.cb_mat.currentText(), fos=self.le_fos.text(), ff=self.le_ff.text(),
                    planes=self.sp_planes.value(), ms_min="%g" % MS_MIN,
                    loads=[[self._txt(tl, r, c) for c in range(len(LOAD_H))] for r in range(tl.rowCount())])

    def from_dict(self, d):
        self.reset()
        self.cb_mat.setCurrentText(d.get("material", self.cb_mat.currentText())); self._mat_changed()
        for w, k in ((self.le_fos, "fos"), (self.le_ff, "ff")):
            if k in d: w.setText(str(d[k]))
        if "planes" in d:
            try: self.sp_planes.setValue(int(d["planes"]))
            except (TypeError, ValueError): pass
        # Older setups also carried D, hole D, Ftu, Fsu, joint type, bending mode, knockdown, edge distance,
        # pitch and the whole composite-laminate / joint-layers-and-bearing section.  Those inputs are
        # gone, so their keys are ignored on purpose: the file still loads, it just brings nothing that
        # no longer exists.
        if str(d.get("ms_min", "")).strip(): set_ms_min(d["ms_min"])   # a setup carries its project's MS reference
        self.tbl_loads.setRowCount(0); self.tbl_loads.blockSignals(True)
        for row in d.get("loads", []): self._add_load_row(row)
        self.tbl_loads.blockSignals(False)

    def save_setup(self, path):
        import json
        with open(path, "w", encoding="utf-8") as fh: json.dump(self.to_dict(), fh, indent=1)

    def load_setup(self, path):
        import json
        with open(path, encoding="utf-8") as fh: self.from_dict(json.load(fh))

    def _save_setup_dialog(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save rivet setup", "rivet_setup" + RIVET_SETUP_SUFFIX, "Rivet setup (*.json)")
        if p: self.save_setup(p)

    def _load_setup_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load rivet setup", "", "Rivet setup (*.json)")
        if not p: return
        try: self.load_setup(p)
        except (OSError, ValueError, KeyError, TypeError) as e: W.QMessageBox.warning(self, "Rivet setup", "Could not read %s:\n%s" % (p, e))


# ============================ MAIN WINDOW ============================
_WIDGETS = [
    (W.QStatusBar, "statusbar"), (W.QTabWidget, "tabWidget"), (W.QTextEdit, "textEditOutput"), (W.QSpinBox, "numberOfShearPlanes"),
    (W.QRadioButton, "radioEsaPss radioEcss radioVdi radioTBJ radioTTJ radioLockYes radioLockNo radioJointMin radioJointMean"),
    (W.QLineEdit, "projectName cofBoltHeadMin cofBoltHeadMax cofThreadMin cofThreadMax tightTorque tightTorqueTol Mp_min Mp_max "
                  "loadingPlaneFactor cofClampedParts throughHoleDiameter substDA fosY fosU fosSlip fosGap fosFit deltaT inputFile outputFile"),
    (W.QComboBox, "comboBolt comboBoltMaterial comboBoltMaterialT tightTorqueTolCombo comboRz"),
    (W.QToolButton, "toolButton_bolt_info toolButton_mat_info toolButton_mu_info toolButton_torque_info toolButton_Mp_info "
                    "toolButton_fric_info toolButton_dhole_info toolButton_da_info toolButton_rz_info"),
    (W.QCheckBox, "checkBox_same_mu useShimCheck overwriteCheck checkBoxVdiThermal checkBoxColLocSlip checkBoxColGap"),
    (W.QTableWidget, "clampedPartsTable loadsTable filterTable"),
    (W.QPushButton, "addCpButton deleteCpButton addRowButton deleteRowButton pasteLoadsExcel copyLoadsTable saveInputFileButton "
                    "saveOutputFileButton calculateButton")]
_DEC = ("cofBoltHeadMin cofBoltHeadMax cofThreadMin cofThreadMax tightTorque tightTorqueTol Mp_min Mp_max loadingPlaneFactor cofClampedParts "
        "throughHoleDiameter substDA fosY fosU fosSlip fosGap fosFit").split()
_IMG = {"toolButton_mu_info": ("friction_bolt_info_table.png", 770, 600, "Bolt Friction Info Window"),
        "toolButton_Mp_info": ("prev_torque_info_table.png", 740, 170, "Prevailing-Torque Info Window"),
        "toolButton_fric_info": ("friction_cp_info_table.png", 700, 600, "Clamped Parts Friction Info Window"),
        "toolButton_dhole_info": ("through_hole_dia_info_table.png", 700, 250, "Through Hole Info Window"),
        "toolButton_rz_info": ("embedding_info.png", 550, 400, "Embedding Preload Loss Info Window"),
        "toolButton_da_info": ("davail_info.png", 700, 410, "Available Diameter of Basic Solid Info Window")}


class Ui(W.QMainWindow):
    def __init__(self, ui_dir, materials=None, bolts=None, inp_dir=None, bat_version="-", info_pic_path=None):
        super().__init__()
        self.ui_dir, self.materials, self.bolts, self.inp_dir, self.bat_version, self.info_pic_path = ui_dir, materials, bolts, inp_dir, bat_version, info_pic_path
        uic.loadUi(ui_dir + "/bat_gui.ui", self)
        self.openedInputFile = self.gih = self.w_bolted_flange = None; self._wins = {}
        self.combo_shim, self.combo_shim_mat, self.combo_shim_matT = W.QComboBox(), W.QComboBox(), W.QComboBox()   # needed by boltComboChanged
        for cls, names in _WIDGETS:
            for n in names.split(): setattr(self, n, self.findChild(cls, n))
        self._reorganize_bolt_tabs()
        self._build_ms_min_field()
        dec, neg = QtGui.QRegExpValidator(QtCore.QRegExp(r"^\d*\.?\d*$")), QtGui.QRegExpValidator(QtCore.QRegExp(r"^(?:^-|\d)*\.?\d*$"))
        for n in _DEC: getattr(self, n).setValidator(dec)
        self.deltaT.setValidator(neg)
        self.setWindowTitle("BAT | Bolt Analysis Tool  ·  v%s" % bat_version); self.statusbar.showMessage("BAT initialized and ready.")
        a = self
        for act, cb in ((a.actionNew, a.menuNew), (a.actionOpen, a.menuOpenInput), (a.actionSave, a.menuSave), (a.actionSave_as, a.menuSaveAs),
                        (a.actionQuit, a.close), (a.actionBolted_Flange, a.menuBoltedFlange), (a.actionBAT_Help, a.menuBatHelp), (a.actionAbout_BAT, a.menuAboutBat)):
            act.triggered.connect(cb)
        for r in (a.radioEsaPss, a.radioEcss, a.radioVdi): r.toggled.connect(a.methodRadioClicked)
        for r in (a.radioLockYes, a.radioLockNo): r.toggled.connect(a.lockRadioClicked)
        a.comboBolt.currentTextChanged.connect(a.boltComboChanged)
        for w in (a.cofBoltHeadMin, a.cofBoltHeadMax): w.textChanged.connect(a.useEqualMuChecked)
        a.checkBox_same_mu.stateChanged.connect(a.useEqualMuChecked); a.tightTorque.textChanged.connect(a.torqueTolClicked)
        a.tightTorqueTolCombo.activated.connect(a.torqueTolClicked); a.useShimCheck.stateChanged.connect(a.useShimChecked)
        a.checkBoxVdiThermal.stateChanged.connect(a.useVdiChecked)
        for b, cb in ((a.toolButton_bolt_info, a.boltInfoPressed), (a.toolButton_mat_info, a.matInfoPressed), (a.toolButton_torque_info, a.torqueInfoPressed),
                      (a.addCpButton, a.addCpPressed), (a.deleteCpButton, a.deleteCpPressed), (a.addRowButton, a.addRowPressed),
                      (a.deleteRowButton, a.deleteRowPressed), (a.pasteLoadsExcel, a.pasteFromExcel), (a.copyLoadsTable, a.copyLoadsTableToClipboard),
                      (a.saveInputFileButton, a.menuSaveAs), (a.saveOutputFileButton, a.saveOutputFilePressed), (a.calculateButton, a.calculatePressed)):
            b.clicked.connect(cb)
        for n, spec in _IMG.items(): getattr(a, n).clicked.connect(lambda _=False, s=spec: a._image_info(*s))
        self.filterCheckBox = [W.QCheckBox("") for _ in range(4)]; self.filterValues = []
        for c in self.filterCheckBox: c.stateChanged.connect(self.outputFilterChecked)
        self.zero_init_dict = {"nmbr_bolts": 0, "pcd": 0.0, "nl_loc": 0.5, "fq_dist": "EQUAL", "force_loc": [0.0] * 3, "force_comp": [0.0] * 3, "force_remark": "-"}
        self._extra_menus(); self.init_gui(); self._modernize(); self._init_undo()
        load_saved_ms_min()                 # every MS-min field now exists: restore the project reference

    # Bolt-input cards: objectName of the group box in bat_gui.ui -> short key
    _CARDS = dict(groupBox="bolt", groupBox_3="clamped", groupBox_4="fos", groupBox_5="loads", groupBox_6="temp",
                  groupBox_7="files", groupBox_8="options", groupBox_9="output", calculateButton="run")
    _PLANS = [[["bolt", "fos"], ["clamped", "temp", "options", "output"], ["loads", "files", "run"]],   # wide / full HD
              [["bolt", "clamped", "fos", "temp"], ["loads", "options", "output", "files", "run"]],      # laptop
              [["bolt", "clamped", "fos", "loads", "temp", "files", "options", "output", "run"]]]        # narrow window

    def _build_ms_min_field(self):
        """Add the project's minimum-MS reference to the bolt 'Factors of Safety' card (not in bat_gui.ui).
        It is the same session value the Rivets tab and the Nastran import dialog show."""
        box = self.findChild(W.QWidget, "groupBox_4")
        g = box.layout() if box is not None else None
        if g is None: self.msMinLimit = None; return
        spacer, srow = None, None                      # the card's trailing vertical spacer moves down one row
        for r in range(g.rowCount()):
            it = g.itemAtPosition(r, 3)
            if it is not None and it.spacerItem() is not None: spacer, srow = it.spacerItem(), r; break
        row = srow if srow is not None else g.rowCount()
        if spacer is not None: g.removeItem(spacer)
        self.msMinLimit = register_ms_min_field(W.QLineEdit())
        self.msMinLimit.setToolTip(MS_MIN_TIP)
        self.msMinLimit.editingFinished.connect(self._ms_min_entered)
        lab = W.QLabel("Minimum MS - report FAIL below"); lab.setToolTip(MS_MIN_TIP)
        sym = W.QLabel("MS<sub>min</sub>:"); sym.setToolTip(MS_MIN_TIP)
        sym.setAlignment(Qt.AlignRight | Qt.AlignTrailing | Qt.AlignVCenter)
        g.addWidget(lab, row, 0); g.addWidget(sym, row, 2); g.addWidget(self.msMinLimit, row, 3)
        if spacer is not None: g.addItem(spacer, row + 1, 3)

    def _ms_min_entered(self):
        """The report is text, so it has to be produced again for a new reference to show up in it."""
        msg = "Minimum MS set to %g - %s" % (MS_MIN, ms_min_note())
        if self.textEditOutput.toPlainText().strip(): msg += "  Press Run to update the bolt report."
        self.statusbar.showMessage(msg)
        if getattr(self, "rivetTab", None) is not None: self.rivetTab._ms_min_changed()

    def _reorganize_bolt_tabs(self):
        """All bolt inputs on ONE page as cards that use the full window width; the report opens in its own window."""
        bolt_page, output_page = self.findChild(W.QWidget, "tabBolt"), self.findChild(W.QWidget, "tabOutput")
        self.boltInputTab = bolt_page
        cards = {}
        for name, key in self._CARDS.items():
            w = self.findChild(W.QWidget, name)
            if w is None: continue
            if w.parentWidget() and w.parentWidget().layout(): w.parentWidget().layout().removeWidget(w)
            cards[key] = w
        for i in reversed(range(self.tabWidget.count())):              # old Clamped Parts / FOS / Loads / Calculate / Output tabs
            if self.tabWidget.widget(i) is not bolt_page: self.tabWidget.removeTab(i)
        self.tabWidget.setTabText(self.tabWidget.indexOf(bolt_page), "Bolt Inputs")
        self._loosen_fixed_widths(cards.values())
        lt = self.findChild(W.QTableWidget, "loadsTable"); lt.setMinimumHeight(260)
        ct = self.findChild(W.QTableWidget, "clampedPartsTable"); ct.setMinimumHeight(170)
        ft = self.findChild(W.QTableWidget, "filterTable"); ft.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        cards["loads"].setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Expanding)
        run = cards.get("run")
        if run: run.setText("Run bolt analysis  (F5)"); run.setMinimumHeight(44); run.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        # page: scroll area (vertical only when the screen is short) around the reflowing card grid
        lay = bolt_page.layout()
        while lay.count():
            it = lay.takeAt(0)
            if it.widget(): it.widget().hide()
        lay.setContentsMargins(0, 0, 0, 0)
        scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(W.QFrame.NoFrame)
        content = W.QWidget(); cl = W.QVBoxLayout(content); cl.setContentsMargins(16, 14, 16, 16)
        self.boltCards = ReflowPanel(cards, [[[k for k in col if k in cards] for col in plan] for plan in self._PLANS],
                                     scroll.viewport(), margins=32, stretch=("loads",))
        cl.addWidget(self.boltCards, 1); scroll.setWidget(content); lay.addWidget(scroll)
        # results window
        self.outputWindow = W.QDialog(self); self.outputWindow.setWindowTitle("Bolt Analysis Results")
        self.outputWindow.setWindowFlags(self.outputWindow.windowFlags() | Qt.WindowMaximizeButtonHint)
        fit_to_screen(self.outputWindow, 1200, 820, min_w=600, min_h=400)
        out_layout = W.QVBoxLayout(self.outputWindow)
        self.textEditOutput.setReadOnly(True); out_layout.addWidget(self.textEditOutput)
        close_button = W.QPushButton("Close"); close_button.clicked.connect(self.outputWindow.hide)
        out_layout.addWidget(close_button, alignment=Qt.AlignRight)

    @staticmethod
    def _loosen_fixed_widths(cards):
        """bat_gui.ui pins many labels / fields to 100-240 px. Let them grow with the window, and shrink to a sane minimum."""
        BIG = 16777215
        for card in cards:
            for w in card.findChildren(W.QWidget):
                if isinstance(w, (W.QToolButton, W.QTableWidget, W.QHeaderView)) or w.parent() is None: continue
                if isinstance(w, W.QLabel):
                    w.setMinimumWidth(0); w.setMaximumWidth(BIG)
                    if len(re.sub(r"<[^>]+>", "", w.text())) > 28: w.setWordWrap(True)
                elif isinstance(w, (W.QLineEdit, W.QComboBox, W.QSpinBox)):
                    w.setMinimumWidth(80); w.setMaximumWidth(BIG)
                    if isinstance(w, W.QComboBox):
                        w.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon); w.setMinimumContentsLength(10)

    # ---- menus / toolbar / theme
    def _extra_menus(self):
        mb = self.menuBar(); ed = mb.addMenu("&Edit")
        self.actUndo = ed.addAction("Undo last change"); self.actUndo.setShortcut(QtGui.QKeySequence.Undo)
        self.actRedo = ed.addAction("Redo"); self.actRedo.setShortcuts([QtGui.QKeySequence("Ctrl+Y"), QtGui.QKeySequence("Ctrl+Shift+Z")])
        self.actUndo.triggered.connect(lambda: self.undo()); self.actRedo.triggered.connect(lambda: self.undo(redo=True))
        self.tabWidget.currentChanged.connect(lambda _=None: self._undo_actions())
        nas = mb.addMenu("&Nastran")
        nas.addAction("Import bolt loads (BDF + F06 / OP2)...").triggered.connect(self.importNastranBolts)
        nas.addAction("Import rivet loads (BDF + F06 / OP2)...").triggered.connect(self.importNastranRivets)
        nas.addSeparator()
        nas.addAction("Composite bearing MOS from laminate cards (pyNastran)...").triggered.connect(self.menuLaminateBearing)
        view = mb.addMenu("&View"); self.actDark = view.addAction("Dark theme"); self.actDark.setCheckable(True)
        self.actDark.setChecked(current_mode() == "dark"); self.actDark.toggled.connect(lambda on: self._theme("dark" if on else "light"))
        for txt, key, d in (("Larger text", QtGui.QKeySequence.ZoomIn, 1), ("Smaller text", QtGui.QKeySequence.ZoomOut, -1)):
            act = view.addAction(txt); act.setShortcut(key); act.triggered.connect(lambda _=False, d=d: self._theme(pt=load_saved_theme()[1] + d))
        W.QShortcut(QtGui.QKeySequence("F5"), self, activated=self._run_tab)

    # ---- undo / redo (Ctrl+Z / Ctrl+Y): one snapshot stack per tab, a step = one user action
    _BOLT_LE = ("projectName cofBoltHeadMin cofBoltHeadMax cofThreadMin cofThreadMax tightTorque tightTorqueTol Mp_min Mp_max "
                "loadingPlaneFactor cofClampedParts throughHoleDiameter substDA fosY fosU fosSlip fosGap fosFit deltaT inputFile outputFile").split()
    _BOLT_CB = "comboBolt comboBoltMaterial comboBoltMaterialT tightTorqueTolCombo comboRz".split()
    _BOLT_RB = "radioEcss radioTBJ radioTTJ radioLockYes radioLockNo radioJointMin radioJointMean".split()
    _BOLT_CK = "checkBox_same_mu useShimCheck overwriteCheck checkBoxVdiThermal checkBoxColLocSlip checkBoxColGap".split()

    def _bolt_state(self):
        ct, lt = self.clampedPartsTable, self.loadsTable
        txt = lambda t, r, c: t.item(r, c).text() if t.item(r, c) else ""
        cw = lambda r, c: ct.cellWidget(r, c).currentText() if ct.cellWidget(r, c) else ""
        return dict(le={n: getattr(self, n).text() for n in self._BOLT_LE}, cb={n: getattr(self, n).currentText() for n in self._BOLT_CB},
                    rb=[n for n in self._BOLT_RB if getattr(self, n).isChecked()], ck={n: getattr(self, n).isChecked() for n in self._BOLT_CK},
                    sp=self.numberOfShearPlanes.value(), shim=[w.currentText() for w in (self.combo_shim, self.combo_shim_mat, self.combo_shim_matT)],
                    cp=[(txt(ct, r, 0), cw(r, 1), cw(r, 2)) for r in range(1, ct.rowCount())],
                    loads=[[txt(lt, r, c) for c in range(lt.columnCount())] for r in range(lt.rowCount())],
                    filt=[(self.filterCheckBox[i].isChecked(), txt(self.filterTable, 1, i)) for i in range(4)])

    def _set_bolt_state(self, s):
        for n in s["rb"]: getattr(self, n).setChecked(True)
        for n, v in s["ck"].items(): getattr(self, n).setChecked(v)
        for n in self._BOLT_CB: getattr(self, n).setCurrentText(s["cb"].get(n, ""))
        self.numberOfShearPlanes.setValue(s["sp"])
        for w, v in zip((self.combo_shim, self.combo_shim_mat, self.combo_shim_matT), s["shim"]): w.setCurrentText(v)
        ct = self.clampedPartsTable
        while ct.rowCount() > 1: ct.removeRow(1)
        for i, (t, m1, m2) in enumerate(s["cp"], start=1):
            ct.insertRow(i); self._cp_row(i); ct.item(i, 0).setText(t); ct.cellWidget(i, 1).setCurrentText(m1); ct.cellWidget(i, 2).setCurrentText(m2)
        self._renumber_cp()
        lt = self.loadsTable; lt.setRowCount(0); lt.setRowCount(len(s["loads"]))
        for r, row in enumerate(s["loads"]):
            for c, v in enumerate(row): lt.setItem(r, c, W.QTableWidgetItem(v))
        for i, (on, v) in enumerate(s["filt"]): self.filterCheckBox[i].setChecked(on); self.filterTable.item(1, i).setText(v)
        for n, v in s["le"].items(): getattr(self, n).setText(v)           # last: combos above may have refilled fields
        for w in (self.Mp_min, self.Mp_max): w.setEnabled(self.radioLockYes.isChecked())
        self.useShimChecked(); self.outputFilterChecked()
        self.tightTorqueTol.setEnabled(self.tightTorqueTolCombo.currentText() == "User Input")

    def _init_undo(self):
        self._undo = {self.boltInputTab: UndoStack(self._bolt_state, self._set_bolt_state),
                      self.rivetTab: UndoStack(self.rivetTab.to_dict, self.rivetTab.from_dict)}
        self._undo_timer = QtCore.QTimer(self); self._undo_timer.setSingleShot(True); self._undo_timer.setInterval(350)
        self._undo_timer.timeout.connect(self._undo_commit)
        QApplication.instance().installEventFilter(self)
        QtCore.QTimer.singleShot(0, self._undo_baseline)               # after the start-up input / setup is loaded

    def _undo_baseline(self):
        for u in self._undo.values(): u.reset()
        self._undo_actions()

    def _cur_undo(self): return getattr(self, "_undo", {}).get(self.tabWidget.currentWidget())

    def _undo_commit(self):
        for u in getattr(self, "_undo", {}).values(): u.commit()
        self._undo_actions()

    def _undo_actions(self):
        u = self._cur_undo()
        if hasattr(self, "actUndo"):
            self.actUndo.setEnabled(bool(u and u.can_undo())); self.actRedo.setEnabled(bool(u and u.can_redo()))

    def undo(self, redo=False):
        u = self._cur_undo()
        if u is None: return
        self._undo_timer.stop()
        ok = u.redo() if redo else u.undo(); tab = self.tabWidget.tabText(self.tabWidget.currentIndex())
        self.statusbar.showMessage(("%s: %s one step (%d more undo, %d redo)" % (tab, "redone" if redo else "undone", len(u.done) - 1, len(u.undone)))
                                   if ok else "%s: nothing to %s." % (tab, "redo" if redo else "undo"), 4000)
        self._undo_actions()

    @staticmethod
    def _in_cell_editor(w):
        """True while a table cell is being typed in (that editor keeps its own Ctrl+Z); cell-widget combos are not editors."""
        p = w.parentWidget() if w else None
        while p is not None:
            if isinstance(p, W.QComboBox): return False
            if isinstance(p, W.QAbstractItemView): return True
            p = p.parentWidget()
        return False

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QtCore.QEvent.KeyPress and (ev.matches(QtGui.QKeySequence.Undo) or ev.matches(QtGui.QKeySequence.Redo)
                                            or (ev.key() == Qt.Key_Y and ev.modifiers() == Qt.ControlModifier)):
            if QApplication.activeWindow() is self and not self._in_cell_editor(QApplication.focusWidget()):
                self.undo(redo=not ev.matches(QtGui.QKeySequence.Undo)); return True
        elif t in (QtCore.QEvent.KeyRelease, QtCore.QEvent.MouseButtonRelease) and hasattr(self, "_undo_timer"):
            self._undo_timer.start()
        return False

    def _theme(self, mode=None, pt=None):
        apply_theme(QApplication.instance(), mode or current_mode(), max(8, min(16, pt or load_saved_theme()[1])))
        self.rivetTab.refresh_theme()

    def _run_tab(self): self.rivetTab.run_analysis() if self.tabWidget.currentWidget() is self.rivetTab else self.calculatePressed()

    def _modernize(self):
        fit_to_screen(self, 1440, 920, min_w=800, min_h=560)          # never bigger than the laptop screen
        tb = W.QToolBar("Quick actions", self); tb.setMovable(False); self.addToolBar(Qt.TopToolBarArea, tb)
        for txt, cb in (("New project", self.menuNew), ("Open", self.menuOpenInput), ("Save", self.menuSave), (None, None),
                        ("Run analysis  ·  F5", self._run_tab), (None, None), ("Toggle dark / light", lambda: self._theme("light" if current_mode() == "dark" else "dark"))):
            tb.addSeparator() if txt is None else tb.addAction(txt, cb)
        self.tabWidget.setDocumentMode(True)
        for t in self.findChildren(W.QTableWidget):
            t.setAlternatingRowColors(True); t.setShowGrid(False); t.verticalHeader().setDefaultSectionSize(30); t.setCornerButtonEnabled(False)
        for b in self.findChildren(W.QPushButton): b.setCursor(QtGui.QCursor(Qt.PointingHandCursor))

    def importNastranBolts(self):
        d = NastranImportDialog("bolt", self, str(self.inp_dir or ""))
        if d.exec_() != W.QDialog.Accepted: return
        t, seen = self.loadsTable, set()
        if self.overwriteCheck.isChecked(): t.clearContents(); t.setRowCount(0)
        else: seen = {t.item(r, 0).text() for r in range(t.rowCount()) if t.item(r, 0)}
        skipped = 0; t.setUpdatesEnabled(False)
        for row in d.result_rows:
            if row[0] in seen: skipped += 1; continue
            seen.add(row[0]); r = t.rowCount(); t.insertRow(r)
            for c, v in enumerate(row[:4]): t.setItem(r, c, W.QTableWidgetItem(v))
        t.setUpdatesEnabled(True); self.tabWidget.setCurrentWidget(self.boltInputTab)
        self.statusbar.showMessage("Imported %d bolt load row(s) from Nastran (%d duplicate(s) skipped)" % (len(d.result_rows) - skipped, skipped))
        if d.summary: self.messageBox(QMessageBox.Information, "Nastran import", d.summary)
        if d.run_after: self.calculatePressed()

    def importNastranRivets(self): self.tabWidget.setCurrentIndex(self.tabWidget.indexOf(self.rivetTab)); self.rivetTab._import_nastran()

    def menuLaminateBearing(self, _=False):
        """Composite bearing MOS at the rivet holes, laminate read by pyNastran.

        The Rivets tab's load rows are handed over as (element id, case, Fx, Fy), so a model whose
        rivet loads are already imported needs nothing typed; the dialog falls back to a single
        typed force when that table is empty."""
        loads = []
        tl = getattr(self.rivetTab, "tbl_loads", None)
        if tl is not None:
            for r in range(tl.rowCount()):
                eid = _int(self.rivetTab._txt(tl, r, 0))
                if eid is None:                     # a typed row with a name, not a BDF element id
                    continue
                loads.append((eid, self.rivetTab._txt(tl, r, 1) or "LC1",
                              _num(self.rivetTab._txt(tl, r, 2)), _num(self.rivetTab._txt(tl, r, 3))))
        d = LaminateBearingDialog(self, start_dir=str(self.inp_dir or ""), loads=loads)
        d.setWindowModality(Qt.ApplicationModal)
        d.show()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Delete and self.tabWidget.currentWidget() is self.boltInputTab and self.loadsTable.hasFocus():
            for it in self.loadsTable.selectedItems(): it.setText("")

    # ---- gui setup
    def _cp_row(self, r):
        mats = list(self.materials.materials); self.clampedPartsTable.setItem(r, 0, W.QTableWidgetItem(""))
        for c in (1, 2): cb = W.QComboBox(); cb.addItems(mats); self.clampedPartsTable.setCellWidget(r, c, cb)

    def _renumber_cp(self):
        for r in range(1, self.clampedPartsTable.rowCount()): self.clampedPartsTable.setVerticalHeaderItem(r, W.QTableWidgetItem("CP(%d)" % r))

    def init_gui(self):
        for r in (self.radioEcss, self.radioJointMin, self.radioLockYes, self.checkBox_same_mu, self.checkBoxColLocSlip, self.checkBoxColGap,
                  self.useShimCheck, self.overwriteCheck): r.setChecked(True)
        self.radioVdi.setEnabled(False); self.radioJointMean.setEnabled(True); self.comboBoltMaterialT.setEnabled(False); self.tightTorqueTol.setEnabled(False)
        # The GUI uses one documented bolt method. Keep legacy methods available
        # to the command-line parser, but do not offer them as GUI choices.
        self.radioEsaPss.hide(); self.radioVdi.hide(); self.radioEcss.setChecked(True)
        self.comboBolt.addItems(list(self.bolts.bolts)); mats = list(self.materials.materials)
        self.comboBoltMaterial.addItems(mats); self.comboBoltMaterialT.addItems(mats)
        self.tightTorqueTolCombo.addItems(["0%", "1%", "2%", "3%", "4%", "5%", "User Input"])
        self.numberOfShearPlanes.setValue(1); self.loadingPlaneFactor.setText("0.5"); self.deltaT.setText("0")
        for w, v in ((self.fosY, "1.1"), (self.fosU, "1.25"), (self.fosSlip, "1.1"), (self.fosGap, "1.0"), (self.fosFit, "1.0")): w.setText(v)
        lt = self.loadsTable; lt.setColumnCount(4)
        lt.setHorizontalHeaderLabels(["Bolt ID /\nLoad case", "FN axial\n[N]", "FQ1 shear\n[N]", "FQ2 shear\n[N]"])
        lt.setToolTip("Enter one bolt and load case per row. FN is axial force; FQ1 and FQ2 are the two shear components. Forces are in N.")
        for c, text in enumerate(("Fastener identifier and load case, e.g. B1/LC1", "Normal (axial) bolt force [N]", "First transverse (shear) force [N]", "Second transverse (shear) force [N]; use 0 if not applicable")):
            lt.horizontalHeaderItem(c).setToolTip(text)
        self._fit_bolt_loads = ColumnFitter(lt, (1.4, 1, 1, 1), min_px=80)
        for c, v in enumerate(["test bolt", "100.0", "10.0", "0.0"]): lt.setItem(0, c, W.QTableWidgetItem(v))
        for c in (1, 2, 3): lt.setItemDelegateForColumn(c, NumericDelegate(lt))
        ct = self.clampedPartsTable; ct.setColumnCount(3); ct.insertRow(0)
        ct.setHorizontalHeaderLabels(["Thickness\n[mm] / Shim", "Material", "Material\n(VDI temp.)"])
        for c in range(3): ct.horizontalHeader().setSectionResizeMode(c, W.QHeaderView.Stretch)
        self.combo_shim.addItems(list(self.bolts.washers)); self.combo_shim_mat.addItems(mats); self.combo_shim_matT.addItems(mats)
        for c, w in enumerate((self.combo_shim, self.combo_shim_mat, self.combo_shim_matT)): ct.setCellWidget(0, c, w)
        ct.setVerticalHeaderItem(0, W.QTableWidgetItem("CP(0)")); ct.insertRow(1); self._cp_row(1); self._renumber_cp()
        self.useShimChecked(); self.boltComboChanged(); ct.setItemDelegateForColumn(0, NumericDelegatePositive(ct))
        ft = self.filterTable; ft.setColumnCount(4); ft.setHorizontalHeaderLabels(["Slippage\nMOS", "Gapping\nMOS", "Yield\nMOS", "Ultimate\nMOS"])
        ft.insertRow(0); ft.setVerticalHeaderItem(0, W.QTableWidgetItem("Activate")); ft.insertRow(1); ft.setVerticalHeaderItem(1, W.QTableWidgetItem("Cut-off [%]"))
        self._fit_filter = ColumnFitter(ft, (1, 1, 1, 1), min_px=72)
        for i in range(4):
            box = W.QWidget(); bl = W.QHBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.setAlignment(Qt.AlignCenter)
            bl.addWidget(self.filterCheckBox[i]); ft.setCellWidget(0, i, box)
            self.filterValues.append(W.QTableWidgetItem("0.0")); self.filterValues[-1].setTextAlignment(Qt.AlignCenter)
            ft.setItem(1, i, self.filterValues[-1]); ft.setItemDelegateForColumn(i, NumericDelegate(ft))
        self.outputFilterChecked()
        ft.setFixedHeight(ft.horizontalHeader().sizeHint().height() + 2 * ft.verticalHeader().defaultSectionSize() + 2 * ft.frameWidth() + 4)
        self.textEditOutput.setLineWrapMode(W.QTextEdit.NoWrap)
        self.rivetTab = RivetTab(); self.tabWidget.addTab(self.rivetTab, "Rivets")       # appended: bolt tab indices unchanged
        self._new_flange(self.zero_init_dict)
        self.calculateButton.setProperty("role", "primary"); self.calculateButton.setToolTip("Run the bolt analysis (F5)")
        self.deleteRowButton.setProperty("role", "danger"); self.deleteCpButton.setProperty("role", "danger")
        # 'Import from BDF...' under Add CP / Delete CP (not in bat_gui.ui)
        self.importCpBdfButton = W.QPushButton("Import from BDF...")
        self.importCpBdfButton.setToolTip("Find the metal plates a bolt clamps in a Nastran BDF and fill this table with them")
        self.importCpBdfButton.clicked.connect(self.importCpFromBdf)
        vl = self.findChild(W.QVBoxLayout, "verticalLayout_2")
        if vl is not None: vl.insertWidget(vl.indexOf(self.deleteCpButton) + 1, self.importCpBdfButton)
        self._stack_dlg = None

    def importCpFromBdf(self):
        if self._stack_dlg is None:
            self._stack_dlg = BoltStackDialog(self, list(self.materials.materials), str(self.inp_dir or ""), self._apply_bolt_stack)
        self._stack_dlg.show(); self._stack_dlg.raise_(); self._stack_dlg.activateWindow()

    def _apply_bolt_stack(self, s):
        """BoltStack -> CP(1)..CP(n) rows (the shim row CP(0) is kept) and the number of shear planes."""
        ct = self.clampedPartsTable
        while ct.rowCount() > 1: ct.removeRow(1)
        for i, L in enumerate(s.layers, 1):
            ct.insertRow(i); self._cp_row(i); ct.item(i, 0).setText("%.4g" % L.t_mm)
            for c in (1, 2): self._sel(ct.cellWidget(i, c), L.bat_material)
            ct.item(i, 0).setToolTip("PID %d %s from %s" % (L.pid, L.card, os.path.basename(self._stack_dlg.model.path)))
        self._renumber_cp(); self.useShimChecked()
        self.numberOfShearPlanes.setValue(max(1, len(s.layers) - 1))
        msg = "Clamped parts from BDF: %d metal plate(s), total %.4g mm, %d shear plane(s)" % (len(s.layers), s.total_t, len(s.layers) - 1)
        b = self.bolts.bolts.get(self.comboBolt.currentText())
        if s.dia_mm and b is not None and abs(b.d - s.dia_mm) > 1e-3:
            msg += "  |  NOTE: the model's fastener is D = %.3g mm, the selected bolt %s has d = %.3g mm" % (s.dia_mm, b.name, b.d)
        self.statusbar.showMessage(msg)
        if hasattr(self, "_undo"): self._undo_commit()

    def _new_flange(self, d): self.w_bolted_flange = FlangeWindow(d, self.ui_dir, self.info_pic_path, self.loadsTable, self.tabWidget)

    def outputFilterChecked(self):
        for i in range(4):
            it, on = self.filterTable.item(1, i), self.filterCheckBox[i].isChecked(); fl = QtCore.Qt.ItemIsEditable | QtCore.Qt.ItemIsEnabled
            it.setFlags(it.flags() | fl if on else it.flags() & ~fl)

    def getFilterSetup(self):
        return [float(self.filterTable.item(1, i).text()) / 100 if self.filterCheckBox[i].isChecked() else math.inf for i in range(4)]

    def erase_gui(self):
        for r in (self.radioEcss, self.radioTBJ, self.radioJointMin, self.radioLockYes, self.checkBox_same_mu, self.overwriteCheck,
                  self.checkBoxColLocSlip, self.checkBoxColGap): r.setChecked(True)
        for c in (self.comboBolt, self.comboBoltMaterial, self.comboBoltMaterialT, self.tightTorqueTolCombo): c.setCurrentIndex(0)
        for n in "cofBoltHeadMax cofThreadMax cofBoltHeadMin cofThreadMin tightTorque tightTorqueTol Mp_min Mp_max cofClampedParts throughHoleDiameter substDA inputFile outputFile".split():
            getattr(self, n).setText("")
        for w, v in ((self.projectName, "new BAT project"), (self.loadingPlaneFactor, "0.5"), (self.deltaT, "0"), (self.fosY, "1.1"), (self.fosU, "1.25"),
                     (self.fosSlip, "1.1"), (self.fosGap, "1.0"), (self.fosFit, "1.0")): w.setText(v)
        self.numberOfShearPlanes.setValue(1); self.checkBoxVdiThermal.setChecked(False)
        while self.clampedPartsTable.rowCount() > 1: self.clampedPartsTable.removeRow(1)
        self.clampedPartsTable.insertRow(1); self._cp_row(1); self._renumber_cp(); self.useShimChecked()
        self.loadsTable.clearContents(); self.loadsTable.setRowCount(0)
        for i in range(4): self.filterCheckBox[i].setChecked(False); self.filterTable.item(1, i).setText("0.0")
        self.textEditOutput.clear(); self.outputWindow.hide(); self.tabWidget.setCurrentWidget(self.boltInputTab)
        self.rivetTab.reset(); self._new_flange(self.zero_init_dict); self.statusbar.showMessage("New BAT project created")
        if hasattr(self, "_undo"): self._undo_commit()                     # 'New' is one undoable step

    # ---- small slots
    def methodRadioClicked(self):
        r = self.sender()
        if r.isChecked():
            self.comboRz.clear()
            self.comboRz.addItems(["-"] if r.text() == "ESA PSS-03-208" else ["5%", "<10", "10-40", "40-160"] if r.text() == "ECSS-E-HB-32-23A" else [])

    def lockRadioClicked(self):
        r = self.sender()
        if r.isChecked():
            for w in (self.Mp_min, self.Mp_max): w.setEnabled(r.text() == "YES")

    def useShimChecked(self):
        for w in (self.combo_shim, self.combo_shim_mat, self.combo_shim_matT): w.setEnabled(self.useShimCheck.isChecked())
        self.useVdiChecked()

    def useEqualMuChecked(self):
        same = self.checkBox_same_mu.isChecked()
        for t, s in ((self.cofThreadMin, self.cofBoltHeadMin), (self.cofThreadMax, self.cofBoltHeadMax)):
            t.setEnabled(not same)
            if same: t.setText(s.text())

    def useVdiChecked(self):
        on, ct = self.checkBoxVdiThermal.isChecked(), self.clampedPartsTable; self.comboBoltMaterialT.setEnabled(on)
        for r in range(ct.rowCount()): ct.cellWidget(r, 2).setEnabled(on and (r > 0 or self.useShimCheck.isChecked()))

    def addCpPressed(self):
        sel = self.clampedPartsTable.selectedIndexes()
        if sel:
            r = sel[0].row() + 1; self.clampedPartsTable.insertRow(r); self._cp_row(r); self._renumber_cp(); self.useShimChecked()

    def deleteCpPressed(self):
        rows = Counter(i.row() for i in self.clampedPartsTable.selectedIndexes())
        if len(rows) == 1:
            r, n = next(iter(rows.items()))
            if n == 3 and r > 0: self.clampedPartsTable.removeRow(r); self._renumber_cp()

    def addRowPressed(self):
        sel = self.loadsTable.selectedIndexes()
        if sel: self.loadsTable.insertRow(sel[0].row() + 1)
        elif self.loadsTable.rowCount() == 0: self.loadsTable.insertRow(0)

    def deleteRowPressed(self):
        off = 0
        for r, n in sorted(Counter(i.row() for i in self.loadsTable.selectedIndexes()).items()):
            if n == 4: self.loadsTable.removeRow(r - off); off += 1

    def torqueTolClicked(self):
        user = self.tightTorqueTolCombo.currentText() == "User Input"; self.tightTorqueTol.setEnabled(user)
        if not user and self.tightTorque.text():
            self.tightTorqueTol.setText("{0:.2f}".format(float(self.tightTorque.text()) * float(self.tightTorqueTolCombo.currentText()[0]) / 100))

    def boltComboChanged(self):
        key = self.comboBolt.currentText().split("_")[1].split("x")[0]; key = key.split("-")[0] if "UN" in key else key
        self.combo_shim.clear(); self.combo_shim.addItems([w for w in self.bolts.washers if w.split("_")[1] == key])
        if not self.combo_shim.count():
            logging.warning("no fitting shim available for selected bolt-size!"); self.messageBox(QMessageBox.Warning, "NO Shim Available", "WARNING: no fitting shim available for selected bolt-size!")

    def _win(self, key, make):                       # info windows: created once, shown non-modal
        if key not in self._wins: self._wins[key] = make()
        self._wins[key].setWindowModality(Qt.WindowModal); self._wins[key].show()

    def boltInfoPressed(self): self._win("bolt", lambda: BoltInfoWindow(self.bolts.db_path))
    def matInfoPressed(self, _=False): self._win("mat", lambda: MatInfoWindow(self.materials))

    def torqueInfoPressed(self):
        self._wins["torque"] = TorqueInfoWindow(self.bolts.bolts[self.comboBolt.currentText()], self.materials.materials[self.comboBoltMaterial.currentText()],
                                                self.cofThreadMin.text(), self.cofBoltHeadMin.text(), self.throughHoleDiameter.text())
        self._wins["torque"].setWindowModality(Qt.WindowModal); self._wins["torque"].show()

    def _image_info(self, fn, w, h, title):
        self._wins[fn] = ImageInfoWindow(self.info_pic_path + "/" + fn, w, h, title); self._wins[fn].setWindowModality(Qt.WindowModal); self._wins[fn].show()

    def messageBox(self, kind, title, text, det=None, btn="Ok"):
        m = QMessageBox(); m.setIcon(kind); m.setText(text); m.setWindowTitle(title)
        if det is not None: m.setDetailedText(det)
        m.setStandardButtons({"Ok": QMessageBox.Ok, "OkCancel": QMessageBox.Ok | QMessageBox.Cancel, "YesCancel": QMessageBox.Yes | QMessageBox.Cancel}[btn])
        return m.exec_()

    def getMosColFormat(self):
        s, g = self.checkBoxColLocSlip.isChecked(), self.checkBoxColGap.isChecked(); return 0 if s and g else 2 if s else 1 if g else 3

    # ---- bolt loads clipboard
    def pasteFromExcel(self):
        text = QApplication.clipboard().text()
        if not text: return
        t, ids, off = self.loadsTable, [], 0
        if not self.overwriteCheck.isChecked() and t.rowCount(): ids = [t.item(r, 0).text() for r in range(t.rowCount())]; off = t.rowCount()
        else: t.clearContents(); t.setRowCount(0)
        for i, it in enumerate(l.split("\t") for l in text.rstrip("\n").split("\n")):
            if len(it) not in (3, 4):
                self.messageBox(QMessageBox.Warning, "Excel Load Error", "ERROR: Excel load format incorrect."); break
            ids.append(it[0]); t.insertRow(i + off)
            for c, v in enumerate((it + ["0"])[:4] if len(it) == 3 else it): t.setItem(i + off, c, W.QTableWidgetItem(v))
        if len(set(ids)) != len(ids):
            self.messageBox(QMessageBox.Warning, "Double Entries Warning", "Double Bolt-ID / Load-Case entries present!\n\nAnalysis will NOT be complete!")

    def copyLoadsTableToClipboard(self):
        t = self.loadsTable
        try:
            s = "".join("\t".join(t.item(r, c).text() for c in range(4)) + "\n" for r in range(t.rowCount()))
            cb = QApplication.clipboard(); cb.clear(mode=cb.Clipboard); cb.setText(s, mode=cb.Clipboard)
        except AttributeError as e: print("Nothing copied --> Load-Table has empty entries (%s)" % e)

    # ---- files
    @staticmethod
    def _ext(name, ext):
        p = name.split(".")
        return p[0] + "." + ext if len(p) == 1 or (len(p) == 2 and p[1] == ext) else None

    def saveOutputFilePressed(self):
        n, _ = QFileDialog.getSaveFileName(self, "BAT Output File", str(self.inp_dir), "BAT Output Files (*.out)", options=QFileDialog.DontUseNativeDialog)
        if n:
            out = self._ext(n, "out") or ((self.inputFile.text().split(".")[0] + ".out") if self.inputFile.text() else "")
            if not self._ext(n, "out"): logging.warning("output file name not correct - do not use special characters")
            self.outputFile.setText(out); logging.info("Output-file redefined: " + out)

    def menuNew(self): self.erase_gui()

    def menuOpenInput(self):
        n, _ = QFileDialog.getOpenFileName(self, "Open BAT Input File", str(self.inp_dir), "BAT Input Files (*.inp)", options=QFileDialog.DontUseNativeDialog)
        if n: self.openInput(n)

    def menuSave(self):
        try: self.readGuiInputs()
        except Exception as e: return print("GUI input ERROR: invalid GUI input --> NO file saved! (%s)" % e)
        if not self.openedInputFile: return self.menuSaveAs()
        diff = self.gih.compareInput(self.openedInputFile)
        if not diff or self.messageBox(QMessageBox.Information, "Save Info", "Input changed - saving will overwrite following inputs:",
                                       "Deviating Items:\n%s" % diff, "OkCancel") == QMessageBox.Ok:
            self.gih.saveInputFile(self.openedInputFile.input_file)
        self._save_rivet_setup(str(self.openedInputFile.input_file))
        self.openInput(str(self.openedInputFile.input_file))

    # rivet tab data is not part of the BAT .inp format -> kept in '<input>_rivet.json' next to it
    @staticmethod
    def _rivet_setup_path(inp): return os.path.splitext(str(inp))[0] + RIVET_SETUP_SUFFIX

    def _save_rivet_setup(self, inp):
        try: self.rivetTab.save_setup(self._rivet_setup_path(inp)); logging.info("Rivet setup saved: " + self._rivet_setup_path(inp))
        except OSError as e: logging.warning("Rivet setup NOT saved: %s" % e)

    def _load_rivet_setup(self, inp):
        p = self._rivet_setup_path(inp)
        if not os.path.isfile(p): return
        try: self.rivetTab.load_setup(p); logging.info("Rivet setup loaded: " + p)
        except (OSError, ValueError, KeyError, TypeError) as e: logging.warning("Rivet setup NOT loaded (%s): %s" % (p, e))

    def menuSaveAs(self):
        probs, bad = self._bolt_input_problems()
        self._mark_missing(bad)
        if probs:
            self.tabWidget.setCurrentWidget(self.boltInputTab)
            return self.messageBox(QMessageBox.Warning, "Bolt inputs incomplete",
                                   "The input file cannot be written until these %d input(s) are filled in:\n\n- %s%s"
                                   % (len(probs), "\n- ".join(probs[:12]),
                                      "\n- ... and %d more" % (len(probs) - 12) if len(probs) > 12 else ""),
                                   "\n".join(probs))
        try: self.readGuiInputs()
        except Exception as e: return print("GUI input ERROR: invalid GUI input --> NO file saved! (%s)" % e)
        n, _ = QFileDialog.getSaveFileName(self, "Save New BAT Input File", str(self.inp_dir), "BAT Input Files (*.inp)", options=QFileDialog.DontUseNativeDialog)
        if not n: return
        f = self._ext(n, "inp")
        if not f: return logging.warning("input file name not correct - do not use special characters")
        self.gih.saveInputFile(f); self._save_rivet_setup(f); logging.info("Input-file saved: " + f); self.inputFile.setText(f); self.outputFile.setText(f.split(".")[0] + ".out"); self.openInput(f)

    # Bolt inputs that readGuiInputs() converts with float(): a blank or non-numeric one
    # used to surface only as "could not convert string to float". Name them instead.
    _REQ_NUM = [("cofBoltHeadMin", "Bolt friction µ under the bolt head - MIN"),
                ("cofBoltHeadMax", "Bolt friction µ under the bolt head - MAX"),
                ("cofThreadMin", "Bolt friction µ in the thread - MIN"),
                ("cofThreadMax", "Bolt friction µ in the thread - MAX"),
                ("tightTorque", "Tightening torque TA [Nm]"),
                ("loadingPlaneFactor", "Loading plane factor n"),
                ("cofClampedParts", "Friction coefficient of the clamped parts"),
                ("throughHoleDiameter", "Through hole diameter Dhole [mm]"),
                ("substDA", "Substitutional outer diameter DA [mm]"),
                ("fosY", "Factor of safety against yield"), ("fosU", "Factor of safety against ultimate"),
                ("fosSlip", "Factor of safety against slippage"), ("fosGap", "Factor of safety against gapping"),
                ("fosFit", "Fitting factor"), ("deltaT", "Delta-T [K]")]

    @staticmethod
    def _float_ok(t):
        """Exactly what readGuiInputs' float() accepts: '1,5' is NOT a number here."""
        try: float(t); return True
        except ValueError: return False

    def _bolt_input_problems(self):
        """-> (list of 'field: why' strings, list of offending QLineEdits). Empty list = inputs are readable."""
        probs, bad = [], []
        _is_num = self._float_ok
        req = list(self._REQ_NUM)
        if self.radioLockYes.isChecked():
            req += [("Mp_min", "Prevailing torque Mp - MIN [Nm]"), ("Mp_max", "Prevailing torque Mp - MAX [Nm]")]
        if self.tightTorqueTolCombo.currentText() == "User Input":
            req += [("tightTorqueTol", "Tightening torque tolerance [Nm]")]
        for name, label in req:
            w = getattr(self, name); t = w.text().strip()
            if not t: probs.append("%s: empty" % label); bad.append(w)
            elif not _is_num(t): probs.append("%s: '%s' is not a number" % (label, t)); bad.append(w)
        ct = self.clampedPartsTable
        for r in range(1, ct.rowCount()):
            it = ct.item(r, 0); t = it.text().strip() if it else ""
            if not t: probs.append("Clamped part CP(%d): thickness is empty" % r)
            elif not _is_num(t): probs.append("Clamped part CP(%d): thickness '%s' is not a number" % (r, t))
        lt = self.loadsTable
        if lt.rowCount() == 0:
            probs.append("Bolt loads: no load row - add at least one row (bolt ID, FN, FQ1, FQ2)")
        for r in range(lt.rowCount()):
            for c, nm in ((1, "FN axial"), (2, "FQ1 shear"), (3, "FQ2 shear")):
                it = lt.item(r, c); t = it.text().strip() if it else ""
                if not t: probs.append("Bolt loads row %d: %s is empty" % (r + 1, nm))
                elif not _is_num(t): probs.append("Bolt loads row %d: %s = '%s' is not a number" % (r + 1, nm, t))
        # physically impossible geometry / torque (only once the numbers themselves are readable)
        num = lambda w: float(w.text()) if _is_num(w.text().strip()) else None
        dh, da, tq = num(self.throughHoleDiameter), num(self.substDA), num(self.tightTorque)
        bolt = self.bolts.bolts.get(self.comboBolt.currentText())
        if dh is not None and da is not None and da <= dh:
            probs.append("Available diameter D_A = %g mm must be LARGER than the through hole D_hole = %g mm: it is the "
                         "outer diameter of the clamped material around the bolt (normally at least the head diameter%s). "
                         "With D_A <= D_hole the clamped parts get a negative stiffness." %
                         (da, dh, " %.3g mm" % bolt.dh if bolt is not None else ""))
            bad.append(self.substDA)
        if dh is not None and bolt is not None and dh < bolt.d:
            probs.append("Through hole D_hole = %g mm is smaller than the bolt diameter d = %.3g mm (%s)" % (dh, bolt.d, bolt.name))
            bad.append(self.throughHoleDiameter)
        if self.radioLockYes.isChecked() and tq is not None:
            mp = num(self.Mp_max)
            if mp is not None and mp >= tq:
                probs.append("Prevailing torque MAX = %g Nm must be smaller than the tightening torque %g Nm "
                             "(the tightening torque INCLUDES the prevailing torque)" % (mp, tq))
                bad.append(self.Mp_max)
        return probs, bad

    def _mark_missing(self, bad):
        for _, name in [(0, n) for n, _ in self._REQ_NUM] + [(0, "Mp_min"), (0, "Mp_max"), (0, "tightTorqueTol")]:
            w = getattr(self, name, None)
            if w is not None: w.setProperty("missing", False); set_state(w, w.property("state"))
        for w in bad: w.setProperty("missing", True); set_state(w, w.property("state"))
        if bad: bad[0].setFocus()

    def calculatePressed(self):
        if getattr(self, "msMinLimit", None) is not None: set_ms_min(self.msMinLimit.text())
        bab.set_mos_min(MS_MIN)          # same project MS reference as the rivet / laminate results
        probs, bad = self._bolt_input_problems()
        self._mark_missing(bad)
        if probs:
            self.tabWidget.setCurrentWidget(self.boltInputTab)
            self.statusbar.showMessage("No analysis performed - %d input(s) missing or not numeric." % len(probs))
            return self.messageBox(QMessageBox.Warning, "Bolt inputs incomplete",
                                   "The bolt analysis needs these %d input(s) before it can run:\n\n- %s%s"
                                   % (len(probs), "\n- ".join(probs[:12]),
                                      "\n- ... and %d more" % (len(probs) - 12) if len(probs) > 12 else ""),
                                   "\n".join(probs))
        if self.openedInputFile is None:
            # BAT runs the analysis from the saved .inp; without one compareInput() used to
            # raise AttributeError and the click did nothing at all.
            self.statusbar.showMessage("No analysis performed - save the project as a BAT input file first.")
            return self.messageBox(QMessageBox.Warning, "No BAT input file",
                                   "The bolt analysis runs from a saved BAT input file (.inp), and this project has not "
                                   "been saved yet.\n\nUse File > Save as... (or the 'Save input file' button) and then "
                                   "press Run again.")
        try:
            self.readGuiInputs(); diff = self.gih.compareInput(self.openedInputFile); bad = self.gih.checkCofMinMax(); f = self.openedInputFile
            if f and not diff and not bad:
                cls = {"ESAPSS": esapss.EsaPss, "ECSS": ecss.Ecss}.get(f.method)
                if not cls: return print("Method not implemented in current BAT version.")
                res = cls(f, self.materials, self.bolts, self.bat_version)
                out = res.print_results(self.outputFile.text(), False, self.getMosColFormat(), self.getFilterSetup())
                self.textEditOutput.setText(out)
                self.outputWindow.show(); self.outputWindow.raise_(); self.outputWindow.activateWindow()
                warns = res.sanity_warnings()
                if warns:
                    self.statusbar.showMessage("Bolt analysis done - %d input warning(s): the margins are not meaningful." % len(warns))
                    self.messageBox(QMessageBox.Warning, "Bolt inputs not physical",
                                    "The analysis ran, but its inputs describe a joint that cannot exist, so the "
                                    "margins are not meaningful:\n\n- " + "\n\n- ".join(warns))
            elif diff and not bad:
                if self.messageBox(QMessageBox.Warning, "GUI Input vs. Input-File Missmatch", "Input does not match opened input file - overwrite values and run "
                                   "BAT-analysis?\n\nDeviating Items:\n%s" % diff, None, "YesCancel") == QMessageBox.Yes:
                    self.gih.saveInputFile(f.input_file); self.openInput(str(f.input_file)); self.calculatePressed()
            elif bad:
                self.messageBox(QMessageBox.Warning, "GUI Input: Bolt CoF Min/Max Error", "Bolt CoF min/max input NOT correct! Check tab <Bolt>.\n\nMU-Error: %s" % bad)
        except (ValueError, AttributeError) as e:
            self.statusbar.showMessage("No analysis performed - check inputs: %s" % e); print("No analysis performed --> input not correct (%s)" % e)

    def _sel(self, combo, text): i = combo.findText(text, QtCore.Qt.MatchFixedString); combo.setCurrentIndex(i) if i >= 0 else None

    def openInput(self, fname):
        o = self.openedInputFile = fp.InputFileParser(fname, self.bolts); self.inp_dir = os.path.dirname(fname)
        # This GUI consistently runs the ECSS implementation. Normalize legacy
        # ESA-tagged GUI inputs so the method label and selected equations agree.
        o.method = "ECSS"
        self.radioEcss.setChecked(True)
        self.projectName.setText(o.project_name); (self.radioJointMin if o.joint_mos_type == "min" else self.radioJointMean).setChecked(True)
        (self.radioTBJ if o.joint_type == "TBJ" else self.radioTTJ).setChecked(True)
        self._sel(self.comboBolt, o.bolt); self._sel(self.comboBoltMaterial, o.bolt_material); self._sel(self.comboBoltMaterialT, o.temp_bolt_material)
        self.checkBox_same_mu.setChecked(False)
        for w, v in zip((self.cofBoltHeadMax, self.cofThreadMax, self.cofBoltHeadMin, self.cofThreadMin), o.cof_bolt): w.setText(str(v))
        self.checkBox_same_mu.setChecked(o.cof_bolt[0] == o.cof_bolt[1] and o.cof_bolt[2] == o.cof_bolt[3])
        self.tightTorque.setText(str(o.tight_torque))
        if "%" in o.torque_tol_tight_device: self._sel(self.tightTorqueTolCombo, o.torque_tol_tight_device); self.torqueTolClicked()
        else: self.tightTorqueTolCombo.setCurrentIndex(6); self.tightTorqueTol.setEnabled(True); self.tightTorqueTol.setText(o.torque_tol_tight_device)
        if o.locking_mechanism == "yes":
            self.radioLockYes.setChecked(True); self.Mp_min.setText(str(o.prevailing_torque[0])); self.Mp_max.setText(str(o.prevailing_torque[1]))
        else: self.radioLockNo.setChecked(True); self.Mp_min.setEnabled(False); self.Mp_max.setEnabled(False)
        self.loadingPlaneFactor.setText(str(o.loading_plane_factor)); self.cofClampedParts.setText(str(o.cof_clamp))
        self.numberOfShearPlanes.setValue(o.nmbr_shear_planes); self.throughHoleDiameter.setText(str(o.through_hole_diameter)); self.substDA.setText(str(o.subst_da))
        if o.method == "ECSS": self._sel(self.comboRz, o.emb_rz)
        ct = self.clampedPartsTable; self.useShimCheck.setChecked(o.use_shim != "no"); self.useShimChecked()
        if o.use_shim != "no":
            self._sel(ct.cellWidget(0, 0), o.use_shim[1]); self._sel(ct.cellWidget(0, 1), o.use_shim[0]); self._sel(ct.cellWidget(0, 2), o.temp_use_shim[0])
        while ct.rowCount() > 1: ct.removeRow(1)
        for i, cp in o.clamped_parts.items():
            if i:
                ct.selectRow(i - 1); self.addCpPressed(); ct.item(i, 0).setText(str(cp[1])); self._sel(ct.cellWidget(i, 1), cp[0])
        for i, tcp in o.temp_clamped_parts.items(): self._sel(ct.cellWidget(i, 2), tcp[0])
        for w, v in zip((self.fosY, self.fosU, self.fosSlip, self.fosGap, self.fosFit), (o.fos_y, o.fos_u, o.fos_slip, o.fos_gap, o.fos_fit)): w.setText(str(v))
        self.deltaT.setText(str(o.delta_t)); self.checkBoxVdiThermal.setChecked(o.temp_use_vdi_method != "no"); self.useShimChecked()
        self.loadsTable.setRowCount(0)
        for i, bi in enumerate(o.bolt_loads):
            self.loadsTable.insertRow(i)
            for c, v in enumerate(bi[:4]): self.loadsTable.setItem(i, c, W.QTableWidgetItem(str(v)))
        self.inputFile.setText(fname); self.outputFile.setText(fname.split(".")[0] + ".out")
        self._new_flange(o.circular_flange if o.is_circularflange() else self.zero_init_dict); self._load_rivet_setup(fname)
        self.statusbar.showMessage("Input File Opened: " + fname)
        if hasattr(self, "_undo"): self._undo_commit()                     # opening a file is one undoable step

    def readGuiInputs(self):
        g = self.gih = GuiInputHandler(); f = lambda w: float(w.text()); ct = self.clampedPartsTable
        g.project_name = self.projectName.text(); g.method = "ESAPSS" if self.radioEsaPss.isChecked() else "ECSS" if self.radioEcss.isChecked() else "VDI" if self.radioVdi.isChecked() else ""
        g.joint_type = "TBJ" if self.radioTBJ.isChecked() else "TTJ"; g.bolt, g.bolt_material = self.comboBolt.currentText(), self.comboBoltMaterial.currentText()
        g.temp_bolt_material = self.comboBoltMaterialT.currentText()
        g.cof_bolt = (f(self.cofBoltHeadMax), f(self.cofThreadMax), f(self.cofBoltHeadMin), f(self.cofThreadMin)); g.tight_torque = f(self.tightTorque)
        g.torque_tol_tight_device = self.tightTorqueTol.text() if self.tightTorqueTolCombo.currentText() == "User Input" else self.tightTorqueTolCombo.currentText()
        g.locking_mechanism = "no" if self.radioLockNo.isChecked() else "yes"
        if g.locking_mechanism == "yes": g.prevailing_torque = (f(self.Mp_min), f(self.Mp_max))
        g.loading_plane_factor, g.cof_clamp, g.nmbr_shear_planes = f(self.loadingPlaneFactor), f(self.cofClampedParts), int(self.numberOfShearPlanes.value())
        g.through_hole_diameter, g.subst_da, g.emb_rz = f(self.throughHoleDiameter), f(self.substDA), self.comboRz.currentText()
        if self.useShimCheck.isChecked():
            shim, sm, tsm = (ct.cellWidget(0, c).currentText() for c in range(3)); g.use_shim, g.temp_use_shim = (sm, shim), (tsm, shim)
            g.clamped_parts[0] = (sm, self.bolts.washers[shim].h); g.temp_clamped_parts[0] = (tsm, self.bolts.washers[shim].h)
        else: g.use_shim = g.temp_use_shim = "no"
        for r in range(1, ct.rowCount()):
            thk = float(ct.item(r, 0).text()); g.clamped_parts[r] = (ct.cellWidget(r, 1).currentText(), thk); g.temp_clamped_parts[r] = (ct.cellWidget(r, 2).currentText(), thk)
        g.fos_y, g.fos_u, g.fos_slip, g.fos_gap, g.fos_fit = (f(w) for w in (self.fosY, self.fosU, self.fosSlip, self.fosGap, self.fosFit))
        lt = self.loadsTable; g.bolt_loads = [[lt.item(r, 0).text(), *(float(lt.item(r, c).text()) for c in (1, 2, 3))] for r in range(lt.rowCount())]
        g.delta_t = f(self.deltaT); g.temp_use_vdi_method = "yes" if self.checkBoxVdiThermal.isChecked() else "no"
        g.joint_mos_type = "min" if self.radioJointMin.isChecked() else "mean"; g.circular_flange = self.w_bolted_flange.get_circular_flange_dict()

    def menuAboutBat(self):
        m = QMessageBox(); m.setIcon(QMessageBox.Information); m.setText("Bolt Analysis Tool - BAT"); m.setInformativeText("Version: v" + self.bat_version)
        m.setWindowTitle("About BAT Info"); m.setDetailedText("Author: Michael Sams\nProject: https://github.com/misams/BAT"); m.exec_()

    def menuBatHelp(self): webbrowser.open_new(os.path.join(Path(self.ui_dir).parents[1], "doc/BAT_doc/LaTex/BAT_UserManual.pdf"))
    def menuBoltedFlange(self, _=False): self.w_bolted_flange.setWindowModality(Qt.ApplicationModal); self.w_bolted_flange.show()


# ============================== ENTRY POINT ==============================
def run_laminate_bearing(a):
    """--laminate_bearing: composite bearing margins straight from a BDF, no GUI.

    Only the composite bearing check runs: MS = Fbru / (P / (D * t)) - 1.  Fbru is taken from
    --fbru MID=MPa, because no Nastran card holds a bearing allowable; a laminate without one is
    reported SKIPPED rather than guessed."""
    mids = {}
    for spec in a.fbru:
        mid, _, val = str(spec).partition("=")
        m, v = _int(mid), _real(val)
        if m is None or v is None or v <= 0:
            print("# ERROR: --fbru wants MID=MPa with a positive allowable, got %r" % spec); return
        mids[m] = dict(Fbru=v)
    try:
        fx, _, fy = a.rivet_force.partition(",")
        fx, fy = float(fx), float(fy or 0.0)
    except ValueError:
        print("# ERROR: --rivet_force wants FX,FY, e.g. 1000,0"); return
    try:
        model = pnl.read_model(a.laminate_bearing)
        fast = pnl.fasteners(model)
        if not fast:
            print("# ERROR: no rivet element with a diameter in %s" % a.laminate_bearing); return
        res, lams, warn = pnl.analyse(model, [(eid, "typed", fx, fy) for eid in fast], mid_allowables=mids,
                                      estimate_fbru=a.clt, criterion=a.criterion)
    except pnl.LaminateError as e:
        print("# ERROR: " + str(e)); logging.error("laminate bearing: " + str(e)); return
    print(pnl.text_report(res, lams, warn))
    if a.Output:
        pnl.write_csv(a.Output, res, lams, warn)
        print("Written: " + a.Output)


def run_predict_fasteners(a):
    """--predict_fasteners: laminate strength of every PCOMP (CLT, first-ply failure) and, for --pid,
    how many fasteners carry --load into it (five laminate modes + fastener shear)."""
    try:
        model = pnl.read_model(a.predict_fasteners)
        lams = pnl.laminates(model)
    except pnl.LaminateError as e:
        print("# ERROR: " + str(e)); return
    phi = None if a.phi is None else float(a.phi)
    print("\n Laminate strength from the plies (CLT, %s, %s):" % (a.criterion, "worst direction" if phi is None else "load at %g deg" % phi))
    strengths = {}
    for pid, lc in sorted(lams.items()):
        try:
            strengths[pid] = lc.strength(a.criterion, phi)
            print("   PID %-6d %s" % (pid, strengths[pid].describe()))
        except pnl.LaminateError as e:
            print("   PID %-6d no strength: %s" % (pid, e))
    if a.pid is None:
        print("\n Give --pid, --load and --dia to predict the fastener count."); return
    if a.pid not in strengths:
        print("# ERROR: PID %s has no laminate strength (see above)" % a.pid); return
    ls = strengths[a.pid]
    try:
        pr = lstr.predict_fasteners(a.load, a.dia, lams[a.pid].t_bearing, ls.S, fbru=a.fbru_value, fsu=a.fsu,
                                    n_planes=a.planes, pitch=a.pitch, edge=a.edge, fos=a.fos, ff=a.ff, ms_min=MS_MIN)
    except lstr.StrengthError as e:
        print("# ERROR: " + str(e)); return
    print(lstr.prediction_report(pr, ls))


def run_rivets_needed(a):
    """--rivets_needed: how many rivets (BEARING ONLY) carry a total load into one laminate.

    A pure hand calc - no BDF, no model - so it answers the sizing question on its own: given a
    total load, a rivet diameter and a laminate's bearing allowable, how many rivets does the
    laminate need so none of them is overstressed in bearing. Fbru is always typed in, as
    everywhere else in this tool: it is never estimated."""
    parts = str(a.rivets_needed).split(",")
    if len(parts) < 4:
        print("# ERROR: --rivets_needed wants P,D,T,FBRU[,FOS,FF,MS_MIN]"); return
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        print("# ERROR: --rivets_needed wants numbers: P,D,T,FBRU[,FOS,FF,MS_MIN], got %r" % a.rivets_needed); return
    p_total, dia, t, fbru = vals[0], vals[1], vals[2], vals[3]
    fos = vals[4] if len(vals) > 4 else 1.5
    ff = vals[5] if len(vals) > 5 else 1.15
    ms_min = vals[6] if len(vals) > 6 else None
    try:
        rs = pnl.required_rivet_count(p_total, dia, t, fbru, fos=fos, fitting_factor=ff, ms_min=ms_min)
    except pnl.LaminateError as e:
        print("# ERROR: " + str(e)); logging.error("rivets needed: " + str(e)); return
    print(pnl.sizing_report(rs))


def main():
    wd = os.path.dirname(os.path.realpath(__file__)); print("BAT home directory: " + wd)
    logging.basicConfig(filename=wd + "/bat.log", filemode="w", format="%(asctime)s %(levelname)-8s %(message)s", level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")
    logging.info("BAT run started, version " + __version__)
    ap = argparse.ArgumentParser(description="Bolt Analysis Tool (BAT)")
    ap.add_argument("-i", "--Input", default=wd + "/input_test_1.inp"); ap.add_argument("-o", "--Output")
    ap.add_argument("--config", default=wd + "/config/bat.ini"); ap.add_argument("--gui", action="store_true", help="GUI (default)")
    ap.add_argument("--cli", action="store_true", help="command-line mode: read -i and print results")
    ap.add_argument("--torque_table", action="store_true"); ap.add_argument("--thread_pull_out", action="store_true")
    ap.add_argument("--laminate_bearing", metavar="MODEL.BDF",
                    help="composite bearing MOS at the rivet holes: read the PCOMP / PCOMPG cards of this BDF with "
                         "pyNastran and print MS = Fbru/(P/(D*t))-1 for every rivet on a laminate")
    ap.add_argument("--fbru", metavar="MID=MPa", action="append", default=[],
                    help="laminate bearing allowable for a ply material, e.g. --fbru 10=700 (repeatable). "
                         "No Nastran card carries one, so a laminate without it is reported SKIPPED.")
    ap.add_argument("--rivet_force", metavar="FX,FY", default="1000,0",
                    help="shear force applied to every rivet for --laminate_bearing (default 1000,0)")
    ap.add_argument("--rivets_needed", metavar="P,D,T,FBRU[,FOS,FF,MS_MIN]",
                    help="BEARING ONLY, no BDF needed: how many rivets of diameter D [mm] are needed so a total "
                         "limit load P [N] into a laminate of bearing thickness T [mm] and allowable FBRU [MPa] "
                         "(always typed in - never estimated) meets the margin. FOS, FF default to 1.5, 1.15; "
                         "MS_MIN defaults to 0 (or the saved 'Minimum MS' setting).")
    ap.add_argument("--clt", action="store_true",
                    help="--laminate_bearing: a laminate with no --fbru uses its CLT first-ply S_xxC as an ESTIMATED Fbru")
    ap.add_argument("--criterion", default="Max stress", choices=list(lstr.CRITERIA), help="ply failure criterion for the laminate strength")
    ap.add_argument("--predict_fasteners", metavar="MODEL.BDF",
                    help="laminate strength (CLT) of every PCOMP; with --pid --load --dia also the number of fasteners needed")
    ap.add_argument("--pid", type=int, help="laminate PID for --predict_fasteners")
    ap.add_argument("--load", type=float, default=0.0, help="total LIMIT load [N] for --predict_fasteners")
    ap.add_argument("--dia", type=float, default=4.8, help="fastener diameter [mm] (default 4.8)")
    ap.add_argument("--pitch", type=float, help="fastener pitch [mm] (default 4 D)")
    ap.add_argument("--edge", type=float, help="edge distance [mm] (default 3 D)")
    ap.add_argument("--fsu", type=float, help="fastener shear strength Fsu [MPa]; omitted = fastener shear not sized")
    ap.add_argument("--planes", type=int, default=1, help="fastener shear planes (default 1)")
    ap.add_argument("--fbru_value", type=float, help="bearing allowable [MPa]; omitted = laminate S_xxC estimate")
    ap.add_argument("--phi", type=float, help="load direction [deg] in the laminate axes; omitted = worst direction")
    ap.add_argument("--fos", type=float, default=1.5, help="factor of safety (default 1.5)")
    ap.add_argument("--ff", type=float, default=1.15, help="fitting factor (default 1.15)")
    ap.add_argument("--version", action="version", version="BAT " + __version__)
    a = ap.parse_args(); out_file = a.Output or a.Input.split(".")[0] + ".out"
    try:
        cfg = configparser.ConfigParser()
        with open(a.config) as fh: cfg.read_file(fh)
        P = cfg["PATHS"]; db_dir = wd + "/db" if P["db_dir"] == "DEFAULT" else os.path.abspath(wd + "/db")
        ui_dir = wd + "/src/gui" if P["ui_dir"] == "DEFAULT" else os.path.abspath(wd + "/src/gui"); inp_dir = wd if P["inp_dir"] == "DEFAULT" else os.path.abspath(wd)
        pics = wd + "/doc/BAT_info" if P["info_pic_path"] == "DEFAULT" else os.path.abspath(wd + "/doc/BAT_info")
        print("BAT config: %s | DB: %s | UI: %s | pics: %s" % (a.config, db_dir, ui_dir, pics))
        materials, bolts = mat.MaterialManager(db_dir + "/materials.mat"), bm.BoltManager(db_dir)
        if a.gui or not (a.cli or a.torque_table or a.thread_pull_out or a.laminate_bearing or a.rivets_needed or a.predict_fasteners):
            app = QtWidgets.QApplication(sys.argv); apply_theme(app, *load_saved_theme(), save=False)
            install_wheel_guard(app)            # scrolling the page must not edit a dropdown
            win = Ui(ui_dir, materials, bolts, inp_dir, __version__, pics); win.showMaximized(); sys.exit(app.exec_())
        elif a.rivets_needed: run_rivets_needed(a)
        elif a.predict_fasteners: run_predict_fasteners(a)
        elif a.laminate_bearing: run_laminate_bearing(a)
        elif a.torque_table: torque_table.TorqueTable(materials, bolts)
        elif a.thread_pull_out: thread_pull_out.ThreadPullOut(materials, bolts)
        else:
            f = fp.InputFileParser(a.Input, bolts); cls = {"ESAPSS": esapss.EsaPss, "ECSS": ecss.Ecss}.get(f.method)
            cls(f, materials, bolts, __version__).print_results(out_file, True, 0) if cls else print("# ERROR: analysis method not implemented.")
    except (ex.Error, ValueError, IndexError, FileNotFoundError, KeyError) as e:
        print("# ERROR --> see bat.log: " + str(e)); logging.error("BAT terminated: " + str(e))
    finally:
        print("# END of BAT analysis"); logging.info("BAT run finished")


if __name__ == "__main__":
    main()