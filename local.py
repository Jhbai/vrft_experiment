"""Offline PyQt5 desktop simulator for Dual-Side Acid-Base pH Gap Control & IV-VRFT.

Purpose:
    Allows basic local simulation testing without any HTTP server, sockets,
    network communication, or real online data connectors.

Reuses the exact core modules unchanged:
    - plant_env.py
    - pid_controller.py
    - vrft_tuner.py

Run:
    python local.py
"""

from __future__ import annotations

import math
import random
import sys
from typing import Any

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pid_controller import (
    DualClosedLoopRunner,
    DualGapPIDController,
    GapControllerConfig,
    PIDConfig,
    compute_gap_kpis,
)
from plant_env import (
    ProcessGymEnv,
    build_comparison_profile,
    default_initial_dual_pid,
    generate_closed_loop_data,
)
from vrft_tuner import DualVRFTResult, DualVRFTTuner


DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Microsoft JhengHei", "Segoe UI", sans-serif;
    font-size: 12px;
}
QScrollArea { border: none; background-color: #0b1120; }
QGroupBox {
    background-color: #111a2e;
    border: 1px solid #243354;
    border-radius: 9px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #cbd5e1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #93c5fd;
}
QFrame#SideAcid {
    background-color: #0d1526;
    border: 1px solid rgba(251, 113, 133, 0.55);
    border-radius: 8px;
}
QFrame#SideBase {
    background-color: #0d1526;
    border: 1px solid rgba(96, 165, 250, 0.55);
    border-radius: 8px;
}
QFrame#KpiCard {
    background-color: #111a2e;
    border: 1px solid #243354;
    border-radius: 8px;
}
QFrame#PipeCard {
    background-color: #111a2e;
    border: 1px solid #243354;
    border-radius: 8px;
}
QLineEdit, QDoubleSpinBox {
    background-color: #0d1526;
    border: 1px solid #243354;
    border-radius: 5px;
    padding: 3px 5px;
    color: #e2e8f0;
}
QPushButton {
    background-color: #16223b;
    border: 1px solid #243354;
    border-radius: 6px;
    padding: 6px 9px;
    color: #e2e8f0;
    font-weight: 600;
}
QPushButton:hover:enabled { background-color: #1d2d4e; border-color: #4b6496; }
QPushButton:disabled { color: #64748b; background-color: #0f172a; }
QPushButton#BtnPrimary { background-color: #2563eb; border-color: #60a5fa; color: #ffffff; }
QPushButton#BtnPrimary:hover { background-color: #1d4ed8; }
QPushButton#BtnEmerald { background-color: rgba(52, 211, 153, 0.22); border-color: #34d399; color: #a7f3d0; }
QPushButton#BtnEmerald:hover { background-color: rgba(52, 211, 153, 0.34); }
QPushButton#BtnAcid { background-color: rgba(251, 113, 133, 0.20); border-color: #fb7185; color: #fecdd3; }
QPushButton#BtnBase { background-color: rgba(96, 165, 250, 0.20); border-color: #60a5fa; color: #bfdbfe; }
QPushButton#BtnAmber { background-color: rgba(251, 191, 36, 0.22); border-color: #fbbf24; color: #fde68a; }
QPushButton:checked { background-color: rgba(56, 189, 248, 0.28); border-color: #38bdf8; color: #ffffff; }
QTabWidget::pane { border: 1px solid #243354; border-radius: 8px; background-color: #0b1120; padding: 6px; }
QTabBar::tab {
    background-color: #111a2e;
    border: 1px solid #243354;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 14px;
    margin-right: 4px;
    color: #94a3b8;
    font-weight: 600;
}
QTabBar::tab:selected { background-color: rgba(56, 189, 248, 0.18); border-color: #38bdf8; color: #ffffff; }
QTableWidget {
    background-color: #0d1526;
    border: 1px solid #243354;
    gridline-color: #1e293b;
    color: #e2e8f0;
}
QHeaderView::section {
    background-color: #16223b;
    color: #cbd5e1;
    border: 1px solid #243354;
    padding: 4px;
    font-weight: 600;
}
QSlider::groove:horizontal { height: 5px; background: #1e293b; border-radius: 3px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #38bdf8; }
"""


class TelemetryChartWidget(QWidget):
    """Lightweight HiDPI QPainter time-series chart matching index.html visuals."""

    def __init__(self, title: str = "", min_height: int = 145) -> None:
        super().__init__()
        self.title = title
        self.subtitle = ""
        self.x: list[float] = []
        self.series: list[dict[str, Any]] = []
        self.h_lines: list[dict[str, Any]] = []
        self.h_band: tuple[float, float, QColor] | None = None
        self.highlights: list[dict[str, Any]] = []
        self.sat_mask: list[bool] | None = None
        self.zero_line: bool = False
        self.y_min: float | None = None
        self.y_max: float | None = None
        self.min_span: float = 2.0
        self.setMinimumHeight(min_height)

    def set_data(
        self,
        *,
        x: list[float],
        series: list[dict[str, Any]],
        h_lines: list[dict[str, Any]] | None = None,
        h_band: tuple[float, float, str] | None = None,
        highlights: list[dict[str, Any]] | None = None,
        sat_mask: list[bool] | None = None,
        zero_line: bool = False,
        y_min: float | None = None,
        y_max: float | None = None,
        min_span: float = 2.0,
        subtitle: str = "",
    ) -> None:
        self.x = x
        self.series = series
        self.h_lines = h_lines or []
        self.h_band = (
            (float(h_band[0]), float(h_band[1]), QColor(h_band[2]))
            if h_band is not None
            else None
        )
        self.highlights = highlights or []
        self.sat_mask = sat_mask
        self.zero_line = zero_line
        self.y_min = y_min
        self.y_max = y_max
        self.min_span = min_span
        self.subtitle = subtitle
        self.update()

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        w = self.width()
        h = self.height()

        # Card background
        p.setPen(QPen(QColor("#243354"), 1))
        p.setBrush(QColor("#111a2e"))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 8, 8)

        # Title + inline legend
        title_font = QFont("Microsoft JhengHei", 9, QFont.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor("#e2e8f0"))
        p.drawText(10, 18, self.title)

        small_font = QFont("Segoe UI", 8)
        p.setFont(small_font)
        leg_x = w - 12
        for s in reversed(self.series):
            lbl = s.get("label", "")
            if not lbl:
                continue
            tw = p.fontMetrics().horizontalAdvance(lbl)
            leg_x -= tw
            p.setPen(QColor("#cbd5e1"))
            p.drawText(leg_x, 18, lbl)
            leg_x -= 15
            pen = QPen(QColor(s["color"]), 2.0)
            if s.get("dashed"):
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.drawLine(leg_x, 14, leg_x + 11, 14)
            leg_x -= 10
        if self.subtitle:
            p.setPen(QColor("#94a3b8"))
            p.drawText(10, 31, self.subtitle)

        pad_l, pad_r, pad_t, pad_b = 46, 12, (36 if self.subtitle else 26), 22
        plot_w = max(10, w - pad_l - pad_r)
        plot_h = max(10, h - pad_t - pad_b)

        p.fillRect(pad_l, pad_t, plot_w, plot_h, QColor("#0d1526"))

        x_arr = self.x
        if len(x_arr) >= 2:
            x_min, x_max = x_arr[0], x_arr[-1]
            if x_max <= x_min:
                x_max = x_min + 1.0
        elif len(x_arr) == 1:
            x_min = max(0.0, x_arr[0] - 5.0)
            x_max = x_arr[0] + 5.0
        else:
            x_min, x_max = 0.0, 10.0

        y_lo = self.y_min if self.y_min is not None else float("inf")
        y_hi = self.y_max if self.y_max is not None else float("-inf")
        if self.y_min is None or self.y_max is None:
            for s in self.series:
                for v in s["data"]:
                    if math.isfinite(v):
                        if self.y_min is None and v < y_lo:
                            y_lo = v
                        if self.y_max is None and v > y_hi:
                            y_hi = v
            for hl in self.h_lines:
                hv = float(hl["y"])
                if self.y_min is None and hv < y_lo:
                    y_lo = hv
                if self.y_max is None and hv > y_hi:
                    y_hi = hv
            if self.h_band is not None:
                if self.y_min is None and self.h_band[0] < y_lo:
                    y_lo = self.h_band[0]
                if self.y_max is None and self.h_band[1] > y_hi:
                    y_hi = self.h_band[1]
            if not math.isfinite(y_lo) or not math.isfinite(y_hi):
                y_lo, y_hi = 0.0, 14.0
            span = max(y_hi - y_lo, self.min_span)
            if self.y_min is None:
                y_lo -= span * 0.14
            if self.y_max is None:
                y_hi += span * 0.14
        if y_hi <= y_lo:
            y_hi = y_lo + 1.0

        def to_x(xv: float) -> float:
            return pad_l + ((xv - x_min) / (x_max - x_min)) * plot_w

        def to_y(yv: float) -> float:
            return pad_t + plot_h - ((yv - y_lo) / (y_hi - y_lo)) * plot_h

        # Grid + ticks
        grid_pen = QPen(QColor(148, 163, 184, 34), 1)
        p.setFont(small_font)
        for i in range(5):
            yv = y_lo + (i / 4.0) * (y_hi - y_lo)
            py = int(round(to_y(yv)))
            p.setPen(grid_pen)
            p.drawLine(pad_l, py, pad_l + plot_w, py)
            p.setPen(QColor("#94a3b8"))
            txt = f"{yv:.1f}" if abs(yv) >= 10 else f"{yv:.2f}"
            p.drawText(2, py - 6, pad_l - 6, 12, Qt.AlignRight | Qt.AlignVCenter, txt)

        for i in range(6):
            xv = x_min + (i / 5.0) * (x_max - x_min)
            px = int(round(to_x(xv)))
            p.setPen(grid_pen)
            p.drawLine(px, pad_t, px, pad_t + plot_h)
            p.setPen(QColor("#94a3b8"))
            p.drawText(px - 22, pad_t + plot_h + 3, 44, 15, Qt.AlignCenter, f"{xv:.0f}s")

        # Clip inside plot area
        p.save()
        p.setClipRect(pad_l, pad_t, plot_w, plot_h)

        # Horizontal deadband
        if self.h_band is not None:
            lo_b, hi_b, col_b = self.h_band
            py_hi = to_y(hi_b)
            py_lo = to_y(lo_b)
            p.fillRect(int(pad_l), int(py_hi), int(plot_w), max(0, int(py_lo - py_hi)), col_b)

        # Vertical PE window highlights
        if x_arr:
            for hl in self.highlights:
                px1 = max(float(pad_l), to_x(float(hl["start"])))
                px2 = min(float(pad_l + plot_w), to_x(float(hl["end"])))
                if px2 > px1:
                    p.fillRect(int(px1), pad_t, int(px2 - px1), plot_h, QColor(hl["fill"]))
                    pen = QPen(QColor(hl["stroke"]), 1.2, Qt.DashLine)
                    p.setPen(pen)
                    p.drawLine(int(px1), pad_t, int(px1), pad_t + plot_h)
                    p.drawLine(int(px2), pad_t, int(px2), pad_t + plot_h)

        # Saturation mask
        if self.sat_mask and len(self.sat_mask) == len(x_arr) and len(x_arr) >= 2:
            step_px = max(2.0, plot_w / float(len(x_arr)))
            sat_col = QColor(251, 191, 36, 42)
            for k, sat in enumerate(self.sat_mask):
                if sat:
                    px = to_x(x_arr[k])
                    p.fillRect(int(px - step_px * 0.5), pad_t, int(step_px), plot_h, sat_col)

        # Zero line
        if self.zero_line and y_lo < 0.0 < y_hi:
            py0 = int(round(to_y(0.0)))
            p.setPen(QPen(QColor(226, 232, 240, 70), 1))
            p.drawLine(pad_l, py0, pad_l + plot_w, py0)

        # Horizontal reference lines
        for hl in self.h_lines:
            py = to_y(float(hl["y"]))
            pen = QPen(QColor(hl["color"]), 1.4, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(pad_l, int(py), pad_l + plot_w, int(py))
            lbl = hl.get("label", "")
            if lbl:
                p.setPen(QColor(hl["color"]))
                p.drawText(pad_l + 6, int(py) - 3, lbl)

        # Curves
        for s in self.series:
            arr = s["data"]
            n_pts = min(len(arr), len(x_arr))
            if n_pts < 2:
                continue
            pen = QPen(QColor(s["color"]), float(s.get("width", 2.0)))
            if s.get("dashed"):
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            prev_pt: tuple[float, float] | None = None
            for k in range(n_pts):
                v = arr[k]
                if not math.isfinite(v):
                    prev_pt = None
                    continue
                cur = (to_x(x_arr[k]), to_y(v))
                if prev_pt is not None:
                    p.drawLine(int(prev_pt[0]), int(prev_pt[1]), int(cur[0]), int(cur[1]))
                prev_pt = cur

        p.restore()

        p.setPen(QPen(QColor("#243354"), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(pad_l, pad_t, plot_w, plot_h)
        p.end()


def _make_spin(lo: float, hi: float, val: float, step: float, decimals: int = 2) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    sb.setDecimals(decimals)
    sb.setValue(val)
    return sb


class LocalVRFTWindow(QMainWindow):
    """Standalone offline PyQt5 simulator reusing core VRFT/PID/Plant modules."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("雙邊酸鹼 pH Gap Control — 離線 PyQt5 模擬測試工具 (local.py)")
        self.resize(1460, 920)
        self.setStyleSheet(DARK_QSS)

        self.dt: float = 0.5
        self.plant_seed: int = 42
        self.env: ProcessGymEnv = ProcessGymEnv(seed=self.plant_seed, dt=self.dt, noise_std=0.03)
        self.initial_pid_cfg: dict[str, Any] = default_initial_dual_pid(dt=self.dt)
        self.vrft_result: DualVRFTResult | None = None
        self.training_data: dict[str, Any] | None = None
        self.comparison: dict[str, Any] | None = None
        self._tuner = DualVRFTTuner(deriv_filter_alpha=0.5, d_reg_weight=0.15)

        self.live_mode: str = "initial_pid"
        self.live_speed: int = 1
        self.live_controller: DualGapPIDController = self._make_dual_controller(
            self.initial_pid_cfg["acid"],
            self.initial_pid_cfg["base"],
            self.initial_pid_cfg["sp_acid"],
            self.initial_pid_cfg["sp_base"],
        )
        self.current_y: float = 7.0
        self.last_ua: float = 0.0
        self.last_ub: float = 0.0
        self.live_acid_area: float = 0.0
        self.live_base_area: float = 0.0
        self.pending_disturbance: float = 0.0
        self.max_live_points: int = 260
        self.live_hist: dict[str, list[Any]] = self._empty_live_hist()
        self.reveal_visible: bool = False

        self.timer = QTimer(self)
        self.timer.setInterval(160)
        self.timer.timeout.connect(self._on_tick)

        self._build_ui()
        self.create_new_plant(seed=None)

    def _empty_live_hist(self) -> dict[str, list[Any]]:
        return {
            "t": [], "y": [], "spa": [], "spb": [],
            "ua": [], "ub": [], "ua_del": [], "ub_del": [],
            "d": [], "sat_a": [], "sat_b": [],
            "area_a": [], "area_b": [], "area_tot": [],
        }

    def _make_dual_controller(
        self,
        acid_cfg: dict[str, Any],
        base_cfg: dict[str, Any],
        sp_acid: float = 7.5,
        sp_base: float = 6.5,
    ) -> DualGapPIDController:
        return DualGapPIDController(
            GapControllerConfig(
                acid=PIDConfig(
                    kp=float(acid_cfg["kp"]),
                    ki=float(acid_cfg["ki"]),
                    kd=float(acid_cfg["kd"]),
                    dt=self.dt,
                    output_low_limit=float(acid_cfg.get("output_low_limit", 0.0)),
                    output_high_limit=float(acid_cfg.get("output_high_limit", 100.0)),
                    deriv_filter_alpha=float(acid_cfg.get("deriv_filter_alpha", 0.5)),
                ),
                base=PIDConfig(
                    kp=float(base_cfg["kp"]),
                    ki=float(base_cfg["ki"]),
                    kd=float(base_cfg["kd"]),
                    dt=self.dt,
                    output_low_limit=float(base_cfg.get("output_low_limit", 0.0)),
                    output_high_limit=float(base_cfg.get("output_high_limit", 100.0)),
                    deriv_filter_alpha=float(base_cfg.get("deriv_filter_alpha", 0.5)),
                ),
                sp_acid=float(sp_acid),
                sp_base=float(sp_base),
            )
        )

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        t_lbl = QLabel("雙邊酸鹼 pH Gap Control — 離線 PyQt5 模擬測試平台 (local.py)")
        t_lbl.setStyleSheet("font-size: 16px; font-weight: 700; color: #f8fafc;")
        s_lbl = QLabel("純本地模擬測試模式 · 無需 HTTP / 網路通訊 · 不連接真實線上資料 · 直接呼叫 plant_env / pid_controller / vrft_tuner")
        s_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
        title_box.addWidget(t_lbl)
        title_box.addWidget(s_lbl)
        hdr.addLayout(title_box, 1)

        self.status_badge = QLabel("Offline Sim · Ready")
        self.status_badge.setStyleSheet(
            "background: rgba(52, 211, 153, 0.16); border: 1px solid #34d399; "
            "color: #a7f3d0; border-radius: 12px; padding: 4px 12px; font-weight: 600;"
        )
        hdr.addWidget(self.status_badge)
        outer.addLayout(hdr)

        # Main split
        body = QHBoxLayout()
        body.setSpacing(10)
        outer.addLayout(body, 1)

        # Left scrollable sidebar
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(430)
        side_w = QWidget()
        side = QVBoxLayout(side_w)
        side.setContentsMargins(2, 0, 6, 0)
        side.setSpacing(8)
        scroll.setWidget(side_w)
        body.addWidget(scroll)

        self._build_plant_group(side)
        self._build_vrft_group(side)
        self._build_live_group(side)
        side.addStretch(1)

        # Right 3-tab visualization area
        self.tabs = QTabWidget()
        body.addWidget(self.tabs, 1)
        self._build_tab_live()
        self._build_tab_compare()
        self._build_tab_training()

    def _build_plant_group(self, parent: QVBoxLayout) -> None:
        gb = QGroupBox("1. 雙邊未知 pH 反應模型 (plant_env.py)")
        lay = QVBoxLayout(gb)
        r1 = QHBoxLayout()
        self.edit_seed = QLineEdit()
        self.edit_seed.setPlaceholderText("Seed (留空=隨機)")
        self.edit_seed.setMaximumWidth(130)
        self.btn_new_plant = QPushButton("產生雙邊模型")
        self.btn_new_plant.setObjectName("BtnPrimary")
        self.btn_new_plant.clicked.connect(self._on_new_plant_clicked)
        r1.addWidget(self.edit_seed)
        r1.addWidget(self.btn_new_plant, 1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.btn_collect = QPushButton("重新擷取閉迴路資料")
        self.btn_collect.clicked.connect(self._on_collect_clicked)
        self.btn_reveal = QPushButton("顯示真實參數")
        self.btn_reveal.clicked.connect(self._on_reveal_clicked)
        r2.addWidget(self.btn_collect, 1)
        r2.addWidget(self.btn_reveal)
        lay.addLayout(r2)

        self.lbl_reveal = QLabel("")
        self.lbl_reveal.setWordWrap(True)
        self.lbl_reveal.setVisible(False)
        self.lbl_reveal.setStyleSheet(
            "background: rgba(167,139,250,0.12); border: 1px dashed #a78bfa; "
            "border-radius: 6px; padding: 6px; color: #ddd6fe; font-size: 11px;"
        )
        lay.addWidget(self.lbl_reveal)
        parent.addWidget(gb)

    def _build_vrft_group(self, parent: QVBoxLayout) -> None:
        gb = QGroupBox("2. 雙邊 VRFT 參數最佳化 (vrft_tuner.py)")
        lay = QVBoxLayout(gb)

        opt_row = QHBoxLayout()
        self.chk_pe = QCheckBox("自動尋找 PE 區段")
        self.chk_pe.setChecked(True)
        self.chk_auto_taum = QCheckBox("Auto τm")
        self.chk_auto_taum.setChecked(True)
        self.chk_auto_taum.toggled.connect(lambda c: self.sb_taum.setEnabled(not c))
        self.sb_taum = _make_spin(1.5, 30.0, 6.0, 0.5, 1)
        self.sb_taum.setEnabled(False)
        self.sb_taum.setMaximumWidth(64)
        opt_row.addWidget(self.chk_pe)
        opt_row.addStretch(1)
        opt_row.addWidget(self.chk_auto_taum)
        opt_row.addWidget(self.sb_taum)
        lay.addLayout(opt_row)

        mu_row = QHBoxLayout()
        self.chk_auto_mu = QCheckBox("Auto PD μ (依 τ/θ 安全推導)")
        self.chk_auto_mu.setChecked(True)
        self.chk_auto_mu.toggled.connect(lambda c: self.sb_mu.setEnabled(not c))
        self.sb_mu = _make_spin(0.35, 0.90, 0.72, 0.02, 2)
        self.sb_mu.setEnabled(False)
        self.sb_mu.setMaximumWidth(64)
        mu_row.addWidget(self.chk_auto_mu)
        mu_row.addStretch(1)
        mu_row.addWidget(QLabel("μ:"))
        mu_row.addWidget(self.sb_mu)
        lay.addLayout(mu_row)

        sides = QHBoxLayout()
        sides.setSpacing(6)

        # Acid panel
        acid_f = QFrame()
        acid_f.setObjectName("SideAcid")
        al = QVBoxLayout(acid_f)
        al.setContentsMargins(7, 7, 7, 7)
        ah = QHBoxLayout()
        a_title = QLabel("酸端 Acid (ua ↓pH)")
        a_title.setStyleSheet("color: #fb7185; font-weight: 700;")
        self.chk_ia = QCheckBox("積分(I)")
        self.chk_ia.toggled.connect(lambda c: self.lbl_mode_a.setText("PID" if c else "PD(D開)"))
        self.lbl_mode_a = QLabel("PD(D開)")
        self.lbl_mode_a.setStyleSheet("color:#fecdd3; font-size:10px;")
        ah.addWidget(a_title)
        ah.addStretch(1)
        ah.addWidget(self.lbl_mode_a)
        al.addLayout(ah)
        al.addWidget(self.chk_ia)

        ag = QGridLayout()
        ag.setSpacing(3)
        ag.addWidget(QLabel(""), 0, 0)
        ag.addWidget(QLabel("Low"), 0, 1)
        ag.addWidget(QLabel("High"), 0, 2)
        self.b_akp_lo, self.b_akp_hi = _make_spin(0, 100, 0, 0.5, 1), _make_spin(0, 100, 30, 1, 1)
        self.b_aki_lo, self.b_aki_hi = _make_spin(0, 20, 0, 0.05, 2), _make_spin(0, 20, 3, 0.1, 2)
        self.b_akd_lo, self.b_akd_hi = _make_spin(0, 50, 0, 0.2, 1), _make_spin(0, 50, 10, 0.5, 1)
        self.b_ahl_lo, self.b_ahl_hi = _make_spin(10, 100, 40, 1, 0), _make_spin(10, 100, 100, 1, 0)
        for r_i, (nm, lo_w, hi_w) in enumerate([
            ("aKp", self.b_akp_lo, self.b_akp_hi),
            ("aKi", self.b_aki_lo, self.b_aki_hi),
            ("aKd", self.b_akd_lo, self.b_akd_hi),
            ("aHL", self.b_ahl_lo, self.b_ahl_hi),
        ], 1):
            ag.addWidget(QLabel(nm), r_i, 0)
            ag.addWidget(lo_w, r_i, 1)
            ag.addWidget(hi_w, r_i, 2)
        al.addLayout(ag)
        self.lbl_res_a = QLabel("Kp: - | Ki: -\nKd: - | HL: -")
        self.lbl_res_a.setStyleSheet("color: #fecdd3; font-size: 11px;")
        self.lbl_diag_a = QLabel("Delay: - | K̂: -\nR²: - | PE: -")
        self.lbl_diag_a.setWordWrap(True)
        self.lbl_diag_a.setStyleSheet("color: #94a3b8; font-size: 10.5px;")
        al.addWidget(self.lbl_res_a)
        al.addWidget(self.lbl_diag_a)

        # Base panel
        base_f = QFrame()
        base_f.setObjectName("SideBase")
        bl = QVBoxLayout(base_f)
        bl.setContentsMargins(7, 7, 7, 7)
        bh = QHBoxLayout()
        b_title = QLabel("鹼端 Base (ub ↑pH)")
        b_title.setStyleSheet("color: #60a5fa; font-weight: 700;")
        self.chk_ib = QCheckBox("積分(I)")
        self.chk_ib.toggled.connect(lambda c: self.lbl_mode_b.setText("PID" if c else "PD(D開)"))
        self.lbl_mode_b = QLabel("PD(D開)")
        self.lbl_mode_b.setStyleSheet("color:#bfdbfe; font-size:10px;")
        bh.addWidget(b_title)
        bh.addStretch(1)
        bh.addWidget(self.lbl_mode_b)
        bl.addLayout(bh)
        bl.addWidget(self.chk_ib)

        bg = QGridLayout()
        bg.setSpacing(3)
        bg.addWidget(QLabel(""), 0, 0)
        bg.addWidget(QLabel("Low"), 0, 1)
        bg.addWidget(QLabel("High"), 0, 2)
        self.b_bkp_lo, self.b_bkp_hi = _make_spin(0, 100, 0, 0.5, 1), _make_spin(0, 100, 30, 1, 1)
        self.b_bki_lo, self.b_bki_hi = _make_spin(0, 20, 0, 0.05, 2), _make_spin(0, 20, 3, 0.1, 2)
        self.b_bkd_lo, self.b_bkd_hi = _make_spin(0, 50, 0, 0.2, 1), _make_spin(0, 50, 10, 0.5, 1)
        self.b_bhl_lo, self.b_bhl_hi = _make_spin(10, 100, 40, 1, 0), _make_spin(10, 100, 100, 1, 0)
        for r_i, (nm, lo_w, hi_w) in enumerate([
            ("bKp", self.b_bkp_lo, self.b_bkp_hi),
            ("bKi", self.b_bki_lo, self.b_bki_hi),
            ("bKd", self.b_bkd_lo, self.b_bkd_hi),
            ("bHL", self.b_bhl_lo, self.b_bhl_hi),
        ], 1):
            bg.addWidget(QLabel(nm), r_i, 0)
            bg.addWidget(lo_w, r_i, 1)
            bg.addWidget(hi_w, r_i, 2)
        bl.addLayout(bg)
        self.lbl_res_b = QLabel("Kp: - | Ki: -\nKd: - | HL: -")
        self.lbl_res_b.setStyleSheet("color: #bfdbfe; font-size: 11px;")
        self.lbl_diag_b = QLabel("Delay: - | K̂: -\nR²: - | PE: -")
        self.lbl_diag_b.setWordWrap(True)
        self.lbl_diag_b.setStyleSheet("color: #94a3b8; font-size: 10.5px;")
        bl.addWidget(self.lbl_res_b)
        bl.addWidget(self.lbl_diag_b)

        sides.addWidget(acid_f, 1)
        sides.addWidget(base_f, 1)
        lay.addLayout(sides)

        self.btn_tune = QPushButton("執行雙邊 VRFT 最佳化")
        self.btn_tune.setObjectName("BtnEmerald")
        self.btn_tune.clicked.connect(self.run_vrft)
        lay.addWidget(self.btn_tune)
        parent.addWidget(gb)

    def _build_live_group(self, parent: QVBoxLayout) -> None:
        gb = QGroupBox("3. 即時 Gap Control 模擬 (pid_controller.py)")
        lay = QVBoxLayout(gb)

        # Modes
        mode_row = QHBoxLayout()
        self.mode_grp = QButtonGroup(self)
        self.btn_mode_open = QPushButton("開迴路手動")
        self.btn_mode_init = QPushButton("調整前 Gap PID")
        self.btn_mode_vrft = QPushButton("VRFT Gap PID")
        for b, m in [
            (self.btn_mode_open, "open_loop"),
            (self.btn_mode_init, "initial_pid"),
            (self.btn_mode_vrft, "vrft_pid"),
        ]:
            b.setCheckable(True)
            b.clicked.connect(lambda _chk, mode=m: self.set_mode(mode))
            self.mode_grp.addButton(b)
            mode_row.addWidget(b)
        self.btn_mode_init.setChecked(True)
        self.btn_mode_vrft.setEnabled(False)
        lay.addLayout(mode_row)

        # Play / Step / Reset
        ctrl_row = QHBoxLayout()
        self.btn_play = QPushButton("▶ 開始模擬")
        self.btn_play.setObjectName("BtnPrimary")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_step = QPushButton("單步 step")
        self.btn_step.clicked.connect(lambda: self.step_live(1))
        self.btn_reset = QPushButton("重置")
        self.btn_reset.clicked.connect(self.reset_live_sim)
        ctrl_row.addWidget(self.btn_play, 1)
        ctrl_row.addWidget(self.btn_step)
        ctrl_row.addWidget(self.btn_reset)
        lay.addLayout(ctrl_row)

        # Speed
        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("模擬速度"))
        spd_row.addStretch(1)
        self.spd_grp = QButtonGroup(self)
        for sp in (1, 2, 5):
            sb = QPushButton(f"{sp}x")
            sb.setCheckable(True)
            sb.setMaximumWidth(44)
            if sp == 1:
                sb.setChecked(True)
            sb.clicked.connect(lambda _c, v=sp: setattr(self, "live_speed", v))
            self.spd_grp.addButton(sb)
            spd_row.addWidget(sb)
        lay.addLayout(spd_row)

        # Dual Setpoints
        spa_hdr = QHBoxLayout()
        lbl_spa_t = QLabel("酸 SP 高限 (Acid SP)")
        lbl_spa_t.setStyleSheet("color: #fb7185; font-weight: 600;")
        self.lbl_spa = QLabel("7.50")
        self.lbl_spa.setStyleSheet("color: #fb7185; font-weight: 700;")
        spa_hdr.addWidget(lbl_spa_t)
        spa_hdr.addStretch(1)
        spa_hdr.addWidget(self.lbl_spa)
        lay.addLayout(spa_hdr)
        self.sl_spa = QSlider(Qt.Horizontal)
        self.sl_spa.setRange(55, 100)
        self.sl_spa.setValue(75)
        self.sl_spa.valueChanged.connect(self._on_sp_changed)
        lay.addWidget(self.sl_spa)

        spb_hdr = QHBoxLayout()
        lbl_spb_t = QLabel("鹼 SP 低限 (Base SP)")
        lbl_spb_t.setStyleSheet("color: #60a5fa; font-weight: 600;")
        self.lbl_spb = QLabel("6.50")
        self.lbl_spb.setStyleSheet("color: #60a5fa; font-weight: 700;")
        spb_hdr.addWidget(lbl_spb_t)
        spb_hdr.addStretch(1)
        spb_hdr.addWidget(self.lbl_spb)
        lay.addLayout(spb_hdr)
        self.sl_spb = QSlider(Qt.Horizontal)
        self.sl_spb.setRange(40, 85)
        self.sl_spb.setValue(65)
        self.sl_spb.valueChanged.connect(self._on_sp_changed)
        lay.addWidget(self.sl_spb)

        gap_row = QHBoxLayout()
        self.lbl_db_w = QLabel("Deadband: 1.00 pH")
        self.lbl_db_w.setStyleSheet("color: #34d399; font-weight: 600;")
        gap_row.addWidget(self.lbl_db_w)
        gap_row.addStretch(1)
        for lo_v, hi_v in [(67, 73), (65, 75), (60, 80)]:
            gb_btn = QPushButton(f"{lo_v/10:.1f}–{hi_v/10:.1f}")
            gb_btn.setMaximumWidth(58)
            gb_btn.clicked.connect(lambda _c, lo=lo_v, hi=hi_v: self._set_gap(lo, hi))
            gap_row.addWidget(gb_btn)
        lay.addLayout(gap_row)

        # Manual valves
        m_row = QHBoxLayout()
        m_a = QVBoxLayout()
        self.lbl_mua = QLabel("手動酸 ua: 0%")
        self.lbl_mua.setStyleSheet("color:#fb7185;")
        self.sl_mua = QSlider(Qt.Horizontal)
        self.sl_mua.setRange(0, 100)
        self.sl_mua.setEnabled(False)
        self.sl_mua.valueChanged.connect(lambda v: self.lbl_mua.setText(f"手動酸 ua: {v}%"))
        m_a.addWidget(self.lbl_mua)
        m_a.addWidget(self.sl_mua)

        m_b = QVBoxLayout()
        self.lbl_mub = QLabel("手動鹼 ub: 0%")
        self.lbl_mub.setStyleSheet("color:#60a5fa;")
        self.sl_mub = QSlider(Qt.Horizontal)
        self.sl_mub.setRange(0, 100)
        self.sl_mub.setEnabled(False)
        self.sl_mub.valueChanged.connect(lambda v: self.lbl_mub.setText(f"手動鹼 ub: {v}%"))
        m_b.addWidget(self.lbl_mub)
        m_b.addWidget(self.sl_mub)
        m_row.addLayout(m_a)
        m_row.addLayout(m_b)
        lay.addLayout(m_row)

        # Disturbances
        d_hdr = QHBoxLayout()
        self.chk_auto_dist = QCheckBox("隨機進水 pH 擾動")
        self.chk_auto_dist.setChecked(True)
        self.lbl_dscale = QLabel("1.0x")
        self.lbl_dscale.setStyleSheet("color: #fb923c; font-weight: 700;")
        d_hdr.addWidget(self.chk_auto_dist)
        d_hdr.addStretch(1)
        d_hdr.addWidget(self.lbl_dscale)
        lay.addLayout(d_hdr)
        self.sl_dscale = QSlider(Qt.Horizontal)
        self.sl_dscale.setRange(0, 25)
        self.sl_dscale.setValue(10)
        self.sl_dscale.valueChanged.connect(lambda v: self.lbl_dscale.setText(f"{v/10:.1f}x"))
        lay.addWidget(self.sl_dscale)

        shock_row = QHBoxLayout()
        btn_alk = QPushButton("+鹼性擾動 (+2.5 pH)")
        btn_alk.setObjectName("BtnAcid")
        btn_alk.clicked.connect(lambda: self._inject_disturbance(2.5))
        btn_acd = QPushButton("-酸性擾動 (-2.5 pH)")
        btn_acd.setObjectName("BtnBase")
        btn_acd.clicked.connect(lambda: self._inject_disturbance(-2.5))
        shock_row.addWidget(btn_alk)
        shock_row.addWidget(btn_acd)
        lay.addLayout(shock_row)

        parent.addWidget(gb)

    def _make_kpi_card(self, label: str, init_val: str, color: str = "#e2e8f0") -> tuple[QFrame, QLabel]:
        f = QFrame()
        f.setObjectName("KpiCard")
        v = QVBoxLayout(f)
        v.setContentsMargins(9, 6, 9, 6)
        l_lbl = QLabel(label)
        l_lbl.setStyleSheet("font-size: 10px; color: #94a3b8;")
        val_lbl = QLabel(init_val)
        val_lbl.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {color};")
        v.addWidget(l_lbl)
        v.addWidget(val_lbl)
        return f, val_lbl

    def _build_tab_live(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(7)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        kc_t, self.kv_t = self._make_kpi_card("時間 t (s)", "0.0")
        kc_y, self.kv_y = self._make_kpi_card("當前 pH", "7.00", "#38bdf8")
        self.kc_zone, self.kv_zone = self._make_kpi_card("控制區間 Zone", "Deadband", "#34d399")
        kc_gap, self.kv_gap = self._make_kpi_card("Deadband", "[6.5, 7.5]")
        kc_ua, self.kv_ua = self._make_kpi_card("酸閥 ua / HL", "0.0% / 100%", "#fb7185")
        kc_ub, self.kv_ub = self._make_kpi_card("鹼閥 ub / HL", "0.0% / 100%", "#60a5fa")
        kc_dist, self.kv_dist = self._make_kpi_card("擾動 d(t)", "0.00", "#fb923c")
        kc_rmse, self.kv_rmse = self._make_kpi_card("Gap RMSE", "0.000")
        for w in [kc_t, kc_y, self.kc_zone, kc_gap, kc_ua, kc_ub, kc_dist, kc_rmse]:
            kpi_row.addWidget(w, 1)
        lay.addLayout(kpi_row)

        # Dual pipe FIFO readout
        pipe_row = QHBoxLayout()
        pf_a = QFrame()
        pf_a.setObjectName("PipeCard")
        pal = QHBoxLayout(pf_a)
        pal.setContentsMargins(8, 5, 8, 5)
        self.lbl_pipe_a = QLabel("酸管路 FIFO: -")
        self.lbl_pipe_a.setStyleSheet("color: #fecdd3; font-size: 11px;")
        pal.addWidget(self.lbl_pipe_a)

        pf_b = QFrame()
        pf_b.setObjectName("PipeCard")
        pbl = QHBoxLayout(pf_b)
        pbl.setContentsMargins(8, 5, 8, 5)
        self.lbl_pipe_b = QLabel("鹼管路 FIFO: -")
        self.lbl_pipe_b.setStyleSheet("color: #bfdbfe; font-size: 11px;")
        pbl.addWidget(self.lbl_pipe_b)
        pipe_row.addWidget(pf_a, 1)
        pipe_row.addWidget(pf_b, 1)
        lay.addLayout(pipe_row)

        self.ch_live_y = TelemetryChartWidget("槽內 pH 響應 y(t) 與 Deadband [SP_base, SP_acid]", min_height=185)
        lay.addWidget(self.ch_live_y, 2)

        v_row = QHBoxLayout()
        self.ch_live_ua = TelemetryChartWidget("酸閥開度 ua(t) vs 延遲 ua(t−θa) & HL", min_height=150)
        self.ch_live_ub = TelemetryChartWidget("鹼閥開度 ub(t) vs 延遲 ub(t−θb) & HL", min_height=150)
        v_row.addWidget(self.ch_live_ua, 1)
        v_row.addWidget(self.ch_live_ub, 1)
        lay.addLayout(v_row, 2)

        self.ch_live_d = TelemetryChartWidget("進水 pH 擾動 d(t)（正值偏鹼 → 酸啟動；負值偏酸 → 鹼啟動）", min_height=120)
        self.ch_live_area = TelemetryChartWidget("用藥面積評估 — 累積酸/鹼閥門面積 (∫ua dt, ∫ub dt)", min_height=130)
        lay.addWidget(self.ch_live_d, 1)
        lay.addWidget(self.ch_live_area, 1)

        self.tabs.addTab(tab, "Live Gap Control 模擬")

    def _build_tab_compare(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(7)

        self.lbl_comp_hint = QLabel("請點擊左側「執行雙邊 VRFT 最佳化」以產生同一雙邊模型與相同擾動波形的調整前後對比。")
        self.lbl_comp_hint.setStyleSheet("color: #94a3b8; padding: 6px;")
        lay.addWidget(self.lbl_comp_hint)

        self.tbl_comp = QTableWidget(0, 4)
        self.tbl_comp.setHorizontalHeaderLabels(["Gap Control 效能指標", "調整前 Initial", "調整後 VRFT", "改善幅度"])
        self.tbl_comp.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_comp.setMaximumHeight(220)
        self.tbl_comp.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.tbl_comp)

        self.ch_comp_y = TelemetryChartWidget("對比 1：pH 響應 y(t) — Initial vs VRFT（綠色帶 = Deadband）", min_height=175)
        lay.addWidget(self.ch_comp_y, 2)

        cv_row = QHBoxLayout()
        self.ch_comp_ua = TelemetryChartWidget("對比 2A：酸閥 ua(t) & VRFT HighLimit", min_height=140)
        self.ch_comp_ub = TelemetryChartWidget("對比 2B：鹼閥 ub(t) & VRFT HighLimit", min_height=140)
        cv_row.addWidget(self.ch_comp_ua, 1)
        cv_row.addWidget(self.ch_comp_ub, 1)
        lay.addLayout(cv_row, 2)

        da_row = QHBoxLayout()
        self.ch_comp_d = TelemetryChartWidget("對比 3：注入的鹼性 / 酸性擾動波形 d(t)", min_height=120)
        self.ch_comp_area = TelemetryChartWidget("對比 4：累積用藥面積評估 (∫ua dt, ∫ub dt)", min_height=125)
        da_row.addWidget(self.ch_comp_d, 1)
        da_row.addWidget(self.ch_comp_area, 1)
        lay.addLayout(da_row, 1)

        self.tabs.addTab(tab, "VRFT 調整前後對比")

    def _build_tab_training(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(7)

        self.lbl_pe_strip = QLabel("執行雙邊 VRFT 後，下方將以粉紅區塊標示 Acid PE、藍色區塊標示 Base PE。")
        self.lbl_pe_strip.setWordWrap(True)
        self.lbl_pe_strip.setStyleSheet(
            "background: rgba(56,189,248,0.09); border: 1px solid rgba(56,189,248,0.35); "
            "border-radius: 7px; padding: 7px 10px; color: #e2e8f0;"
        )
        lay.addWidget(self.lbl_pe_strip)

        self.ch_tr_y = TelemetryChartWidget("閉迴路訓練資料：pH y(t)（粉紅 = Acid PE，藍 = Base PE）", min_height=220)
        lay.addWidget(self.ch_tr_y, 2)

        tr_row = QHBoxLayout()
        self.ch_tr_ua = TelemetryChartWidget("酸閥訓練資料 ua(t)", min_height=180)
        self.ch_tr_ub = TelemetryChartWidget("鹼閥訓練資料 ub(t)", min_height=180)
        tr_row.addWidget(self.ch_tr_ua, 1)
        tr_row.addWidget(self.ch_tr_ub, 1)
        lay.addLayout(tr_row, 2)

        self.tabs.addTab(tab, "閉迴路訓練資料（雙邊 PE）")

    # ---- Core Actions ----

    def _get_sp(self) -> tuple[float, float]:
        sp_a = self.sl_spa.value() / 10.0
        sp_b = self.sl_spb.value() / 10.0
        if sp_a < sp_b + 0.2:
            sp_a = min(10.0, round(sp_b + 0.2, 1))
        return sp_a, sp_b

    def _set_gap(self, lo_10: int, hi_10: int) -> None:
        self.sl_spb.setValue(lo_10)
        self.sl_spa.setValue(hi_10)

    def _on_sp_changed(self) -> None:
        sp_a, sp_b = self._get_sp()
        if int(round(sp_a * 10)) != self.sl_spa.value():
            self.sl_spa.blockSignals(True)
            self.sl_spa.setValue(int(round(sp_a * 10)))
            self.sl_spa.blockSignals(False)
        self.lbl_spa.setText(f"{sp_a:.2f}")
        self.lbl_spb.setText(f"{sp_b:.2f}")
        self.lbl_db_w.setText(f"Deadband: {sp_a - sp_b:.2f} pH")
        self.kv_gap.setText(f"[{sp_b:.1f}, {sp_a:.1f}]")
        self._render_live()

    def _inject_disturbance(self, val: float) -> None:
        self.pending_disturbance += float(val)

    def _toggle_play(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.btn_play.setText("▶ 開始模擬")
            self.btn_play.setObjectName("BtnPrimary")
        else:
            self.timer.start()
            self.btn_play.setText("⏸ 暫停模擬")
            self.btn_play.setObjectName("BtnAmber")
        self.btn_play.style().unpolish(self.btn_play)
        self.btn_play.style().polish(self.btn_play)

    def _stop_play(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.btn_play.setText("▶ 開始模擬")
            self.btn_play.setObjectName("BtnPrimary")
            self.btn_play.style().unpolish(self.btn_play)
            self.btn_play.style().polish(self.btn_play)

    def _on_new_plant_clicked(self) -> None:
        raw = self.edit_seed.text().strip()
        seed = None
        if raw:
            try:
                seed = int(raw)
            except ValueError:
                QMessageBox.warning(self, "Seed 格式錯誤", "請輸入整數 Seed，或留空使用隨機種子。")
                return
        self.create_new_plant(seed=seed)

    def create_new_plant(self, seed: int | None = None) -> None:
        self._stop_play()
        self.plant_seed = random.SystemRandom().randint(1, 999999) if seed is None else int(seed)
        self.env = ProcessGymEnv(seed=self.plant_seed, dt=self.dt, noise_std=0.03)
        self.initial_pid_cfg = default_initial_dual_pid(dt=self.dt)
        self.vrft_result = None
        self.comparison = None
        self.btn_mode_vrft.setEnabled(False)
        self.status_badge.setText(f"Offline Sim #{self.plant_seed} · dt={self.dt}s")
        self.collect_training_data(seed=self.plant_seed + 101)
        self.set_mode("initial_pid")
        self.reset_live_sim()
        self._update_param_labels()
        self._render_training()
        self._render_comparison()
        if self.reveal_visible:
            self._update_reveal_label()

    def _on_collect_clicked(self) -> None:
        self.collect_training_data()
        self._render_training()
        self.tabs.setCurrentIndex(2)

    def collect_training_data(self, duration: float = 720.0, seed: int | None = None) -> dict[str, Any]:
        s = random.SystemRandom().randint(1, 999999) if seed is None else int(seed)
        self.training_data = generate_closed_loop_data(
            self.env,
            duration=duration,
            seed=s,
            initial_pid=self.initial_pid_cfg,
            noise_std=0.03,
            disturbance_std=0.015,
            include_quiet_margins=True,
        )
        return self.training_data

    def _on_reveal_clicked(self) -> None:
        self.reveal_visible = not self.reveal_visible
        self.btn_reveal.setText("隱藏真實參數" if self.reveal_visible else "顯示真實參數")
        self._update_reveal_label()

    def _update_reveal_label(self) -> None:
        if not self.reveal_visible:
            self.lbl_reveal.setVisible(False)
            return
        p = self.env.reveal_true_params()
        self.lbl_reveal.setText(
            f"酸端 G_a(s) = -{p['gain_a']}·e^(-{p['effective_dead_time_a']}s)/({p['tau_a']}s+1) "
            f"[pipe={p['delay_steps_a']}, io={p['io_delay_steps_a']} steps]\n"
            f"鹼端 G_b(s) = +{p['gain_b']}·e^(-{p['effective_dead_time_b']}s)/({p['tau_b']}s+1) "
            f"[pipe={p['delay_steps_b']}, io={p['io_delay_steps_b']} steps]"
        )
        self.lbl_reveal.setVisible(True)

    def _read_bounds(self) -> list[list[float]]:
        return [
            [self.b_akp_lo.value(), self.b_akp_hi.value()],
            [self.b_aki_lo.value(), self.b_aki_hi.value()],
            [self.b_akd_lo.value(), self.b_akd_hi.value()],
            [self.b_ahl_lo.value(), self.b_ahl_hi.value()],
            [self.b_bkp_lo.value(), self.b_bkp_hi.value()],
            [self.b_bki_lo.value(), self.b_bki_hi.value()],
            [self.b_bkd_lo.value(), self.b_bkd_hi.value()],
            [self.b_bhl_lo.value(), self.b_bhl_hi.value()],
        ]

    def run_vrft(self) -> None:
        if self.training_data is None:
            self.collect_training_data()
        assert self.training_data is not None

        td = self.training_data
        sp_a, sp_b = self._get_sp()
        tm = None if self.chk_auto_taum.isChecked() else float(self.sb_taum.value())
        mu = None if self.chk_auto_mu.isChecked() else float(self.sb_mu.value())

        try:
            result = self._tuner.tune(
                y=td["y"],
                ua=td["ua"],
                ub=td["ub"],
                dt=td["dt"],
                bounds=self._read_bounds(),
                sp_acid=sp_a,
                sp_base=sp_b,
                ra=td.get("ra"),
                rb=td.get("rb"),
                tau_m_acid=tm,
                tau_m_base=tm,
                pd_dc_gain_acid=mu,
                pd_dc_gain_base=mu,
                allow_integral_acid=self.chk_ia.isChecked(),
                allow_integral_base=self.chk_ib.isChecked(),
                select_excited_window=self.chk_pe.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "雙邊 VRFT 失敗", str(exc))
            return

        self.vrft_result = result
        self.btn_mode_vrft.setEnabled(True)

        # Synchronized Before vs After Gap Control comparison
        comp_seed = self.plant_seed + 505
        spa_seq, spb_seq, dist_seq = build_comparison_profile(
            duration=220.0, dt=self.dt, seed=comp_seed, sp_acid=sp_a, sp_base=sp_b
        )
        ep_init = DualClosedLoopRunner(
            self.env.clone_with_same_plant(seed=comp_seed + 1),
            self._make_dual_controller(
                self.initial_pid_cfg["acid"], self.initial_pid_cfg["base"], sp_a, sp_b
            ),
        ).run_episode(spa_seq, spb_seq, dist_seq, add_noise=True, seed=comp_seed + 1)

        ep_vrft = DualClosedLoopRunner(
            self.env.clone_with_same_plant(seed=comp_seed + 1),
            self._make_dual_controller(
                result.acid.to_dict(), result.base.to_dict(), sp_a, sp_b
            ),
        ).run_episode(spa_seq, spb_seq, dist_seq, add_noise=True, seed=comp_seed + 1)

        iae_i, iae_v = ep_init["kpis"]["gap_iae"], ep_vrft["kpis"]["gap_iae"]
        rmse_i, rmse_v = ep_init["kpis"]["gap_rmse"], ep_vrft["kpis"]["gap_rmse"]
        use_i, use_v = ep_init["kpis"]["total_usage"], ep_vrft["kpis"]["total_usage"]

        self.comparison = {
            "t": ep_init["t"],
            "sp_acid": spa_seq,
            "sp_base": spb_seq,
            "disturbance": dist_seq,
            "initial": ep_init,
            "vrft": ep_vrft,
            "improvements": {
                "gap_iae_reduction_pct": round(100.0 * (iae_i - iae_v) / max(iae_i, 1e-6), 1) if iae_i > 0 else 0.0,
                "gap_rmse_reduction_pct": round(100.0 * (rmse_i - rmse_v) / max(rmse_i, 1e-6), 1) if rmse_i > 0 else 0.0,
                "total_usage_reduction_pct": round(100.0 * (use_i - use_v) / max(use_i, 1e-6), 1) if use_i > 0 else 0.0,
            },
        }

        self._update_param_labels()
        self.set_mode("vrft_pid")
        self._render_comparison()
        self._render_training()
        self.tabs.setCurrentIndex(1)

    def _update_param_labels(self) -> None:
        if self.vrft_result is None:
            self.lbl_res_a.setText("Kp: - | Ki: -\nKd: - | HL: -")
            self.lbl_res_b.setText("Kp: - | Ki: -\nKd: - | HL: -")
            self.lbl_diag_a.setText("Delay: - | K̂: -\nR²: - | PE: -")
            self.lbl_diag_b.setText("Delay: - | K̂: -\nR²: - | PE: -")
            return

        for ch, sign, res_lbl, diag_lbl in [
            (self.vrft_result.acid, "-", self.lbl_res_a, self.lbl_diag_a),
            (self.vrft_result.base, "+", self.lbl_res_b, self.lbl_diag_b),
        ]:
            res_lbl.setText(
                f"Kp: {ch.kp:.3f} | Ki: {ch.ki:.3f}\nKd: {ch.kd:.3f} | HL: {ch.output_high_limit:.1f}%"
            )
            valid_txt = "有效" if ch.is_valid else "無效"
            mu_txt = ""
            if ch.pd_dc_gain is not None and ch.pd_dc_gain_safe_range is not None:
                mu_txt = (
                    f"\nμ={ch.pd_dc_gain:.3f} (偏移{ch.pd_allowable_offset_pct:.0f}%) "
                    f"[{ch.pd_dc_gain_safe_range[0]:.2f}-{ch.pd_dc_gain_safe_range[1]:.2f}]"
                )
            diag_lbl.setText(
                f"Delay: {ch.estimated_delay_sec:.1f}s | K̂: {sign}{ch.estimated_dc_gain:.3f} [{valid_txt}]\n"
                f"R²: {ch.vrft_fit_r2:.3f} | PE: {ch.excitation['start_time']:.0f}-{ch.excitation['end_time']:.0f}s"
                f"{mu_txt}"
            )
            if not ch.is_valid and ch.invalid_reasons:
                diag_lbl.setToolTip(" | ".join(ch.invalid_reasons))
            else:
                diag_lbl.setToolTip("")

    def set_mode(self, mode: str) -> None:
        if mode == "vrft_pid" and self.vrft_result is None:
            return
        prev = self.live_mode
        self.live_mode = mode
        self.btn_mode_open.setChecked(mode == "open_loop")
        self.btn_mode_init.setChecked(mode == "initial_pid")
        self.btn_mode_vrft.setChecked(mode == "vrft_pid")
        is_open = mode == "open_loop"
        self.sl_mua.setEnabled(is_open)
        self.sl_mub.setEnabled(is_open)

        if not is_open:
            sp_a, sp_b = self._get_sp()
            if mode == "vrft_pid" and self.vrft_result is not None:
                a_cfg, b_cfg = self.vrft_result.acid.to_dict(), self.vrft_result.base.to_dict()
            else:
                a_cfg, b_cfg = self.initial_pid_cfg["acid"], self.initial_pid_cfg["base"]
            if prev == "open_loop":
                self.live_controller.update_params(
                    acid_cfg=a_cfg, base_cfg=b_cfg, sp_acid=sp_a, sp_base=sp_b, bumpless=False
                )
                self.live_controller.sync_manual_output(self.last_ua, self.last_ub, self.current_y)
            else:
                self.live_controller.update_params(
                    acid_cfg=a_cfg, base_cfg=b_cfg, sp_acid=sp_a, sp_base=sp_b, bumpless=(prev != mode)
                )
        self._render_live()

    def reset_live_sim(self) -> None:
        self._stop_play()
        obs, info = self.env.reset(
            seed=self.plant_seed + 9001, initial_y=7.0, initial_ua=0.0, initial_ub=0.0
        )
        self.current_y = obs
        self.last_ua = 0.0
        self.last_ub = 0.0
        self.live_acid_area = 0.0
        self.live_base_area = 0.0
        self.pending_disturbance = 0.0
        self.live_hist = self._empty_live_hist()
        sp_a, sp_b = self._get_sp()
        if self.live_mode == "vrft_pid" and self.vrft_result is not None:
            a_cfg, b_cfg = self.vrft_result.acid.to_dict(), self.vrft_result.base.to_dict()
        else:
            a_cfg, b_cfg = self.initial_pid_cfg["acid"], self.initial_pid_cfg["base"]
        self.live_controller = self._make_dual_controller(a_cfg, b_cfg, sp_a, sp_b)
        self.live_controller.reset()

        self.kv_t.setText("0.0")
        self.kv_y.setText("7.00")
        self.kv_dist.setText("0.00")
        self.kv_rmse.setText("0.000")
        self.kv_zone.setText("Deadband")
        self.kv_zone.setStyleSheet("font-size: 15px; font-weight: 700; color: #34d399;")
        self._update_pipe_labels(info["delay_buffer_a"], info["delay_buffer_b"])
        self._render_live()

    def _on_tick(self) -> None:
        self.step_live(self.live_speed)

    def step_live(self, n_steps: int = 1) -> None:
        sp_a, sp_b = self._get_sp()
        auto_dist = self.chk_auto_dist.isChecked()
        dist_scale = self.sl_dscale.value() / 10.0

        last_info: dict[str, Any] | None = None
        last_zone = "deadband"
        last_hl_a = 100.0
        last_hl_b = 100.0

        for idx in range(max(1, int(n_steps))):
            dist_arg: float | None = None
            if self.pending_disturbance != 0.0 and idx == 0:
                dist_arg = self.pending_disturbance
                self.pending_disturbance = 0.0

            if self.live_mode == "open_loop":
                ua_cmd = float(self.sl_mua.value())
                ub_cmd = float(self.sl_mub.value())
                sat_a = sat_b = False
                hl_a = hl_b = 100.0
                zone = "open_loop"
            else:
                ctrl = self.live_controller.compute(
                    measurement=self.current_y, sp_acid=sp_a, sp_base=sp_b
                )
                ua_cmd, ub_cmd = ctrl["ua"], ctrl["ub"]
                sat_a = bool(ctrl["saturated_high_a"])
                sat_b = bool(ctrl["saturated_high_b"])
                hl_a = float(ctrl["output_high_limit_a"])
                hl_b = float(ctrl["output_high_limit_b"])
                zone = str(ctrl["zone"])

            next_obs, _, _, _, info = self.env.step(
                action=(ua_cmd, ub_cmd),
                disturbance=dist_arg,
                auto_disturbance=auto_dist,
                disturbance_scale=dist_scale,
                add_noise=True,
            )
            self.current_y = next_obs
            self.last_ua = ua_cmd
            self.last_ub = ub_cmd
            self.live_acid_area += ua_cmd * self.dt
            self.live_base_area += ub_cmd * self.dt

            h = self.live_hist
            h["t"].append(float(info["t"]))
            h["y"].append(float(next_obs))
            h["spa"].append(sp_a)
            h["spb"].append(sp_b)
            h["ua"].append(ua_cmd)
            h["ub"].append(ub_cmd)
            h["ua_del"].append(float(info["ua_delayed"]))
            h["ub_del"].append(float(info["ub_delayed"]))
            h["d"].append(float(info["disturbance"]))
            h["sat_a"].append(sat_a)
            h["sat_b"].append(sat_b)
            h["area_a"].append(self.live_acid_area)
            h["area_b"].append(self.live_base_area)
            h["area_tot"].append(self.live_acid_area + self.live_base_area)
            if len(h["t"]) > self.max_live_points:
                for k in h:
                    del h[k][:-self.max_live_points]

            last_info = info
            last_zone = zone
            last_hl_a, last_hl_b = hl_a, hl_b

        if last_info is not None:
            kpis = compute_gap_kpis(
                t=self.live_hist["t"],
                y=self.live_hist["y"],
                sp_acid=self.live_hist["spa"],
                sp_base=self.live_hist["spb"],
                ua=self.live_hist["ua"],
                ub=self.live_hist["ub"],
                sat_high_a=self.live_hist["sat_a"],
                sat_high_b=self.live_hist["sat_b"],
                dt=self.dt,
            )
            self.kv_t.setText(f"{last_info['t']:.1f}")
            self.kv_y.setText(f"{self.current_y:.2f}")
            self.kv_ua.setText(f"{self.last_ua:.1f}% / {last_hl_a:.0f}%")
            self.kv_ub.setText(f"{self.last_ub:.1f}% / {last_hl_b:.0f}%")
            self.kv_dist.setText(f"{last_info['disturbance']:.2f}")
            self.kv_rmse.setText(f"{kpis['gap_rmse']:.3f}")

            if last_zone == "acid_active":
                self.kv_zone.setText("Acid 酸端")
                self.kv_zone.setStyleSheet("font-size: 15px; font-weight: 700; color: #fb7185;")
            elif last_zone == "base_active":
                self.kv_zone.setText("Base 鹼端")
                self.kv_zone.setStyleSheet("font-size: 15px; font-weight: 700; color: #60a5fa;")
            elif last_zone == "open_loop":
                self.kv_zone.setText("Open-Loop")
                self.kv_zone.setStyleSheet("font-size: 15px; font-weight: 700; color: #fbbf24;")
            else:
                self.kv_zone.setText("Deadband")
                self.kv_zone.setStyleSheet("font-size: 15px; font-weight: 700; color: #34d399;")

            self._update_pipe_labels(last_info["delay_buffer_a"], last_info["delay_buffer_b"])
        self._render_live()

    def _update_pipe_labels(self, buf_a: list[float], buf_b: list[float]) -> None:
        a_str = " ◀ ".join(f"{v:.0f}%" for v in buf_a)
        b_str = " ◀ ".join(f"{v:.0f}%" for v in buf_b)
        self.lbl_pipe_a.setText(f"酸管路 FIFO ({len(buf_a)} steps = {len(buf_a)*self.dt:.1f}s):  {a_str}")
        self.lbl_pipe_b.setText(f"鹼管路 FIFO ({len(buf_b)} steps = {len(buf_b)*self.dt:.1f}s):  {b_str}")

    def _active_limits(self) -> tuple[float, float]:
        if self.live_mode == "vrft_pid" and self.vrft_result is not None:
            return self.vrft_result.acid.output_high_limit, self.vrft_result.base.output_high_limit
        if self.live_mode == "initial_pid":
            return float(self.initial_pid_cfg["acid"]["output_high_limit"]), float(self.initial_pid_cfg["base"]["output_high_limit"])
        return 100.0, 100.0

    # ---- Chart Rendering ----

    def _render_live(self) -> None:
        lv = self.live_hist
        sp_a, sp_b = self._get_sp()
        hl_a, hl_b = self._active_limits()

        self.ch_live_y.set_data(
            x=lv["t"],
            min_span=3.5,
            h_band=(sp_b, sp_a, "#2134d399"),
            h_lines=[
                {"y": sp_a, "color": "#fb7185", "label": f"Acid SP {sp_a:.1f}"},
                {"y": sp_b, "color": "#60a5fa", "label": f"Base SP {sp_b:.1f}"},
            ],
            series=[{"data": lv["y"], "color": "#38bdf8", "width": 2.2, "label": "pH y(t)"}],
        )
        self.ch_live_ua.set_data(
            x=lv["t"],
            y_min=0.0,
            y_max=105.0,
            sat_mask=lv["sat_a"],
            h_lines=[{"y": hl_a, "color": "#fbbf24", "label": f"HL {hl_a:.0f}%"}],
            series=[
                {"data": lv["ua_del"], "color": "#a78bfa", "width": 1.5, "dashed": True, "label": "延遲"},
                {"data": lv["ua"], "color": "#fb7185", "width": 2.1, "label": "ua"},
            ],
        )
        self.ch_live_ub.set_data(
            x=lv["t"],
            y_min=0.0,
            y_max=105.0,
            sat_mask=lv["sat_b"],
            h_lines=[{"y": hl_b, "color": "#fbbf24", "label": f"HL {hl_b:.0f}%"}],
            series=[
                {"data": lv["ub_del"], "color": "#a78bfa", "width": 1.5, "dashed": True, "label": "延遲"},
                {"data": lv["ub"], "color": "#60a5fa", "width": 2.1, "label": "ub"},
            ],
        )
        self.ch_live_d.set_data(
            x=lv["t"],
            zero_line=True,
            min_span=2.0,
            series=[{"data": lv["d"], "color": "#fb923c", "width": 1.8, "label": "d(t)"}],
        )
        area_sub = (
            f"酸面積: {self.live_acid_area:.1f} %·s   |   鹼面積: {self.live_base_area:.1f} %·s   |   "
            f"總用藥面積: {self.live_acid_area + self.live_base_area:.1f} %·s"
        )
        self.ch_live_area.set_data(
            x=lv["t"],
            y_min=0.0,
            min_span=100.0,
            subtitle=area_sub,
            series=[
                {"data": lv["area_a"], "color": "#fb7185", "width": 2.0, "label": "酸面積"},
                {"data": lv["area_b"], "color": "#60a5fa", "width": 2.0, "label": "鹼面積"},
                {"data": lv["area_tot"], "color": "#fbbf24", "width": 2.1, "dashed": True, "label": "總面積"},
            ],
        )

    def _render_comparison(self) -> None:
        comp = self.comparison
        if comp is None:
            self.tbl_comp.setRowCount(0)
            self.lbl_comp_hint.setVisible(True)
            for ch in (self.ch_comp_y, self.ch_comp_ua, self.ch_comp_ub, self.ch_comp_d, self.ch_comp_area):
                ch.set_data(x=[], series=[])
            return

        self.lbl_comp_hint.setVisible(False)
        ki = comp["initial"]["kpis"]
        kv = comp["vrft"]["kpis"]
        imp = comp["improvements"]
        rows = [
            ("Gap IAE (越界誤差積分)", f"{ki['gap_iae']:.1f}", f"{kv['gap_iae']:.1f}", f"{imp['gap_iae_reduction_pct']:+.1f}%"),
            ("Gap RMSE (越界均方根誤差)", f"{ki['gap_rmse']:.3f}", f"{kv['gap_rmse']:.3f}", f"{imp['gap_rmse_reduction_pct']:+.1f}%"),
            ("Deadband 內時間比例", f"{ki['in_deadband_pct']:.1f}%", f"{kv['in_deadband_pct']:.1f}%", f"{kv['in_deadband_pct'] - ki['in_deadband_pct']:+.1f}%"),
            ("最大超出 Acid SP (pH)", f"{ki['max_above_acid']:.2f}", f"{kv['max_above_acid']:.2f}", "-"),
            ("最大低於 Base SP (pH)", f"{ki['max_below_base']:.2f}", f"{kv['max_below_base']:.2f}", "-"),
            ("酸用藥面積 (∫ua dt)", f"{ki['acid_usage']:.1f} %·s", f"{kv['acid_usage']:.1f} %·s", "-"),
            ("鹼用藥面積 (∫ub dt)", f"{ki['base_usage']:.1f} %·s", f"{kv['base_usage']:.1f} %·s", "-"),
            ("總用藥面積 (%·s)", f"{ki['total_usage']:.1f} %·s", f"{kv['total_usage']:.1f} %·s", f"{imp['total_usage_reduction_pct']:+.1f}%"),
        ]
        self.tbl_comp.setRowCount(len(rows))
        for r_i, row in enumerate(rows):
            for c_i, txt in enumerate(row):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignLeft if c_i == 0 else Qt.AlignRight)
                self.tbl_comp.setItem(r_i, c_i, item)

        sp_a, sp_b = comp["sp_acid"][0], comp["sp_base"][0]
        self.ch_comp_y.set_data(
            x=comp["t"],
            min_span=3.5,
            h_band=(sp_b, sp_a, "#2134d399"),
            h_lines=[
                {"y": sp_a, "color": "#fb7185", "label": f"SP_a {sp_a:.1f}"},
                {"y": sp_b, "color": "#60a5fa", "label": f"SP_b {sp_b:.1f}"},
            ],
            series=[
                {"data": comp["initial"]["y"], "color": "#94a3b8", "width": 1.8, "label": "Initial"},
                {"data": comp["vrft"]["y"], "color": "#38bdf8", "width": 2.2, "label": "VRFT"},
            ],
        )
        hl_a = comp["vrft"]["output_high_limit_a"]
        hl_b = comp["vrft"]["output_high_limit_b"]
        self.ch_comp_ua.set_data(
            x=comp["t"], y_min=0.0, y_max=105.0, sat_mask=comp["vrft"]["saturated_high_a"],
            h_lines=[{"y": hl_a, "color": "#fbbf24", "label": f"HL {hl_a:.0f}%"}],
            series=[
                {"data": comp["initial"]["ua"], "color": "#94a3b8", "width": 1.6, "label": "Init ua"},
                {"data": comp["vrft"]["ua"], "color": "#fb7185", "width": 2.0, "label": "VRFT ua"},
            ],
        )
        self.ch_comp_ub.set_data(
            x=comp["t"], y_min=0.0, y_max=105.0, sat_mask=comp["vrft"]["saturated_high_b"],
            h_lines=[{"y": hl_b, "color": "#fbbf24", "label": f"HL {hl_b:.0f}%"}],
            series=[
                {"data": comp["initial"]["ub"], "color": "#94a3b8", "width": 1.6, "label": "Init ub"},
                {"data": comp["vrft"]["ub"], "color": "#60a5fa", "width": 2.0, "label": "VRFT ub"},
            ],
        )
        self.ch_comp_d.set_data(
            x=comp["t"], zero_line=True, min_span=2.0,
            series=[{"data": comp["disturbance"], "color": "#fb923c", "width": 1.8, "label": "d(t)"}],
        )
        self.ch_comp_area.set_data(
            x=comp["t"], y_min=0.0, min_span=100.0,
            series=[
                {"data": comp["initial"]["total_area"], "color": "#94a3b8", "width": 1.7, "dashed": True, "label": "Init 總面積"},
                {"data": comp["vrft"]["acid_area"], "color": "#fb7185", "width": 1.8, "label": "VRFT 酸"},
                {"data": comp["vrft"]["base_area"], "color": "#60a5fa", "width": 1.8, "label": "VRFT 鹼"},
                {"data": comp["vrft"]["total_area"], "color": "#fbbf24", "width": 2.1, "label": "VRFT 總"},
            ],
        )

    def _render_training(self) -> None:
        td = self.training_data
        if td is None:
            return
        highlights_all: list[dict[str, Any]] = []
        hl_a: list[dict[str, Any]] = []
        hl_b: list[dict[str, Any]] = []
        if self.vrft_result is not None:
            ea = self.vrft_result.acid.excitation
            eb = self.vrft_result.base.excitation
            if ea.get("enabled"):
                item_a = {"start": ea["start_time"], "end": ea["end_time"], "fill": "#22fb7185", "stroke": "#fb7185"}
                highlights_all.append(item_a)
                hl_a.append(item_a)
            if eb.get("enabled"):
                item_b = {"start": eb["start_time"], "end": eb["end_time"], "fill": "#2260a5fa", "stroke": "#60a5fa"}
                highlights_all.append(item_b)
                hl_b.append(item_b)
            self.lbl_pe_strip.setText(
                f"Acid PE: {ea['start_time']:.1f}–{ea['end_time']:.1f}s ({ea['selected_samples']}/{ea['total_samples']}, SNR={ea['snr_y']:.1f})   |   "
                f"Base PE: {eb['start_time']:.1f}–{eb['end_time']:.1f}s ({eb['selected_samples']}/{eb['total_samples']}, SNR={eb['snr_y']:.1f})"
            )
        else:
            self.lbl_pe_strip.setText("執行雙邊 VRFT 後，下方將以粉紅區塊標示 Acid PE、藍色區塊標示 Base PE。")

        self.ch_tr_y.set_data(
            x=td["t"], min_span=3.5,
            highlights=highlights_all,
            h_band=(float(td.get("sp_base", 6.5)), float(td.get("sp_acid", 7.5)), "#1734d399"),
            series=[{"data": td["y"], "color": "#38bdf8", "width": 2.0, "label": "pH y(t)"}],
        )
        self.ch_tr_ua.set_data(
            x=td["t"], y_min=0.0, y_max=105.0, highlights=hl_a,
            series=[{"data": td["ua"], "color": "#fb7185", "width": 1.9, "label": "ua(t)"}],
        )
        self.ch_tr_ub.set_data(
            x=td["t"], y_min=0.0, y_max=105.0, highlights=hl_b,
            series=[{"data": td["ub"], "color": "#60a5fa", "width": 1.9, "label": "ub(t)"}],
        )


def main() -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    win = LocalVRFTWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
