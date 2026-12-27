#!/usr/bin/env python3
"""Pure-Python PDF 1.4 vector figure generator for Paper VII:
Conservative Helmholtz-QUMOND Screening Across Cassini Quadrupoles,
Gaia Wide Binaries, Open-Cluster Tidal Tails, and Asymmetric-Binary Momentum Conservation.

Generates three publication-grade vector PDF figures inside paper/:
  1. fig1_cassini_q2_and_gaia_wide_binaries.pdf
  2. fig2_trilemma_window_and_open_clusters.pdf
  3. fig3_pareto_nogo_and_galileon_stability.pdf
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RESEARCH_RES = ROOT.parent / "research" / "results"
sys.path.insert(0, str(ROOT / "src"))

from vacuum_saturation import (
    A0_SI,
    AU_M,
    G_SI,
    LD_CANONICAL_PC,
    M_SUN,
    PC_M,
    U_EXT_MW,
    eval_galileon_1d_stability,
    mu_boltz,
    mu_mcgaugh,
    nu_boltz_vec,
    nu_mcgaugh_vec,
    solve_helmholtz_qumond_2d,
)


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def color_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def color_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def linewidth(self, lw: float) -> None:
        self.ops.append(f"{lw:.2f} w")

    def dash(self, pattern: str = "") -> None:
        self.ops.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.ops.append(" ".join(cmd))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def diamond(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx:.2f} {cy + r:.2f} m {cx + r:.2f} {cy:.2f} l {cx:.2f} {cy - r:.2f} l {cx - r:.2f} {cy:.2f} l h {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", angle_deg: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * (0.53 if bold else 0.49)
        if align == "center" and angle_deg == 0.0:
            x -= 0.5 * est_w
        elif align == "right" and angle_deg == 0.0:
            x -= est_w
        if angle_deg == 0.0:
            self.ops.append(f"BT {font} {size:.1f} Tf {x:.2f} {y:.2f} Td ({esc(s)}) Tj ET")
        else:
            rad = math.radians(angle_deg)
            cs, sn = math.cos(rad), math.sin(rad)
            if align == "center":
                x -= 0.5 * est_w * cs
                y -= 0.5 * est_w * sn
            self.ops.append(f"BT {font} {size:.1f} Tf {cs:.4f} {sn:.4f} {-sn:.4f} {cs:.4f} {x:.2f} {y:.2f} Tm ({esc(s)}) Tj ET")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = "\n".join(self.ops).encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode("ascii"),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
            f"6 0 obj << /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
        path.write_bytes(out)


def draw_axes(c: PDFCanvas, x0: float, y0: float, w: float, h: float, title: str, xlabel: str, ylabel: str) -> None:
    c.color_stroke(0.15, 0.15, 0.15)
    c.linewidth(0.9)
    c.dash("")
    c.rect(x0, y0, w, h, fill=False, stroke=True)
    c.color_fill(0.10, 0.10, 0.10)
    c.text(x0 + 0.5 * w, y0 + h + 7.0, title, size=8.5, bold=True, align="center")
    c.text(x0 + 0.5 * w, y0 - 24.0, xlabel, size=8.0, align="center")
    c.text(x0 - 33.0, y0 + 0.5 * h, ylabel, size=8.0, align="center", angle_deg=90.0)


def make_fig1() -> None:
    """Fig 1: (a) Cassini Q_2(l_D) vs Desmond+24 band; (b) Gaia DR3/DR4 Wide-Binary Boost 2..100 kAU."""
    c = PDFCanvas(540.0, 232.0)

    # Panel (a): Cassini Q_2 vs log10(l_D / pc)
    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    lx_min, lx_max = -2.0, 0.0   # l_D in [0.01, 1.0] pc
    ly_min, ly_max = -3.3, 1.75  # log10(Q_2 / 1e-27 s^-2) in [5e-4, 56]

    def px(ld): return x0 + w * (math.log10(max(ld, 1e-2)) - lx_min) / (lx_max - lx_min)
    def py(q2_27): return y0 + h * (math.log10(max(q2_27, 5e-4)) - ly_min) / (ly_max - ly_min)

    # Shaded Cassini +-2 sigma band (Q_2 <= 5.2e-27) and +-1 sigma band (Q_2 <= 3.4e-27)
    c.color_fill(0.86, 0.95, 0.87)
    c.rect(x0, y0, w, py(5.2) - y0, fill=True, stroke=False)
    c.color_fill(0.76, 0.90, 0.78)
    c.rect(x0, y0, w, py(3.4) - y0, fill=True, stroke=False)

    # Vertical dashed line at zero-new-scale l_D = l_Q = 0.45 pc
    c.color_stroke(0.22, 0.22, 0.55); c.linewidth(0.9); c.dash("3 2")
    c.line(px(LD_CANONICAL_PC), y0, px(LD_CANONICAL_PC), y0 + h)
    c.dash("")

    lds = np.geomspace(0.012, 0.95, 18)
    g_bo = A0_SI * U_EXT_MW * mu_boltz(U_EXT_MW)
    g_mc = A0_SI * U_EXT_MW * mu_mcgaugh(U_EXT_MW)
    pts_bo, pts_mc = [], []
    for ld in lds:
        s_bo = solve_helmholtz_qumond_2d(M_SUN, g_bo, nu_boltz_vec, float(ld), 5.0 * AU_M, 20.0 * PC_M, n_r=220, n_mu=44)
        s_mc = solve_helmholtz_qumond_2d(M_SUN, g_mc, nu_mcgaugh_vec, float(ld), 5.0 * AU_M, 20.0 * PC_M, n_r=220, n_mu=44)
        q_bo = float(np.interp(10.0 * AU_M, s_bo["r"], s_bo["Q2_prof"])) * 1e27
        q_mc = float(np.interp(10.0 * AU_M, s_mc["r"], s_mc["Q2_prof"])) * 1e27
        pts_bo.append((px(float(ld)), py(q_bo)))
        pts_mc.append((px(float(ld)), py(q_mc)))

    # Unscreened horizontal lines (l_D = 0)
    c.color_stroke(0.80, 0.15, 0.15); c.linewidth(0.8); c.dash("2 2")
    c.line(x0, py(33.15), x0 + w, py(33.15))
    c.color_stroke(0.10, 0.45, 0.78)
    c.line(x0, py(26.98), x0 + w, py(26.98))
    c.dash("")

    c.color_stroke(0.80, 0.15, 0.15); c.linewidth(1.5); c.polyline(pts_mc)
    c.color_stroke(0.10, 0.45, 0.78); c.linewidth(1.7); c.polyline(pts_bo)

    c.color_fill(0.10, 0.45, 0.78); c.color_stroke(0.05, 0.05, 0.05); c.linewidth(0.6)
    c.circle(px(LD_CANONICAL_PC), py(0.001), 3.0)

    draw_axes(c, x0, y0, w, h, "(a) Solar System Cassini Quadrupole Q2", "Coherence Length l_D (pc)", "Q2 (10^-27 s^-2)")
    c.color_fill(0.10, 0.10, 0.10)
    for ld_t, lab in [(0.01, "0.01"), (0.05, "0.05"), (0.1, "0.1"), (0.45, "0.45"), (1.0, "1.0")]:
        tx = px(ld_t); c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, lab, size=7.0, align="center")
    for q_t, lab in [(1e-3, "1e-3"), (1e-2, "0.01"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        ty = py(q_t); c.line(x0, ty, x0 + 3.5, ty); c.text(x0 - 4.0, ty - 2.5, lab, size=6.8, align="right")

    c.color_fill(0.12, 0.45, 0.18)
    c.text(x0 + 6.0, py(1.3), "Cassini 1s / 2s (Park+26)", size=6.4, bold=True)
    c.color_fill(0.80, 0.15, 0.15)
    c.text(x0 + w - 4.0, py(33.15) + 3.0, "Unscr. McGaugh (17.5s)", size=6.2, align="right")
    c.color_fill(0.10, 0.45, 0.78)
    c.text(x0 + w - 4.0, py(26.98) - 8.5, "Unscr. Boltzmann (14.1s)", size=6.2, align="right")
    c.color_fill(0.20, 0.20, 0.50)
    c.text(px(LD_CANONICAL_PC) - 3.0, y0 + 18.0, "Fiducial l_D=0.45 pc", size=6.2, bold=True, align="right")

    # Panel (b): Gaia DR3/DR4 Wide-Binary Boost gamma(s) - 1 across log10(s / kAU) in [3, 100] kAU
    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    ls_min, ls_max = math.log10(3.0), math.log10(110.0)
    b_min, b_max = -0.5, 19.0

    def bx(s): return x1 + w1 * (math.log10(s) - ls_min) / (ls_max - ls_min)
    def by(b): return y1 + h1 * (b - b_min) / (b_max - b_min)

    # Banik+24 2-sigma band (boost <= 1.86%)
    c.color_fill(0.86, 0.95, 0.87)
    c.rect(x1, by(-0.5), w1, by(1.86) - by(-0.5), fill=True, stroke=False)
    c.color_stroke(0.45, 0.45, 0.45); c.linewidth(0.6); c.dash("2 2")
    c.line(x1, by(0.0), x1 + w1, by(0.0))
    c.dash("")

    s_arr = np.geomspace(3.0, 105.0, 28)
    sol_mc0 = solve_helmholtz_qumond_2d(1.5 * M_SUN, g_mc, nu_mcgaugh_vec, 0.0, 1.0e3 * AU_M, 20.0 * PC_M, n_r=260, n_mu=48)
    sol_bo0 = solve_helmholtz_qumond_2d(1.5 * M_SUN, g_bo, nu_boltz_vec, 0.0, 1.0e3 * AU_M, 20.0 * PC_M, n_r=260, n_mu=48)
    sol_bo15 = solve_helmholtz_qumond_2d(1.5 * M_SUN, g_bo, nu_boltz_vec, 0.15, 1.0e3 * AU_M, 20.0 * PC_M, n_r=260, n_mu=48)
    sol_mc45 = solve_helmholtz_qumond_2d(1.5 * M_SUN, g_mc, nu_mcgaugh_vec, LD_CANONICAL_PC, 1.0e3 * AU_M, 20.0 * PC_M, n_r=260, n_mu=48)
    sol_bo45 = solve_helmholtz_qumond_2d(1.5 * M_SUN, g_bo, nu_boltz_vec, LD_CANONICAL_PC, 1.0e3 * AU_M, 20.0 * PC_M, n_r=260, n_mu=48)

    def wb_pts(sol):
        pts = []
        for s in s_arr:
            s_m = float(s) * 1e3 * AU_M
            g_N = G_SI * (1.5 * M_SUN) / (s_m ** 2)
            gp = float(np.interp(s_m, sol["r"], sol["g_phi_0"]))
            b = (math.sqrt(max(1.0 + gp / g_N, 1e-6)) - 1.0) * 100.0
            pts.append((bx(float(s)), by(b)))
        return pts

    c.color_stroke(0.82, 0.16, 0.16); c.linewidth(1.2); c.dash("4 2"); c.polyline(wb_pts(sol_mc0))
    c.color_stroke(0.10, 0.45, 0.78); c.linewidth(1.2); c.dash("4 2"); c.polyline(wb_pts(sol_bo0))
    c.color_stroke(0.12, 0.58, 0.30); c.linewidth(1.4); c.dash("2 2"); c.polyline(wb_pts(sol_bo15))
    c.dash("")
    c.color_stroke(0.82, 0.16, 0.16); c.linewidth(1.5); c.polyline(wb_pts(sol_mc45))
    c.color_stroke(0.10, 0.45, 0.78); c.linewidth(1.8); c.polyline(wb_pts(sol_bo45))

    draw_axes(c, x1, y1, w1, h1, "(b) Gaia Wide-Binary Boost (Zero Overshoot)", "Separation s (kAU)", "Velocity Boost gamma - 1 (%)")
    c.color_fill(0.10, 0.10, 0.10)
    for st in (5, 10, 15, 30, 50, 100):
        tx = bx(st); c.line(tx, y1, tx, y1 + 3.5); c.text(tx, y1 - 11.0, str(st), size=7.0, align="center")
    for bt in (0, 5, 10, 15):
        ty = by(bt); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, f"{bt}%", size=7.0, align="right")

    c.color_fill(0.82, 0.16, 0.16); c.text(bx(12.0), by(17.5), "Unscr. McGaugh (15.7s)", size=6.2, bold=True)
    c.color_fill(0.10, 0.45, 0.78); c.text(bx(12.0), by(5.4), "Unscr. Boltzmann (4.6s)", size=6.2, bold=True)
    c.color_fill(0.12, 0.55, 0.25); c.text(bx(38.0), by(3.4), "l_D=0.15 pc", size=6.0, bold=True)
    c.color_fill(0.10, 0.45, 0.78); c.text(bx(5.5), by(2.3), "L_UV l_D=0.45 pc (<0.4s)", size=6.2, bold=True)
    c.color_fill(0.12, 0.45, 0.18); c.text(x1 + 5.0, by(0.5), "Banik+24 2s band", size=6.0)

    c.save(PAPER / "fig1_cassini_q2_and_gaia_wide_binaries.pdf")


def make_fig2() -> None:
    """Fig 2: (a) 5-Gate Joint Survival Window in l_D; (b) Asymmetric-Binary Momentum Conservation Audit."""
    c = PDFCanvas(540.0, 232.0)
    with (RESEARCH_RES / "74_helmholtz_qumond_full_window_and_convergence.json").open("r") as f:
        d74 = json.load(f)
    rows = [r for r in d74["part_b_full_window"]["Boltzmann 1-exp(-u)"] if r["l_D_pc"] >= 0.025]

    # Panel (a): Joint 5-gate metrics vs log10(l_D / pc) in [0.025, 3.2] pc
    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    lx_min, lx_max = math.log10(0.025), math.log10(3.3)
    y_min, y_max = 0.0, 108.0

    def px(ld): return x0 + w * (math.log10(max(ld, 0.025)) - lx_min) / (lx_max - lx_min)
    def py(v): return y0 + h * (v - y_min) / (y_max - y_min)

    # Shaded PASS window l_D in [0.05, 3.0] pc
    c.color_fill(0.87, 0.96, 0.89)
    c.rect(px(0.05), y0, px(3.0) - px(0.05), h, fill=True, stroke=False)
    c.color_stroke(0.20, 0.20, 0.55); c.linewidth(0.9); c.dash("3 2")
    c.line(px(LD_CANONICAL_PC), y0, px(LD_CANONICAL_PC), y0 + h)
    c.dash("")

    pts_oc_dip = [(px(r["l_D_pc"]), py(r["min_oc_dip"] * 100.0)) for r in rows]
    pts_oc_b = [(px(r["l_D_pc"]), py(r["min_oc_g_b"] * 100.0)) for r in rows]
    pts_cas = [(px(r["l_D_pc"]), py(min(r["cas_s"] * 20.0, 104.0))) for r in rows]
    pts_ban = [(px(r["l_D_pc"]), py(min(r["ban_s"] * 20.0, 104.0))) for r in rows]

    c.color_stroke(0.55, 0.55, 0.55); c.linewidth(0.7); c.dash("2 2")
    c.line(x0, py(40.0), x0 + w, py(40.0))
    c.dash("")

    c.color_stroke(0.10, 0.58, 0.25); c.linewidth(1.7); c.polyline(pts_oc_dip)
    c.color_stroke(0.10, 0.58, 0.25); c.linewidth(1.2); c.dash("4 2"); c.polyline(pts_oc_b); c.dash("")
    c.color_stroke(0.80, 0.16, 0.16); c.linewidth(1.5); c.polyline(pts_cas)
    c.color_stroke(0.12, 0.42, 0.78); c.linewidth(1.5); c.polyline(pts_ban)

    draw_axes(c, x0, y0, w, h, "(a) Joint 5-Gate Survival Window", "Coherence Length l_D (pc)", "OC Ret. (%)  /  20 x Tension (sigma)")
    c.color_fill(0.10, 0.10, 0.10)
    for ld_t, lab in [(0.03, "0.03"), (0.1, "0.1"), (0.45, "0.45"), (1.0, "1"), (3.0, "3")]:
        tx = px(ld_t); c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, lab, size=6.8, align="center")
    for vt, lab in [(0, "0"), (20, "1s/20%"), (40, "2s/40%"), (60, "3s/60%"), (80, "80%"), (100, "100%")]:
        ty = py(vt); c.line(x0, ty, x0 + 3.5, ty); c.text(x0 - 4.0, ty - 2.5, lab, size=6.5, align="right")

    c.color_fill(0.10, 0.55, 0.22); c.text(px(0.28), py(87.0), "4 OC: L1/L2 & core >91%", size=6.2, bold=True)
    c.color_fill(0.80, 0.16, 0.16); c.text(px(0.06), py(22.5), "Cassini Q2 (0.89s)", size=6.1, bold=True)
    c.color_fill(0.12, 0.42, 0.78); c.text(px(0.07), py(10.0), "Banik+24 WB (0.33s)", size=6.1, bold=True)
    c.color_fill(0.12, 0.45, 0.18); c.text(px(0.55), py(62.0), "5-Gate PASS [0.05, 3.0] pc", size=6.8, bold=True, align="center")
    c.color_fill(0.45, 0.45, 0.45); c.text(x0 + w - 4.0, py(41.5), "2 sigma limit", size=5.9, align="right")

    # Panel (b): Asymmetric-Binary Self-Force |F_net|/F_ph at s = l_D (93 kAU) & s = 2 l_D (186 kAU)
    with (RESEARCH_RES / "76_paper7_large_s_momentum_convergence.json").open("r") as f:
        d76 = json.load(f)
    r93 = [r for r in d76 if abs(r["s_kAU"] - 93.0) < 1.0]
    r186 = [r for r in d76 if abs(r["s_kAU"] - 186.0) < 1.0]

    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    grids = [0, 1, 2]
    ly_min, ly_max = -5.5, 2.0  # log10(|F_net| / F_ph) from 3e-6 to 100

    def mx(i): return x1 + w1 * (0.14 + 0.36 * i)
    def my(v): return y1 + h1 * (math.log10(max(v, 3e-6)) - ly_min) / (ly_max - ly_min)

    # Shaded green Noether convergence zone (< 1e-3 of F_ph)
    c.color_fill(0.87, 0.96, 0.89)
    c.rect(x1, y1, w1, my(1e-3) - y1, fill=True, stroke=False)
    # Shaded red momentum-violation zone (> 0.1 of F_ph)
    c.color_fill(0.98, 0.88, 0.88)
    c.rect(x1, my(0.1), w1, (y1 + h1) - my(0.1), fill=True, stroke=False)

    pts_pt93 = [(mx(i), my(r93[i]["F_pointwise_ratio"] / r93[i]["g_phi_over_gN"])) for i in grids]
    pts_pt186 = [(mx(i), my(r186[i]["F_pointwise_ratio"] / r186[i]["g_phi_over_gN"])) for i in grids]
    pts_uv93 = [(mx(i), my(r93[i]["F_uv_direct_over_Fph"])) for i in grids]
    pts_uv186 = [(mx(i), my(r186[i]["F_uv_direct_over_Fph"])) for i in grids]

    c.color_stroke(0.82, 0.15, 0.15); c.linewidth(1.8); c.polyline(pts_pt93)
    c.color_stroke(0.85, 0.45, 0.10); c.linewidth(1.4); c.dash("4 2"); c.polyline(pts_pt186); c.dash("")
    c.color_stroke(0.10, 0.45, 0.78); c.linewidth(1.8); c.polyline(pts_uv93)
    c.color_stroke(0.10, 0.60, 0.28); c.linewidth(1.5); c.dash("3 2"); c.polyline(pts_uv186); c.dash("")

    for i in grids:
        c.color_fill(0.82, 0.15, 0.15); c.color_stroke(0.1, 0.1, 0.1); c.linewidth(0.5); c.circle(pts_pt93[i][0], pts_pt93[i][1], 2.8)
        c.color_fill(0.10, 0.45, 0.78); c.diamond(pts_uv93[i][0], pts_uv93[i][1], 3.2)
        c.color_fill(0.10, 0.60, 0.28); c.diamond(pts_uv186[i][0], pts_uv186[i][1], 2.8)

    draw_axes(c, x1, y1, w1, h1, "(b) Self-Force |F_net|/F_ph at s >= l_D", "2D Cylindrical Grid Resolution", "log10( |F_net| / F_ph )")
    c.color_fill(0.10, 0.10, 0.10)
    for i, lab in [(0, "64x120"), (1, "96x180"), (2, "128x240")]:
        tx = mx(i); c.line(tx, y1, tx, y1 + 3.5); c.text(tx, y1 - 11.0, lab, size=7.0, align="center")
    for p, lab in [(-5, "1e-5"), (-3, "1e-3"), (-1, "0.1"), (1, "10")]:
        ty = my(10.0 ** p); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, lab, size=6.6, align="right")

    c.color_fill(0.80, 0.12, 0.12); c.text(x1 + 0.5 * w1, my(35.0), "Pointwise C(S) s=l_D: 20x F_ph!", size=6.2, bold=True, align="center")
    c.color_fill(0.78, 0.38, 0.08); c.text(x1 + 0.5 * w1, my(1.5), "Pointwise s=2 l_D: 0.84x F_ph", size=6.0, bold=True, align="center")
    c.color_fill(0.10, 0.55, 0.25); c.text(x1 + 0.5 * w1, my(3.5e-4), "L_UV s=2 l_D: O(h^2) -> 4.6e-5", size=6.1, bold=True, align="center")
    c.color_fill(0.10, 0.45, 0.78); c.text(x1 + 0.5 * w1, my(6.5e-6), "L_UV s=l_D: O(h^2) -> 1.9e-5", size=6.2, bold=True, align="center")

    c.save(PAPER / "fig2_trilemma_window_and_open_clusters.pdf")


def make_fig3() -> None:
    """Fig 3: (a) Pure-F(X) Pareto No-Go Frontier vs Conservative L_UV; (b) Galileon Sound Speed."""
    c = PDFCanvas(540.0, 232.0)
    with (RESEARCH_RES / "65_wide_binary_sparc_pinch_mechanisms.json").open("r") as f:
        d65 = json.load(f)

    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    xm, xM = -1.5, 20.5
    ym, yM = 0.112, 0.144

    def px(b): return x0 + w * (b - xm) / (xM - xm)
    def py(s): return y0 + h * (s - ym) / (yM - ym)

    c.color_fill(0.86, 0.96, 0.88)
    c.rect(px(-1.5), py(0.112), px(2.0) - px(-1.5), py(0.125) - py(0.112), fill=True, stroke=False)
    c.color_stroke(0.15, 0.55, 0.25); c.linewidth(0.8); c.dash("3 2")
    c.line(px(2.0), y0, px(2.0), y0 + h)
    c.line(x0, py(0.125), x0 + w, py(0.125))
    c.dash("")

    for row in d65["part2_pure_fx_pareto"]:
        b = row["qumond_exact_pct"]
        s = row["sparc_rms"]
        if ym <= s <= yM and xm <= b <= xM:
            col = (0.78, 0.20, 0.20) if row["name"].startswith("Boltz") else ((0.55, 0.25, 0.65) if row["name"].startswith("Alg") else (0.75, 0.50, 0.10))
            c.color_fill(*col); c.color_stroke(0.15, 0.15, 0.15); c.linewidth(0.5)
            c.circle(px(b), py(s), 2.5)

    # Conservative Helmholtz-QUMOND breakthroughs at l_D = 0.45 pc (+0.00% / 0.1215 & +0.01% / 0.1160)
    c.color_fill(0.08, 0.50, 0.82); c.color_stroke(0.05, 0.05, 0.05); c.linewidth(0.7)
    c.diamond(px(0.00), py(0.1215), 4.2)
    c.color_fill(0.10, 0.60, 0.25)
    c.diamond(px(0.01), py(0.1160), 4.2)

    draw_axes(c, x0, y0, w, h, "(a) Pure-F(X) Parametric Tension vs. L_UV", "10-15 kAU Wide-Binary Boost (%)", "83 SPARC Spirals RMS (dex)")
    c.color_fill(0.10, 0.10, 0.10)
    for bt in (0, 5, 10, 15, 20):
        tx = px(bt); c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, f"{bt}%", size=7.0, align="center")
    for st in (0.115, 0.120, 0.125, 0.130, 0.135, 0.140):
        ty = py(st); c.line(x0, ty, x0 + 3.5, ty); c.text(x0 - 4.0, ty - 2.5, f"{st:.3f}", size=6.6, align="right")

    c.color_fill(0.75, 0.18, 0.18); c.text(px(9.5), py(0.134), "16-Curve Sweep: 0/16", size=6.8, bold=True)
    c.color_fill(0.08, 0.45, 0.78); c.text(px(2.4), py(0.121), "L_UV Boltz (0.00%)", size=6.2, bold=True)
    c.color_fill(0.10, 0.55, 0.22); c.text(px(2.4), py(0.1155), "L_UV McGaugh (0.01%)", size=6.2, bold=True)

    # Panel (b): Cubic Galileon 1D Perturbation Sound Speed c_r^2 / c^2 vs r (kAU)
    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    lx1, lx2 = 0.5, 2.3
    ly1, ly2 = -0.8, 3.5

    def gx(rk): return x1 + w1 * (math.log10(rk) - lx1) / (lx2 - lx1)
    def gy(cr2): return y1 + h1 * (math.log10(max(cr2, 0.16)) - ly1) / (ly2 - ly1)

    c.color_fill(0.86, 0.96, 0.88)
    c.rect(x1, y1, w1, gy(1.0) - y1, fill=True, stroke=False)
    c.color_stroke(0.15, 0.55, 0.25); c.linewidth(0.8); c.dash("3 2")
    c.line(x1, gy(1.0), x1 + w1, gy(1.0))
    c.dash("")

    r_ks = np.geomspace(3.5, 180.0, 28)
    for bt, col, dash_p in [
        (0.0, (0.82, 0.15, 0.15), "4 2"),
        (2.0, (0.80, 0.52, 0.10), ""),
        (4.0, (0.10, 0.45, 0.78), ""),
    ]:
        pts = []
        for rk in r_ks:
            st = eval_galileon_1d_stability(1.5, float(rk) * 1e3 * AU_M / PC_M, 26.8, bt)
            pts.append((gx(float(rk)), gy(st["cr2"])))
        c.color_stroke(*col); c.linewidth(1.6); c.dash(dash_p); c.polyline(pts)
    c.dash("")

    draw_axes(c, x1, y1, w1, h1, "(b) Cubic Galileon Sound Speed c_r^2 / c^2", "Radius r (kAU)", "log10( c_r^2 / c^2 )")
    c.color_fill(0.10, 0.10, 0.10)
    for rk, lab in [(5, "5"), (10, "10"), (20, "20"), (50, "50"), (100, "100")]:
        tx = gx(rk); c.line(tx, y1, tx, y1 + 3.5); c.text(tx, y1 - 11.0, lab, size=7.0, align="center")
    for lgv, lab in [(0, "1"), (1, "10"), (2, "100"), (3, "1000")]:
        ty = gy(10.0 ** lgv); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, lab, size=6.8, align="right")

    c.color_fill(0.82, 0.15, 0.15); c.text(gx(6.5), gy(1800), "Pure Spatial (beta_t=0)", size=6.3, bold=True)
    c.color_fill(0.75, 0.45, 0.08); c.text(gx(7.5), gy(2.4), "4D Covariant (beta_t=2)", size=6.2, bold=True)
    c.color_fill(0.10, 0.45, 0.78); c.text(gx(6.0), gy(0.22), "Aether-Coupled (beta_t=4): Subluminal", size=6.2, bold=True)

    c.save(PAPER / "fig3_pareto_nogo_and_galileon_stability.pdf")


def main() -> None:
    print("Generating upgraded Paper VII vector PDF figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in paper/.")


if __name__ == "__main__":
    main()
