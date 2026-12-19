"""
论文图和结果表: 只读 paper/data/(由 run_plans.py 生成), 不再规划。
图存到 paper/figures/(PDF 矢量图 + 300 dpi PNG), 表存到 paper/results.md 和 paper/results.csv。

运行(在 cs_simulation/ 下):  python shape_control/paper/make_figures.py
图上的文字用英文(直接放进论文); 配色: 类别用固定顺序的色盘, 高度用单色顺序色阶, 误差用蓝-灰-红发散色阶。
"""
from __future__ import annotations

import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
STEP = 1e-3                                                          # 1 个轨迹点 = 1 ms(cs_process.STEP_TIME_S)

# ---------------------------------------------------------------- 样式
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # 类别色, 固定顺序
TEXT, TEXT2, GRID, FOOT = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
SEQ = LinearSegmentedColormap.from_list("height", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("error", ["#0f4a96", "#6aabf1", "#efefef", "#f39a9a", "#b8292a"])
SPEED = LinearSegmentedColormap.from_list("speed", ["#fde8da", "#f9b48a", "#f47230", "#bf5016", "#6e2c09"])
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.titlecolor": TEXT, "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlelocation": "left",
})
W1, W2 = 3.5, 7.2                                                    # 单栏 / 双栏宽度 inch

MAIN = ["dome_30x20x3", "wedge_30x16x2.5", "two_bumps", "tian_40x6x1", "frustum_45x4", "berlin_bear"]
NAMES = {"dome_30x20x3": "Dome 30×20×3", "wedge_30x16x2.5": "Wedge 30×16×2.5", "two_bumps": "Two bumps",
         "tian_40x6x1": "Grid 40×6×1", "frustum_45x4": "Frustum 45°, h 4", "berlin_bear": "Bear relief"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("  ->", name)


def panel(ax, s):
    ax.set_title(s, fontweight="bold", loc="left")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def en_label(s):
    """起点标签(规划器打印的中文) -> 英文。"""
    m = re.match(r"(?:(\d+) 层错位 × )?(\d+) (?:笔平行笔画\((\d+)°\)|圈沿轮廓)", s)
    if not m:
        return s
    layers, n, ang = m.groups()
    base = f"parallel passes {ang}° ({n} strokes)" if ang is not None else f"contour rings ({n} rings)"
    return (f"{layers} staggered layers × " if layers else "") + base


# ---------------------------------------------------------------- 数据
def runs(name):
    """一个算例的所有重复(<名字>, <名字>_r2, ...)的 json。"""
    out = []
    for suf in [""] + [f"_r{i}" for i in range(2, 10)]:
        p = os.path.join(DATA, name + suf + ".json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def load(name):
    return np.load(os.path.join(DATA, name + ".npz"))


def crop(d, pad=6.0):
    """目标(高于最高处 2% 的区域)外扩 pad mm 的范围。"""
    T = d["T_fine"]
    jj, ii = np.nonzero(T > 0.02 * T.max())
    fx, fy = d["fx"], d["fy"]
    return (max(fx[0], fx[ii.min()] - pad), min(fx[-1], fx[ii.max()] + pad),
            max(fy[0], fy[jj.min()] - pad), min(fy[-1], fy[jj.max()] + pad))


def section_point(T):
    """离目标边缘最远的点(和 plan3d_io.section_point 一样)。"""
    depth = distance_transform_edt(T > 0.02 * T.max())
    jj, ii = np.nonzero(depth >= 0.999 * depth.max())
    k = np.argsort(jj * T.shape[1] + ii)[jj.size // 2]
    return int(jj[k]), int(ii[k])


def kin(P):
    """1 ms 点列 (N,2|3) -> 速度 mm/s (N-1), 加速度 m/s2 (N-2)。"""
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / STEP
    a = np.linalg.norm(np.diff(P, 2, axis=0), axis=1) / STEP ** 2 / 1000.0
    return v, a


def spread(name, key, src="metrics"):
    vals = np.array([r[src][key] for r in runs(name)], dtype=float)
    return vals.mean(), vals.min(), vals.max(), len(vals)


# ---------------------------------------------------------------- 图 1: 方法流程
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f2f7fe", ec=C[0], fs=6.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=fs, color=TEXT2, linespacing=1.25)

    def arrow(p, q, rad=0.0, txt=None, off=(0, 0)):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=TEXT2,
                                     connectionstyle=f"arc3,rad={rad}"))
        if txt:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, ha="center", va="center", fontsize=6.3,
                    color=TEXT2)

    box(0.5, 20, 15, 14, "Target", "height map T(x, y)\nfrom formula or STL\n(top surface)")
    box(18.5, 20, 15, 14, "Geometry", "footprint polygon,\nwalls → edge\nweights W,\nlayer count L")
    box(36.5, 20, 27, 14, "Start candidates", "parallel passes (2 directions),\ncontour rings; connected route,\ndwell-time QP for speeds; each\noptimised once, lowest model error")
    box(66.5, 20, 33, 14, "Trajectory optimisation", "cubic B-spline, control point every 10 ms\n+ global time scale; min Σ W(η·H_lin + δ − T)²\ns.t. |a_tip| ≤ 0.97·2 m/s², |v| ≤ 0.97·500 mm/s\naugmented Lagrangian + L-BFGS-B", fs=5.7)
    box(66.5, 1.5, 33, 14, "Nonlinear simulation", "1 ms steps, 0.1 mm grid: tilted cone jet,\nincidence efficiency, growth along normal;\nnozzle rise and tilt smoothed until the\ntip speed and acceleration limits hold", fc="#fff4ec", ec=C[1], fs=5.9)
    box(33.5, 1.5, 26, 14, "Model correction", "gain map η = h_sim / H_lin,\nresidual δ, nozzle-motion\nterms; keep the best round", fc="#fff4ec", ec=C[1])
    box(0.5, 1.5, 25, 14, "Output", "1 ms trajectory: spray point,\nnozzle position and axis,\nsimulated height map", fc="#effaf6", ec=C[2])
    arrow((16.3, 27), (18.1, 27)); arrow((34.3, 27), (36.1, 27)); arrow((64.3, 27), (66.1, 27))
    arrow((83, 19.4), (83, 16.2), txt="simulate", off=(4.0, 0))
    arrow((66.1, 8.5), (60.3, 8.5))
    arrow((60.3, 15.0), (66.6, 19.6), txt="3 rounds", off=(-4.2, 1.6))
    arrow((33.1, 8.5), (26.3, 8.5), txt="best", off=(0, 1.8))
    save(fig, "fig01_pipeline")


# ---------------------------------------------------------------- 图 2: 沉积模型
def fig_model():
    m = np.load(os.path.join(DATA, "model_validation.npz"))
    with open(os.path.join(DATA, "model_validation.json"), encoding="utf-8") as f:
        info = json.load(f)
    mat = {"fe": "316L", "cu": "Cu"}
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.0))
    ax = axes[0, 0]
    ax.plot(m["spot_r"], m["spot_rate"], color=TEXT2, lw=1.2)
    ax.axvline(info["spot_radius_mm"], color=TEXT2, lw=0.6, ls=":")
    ax.text(info["spot_radius_mm"] - 0.1, m["spot_rate"].max() * 0.9, f"R₀ = {info['spot_radius_mm']:.2f} mm",
            ha="right", fontsize=6.5, color=TEXT2)
    ax.set_xlabel("distance from spot centre r / mm"); ax.set_ylabel("growth rate / mm s⁻¹")
    panel(ax, "(a) Spot kernel, nozzle at rest"); grid(ax)
    ax = axes[0, 1]
    for i, v in enumerate(m["speeds"]):                        # 灰色 + 线型: 本图里蓝色只表示送粉率
        ax.plot(m["prof_y"], m["profiles"][i], color=TEXT2, ls=("-", "--", ":")[i], lw=1.2, label=f"{v:g} mm/s")
    ax.set_xlim(-6, 6); ax.set_xlabel("y / mm"); ax.set_ylabel("height / mm")
    ax.legend(loc="upper right"); panel(ax, f"(b) Model track, {info['feed_rpm']:g} min⁻¹ (planning)"); grid(ax)
    mv, mm_, mf = m["meas"], m["meas_material"], m["meas_feed"]
    fcol = {5.0: "#84b9f3", 7.0: "#0f4a96"}                    # 同一送粉率: 模型线和实测点同色
    for ax, col, ylab, title in ((axes[0, 2], 1, "peak height / mm", "(c) Peak height"),
                                 (axes[1, 0], 2, "FWHM / mm", "(d) Track width (FWHM)"),
                                 (axes[1, 1], 3, "cross-section area / mm²", "(e) Cross-section area")):
        ax.plot(m["model"][:, 0], m["model"][:, col], ":", color=TEXT2, lw=1.0,
                label=f"model {info['feed_rpm']:g} min⁻¹ (plan)")
        for k, f in enumerate(m["feeds"]):
            mb = m["model_by_feed"][k]
            ax.plot(mb[:, 0], mb[:, col], "-", color=fcol[float(f)], lw=1.4, label=f"model {f:g} min⁻¹")
        for key, mk in (("cu", "s"), ("fe", "^")):
            for f in m["feeds"]:
                sel = (mm_ == key) & (mf == f)
                ax.plot(mv[sel, 0], mv[sel, col], mk, color=fcol[float(f)], ms=4.5, ls="none", mec="white", mew=0.5)
        ax.set_xlabel("traverse speed / mm s⁻¹"); ax.set_ylabel(ylab); ax.set_xticks(m["speeds"])
        ax.set_ylim(bottom=0); panel(ax, title); grid(ax)
    for key, mk in (("cu", "s"), ("fe", "^")):                 # 图例里只说明形状 = 材料
        axes[1, 0].plot([], [], mk, color=TEXT2, ms=4.5, ls="none", mec="white", mew=0.5, label=f"{mat[key]} measured")
    axes[1, 0].legend(loc="lower center", bbox_to_anchor=(0.55, 0.0), fontsize=5.6, handlelength=1.4, ncol=2,
                      columnspacing=0.8, handletextpad=0.4)
    ax = axes[1, 2]
    for j, (key, arr) in enumerate((("cu", m["ang_cu"]), ("fe", m["ang_fe"]))):
        a, e = arr
        ax.plot(a[:-1], e[:-1], "-o", color=C[1 + j], ms=4, label=mat[key])
        ax.plot(a[-2:], e[-2:], "--", color=C[1 + j], lw=1.0)
    ax.axvspan(45, 90, color=GRID, lw=0)
    ax.text(47, 0.92, "extrapolated", fontsize=6.3, color=TEXT2)
    ax.set_xlim(0, 80); ax.set_ylim(0, 1.05)
    ax.set_xlabel("incidence angle / °"); ax.set_ylabel("relative deposition")
    ax.legend(loc="lower left", fontsize=6.3, handlelength=1.6); panel(ax, "(f) Incidence-angle efficiency"); grid(ax)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig02_deposition_model")


# ---------------------------------------------------------------- 图 3: 起点候选
def fig_starts(names=("tian_40x6x1", "berlin_bear")):
    names = [n for n in names if os.path.exists(os.path.join(DATA, n + ".npz"))]
    fig, axes = plt.subplots(len(names), 3, figsize=(W2, 2.55 * len(names)), squeeze=False)
    for r, name in enumerate(names):
        d, info = load(name), runs(name)[0]
        x0, x1, y0, y1 = crop(d, 10.0)
        for c in range(3):
            ax = axes[r, c]
            if c >= len(info["candidates"]):
                ax.axis("off"); continue
            cand = info["candidates"][c]
            ax.contourf(d["fx"], d["fy"], d["T_fine"] > 0.02 * d["T_fine"].max(), levels=[0.5, 1.5], colors=[FOOT])
            xy = d[f"cand{c}_xy"]
            ax.plot(xy[:, 0], xy[:, 1], color=C[0], lw=0.45)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
            sel = cand["label"] == info["start"]
            ax.set_title(f"{en_label(cand['label'])}\nmodel RMSE {cand['model_rmse']:.3f} mm" + ("  — selected" if sel else ""),
                         fontsize=7, fontweight="bold" if sel else "normal")
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(C[1] if sel else GRID); s.set_linewidth(1.4 if sel else 0.6)
            ax.set_xlabel("x / mm")
            if c == 0:
                ax.set_ylabel(f"{NAMES.get(name, name)}\ny / mm")
    fig.tight_layout()
    save(fig, "fig03_start_candidates")


# ---------------------------------------------------------------- 图 4: 结果总览
def fig_gallery():
    names = [n for n in MAIN if os.path.exists(os.path.join(DATA, n + ".npz"))]
    ratios = []
    for name in names:
        x0, x1, y0, y1 = crop(load(name))
        ratios.append(max((y1 - y0) / (x1 - x0), 0.45))
    col_w = (W2 - 0.55) / 4
    fig, axes = plt.subplots(len(names), 4, figsize=(W2, col_w * sum(ratios) + 0.25 * len(names) + 0.9), squeeze=False,
                             gridspec_kw=dict(height_ratios=ratios))
    for r, name in enumerate(names):
        d, info = load(name), runs(name)[0]
        T, h, fx, fy = d["T_fine"], d["h"], d["fx"], d["fy"]
        H = float(T.max())
        ext = [fx[0], fx[-1], fy[0], fy[-1]]
        x0, x1, y0, y1 = crop(d)
        im_h = axes[r, 0].imshow(T / H, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=1.25)
        axes[r, 1].imshow(h / H, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=1.25)
        im_e = axes[r, 2].imshow((h - T) / H, origin="lower", extent=ext, cmap=DIV, vmin=-0.5, vmax=0.5)
        ax = axes[r, 3]
        P, v = d["knots"], d["knot_v"]
        lc = LineCollection(np.stack((P[:-1], P[1:]), axis=1), cmap=SPEED, norm=LogNorm(5, 500), linewidths=0.55)
        lc.set_array(np.clip(0.5 * (v[:-1] + v[1:]), 5, 500))
        ax.add_collection(lc)
        ax.contour(fx, fy, T, levels=[0.02 * H], colors=TEXT2, linewidths=0.4)
        for ax in axes[r]:
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
            ax.tick_params(length=2, pad=1)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(GRID)
        m = info["metrics"]
        axes[r, 0].set_ylabel(f"{NAMES[name]}\nH = {H:.3g} mm", fontsize=7)
        for ax, txt in ((axes[r, 2], f"RMSE {m['rmse']:.3f} mm"), (axes[r, 3], f"{m['spray_time']:.0f} s, L = {info['layers']}")):
            ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=6, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        if r < len(names) - 1:
            for ax in axes[r]:
                ax.tick_params(labelbottom=False)
    for c, t in enumerate(("target T / H", "simulated h / H", "error (h − T) / H", "spray-point path")):
        axes[0, c].text(0.5, 1.08, t, transform=axes[0, c].transAxes, ha="center", fontweight="bold", fontsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("x / mm", fontsize=6.5)
    fig.tight_layout(h_pad=0.5, w_pad=0.4, rect=(0, 0.055, 1, 1))
    for c, (im, lab, kw) in enumerate(((im_h, "height / H", dict(extend="max")), (im_e, "error / H", dict(extend="both")),
                                       (lc, "speed / mm s⁻¹ (log)", dict()))):
        pos = [axes[-1, 0].get_position(), axes[-1, 2].get_position(), axes[-1, 3].get_position()][c]
        x_l = pos.x0 if c != 0 else axes[-1, 0].get_position().x0
        w = pos.width if c != 0 else axes[-1, 1].get_position().x1 - x_l
        cax = fig.add_axes([x_l, 0.025, w, 0.012])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", **kw)
        cb.set_label(lab, fontsize=6.5); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_linewidth(0.4)
    save(fig, "fig04_results_gallery")


# ---------------------------------------------------------------- 图 5: 截面
def fig_sections():
    names = [n for n in MAIN if os.path.exists(os.path.join(DATA, n + ".npz"))]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.6), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        d, info = load(name), runs(name)[0]
        T, h, hb, fx = d["T_fine"], d["h"], d["baseline_h"], d["fx"]
        jy, ix = section_point(T)
        x0, x1, _, _ = crop(d, 5.0)
        ax.plot(fx, T[jy], "--", color=TEXT, lw=1.0, label="target")
        ax.plot(fx, hb[jy], color=C[1], lw=1.0, label="initial route only")
        ax.plot(fx, h[jy], color=C[0], lw=1.2, label="optimised")
        ax.set_xlim(x0, x1); ax.set_ylim(bottom=0)
        ax.set_title(f"{NAMES[name]}  (y = {d['fy'][jy]:.0f} mm)", fontsize=7)
        ax.set_xlabel("x / mm"); grid(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("height / mm")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=1.0, rect=(0, 0, 1, 0.94))
    save(fig, "fig05_sections")


# ---------------------------------------------------------------- 图 6: 约束
def fig_constraints(name="berlin_bear"):
    if not os.path.exists(os.path.join(DATA, name + ".npz")):
        name = "tian_40x6x1"
    d, info = load(name), runs(name)[0]
    pts, tip, btip = d["pts"], d["tip"][:3].T, d["baseline_tip"][:3].T
    lim = info["limits"]
    v_sp, _ = kin(pts[:, :2])
    v_tip, a_tip = kin(tip)
    _, a_b = kin(btip)
    t = (np.arange(len(pts)) + 0.5) * STEP
    tb = (np.arange(len(btip)) + 0.5) * STEP
    tilt = np.degrees(np.arccos(np.clip(-pts[:, 6], -1, 1)))
    fig, axes = plt.subplots(5, 1, figsize=(W2, 5.6), sharex=True)
    ax = axes[0]
    lo, hi = info["process"]["v_experiments_mm_s"]
    ax.axhspan(lo, hi, color=GRID, lw=0)
    ax.text(t[-1], (lo + hi) / 2, "calibrated speed range", ha="right", va="center", fontsize=6, color=TEXT2)
    ax.plot(t[1:], v_tip, color=C[1], lw=0.5, label="nozzle tip")
    ax.plot(t[1:], v_sp, color=C[0], lw=0.5, label="spray point")
    ax.axhline(lim["v_top_mm_s"], color=TEXT, lw=0.7, ls="--")
    ax.set_ylabel("speed\n/ mm s⁻¹"); ax.set_ylim(0, lim["v_top_mm_s"] * 1.1)
    ax.legend(loc="upper left", ncol=2, fontsize=6.3); panel(ax, f"(a) Speed — {NAMES.get(name, name)}")
    amax = max(a_b.max(), a_tip.max()) * 1.05
    for ax, tt, a, col, title in ((axes[1], t[1:-1], a_tip, C[0], "(b) Nozzle-tip acceleration, optimised trajectory"),
                                  (axes[2], tb[1:-1], a_b, C[1], "(c) Nozzle-tip acceleration, initial route (no optimisation)")):
        ax.plot(tt, a, color=col, lw=0.4)
        ax.axhline(lim["a_tip_m_s2"], color=TEXT, lw=0.7, ls="--")
        ax.set_ylim(0, amax); ax.set_ylabel("|a| / m s⁻²")
        ax.text(0.995, 0.92, f"max {a.max():.2f} m/s²", transform=ax.transAxes, ha="right", va="top", fontsize=6.3)
        panel(ax, title)
    axes[3].plot(t, tilt, color=C[2], lw=0.5)
    axes[3].set_ylabel("tilt / °"); panel(axes[3], "(d) Nozzle tilt from vertical")
    axes[4].plot(t, pts[:, 3], color=C[6], lw=0.5)
    axes[4].set_ylabel("rise / mm"); panel(axes[4], "(e) Nozzle rise (standoff kept at 30 mm)")
    axes[4].set_xlabel("time / s"); axes[4].set_xlim(0, max(t[-1], tb[-1]))
    for ax in axes:
        grid(ax)
    fig.tight_layout(h_pad=0.4)
    save(fig, "fig06_constraints")


# ---------------------------------------------------------------- 图 7: 收敛
def fig_convergence():
    names = [n for n in MAIN if runs(n)]
    fig, ax = plt.subplots(figsize=(W1, 2.9))
    xs = np.arange(5)
    for i, name in enumerate(names):
        rs = runs(name)
        H = rs[0]["metrics"]["height"]
        Y = np.array([[r["baseline_metrics"]["rmse"]] + r["history"] for r in rs]) / H * 100
        mean = Y.mean(axis=0)
        ax.plot(xs, mean, "-o", color=C[i], ms=3.5, label=NAMES[name])
        if len(rs) > 1:
            ax.vlines(xs, Y.min(axis=0), Y.max(axis=0), color=C[i], lw=0.8)
    ax.set_xticks(xs, ["initial\nroute", "start\n(linear)", "round 1", "round 2", "round 3"])
    ax.set_ylabel("RMSE / H  (%)"); ax.set_ylim(bottom=0); grid(ax)
    ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.25))
    fig.tight_layout()
    save(fig, "fig07_convergence")


# ---------------------------------------------------------------- 图 8: 对比实验
ABL = [("tian_40x6x1", "Grid: default (auto start)", 0), ("tian_40x6x1_rings", "Grid: contour rings only", 1),
       ("tian_40x6x1_passes", "Grid: parallel passes only", 1), ("tian_40x6x1_noweight", "Grid: no edge weighting", 1),
       ("frustum_45x4", "Frustum: auto layers", 0), ("frustum_45x4_L1", "Frustum: single layer", 1),
       ("dome_30x20x3", "Dome: nozzle follows normal", 0), ("dome_30x20x3_vertical", "Dome: vertical nozzle", 1)]


def fig_ablation():
    have = [a for a in ABL if runs(a[0])]
    fig = plt.figure(figsize=(W2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.85], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    for k, (name, lab, variant) in enumerate(have):
        rs = runs(name)
        vals = np.array([r["metrics"]["rmse"] for r in rs])
        y = len(have) - 1 - k
        ax.hlines(y, vals.min(), vals.max(), color=C[variant], lw=1.0)
        ax.plot(vals, np.full(vals.size, y), "o", color=C[variant], ms=4, mec="white", mew=0.5)
        L = rs[0]["layers"]
        ax.text(vals.max() + 0.003, y, f"{vals.mean():.3f}" + (f"  (L={L})" if name.startswith("frustum") else ""),
                va="center", fontsize=6.2, color=TEXT2)
    ax.set_yticks(range(len(have)), [a[1] for a in have][::-1], fontsize=6.5)
    ax.set_xlabel("RMSE / mm (each dot = one run)"); ax.set_xlim(0, 0.175); grid(ax, "x")
    panel(ax, "(a) Ablations")
    sub = gs[1].subgridspec(2, 1, hspace=0.45)
    for i, (name, lab) in enumerate((("frustum_45x4_L1", "single layer"), ("frustum_45x4", "auto layers"))):
        ax = fig.add_subplot(sub[i])
        if not runs(name):
            ax.axis("off"); continue
        d, info = load(name), runs(name)[0]
        T, h, fx, fy = d["T_fine"], d["h"], d["fx"], d["fy"]
        im_e = ax.imshow((h - T) / T.max(), origin="lower", extent=[fx[0], fx[-1], fy[0], fy[-1]], cmap=DIV, vmin=-0.3, vmax=0.3)
        x0, x1, y0, y1 = crop(d, 3.0)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        if i == 0:
            ax.text(0.0, 1.42, "(b) Frustum error", transform=ax.transAxes, fontweight="bold", fontsize=8)
        ax.set_title(f"{lab}, L = {info['layers']}", fontsize=6.5)
        ax.tick_params(labelsize=6)
        if i == 1:
            ax.set_xlabel("x / mm")
            cax = ax.inset_axes([0.0, -0.75, 1.0, 0.09])
            cb = fig.colorbar(im_e, cax=cax, orientation="horizontal", extend="both")
            cb.set_label("error (h − T) / H", fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    ax = fig.add_subplot(gs[2])
    d = load("tian_40x6x1")
    x0, x1, y0, y1 = crop(d, 3.0)
    im = ax.imshow(d["weights"], origin="lower", extent=[d["cx"][0], d["cx"][-1], d["cy"][0], d["cy"][-1]],
                   cmap=SEQ.reversed(), vmin=0, vmax=1)
    ax.contour(d["fx"], d["fy"], d["T_fine"], levels=[0.5 * d["T_fine"].max()], colors=TEXT2, linewidths=0.4)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xlabel("x / mm")
    cax = ax.inset_axes([1.05, 0.0, 0.06, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4); cb.set_label("weight W", fontsize=6.5)
    ax.set_ylabel("y / mm")
    panel(ax, "(c) Edge weights, grid")
    save(fig, "fig08_ablation")


# ---------------------------------------------------------------- 结果表
COLS = [("case", "case"), ("shape", "shape"), ("H_mm", "H / mm"), ("layers", "L"), ("start", "start"),
        ("rmse", "RMSE / mm"), ("rmse_range", "RMSE range"), ("max_err", "max err / mm"), ("spray_time", "time / s"),
        ("v_median", "median v / mm s⁻¹"), ("tip_v", "max tip v / mm s⁻¹"), ("tip_a", "max tip a / m s⁻²"),
        ("tilt", "max tilt / °"), ("vol", "V_sim / V_target"), ("outside", "off target"), ("off_window", "t outside 250–500 mm/s"),
        ("base_rmse", "initial-route RMSE / mm"), ("base_a", "initial-route max tip a / m s⁻²"), ("runs", "runs"),
        ("plan_s", "plan time / s")]


def tables():
    rows = []
    for name in MAIN + [a[0] for a in ABL if a[0] not in MAIN]:
        rs = runs(name)
        if not rs:
            continue
        r0, M = rs[0], lambda key, src="metrics": np.mean([r[src][key] for r in rs])
        rm = np.array([r["metrics"]["rmse"] for r in rs])
        rows.append(dict(case=name, shape=NAMES.get(r0["demo"], r0["demo"]), H_mm=f"{r0['metrics']['height']:.3g}",
                         layers=str(r0["layers"]), start=en_label(r0["start"]), rmse=f"{rm.mean():.3f}",
                         rmse_range=f"{rm.min():.3f}–{rm.max():.3f}", max_err=f"{M('max_err'):.2f}",
                         spray_time=f"{M('spray_time'):.1f}", v_median=f"{M('v_median'):.0f}",
                         tip_v=f"{max(r['metrics']['tip_speed_max'] for r in rs):.0f}",
                         tip_a=f"{max(r['metrics']['tip_accel_max'] for r in rs):.2f}", tilt=f"{M('tilt_max'):.0f}",
                         vol=f"{np.mean([r['metrics']['volume_sim'] / r['metrics']['volume_target'] for r in rs]):.2f}",
                         outside=f"{M('outside') * 100:.0f}%", off_window=f"{M('off_window') * 100:.0f}%",
                         base_rmse=f"{M('rmse', 'baseline_metrics'):.3f}",
                         base_a=f"{max(r['baseline_metrics']['tip_accel_max'] for r in rs):.2f}", runs=str(len(rs)),
                         plan_s=f"{np.mean([r['plan_seconds'] for r in rs]):.0f}"))
    with open(os.path.join(HERE, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in COLS])
        for r in rows:
            w.writerow([r[c[0]] for c in COLS])
    env = runs(rows[0]["case"])[0]["environment"] if rows else {}
    lines = ["# 结果表（由 make_figures.py 从 data/ 生成，勿手改）", "",
             f"规划代码版本 `{env.get('git_head')}`，规划代码有未提交改动：{env.get('planner_files_modified')}；"
             f"后端 {env.get('backend')}（{env.get('gpu')}）；日期 {env.get('date')}。",
             "RMSE 和其余各列是每个算例全部重复运行的平均值；max tip v / max tip a / initial-route max tip a 取所有运行里的最大值。", "",
             "| " + " | ".join(c[1] for c in COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        lines.append("| " + " | ".join(r[c[0]] for c in COLS) + " |")
    lines += ["", "## 田字：墙边与内部的误差（求解网格 0.5 mm）", "",
              "内部 = 目标内、离墙超过一个喷斑半径（默认算例里权重 W = 1 的点）；墙边 = 目标内其余的点。三次运行的平均值和范围。", "",
              "| case | start | interior RMSE / mm | near-wall RMSE / mm | in-target RMSE / mm |", "|---|---|---|---|---|"]
    lines += grid_regions()
    lines += feed_table()
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("  -> results.md, results.csv")


def feed_table():
    """送粉率对比: 主算例在 4 /min(Parameter_3d.ini, 默认)和实验做过的 5、7 /min 下的结果。"""
    with open(os.path.join(DATA, "model_validation.json"), encoding="utf-8") as fh:
        ini_feed = json.load(fh)["feed_rpm"]                    # 默认算例用的 Parameter_3d.ini 送粉率
    out = []
    for name in MAIN:
        for suf, feed, step in (("", ini_feed, 2.0), ("_f5", 5.0, 2.0), ("_f7", 7.0, 2.0), ("_f5_s1.5", 5.0, 1.5)):
            rs = runs(name + suf)
            if not rs:
                continue
            M = lambda key: np.mean([r["metrics"][key] for r in rs])
            rm = np.array([r["metrics"]["rmse"] for r in rs])
            vol = np.mean([r["metrics"]["volume_sim"] / r["metrics"]["volume_target"] for r in rs])
            out.append(f"| {NAMES.get(name, name)} | {feed:g} | {step:g} | {rs[0]['layers']} | {en_label(rs[0]['start'])} | "
                       f"{rm.mean():.3f} ({rm.min():.3f}–{rm.max():.3f}) | {M('spray_time'):.1f} | {M('v_median'):.0f} | "
                       f"{M('off_window') * 100:.0f}% | {max(r['metrics']['tip_speed_max'] for r in rs):.0f} | "
                       f"{max(r['metrics']['tip_accel_max'] for r in rs):.2f} | {vol:.2f} | {M('outside') * 100:.0f}% | "
                       f"{np.mean([r['plan_seconds'] for r in rs]):.0f} | {len(rs)} |")
    if not any(" | 5 | " in r or " | 7 | " in r for r in out):
        return []
    return ["", "## 送粉率和道距对比（主算例）", "",
            "默认送粉率 4 /min ，单道实验做过 5–7 /min ；初始路线道距默认 2 mm，"
            "实验做过 0.5–1.5 mm。这里按 5、7 /min（道距 2 mm）和 5 /min + 1.5 mm 重新规划，其余设置不变。"
            "各列是全部重复运行的平均值（RMSE 带范围），max tip v / a 取最大值。", "",
            "| shape | feed / min⁻¹ | spacing / mm | L | start | RMSE / mm | spray time / s | median v / mm s⁻¹ | "
            "t outside 250–500 mm/s | max tip v / mm s⁻¹ | max tip a / m s⁻² | V_sim/V_target | off-target | plan time / s | runs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + out


def grid_regions():
    """田字各变体: 离墙远的内部、墙边、整个目标内的 RMSE。内部按默认算例的权重(W = 1)划分。"""
    if not runs("tian_40x6x1"):
        return []
    ref = load("tian_40x6x1")
    T, k = ref["T"], int(ref["k"])
    tgt = T > 0.02 * T.max()
    inner = tgt & (ref["weights"] > 0.999)
    out = []
    for name in ("tian_40x6x1", "tian_40x6x1_rings", "tian_40x6x1_passes", "tian_40x6x1_noweight"):
        vals = []
        for suf in [""] + [f"_r{i}" for i in range(2, 10)]:
            p = os.path.join(DATA, name + suf + ".npz")
            if os.path.exists(p):
                e = np.load(p)["h"][::k, ::k] - T
                vals.append([np.sqrt(np.mean(e[m] ** 2)) for m in (inner, tgt & ~inner, tgt)])
        if vals:
            v = np.array(vals)
            cell = lambda j: f"{v[:, j].mean():.3f} ({v[:, j].min():.3f}–{v[:, j].max():.3f})"
            out.append(f"| {name} | {en_label(runs(name)[0]['start'])} | {cell(0)} | {cell(1)} | {cell(2)} |")
    return out


# ---------------------------------------------------------------- 图 9: 送粉率和道距
PROC = [("", "4 min⁻¹, 2 mm (default)"), ("_f5", "5 min⁻¹, 2 mm"), ("_f7", "7 min⁻¹, 2 mm"), ("_f5_s1.5", "5 min⁻¹, 1.5 mm")]


def fig_process():
    if not runs(MAIN[0] + "_f7"):
        return
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.08))
    n = len(PROC)
    for i, name in enumerate(MAIN):
        y0 = len(MAIN) - 1 - i
        for j, (suf, lab) in enumerate(PROC):
            rs = runs(name + suf)
            if not rs:
                continue
            y = y0 + 0.3 - 0.6 * j / (n - 1)
            e = np.array([r["metrics"]["rmse"] for r in rs])
            axes[0].hlines(y, e.min(), e.max(), color=C[j], lw=1.0)
            axes[0].plot(e, np.full(e.size, y), "o", color=C[j], ms=3.5, mec="white", mew=0.4,
                         label=lab if i == 0 else None)
            v = np.array([r["metrics"]["v_median"] for r in rs])
            axes[1].plot(v.mean(), y, "o", color=C[j], ms=3.5, mec="white", mew=0.4)
    for ax in axes:
        ax.set_ylim(-0.6, len(MAIN) - 0.4)
        for k in range(len(MAIN) - 1):
            ax.axhline(k + 0.5, color=GRID, lw=0.5)
    axes[0].set_yticks(range(len(MAIN)), [NAMES[m] for m in MAIN][::-1], fontsize=6.5)
    axes[0].set_xlabel("RMSE / mm (each dot = one run)"); axes[0].set_xlim(0, 0.18); grid(axes[0], "x")
    panel(axes[0], "(a) Shape error")
    axes[1].axvspan(250, 500, color=GRID, lw=0)
    axes[1].text(260, len(MAIN) - 0.75, "calibrated\n250–500 mm/s", fontsize=6.2, color=TEXT2, va="top")
    axes[1].set_xscale("log"); axes[1].set_xlim(10, 600); axes[1].set_yticks([])
    axes[1].set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"]); axes[1].minorticks_off()
    axes[1].set_xlabel("median spray-point speed / mm s⁻¹"); grid(axes[1], "x")
    panel(axes[1], "(b) Speed")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.85, bottom=0.17)
    save(fig, "fig09_feed_spacing")


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_pipeline()
    fig_model()
    fig_starts()
    fig_gallery()
    fig_sections()
    fig_constraints()
    fig_convergence()
    fig_ablation()
    fig_process()
    tables()


if __name__ == "__main__":
    main()
