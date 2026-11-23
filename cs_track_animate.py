"""
喷涂过程动画: 用 cs_track_planner 规划, 然后一遍一遍地把涂层长出来。

每一帧 = 喷嘴沿某条轨道走完一遍(轨道垂直于画面, 所以画面里喷嘴只是停在该轨道的 x 位置)。
上图: 截面, 虚线是目标, 灰色是已有涂层, 橙色是这一遍新增的部分。
下图: 每条轨道的计划遍数(浅色)和已完成遍数(深色), 当前轨道标橙色。

运行:  python shape_control/cs_track_animate.py                 # 四个示例目标各出一个 gif
       python shape_control/cs_track_animate.py two_bumps       # 只做指定的目标
输出:  outputs/track_anim_<目标名>.gif
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MaxNLocator

from cs_track_planner import TrackPlanner, demo_targets

FPS = 10
HOLD = 20          # 结尾停留帧数


def record(planner, plan):
    """按规划逐遍执行, 记下每一遍前后的剖面、喷斑范围, 以及到这一遍为止各轨道完成的遍数。"""
    sim, xs = planner.sim, plan["xs"]
    sim.reset()
    frames, done = [], np.zeros(xs.size, dtype=int)
    for layer, i, steps in planner.passes(xs, plan["D"]):
        before = sim.height().copy()
        span = None
        for _ in range(steps):
            fp = sim.step(np.array([xs[i], planner.standoff, 0.0]))
            if fp is not None:
                span = (sim.x[fp[0]], sim.x[fp[1] - 1])
        done[i] += 1
        frames.append(dict(layer=layer, track=i, before=before, after=sim.height().copy(), span=span, done=done.copy()))
    return frames


def animate(planner, name, target):
    plan = planner.plan(target)
    frames = record(planner, plan)
    x, xs = planner.x, plan["xs"]
    n_plan, speed = planner.schedule(plan["D"])
    used = np.flatnonzero(n_plan > 0)
    layers = int(n_plan.max())
    final = frames[-1]["after"]
    hmax = max(target.max(), final.max())
    top = 1.5 * hmax
    noz_y0, noz_y1, noz_w = 1.28 * hmax, 1.45 * hmax, 3.0       # 喷嘴示意块, 不按比例
    shown = x[np.maximum(target, final) > 0.005 * hmax]
    xlim = (min(shown.min(), xs[used].min()) - 3, max(shown.max(), xs[used].max()) + 3)

    fig, (ax, axb) = plt.subplots(2, 1, figsize=(9, 6.4), height_ratios=[2.4, 1], constrained_layout=True)
    fig.suptitle(f"{name}: {used.size} tracks, {int(n_plan.sum())} passes, {layers} layers  "
                 f"({planner.material}, feed {planner.sim.p.rpm_n * 60:g}/min, {planner.v_min:g}-{planner.v_max:g} mm/s)", fontsize=11)
    ax.plot(x, target, "k--", lw=1.2, label="target", zorder=5)
    ax.axhline(0, color="0.3", lw=0.8)
    coat = ax.fill_between(x, 0, 0 * x, color="0.55", lw=0, label="coating")
    new = ax.fill_between(x, 0, 0 * x, color="tab:orange", lw=0, label="added by this pass")
    jet = ax.fill([0], [0], color="tab:orange", alpha=0.18, lw=0)[0]
    nozzle = ax.fill([0], [0], color="0.25")[0]
    info = ax.set_title("", loc="left", fontsize=9.5, family="monospace")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, fontsize=8, frameon=False, borderaxespad=0)
    ax.set_xlim(*xlim); ax.set_ylim(-0.03 * top, top)
    ax.set_ylabel("height / mm"); ax.grid(alpha=0.3)

    w = 0.6 * planner.track_step
    axb.bar(xs[used], n_plan[used], width=w, color="tab:blue", alpha=0.25, label="planned")
    done_bars = axb.bar(xs[used], 0 * n_plan[used], width=w, color="tab:blue", label="done")
    axb.set_xlim(*xlim); axb.set_ylim(0, n_plan.max() * 1.3)
    axb.yaxis.set_major_locator(MaxNLocator(integer=True))
    axb.set_xlabel("x / mm"); axb.set_ylabel("passes per track")
    axb.legend(loc="upper right", fontsize=8, ncol=2, frameon=False); axb.grid(alpha=0.3)
    fig.supxlabel(f"each frame = one pass along a track; tracks run perpendicular to this section. "
                  f"Nozzle block is not to scale (standoff {planner.standoff:g} mm).", fontsize=7.5, color="0.4")

    def draw(f):
        nonlocal coat, new
        running = f < len(frames)
        fr = frames[f] if running else frames[-1]
        coat.remove(); new.remove()
        if running:
            coat = ax.fill_between(x, 0, fr["before"], color="0.55", lw=0)
            new = ax.fill_between(x, fr["before"], fr["after"], where=fr["after"] - fr["before"] > 1e-6,
                                  color="tab:orange", lw=0)
        else:
            coat = ax.fill_between(x, 0, fr["after"], color="0.55", lw=0)
            new = ax.fill_between(x, 0, 0 * x, color="tab:orange", lw=0)
        i = fr["track"]
        for k, bar in enumerate(done_bars):
            bar.set_height(fr["done"][used[k]])
            bar.set_color("tab:orange" if running and used[k] == i else "tab:blue")
        show = running and fr["span"] is not None
        jet.set_visible(show); nozzle.set_visible(show)
        if show:
            a, b = fr["span"]
            hit = (x >= a) & (x <= b)                           # 喷流底边贴着当前表面
            jet.set_xy([(xs[i] - noz_w / 2, noz_y0), (xs[i] + noz_w / 2, noz_y0)]
                       + list(zip(x[hit][::-1], fr["after"][hit][::-1])))
            nozzle.set_xy([(xs[i] - noz_w / 2, noz_y0), (xs[i] + noz_w / 2, noz_y0),
                           (xs[i] + noz_w / 2, noz_y1), (xs[i] - noz_w / 2, noz_y1)])
        if running:
            info.set_text(f"layer {fr['layer'] + 1:>2}/{layers}   pass {f + 1:>3}/{len(frames)}\n"
                          f"track x = {xs[i]:+6.2f} mm   speed {speed[i]:4.0f} mm/s")
        else:
            err = np.sqrt(np.mean((fr["after"] - target) ** 2))
            info.set_text(f"finished: {len(frames)} passes\nrmse = {err:.3f} mm")
        return ()

    anim = FuncAnimation(fig, draw, frames=len(frames) + HOLD, blit=False)
    out = _os.path.join(OUT, f"track_anim_{name}.gif")
    anim.save(out, writer=PillowWriter(fps=FPS), dpi=85)
    plt.close(fig)
    return out, len(frames)


if __name__ == "__main__":
    planner = TrackPlanner()
    targets = demo_targets(planner.x)
    names = _sys.argv[1:] or list(targets)
    for name in names:
        if name not in targets:
            raise SystemExit(f"未知目标 {name}; 可选: {', '.join(targets)}")
        out, n = animate(planner, name, targets[name])
        print(f"{name}: {n} passes -> {out}  ({_os.path.getsize(out) / 1e6:.1f} MB)", flush=True)
