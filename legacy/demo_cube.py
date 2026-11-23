"""
正方体(横截面=矩形/tophat: 平顶+垂直边)的喷涂方案。
这是最难的目标(既要平顶又要锐利直边)。用 NNLS 求解器 + 监督网络各做一遍对比。
输出: demo_cube.png
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs_plan_solver import SprayPlanSolver
from cs_plan_train import PlanNet

HALF_WIDTH = 4.0    # 方块半宽 (x in [-4,4], 宽8mm)
HEIGHT = 0.25       # 方块高度


def main():
    solver = SprayPlanSolver()
    x = solver.x_roi
    target = np.where(np.abs(x) <= HALF_WIDTH, HEIGHT, 0.0)

    # NNLS 最优方案
    w_nnls = solver.solve(target)
    real_nnls = solver.execute(w_nnls)
    r_nnls = solver.rmse(real_nnls, target)
    print(f"NNLS: rmse={r_nnls:.4f} mm, total passes={int(np.round(w_nnls).sum())*solver.basis_passes}", flush=True)

    # 监督网络秒出方案(若已训练)
    real_net = None
    try:
        net = PlanNet(x.size, solver.positions.size)
        net.load_state_dict(torch.load(os.path.join(MODELS, "cs_plan_net.pt"), map_location="cpu"))
        net.eval()
        with torch.no_grad():
            w_net = net(torch.tensor(target[None], dtype=torch.float32)).numpy()[0]
        real_net = solver.execute(w_net)
        r_net = solver.rmse(real_net, target)
        print(f"net : rmse={r_net:.4f} mm", flush=True)
    except Exception as e:
        print(f"net skipped: {e}", flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(x, target, "k--", lw=2.5, label="target (square block x-section)")
    ax1.plot(x, real_nnls, "b-", lw=2, label=f"NNLS plan (rmse={r_nnls:.4f})")
    if real_net is not None:
        ax1.plot(x, real_net, "r-", lw=1.5, alpha=0.8, label=f"net plan (rmse={r_net:.4f})")
    ax1.fill_between(x, real_nnls, alpha=0.15)
    ax1.set_xlabel("X / mm"); ax1.set_ylabel("coating height / mm")
    ax1.set_title("Cube (square cross-section) via fine spot + deconvolution")
    ax1.legend(fontsize=9)

    ax2.bar(solver.positions, w_nnls, width=(solver.positions[1]-solver.positions[0])*0.9, color="tab:orange")
    ax2.set_xlabel("nozzle x position / mm"); ax2.set_ylabel("spray weight")
    ax2.set_title("Optimal spray schedule (note the big edge spikes)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "demo_cube.png"), dpi=140)
    print(f"[done] saved -> {os.path.join(OUT, 'demo_cube.png')}", flush=True)


if __name__ == "__main__":
    main()
