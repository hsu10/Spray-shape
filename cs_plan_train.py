"""
监督式"形状 -> 喷涂方案"网络: 训好后对任意新目标形状"秒出"喷涂计划(一次前向传播)。

- 不是 RL: 环境确定性, NNLS 已能最优求解, 这里只需学会这个映射以便瞬时泛化。
- 训练: 随机生成各种目标形状(半椭圆/梯形/高斯/三角/双峰), 用物理矩阵 A 做损失
        loss = || A @ softplus(net(target)) - target ||  (深度反卷积, 无需逐个跑NNLS)。
- 评估: 在没见过的形状上, 网络出方案 -> 真实非线性仿真执行 -> 对比 rmse 与 NNLS。
输出: cs_plan_net.pt, cs_plan_generalization.png
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import os
import time
import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs_plan_solver import SprayPlanSolver


def random_targets(x, n, rng):
    """批量生成随机目标剖面 (n, len(x)), 覆盖多种形状族。"""
    x = x[None, :]
    out = np.zeros((n, x.shape[1]))
    kinds = rng.integers(0, 5, size=n)
    for i in range(n):
        k = kinds[i]
        H = rng.uniform(0.1, 0.3)
        c = rng.uniform(-2.0, 2.0)
        if k == 0:      # 半椭圆
            R = rng.uniform(3.0, 6.0)
            out[i] = H * np.sqrt(np.clip(1 - ((x[0]-c)/R)**2, 0, 1))
        elif k == 1:    # 梯形
            a = rng.uniform(1.0, 3.0); b = rng.uniform(0.8, 2.5)
            d = np.abs(x[0]-c)
            out[i] = H * np.clip((a + b - d)/b, 0, 1)
        elif k == 2:    # 高斯包
            sig = rng.uniform(1.0, 3.0)
            out[i] = H * np.exp(-0.5*((x[0]-c)/sig)**2)
        elif k == 3:    # 三角
            R = rng.uniform(2.5, 5.5)
            out[i] = H * np.clip(1 - np.abs(x[0]-c)/R, 0, 1)
        else:           # 双峰
            c2 = c + rng.uniform(2.0, 5.0); sig = rng.uniform(0.8, 1.8)
            out[i] = H*(np.exp(-0.5*((x[0]-c)/sig)**2) + np.exp(-0.5*((x[0]-c2)/sig)**2))
    return out


class PlanNet(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_out), nn.Softplus(),  # softplus -> 权重 >= 0
        )

    def forward(self, x):
        return self.net(x)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solver = SprayPlanSolver()
    A = torch.tensor(solver.A, dtype=torch.float32, device=dev)  # (n_roi, n_pos)
    x = solver.x_roi
    n_in, n_out = x.size, solver.positions.size
    rng = np.random.default_rng(0)

    net = PlanNet(n_in, n_out).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ITERS, BATCH = 8000, 128

    print(f"[train] device={dev}, in={n_in} out={n_out}", flush=True)
    for it in range(ITERS):
        tgt = random_targets(x, BATCH, rng)
        t = torch.tensor(tgt, dtype=torch.float32, device=dev)
        w = net(t)                       # (B, n_pos)
        pred = w @ A.T                    # (B, n_roi) = A @ w
        loss = ((pred - t) ** 2).mean() + 1e-6 * (w ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (it+1) % 1000 == 0:
            print(f"  iter {it+1}/{ITERS}  profile-rmse={loss.item()**0.5:.5f}", flush=True)
    torch.save(net.state_dict(), os.path.join(MODELS, "cs_plan_net.pt"))
    print(f"[train] saved -> {os.path.join(MODELS, 'cs_plan_net.pt')}", flush=True)

    # ---- 泛化测试: 4 个"没在训练里专门指定"的目标形状 ----
    tests = {
        "semicircle R=6": 0.25*np.sqrt(np.clip(1-(x/6.0)**2, 0, 1)),
        "trapezoid":       0.22*np.clip((2.5+1.5-np.abs(x))/1.5, 0, 1),
        "gaussian":        0.25*np.exp(-0.5*(x/2.2)**2),
        "double bump":     0.2*(np.exp(-0.5*((x+3)/1.2)**2)+np.exp(-0.5*((x-3)/1.2)**2)),
    }
    net.eval()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, tgt) in zip(axes.ravel(), tests.items()):
        # 网络秒出方案
        t0 = time.time()
        with torch.no_grad():
            w_net = net(torch.tensor(tgt[None], dtype=torch.float32, device=dev)).cpu().numpy()[0]
        t_net = (time.time()-t0)*1000
        # NNLS 参照
        t1 = time.time(); w_nnls = solver.solve(tgt); t_nnls = (time.time()-t1)*1000
        # 真实仿真执行网络方案
        real = solver.execute(w_net)
        r_net = solver.rmse(real, tgt)
        r_nnls = solver.rmse(solver.execute(w_nnls), tgt)
        ax.plot(x, tgt, "k--", lw=2, label="target")
        ax.plot(x, real, "b-", lw=2, label=f"net plan (rmse={r_net:.4f})")
        ax.fill_between(x, real, alpha=0.15)
        ax.set_title(f"{name}\nnet {t_net:.1f}ms vs NNLS {t_nnls:.1f}ms  (NNLS rmse={r_nnls:.4f})", fontsize=9)
        ax.set_xlabel("X / mm"); ax.set_ylabel("height / mm"); ax.legend(fontsize=8)
        print(f"{name:16s}: net rmse={r_net:.4f} ({t_net:.1f}ms)  NNLS rmse={r_nnls:.4f} ({t_nnls:.1f}ms)", flush=True)
    fig.suptitle("Supervised 'shape -> spray plan' net: instant plans for unseen targets", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cs_plan_generalization.png"), dpi=140)
    print(f"[done] saved -> {os.path.join(OUT, 'cs_plan_generalization.png')}", flush=True)


if __name__ == "__main__":
    main()
