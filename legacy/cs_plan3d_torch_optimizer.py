# 留档(2026-11-19): 轨迹优化的 GPU 版尝试(求值在 GPU 上, 梯度用 autograd)。整体只快约 1.5 倍,
# 而且 GPU 上原子加的顺序不固定、结果每次略有不同, 所以主程序里的轨迹优化仍用 numpy 版。不再维护。
"""
cs_plan3d.Planner3D 的 GPU 加速版, 不改 cs_plan3d.py, 只覆盖两处:
  _motion_optimize: 轨迹优化里的沉积模型(B 样条采样 -> 三次 B 样条权重摊到网格 -> FFT 卷积)和加速度约束都用 torch 在
                    GPU 上算, 梯度用 autograd 求。优化器仍是 scipy 的 L-BFGS-B + 增广拉格朗日, 步骤和参数和原来完全一样,
                    只是每次求目标值和梯度在 GPU 上做(float64)。
  _smooth_motion:   喷嘴抬高/转头的局部平滑(给了 path_acc 时), 同样的算法, 滑动平均用 GPU 上的 conv1d。
仿真用 cs_sim3d_torch.Sim3DTorch(backend="torch")。

用法: planner = Planner3DTorch(); plan = planner.plan(target_fn)  —— 其余和 Planner3D 一样。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as tF
from scipy.optimize import minimize

import cs_plan3d
from cs_plan3d import MOTION_ITERS, MOTION_LAM, MOTION_MARGIN, MOTION_SUB, STEP_TIME_S, Planner3D


def _basis(u):
    return torch.stack(((1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6),
                       dim=-1)


class Planner3DTorch(Planner3D):
    def __init__(self, *args, device=None, **kwargs):
        kwargs.setdefault("backend", "torch")
        super().__init__(*args, **kwargs)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._cache = {}

    # ---------------------------------------------------------------- 轨迹优化
    def _gpu_setup(self, dep, samples):
        """
        同一个 _GridDeposit / 采样矩阵只转一次到 GPU。采样矩阵每行正好 4 个非零(三次 B 样条: 第 j..j+3 个控制点),
        存成 (起始控制点 j, 4 个权重), 采样时直接按下标取, 不用稀疏矩阵乘法。
        """
        key = (id(dep), id(samples))
        if key not in self._cache:
            dev = self.device
            csr = samples.tocsr()
            cols, vals = csr.indices.reshape(-1, 4), csr.data.reshape(-1, 4)
            if not np.all(np.diff(csr.indptr) == 4) or not np.all(cols == cols[:, :1] + np.arange(4)):
                raise ValueError("采样矩阵不是每行 4 个相邻控制点")
            j = torch.as_tensor(cols[:, 0], device=dev)
            self._cache = {key: dict(J=j[:, None] + torch.arange(4, device=dev), Bw=torch.as_tensor(vals, device=dev, dtype=torch.float64),
                                     FG=torch.as_tensor(dep.FG, device=dev))}
        return self._cache[key]

    def _motion_optimize(self, dep, samples, D2, Q, ldt, dt0, fixed, eta, target, dE, nref):
        """和 Planner3D._motion_optimize 相同的问题和解法, 目标值和梯度在 GPU 上算。"""
        dev, f64 = self.device, torch.float64
        gpu = self._gpu_setup(dep, samples)
        J, Bw, FG = gpu["J"], gpu["Bw"], gpu["FG"]
        free = ~fixed
        free_t = torch.as_tensor(np.nonzero(free)[0], device=dev)
        x0p, x1p, y0p, y1p = self.plate
        pad = self.R0 + 2.0
        ts = float(np.sqrt(2 * free.sum()))
        bounds = ([(x0p - pad, x1p + pad), (y0p - pad, y1p + pad)] * int(free.sum())
                  + [(ts * (ldt - np.log(1.5)), ts * (ldt + np.log(1.5)))])
        amax = MOTION_MARGIN * self.a_total * 1000.0
        nx, ny, g, X0, Y0 = dep.nx, dep.ny, dep.g, dep.x0, dep.y0
        shape = dep.shape
        Qfix = torch.as_tensor(Q, device=dev, dtype=f64)
        eta_t = torch.as_tensor(eta, device=dev, dtype=f64)
        target_t = torch.as_tensor(target, device=dev, dtype=f64)
        dE_t = torch.as_tensor(dE, device=dev, dtype=f64)
        ar4 = torch.arange(-1, 3, device=dev)

        def unpack(x):
            Qn = Qfix.clone()
            Qn[free_t] = x[:-1].view(-1, 2)
            return Qn, dt0 * torch.exp(x[-1] / ts)

        def accel(Qn, dt):
            A2 = Qn[:-2] - 2.0 * Qn[1:-1] + Qn[2:]
            tip = torch.cat((A2 + dE_t[:, :2], dE_t[:, 2:]), dim=1)
            a2 = torch.cat(((tip * tip).sum(dim=1), (A2 * A2).sum(dim=1))) / (amax * dt * dt) ** 2
            return a2

        def model(Qn, dt):
            P = (Bw[:, :, None] * Qn[J]).sum(dim=1)                    # 采样点 = 4 个相邻控制点的加权和
            u, v = (P[:, 0] - X0) / g, (P[:, 1] - Y0) / g
            iu, iv = torch.floor(u).detach(), torch.floor(v).detach()
            bu, bv = _basis(u - iu), _basis(v - iv)
            cols = iu.long()[:, None] + ar4
            rows = iv.long()[:, None] + ar4
            ok = ((cols >= 0) & (cols < nx))[:, None, :] & ((rows >= 0) & (rows < ny))[:, :, None]   # 形状固定, 不同步
            idx = torch.where(ok, rows.clamp(0, ny - 1)[:, :, None] * nx + cols.clamp(0, nx - 1)[:, None, :], 0)
            w = torch.where(ok, bv[:, :, None] * bu[:, None, :] * (dt / MOTION_SUB), 0.0)
            M = torch.zeros(ny * nx, device=dev, dtype=f64).index_add(0, idx.reshape(-1), w.reshape(-1)).view(ny, nx)
            Mp = tF.pad(M, (0, shape[1] - nx, 0, shape[0] - ny))
            return eta_t * torch.fft.irfft2(torch.fft.rfft2(Mp) * FG, s=shape)[:ny, :nx]

        def make(mu, rho):
            mu_t = torch.as_tensor(mu, device=dev, dtype=f64)

            def fun(xn):
                x = torch.tensor(xn, device=dev, dtype=f64, requires_grad=True)
                Qn, dt = unpack(x)
                r = model(Qn, dt) - target_t
                a2 = accel(Qn, dt)
                z = torch.clamp(a2 - 1.0 + mu_t / rho, min=0.0)
                F = 0.5 * (r * r).sum() / nref + 0.5 * rho * (z * z).sum() + 0.5 * MOTION_LAM * a2.mean()
                F.backward()
                return float(F), x.grad.cpu().numpy()
            return fun

        mu, rho, x = np.zeros(2 * D2.shape[0]), 10.0, np.r_[Q[free].ravel(), ldt * ts]
        for _ in range(10):
            x = minimize(make(mu, rho), x, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=MOTION_ITERS, maxcor=20)).x
            with torch.no_grad():
                xt = torch.as_tensor(x, device=dev, dtype=f64)
                Qn, dt = unpack(xt)
                a2 = accel(Qn, dt).cpu().numpy()
            mu = np.maximum(0.0, mu + rho * (a2 - 1.0))
            if np.sqrt(a2.max()) - 1.0 < 2e-3:
                break
            rho *= 4.0
        return Qn.cpu().numpy(), float(x[-1] / ts)

    # ---------------------------------------------------------------- 喷嘴抬高/转头的平滑
    def _smooth_motion(self, rise, axis=None, path_acc=None):
        """给了 path_acc 时在 GPU 上做和 Planner3D._smooth_motion 相同的局部平滑; 否则用原来的。"""
        if path_acc is None:
            return super()._smooth_motion(rise, axis)
        dev, f64 = self.device, torch.float64
        z = torch.as_tensor(np.asarray(rise, dtype=float), device=dev, dtype=f64)
        A = None if axis is None else torch.as_tensor(np.asarray(axis, dtype=float), device=dev, dtype=f64)
        pa = torch.as_tensor(np.asarray(path_acc, dtype=float), device=dev, dtype=f64)[1:-1]
        if len(z) < 3:
            return z.cpu().numpy(), None if A is None else A.cpu().numpy()
        d = self.standoff
        lim = 0.98 * self.a_total * 1000.0
        k21 = torch.full((1, 1, 21), 1.0 / 21.0, device=dev, dtype=f64)
        k51 = torch.ones((1, 1, 51), device=dev, dtype=f64)
        k101 = torch.full((1, 1, 101), 1.0 / 51.0, device=dev, dtype=f64)

        def smooth(V):                                                # 每一列做 21 点滑动平均, 两端按端点值延拓
            V2 = V.T[:, None, :] if V.dim() == 2 else V[None, None, :]
            out = tF.conv1d(tF.pad(V2, (10, 10), mode="replicate"), k21)
            return out[:, 0, :].T if V.dim() == 2 else out[0, 0]

        def extra(z, A):
            if A is None:
                return torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), dim=1)
            return torch.stack((-d * A[:, 0], -d * A[:, 1], z - d * A[:, 2]), dim=1)

        for it in range(1500):
            E = extra(z, A)
            acc = (E[2:] - 2.0 * E[1:-1] + E[:-2]) / STEP_TIME_S ** 2
            bad = torch.linalg.norm(acc + pa, dim=1) > lim
            if not bool(bad.any()):
                break
            if it < 400:                                              # 超限处前后 25 ms 全平滑, 再往外 50 ms 内逐渐过渡
                hard = (tF.conv1d(tF.pad(bad.to(f64), (1, 1))[None, None, :], k51, padding=25)[0, 0] > 0).to(f64)
                w = torch.clamp(tF.conv1d(hard[None, None, :], k101, padding=50)[0, 0], 0.0, 1.0)
            else:                                                     # 400 次还不行就整条平滑
                w = torch.ones_like(z)
            z = z + w * (smooth(z) - z)
            if A is not None:
                As = A + w[:, None] * (smooth(A) - A)
                A = As / torch.linalg.norm(As, dim=1, keepdim=True)
        return z.cpu().numpy(), None if A is None else A.cpu().numpy()
