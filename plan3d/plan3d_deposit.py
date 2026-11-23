"""
三维沉积模型(规划用的快速版本)。公式照搬三维主仿真 simulationCore_3d.simulation_start_3d(圆锥喷流、截断高斯分布),
加上倾斜喷嘴、按参数辨识出的入射角效率打折、沿法向生长(换算成竖直增高)。

  Sim3D        逐个 1 ms 轨迹点算(numpy)。和三维主仿真核对时用它(plan3d_check)。
  Sim3DTorch   每 batch 个点一批在 GPU 上算(PyTorch)。同一批里的点用批开始时的高度算法向和喷嘴抬高
               (16 ms 里喷斑下的涂层只长几十微米); batch=1 时和 Sim3D 完全一致, batch=16 时高度差约 0.001 mm。
  make_sim     按后端选一个。
  GridDeposit  平基板上的线性沉积模型(停留时间 x 喷斑核, FFT 卷积, 对轨迹点位置可导), 轨迹优化用。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from cs_process import STEP_TIME_S

try:
    import torch
except ImportError:                                                  # 没装 PyTorch 时只能用 numpy 版
    torch = None

COS_SLOPE_MIN = float(np.cos(np.radians(80.0)))   # 沿法向的生长换成竖直增高时 1/cos(坡角) 的上限(坡角最多按 80° 算)
TILT_MAX = 45.0         # 喷头跟随表面法向时的最大倾斜角 deg(按角度辨识的实验只做到 45°)


class Sim3D:
    """simulation_start_3d 的沉积公式的快速实现: 垂直喷嘴, 高度图, 每调用一次 step = 一个轨迹点。"""

    def __init__(self, p, x_axis, y_axis, follow=False, angle_table=None, tilt_max=0.0):
        """
        follow     : 喷嘴随涂层抬高, 喷嘴到正下方涂层(喷斑中心 R0/2 以内的平均高度)的距离保持喷距不变。
        angle_table: (入射角 deg, 沉积比例), 见 cs_process.angle_efficiency。给了就按涂层表面的倾角(喷嘴竖直, 倾角就是
                     喷流打在表面上的入射角)给沉积打折; None = 照搬 simulationCore_3d, 只乘入射角的余弦。
        tilt_max   : > 0 时喷头跟随喷斑中心一带的平均表面法向(倾斜角不超过它, deg); 0 = 喷嘴竖直。
                     也可以在 run(axis=...) 里直接给定每个点的喷流方向。
        """
        self.follow = bool(follow)
        self.angle_table = angle_table
        self.tilt_max = float(tilt_max)
        self.axis = np.zeros((0, 3))
        self.rise = np.zeros(0)
        self.x, self.y = np.asarray(x_axis, dtype=float), np.asarray(y_axis, dtype=float)
        self.grid = float(self.x[1] - self.x[0])
        self.standoff = float(p.mastercam_surface_offset_mm)
        self.r0, self.tan, self.k2 = float(p.nozzle_r), float(np.tan(p.displacement_angle)), float(p.modell_k_2)
        self.s0 = float(p.modell_a * p.rpm_n * p.volumen)            # 喷斑中心每步增高 mm
        self.e = float(np.exp(-self.k2))
        self.R0 = float(np.sqrt(self.r0 ** 2 + (self.standoff * self.tan) ** 2))   # 平基板上的喷斑半径
        self.m = int(np.ceil(self.R0 / np.cos(np.radians(max(self.tilt_max, 0.0))) / self.grid)) + 1   # 倾斜时喷斑会拉长
        self.h = np.zeros((self.y.size, self.x.size))

    def reset(self):
        self.h[:] = 0.0

    def flat(self, r2):
        """平基板上距喷斑中心 r 处每步的增高。"""
        g = (np.exp(-self.k2 * r2 / self.R0 ** 2) - self.e) / (1.0 - self.e)
        return np.where(r2 < self.R0 ** 2, self.s0 * g * self.standoff / np.sqrt(r2 + self.standoff ** 2), 0.0)

    def step(self, cx, cy, rise=None, axis=None):
        """
        一个轨迹点。(cx, cy) 是喷流轴线打到表面的点。rise = 喷斑中心表面比基板高多少 mm(喷嘴跟着抬高);
        None 时 follow 模式自己算, 否则为 0。axis = 喷流方向(单位向量, 朝下); None 时竖直, 或 tilt_max > 0 时对准表面法向。
        返回用到的 (rise, axis)。
        """
        vertical = np.array([0.0, 0.0, -1.0])
        ix, iy = int(round((cx - self.x[0]) / self.grid)), int(round((cy - self.y[0]) / self.grid))
        i0, i1 = max(ix - self.m, 0), min(ix + self.m + 1, self.x.size)
        j0, j1 = max(iy - self.m, 0), min(iy + self.m + 1, self.y.size)
        if i1 - i0 < 3 or j1 - j0 < 3:
            return (0.0 if rise is None else float(rise)), (vertical if axis is None else np.asarray(axis, dtype=float))
        hw = self.h[j0:j1, i0:i1]
        dx, dy = (self.x[i0:i1] - cx)[None, :], (self.y[j0:j1] - cy)[:, None]
        r2 = dx * dx + dy * dy
        core = r2 <= (0.5 * self.R0) ** 2
        if rise is None:
            rise = float(hw[core].mean()) if self.follow and core.any() else 0.0
        if axis is None and self.tilt_max > 0 and core.any():          # 对准喷斑中心一带的平均表面法向
            gy, gx = np.gradient(hw, self.grid)
            n = np.array([-gx[core].mean(), -gy[core].mean(), 1.0])
            n /= np.linalg.norm(n)
            if n[2] < np.cos(np.radians(self.tilt_max)):
                s = np.sin(np.radians(self.tilt_max)) / max(np.hypot(n[0], n[1]), 1e-12)
                n = np.array([n[0] * s, n[1] * s, np.cos(np.radians(self.tilt_max))])
            axis = -n
        axis = vertical if axis is None else np.asarray(axis, dtype=float)
        if self.angle_table is not None or axis[2] > -1.0 + 1e-9:     # 通用公式; 下面的竖直写法只在和主仿真核对时用
            return rise, self._tilted(hw, dx, dy, rise, axis)
        dist = self.standoff + rise - hw                             # 喷嘴到当前表面的垂直距离
        inside = r2 < self.r0 ** 2 + (dist * self.tan) ** 2
        if not inside.any():
            return rise, axis
        g = (np.exp(-self.k2 * r2 / r2[inside].max()) - self.e) / (1.0 - self.e)
        gy, gx = np.gradient(hw, self.grid)
        if self.angle_table is None:                                 # 主仿真的写法: 乘射线和表面法向夹角的余弦, 再沿法向生长
            nrm = np.sqrt(gx * gx + gy * gy + 1.0)
            cos = np.abs(gx * dx + gy * dy + dist) / (nrm * np.sqrt(r2 + dist * dist)) * np.minimum(nrm, 1.0 / COS_SLOPE_MIN)
        else:                                                        # 平面上和上面一样; 斜面上按辨识出的入射角比例打折
            slope = np.degrees(np.arctan(np.hypot(gx, gy)))
            cos = dist / np.sqrt(r2 + dist * dist) * np.interp(slope, self.angle_table[0], self.angle_table[1])
        hw += np.where(inside, self.s0 * g * cos, 0.0)
        return rise, axis

    def _tilted(self, hw, dx, dy, rise, a):
        """
        倾斜喷嘴(喷流方向 a)的一步。喷嘴在喷斑中心 (0, 0, rise) 沿 -a 方向一个喷距处; 喷流是圆锥, 喷流截面上的分布和
        竖直时相同(按到轴线的距离)。竖直方向的增高 = 中心增高 * 分布 * cos(射线和轴线) * cos(入射角) / cos(表面倾角)
        * 入射角比例: 喷流截面单位面积的通量落到斜面上, 再换成竖直方向的厚度。
        没有角度表时(和主仿真核对用)照搬 simulationCore_3d: 分布按喷斑里最远的点归一化, 只乘射线和表面法向夹角的余弦。
        """
        vx, vy = dx + self.standoff * a[0], dy + self.standoff * a[1]
        vz = hw - (rise - self.standoff * a[2])
        za = vx * a[0] + vy * a[1] + vz * a[2]                       # 沿轴线的距离
        rho2 = vx * vx + vy * vy + vz * vz - za * za                 # 到轴线距离的平方
        R2 = self.r0 ** 2 + (za * self.tan) ** 2                     # 喷流在这个轴向距离上的截面半径的平方
        inside = (za > 0) & (rho2 < R2)
        if not inside.any():
            return a
        gy, gx = np.gradient(hw, self.grid)
        nrm = np.sqrt(gx * gx + gy * gy + 1.0)                       # 1 / cos(坡角): 沿法向的生长换成竖直方向的增高
        grow = np.minimum(nrm, 1.0 / COS_SLOPE_MIN)
        vlen = np.sqrt(vx * vx + vy * vy + vz * vz)
        if self.angle_table is None:                                 # 主仿真的写法
            g = (np.exp(-self.k2 * rho2 / rho2[inside].max()) - self.e) / (1.0 - self.e)
            fac = np.abs(-gx * vx - gy * vy + vz) / (nrm * vlen) * grow
        else:
            g = (np.exp(-self.k2 * rho2 / R2) - self.e) / (1.0 - self.e)  # 分布随锥一起放大
            cos_inc = np.abs(-gx * a[0] - gy * a[1] + a[2]) / nrm
            fac = za / vlen * cos_inc * grow * np.interp(np.degrees(np.arccos(np.clip(cos_inc, 0.0, 1.0))),
                                                       self.angle_table[0], self.angle_table[1])
        hw += np.where(inside, self.s0 * g * fac, 0.0)
        return a

    def run(self, xy, rise=None, axis=None):
        """逐点执行。rise / axis: 每个点的喷嘴抬高量和喷流方向(给定时照用); 实际用到的记在 self.rise / self.axis。"""
        out, ax = np.empty(len(xy)), np.empty((len(xy), 3))
        for n, (cx, cy) in enumerate(xy):
            out[n], ax[n] = self.step(cx, cy, None if rise is None else rise[n], None if axis is None else axis[n])
        self.rise, self.axis = out, ax
        return self.h


def bspline_basis(u):
    """均匀三次 B 样条在一段里的 4 个基函数(u 在 0-1)。"""
    return np.stack([(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6],
                    axis=-1)


def bspline_dbasis(u):
    return np.stack([-(1 - u) ** 2 / 2, (3 * u ** 2 - 4 * u) / 2, (-3 * u ** 2 + 2 * u + 1) / 2, u ** 2 / 2], axis=-1)


def bspline_matrix(n_ctrl, s):
    """均匀三次 B 样条: 参数 s 处(以控制点间隔为单位, 0 <= s <= n_ctrl - 3)的点 = 返回的稀疏矩阵 @ 控制点。"""
    spans = n_ctrl - 3
    j = np.clip(np.floor(s).astype(int), 0, spans - 1)
    B = bspline_basis(np.clip(s - j, 0.0, 1.0))
    rows = np.repeat(np.arange(len(s)), 4)
    return sparse.csr_matrix((B.ravel(), (rows, (j[:, None] + np.arange(4)).ravel())), shape=(len(s), n_ctrl))


class GridDeposit:
    """
    平基板上的线性沉积模型(求解网格上): 轨迹上各点的停留时间按三次 B 样条权重摊到网格点上, 再和喷斑核卷积(FFT)。
    高度对轨迹点位置可导(B 样条权重光滑), 梯度是解析的。
    """

    def __init__(self, sim, cx, cy):
        self.x0, self.y0, self.g = float(cx[0]), float(cy[0]), float(cx[1] - cx[0])
        self.nx, self.ny = cx.size, cy.size
        m = int(np.ceil(sim.R0 / self.g)) + 1
        d = np.arange(-m, m + 1) * self.g
        G = sim.flat(d[None, :] ** 2 + d[:, None] ** 2) / STEP_TIME_S          # 喷嘴停在一点时每秒的增高 mm/s
        from scipy import fft as sfft
        self.fft = sfft
        self.shape = (sfft.next_fast_len(self.ny + m + 1), sfft.next_fast_len(self.nx + m + 1))
        Gp = np.zeros(self.shape)
        Gp[np.ix_(np.arange(-m, m + 1) % self.shape[0], np.arange(-m, m + 1) % self.shape[1])] = G
        self.FG = sfft.rfft2(Gp)

    def conv(self, M):
        Mp = np.zeros(self.shape)
        Mp[:self.ny, :self.nx] = M
        return self.fft.irfft2(self.fft.rfft2(Mp) * self.FG, s=self.shape)[:self.ny, :self.nx]

    def stencil(self, P):
        """每个点摊到周围 4x4 个网格点: 网格序号、权重、权重对 x / y 的导数。"""
        u, v = (P[:, 0] - self.x0) / self.g, (P[:, 1] - self.y0) / self.g
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        bu, bv = bspline_basis(u - iu), bspline_basis(v - iv)
        dbu, dbv = bspline_dbasis(u - iu), bspline_dbasis(v - iv)
        cols, rows = iu[:, None] + np.arange(-1, 3), iv[:, None] + np.arange(-1, 3)
        ok = ((cols >= 0) & (cols < self.nx))[:, None, :] & ((rows >= 0) & (rows < self.ny))[:, :, None]
        n = len(P)
        idx = np.where(ok, rows[:, :, None] * self.nx + cols[:, None, :], 0).reshape(n, 16)
        w = np.where(ok, bv[:, :, None] * bu[:, None, :], 0.0).reshape(n, 16)
        wx = np.where(ok, bv[:, :, None] * dbu[:, None, :], 0.0).reshape(n, 16) / self.g
        wy = np.where(ok, dbv[:, :, None] * bu[:, None, :], 0.0).reshape(n, 16) / self.g
        return idx, w, wx, wy

    def height(self, P, dwell):
        """轨迹点 P 各停留 dwell 秒后的高度。"""
        idx, w, _, _ = self.stencil(P)
        return self.conv(np.bincount(idx.ravel(), (w * dwell).ravel(), minlength=self.ny * self.nx).reshape(self.ny, self.nx))


# -------------------------------------------------------------------- GPU 版
def gpu_available():
    return torch is not None and torch.cuda.is_available()


def make_sim(p, x, y, angle_table, tilt_max, backend="auto", batch=16):
    """
    快速沉积模型。backend: "torch" = Sim3DTorch(每 batch 个点一批), "numpy" = Sim3D(逐点), "auto" = 有 CUDA GPU 就用 torch。
    喷嘴始终随涂层抬高(follow)。没有入射角效率表时只能用 numpy。
    """
    use_torch = backend == "torch" or (backend == "auto" and gpu_available())
    if use_torch and angle_table is not None:
        return Sim3DTorch(p, x, y, follow=True, angle_table=angle_table, tilt_max=tilt_max, batch=batch)
    return Sim3D(p, x, y, follow=True, angle_table=angle_table, tilt_max=tilt_max)


class Sim3DTorch(Sim3D):
    """Sim3D 的成批 GPU 版(公式相同, 只实现有入射角效率表的通用倾斜公式)。sim.h 每次读取都从 GPU 拷一份 numpy 数组。"""
    def __init__(self, p, x_axis, y_axis, follow=False, angle_table=None, tilt_max=0.0, batch=16,
                 device=None, dtype=None):
        dtype = torch.float32 if dtype is None else dtype
        if angle_table is None:
            raise ValueError("Sim3DTorch 只实现有入射角效率表的写法; 没有效率表请用 Sim3D")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        self.batch = int(batch)
        self._hp = None
        super().__init__(p, x_axis, y_axis, follow=follow, angle_table=angle_table, tilt_max=tilt_max)
        m = self.m
        self.W = 2 * m + 1
        self.off = torch.arange(-m, m + 1, device=self.device)
        self.table = (torch.as_tensor(np.asarray(angle_table[0], dtype=float), device=self.device, dtype=dtype),
                      torch.as_tensor(np.asarray(angle_table[1], dtype=float), device=self.device, dtype=dtype))

    # 高度图: 内部是四周各多 2m 格的零边框(喷斑中心在基板外 m 格以内时窗口也不越界; 落在边框里的沉积就是落到基板外),
    # 对外是 numpy 数组
    @property
    def h(self):
        P = 2 * self.m
        return self._hp[P:P + self.y.size, P:P + self.x.size].double().cpu().numpy()

    @h.setter
    def h(self, value):
        P = 2 * self.m
        value = np.asarray(value, dtype=float)
        if self._hp is None or self._hp.shape != (value.shape[0] + 2 * P, value.shape[1] + 2 * P):
            self._hp = torch.zeros((value.shape[0] + 2 * P, value.shape[1] + 2 * P), device=self.device, dtype=self.dtype)
        self._hp[P:P + value.shape[0], P:P + value.shape[1]] = torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def reset(self):
        self._hp.zero_()

    def _interp(self, xq):
        """一维线性插值(超出表的范围取端点值), 同 np.interp。"""
        xp, fp = self.table
        i = torch.clamp(torch.searchsorted(xp, xq.contiguous()), 1, xp.numel() - 1)
        x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
        t = torch.clamp((xq - x0) / (x1 - x0), 0.0, 1.0)
        return f0 + t * (f1 - f0)

    def _batch(self, cx, cy, rise, axis):
        """一批点: cx, cy (B,) 张量; rise (B,) 或 None; axis (B,3) 或 None。返回用到的 (rise, axis)。"""
        m, W, g = self.m, self.W, self.grid
        B = cx.numel()
        nyp, nxp = self._hp.shape
        ix = torch.round((cx - float(self.x[0])) / g).long()
        iy = torch.round((cy - float(self.y[0])) / g).long()
        valid = (ix > -m + 1) & (ix < self.x.size + m - 2) & (iy > -m + 1) & (iy < self.y.size + m - 2)
        ixc, iyc = torch.clamp(ix, -m, self.x.size - 1 + m), torch.clamp(iy, -m, self.y.size - 1 + m)
        cols = ixc[:, None] + 2 * m + self.off[None, :]                # 在带边框的数组里的列号 (B, W)
        rows = iyc[:, None] + 2 * m + self.off[None, :]
        hw = self._hp[rows[:, :, None], cols[:, None, :]]              # (B, W, W), 批开始时的高度
        dx = (float(self.x[0]) + (ixc[:, None] + self.off[None, :]).to(self.dtype) * g - cx[:, None])[:, None, :]
        dy = (float(self.y[0]) + (iyc[:, None] + self.off[None, :]).to(self.dtype) * g - cy[:, None])[:, :, None]
        r2 = dx * dx + dy * dy
        core = (r2 <= (0.5 * self.R0) ** 2).to(self.dtype)
        ncore = core.sum(dim=(1, 2)).clamp_min(1.0)
        gy, gx = torch.gradient(hw, spacing=g, dim=(1, 2))
        if rise is None:
            rise = (hw * core).sum(dim=(1, 2)) / ncore if self.follow else torch.zeros(B, device=self.device, dtype=self.dtype)
        if axis is None:
            if self.tilt_max > 0:                                      # 对准喷斑中心一带的平均表面法向
                n = torch.stack((-(gx * core).sum(dim=(1, 2)) / ncore, -(gy * core).sum(dim=(1, 2)) / ncore,
                                 torch.ones(B, device=self.device, dtype=self.dtype)), dim=1)
                n = n / n.norm(dim=1, keepdim=True)
                cmin = float(np.cos(np.radians(self.tilt_max)))
                s = float(np.sin(np.radians(self.tilt_max))) / torch.hypot(n[:, 0], n[:, 1]).clamp_min(1e-12)
                clamp = torch.stack((n[:, 0] * s, n[:, 1] * s, torch.full_like(s, cmin)), dim=1)
                n = torch.where((n[:, 2] < cmin)[:, None], clamp, n)
                axis = -n
            else:
                axis = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=self.dtype).expand(B, 3)
        a0, a1, a2 = (axis[:, i].reshape(B, 1, 1) for i in range(3))
        d = self.standoff
        vx, vy = dx + d * a0, dy + d * a1
        vz = hw - (rise.reshape(B, 1, 1) - d * a2)
        za = vx * a0 + vy * a1 + vz * a2                               # 沿轴线的距离
        vv = vx * vx + vy * vy + vz * vz
        rho2 = vv - za * za                                            # 到轴线距离的平方
        R2 = self.r0 ** 2 + (za * self.tan) ** 2                       # 这个轴向距离上喷流截面半径的平方
        inside = (za > 0) & (rho2 < R2) & valid.reshape(B, 1, 1)
        nrm = torch.sqrt(gx * gx + gy * gy + 1.0)
        grow = torch.clamp(nrm, max=1.0 / COS_SLOPE_MIN)
        gdist = (torch.exp(-self.k2 * rho2 / R2) - self.e) / (1.0 - self.e)
        cos_inc = torch.abs(-gx * a0 - gy * a1 + a2) / nrm
        eff = self._interp(torch.rad2deg(torch.arccos(torch.clamp(cos_inc, 0.0, 1.0))))
        inc = torch.where(inside, self.s0 * gdist * (za / torch.sqrt(vv)) * cos_inc * grow * eff, torch.zeros_like(hw))
        idx = rows[:, :, None] * nxp + cols[:, None, :]
        self._hp.view(-1).index_add_(0, idx.reshape(-1), inc.reshape(-1))
        return rise, axis

    def run(self, xy, rise=None, axis=None):
        """逐批执行。rise / axis: 每个点的喷嘴抬高量和喷流方向(给定时照用); 实际用到的记在 self.rise / self.axis。"""
        n = len(xy)
        dev, dt = self.device, self.dtype
        XY = torch.as_tensor(np.asarray(xy, dtype=float)[:, :2], device=dev, dtype=dt)
        R = None if rise is None else torch.as_tensor(np.asarray(rise, dtype=float), device=dev, dtype=dt)
        A = None if axis is None else torch.as_tensor(np.asarray(axis, dtype=float), device=dev, dtype=dt)
        out_r = torch.empty(n, device=dev, dtype=dt)
        out_a = torch.empty((n, 3), device=dev, dtype=dt)
        with torch.no_grad():
            for s in range(0, n, self.batch):
                e = min(s + self.batch, n)
                r, a = self._batch(XY[s:e, 0], XY[s:e, 1], None if R is None else R[s:e], None if A is None else A[s:e])
                out_r[s:e], out_a[s:e] = r, a
        self.rise, self.axis = out_r.double().cpu().numpy(), out_a.double().cpu().numpy()
        return self.h
