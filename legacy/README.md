# shape_control —— 冷喷涂"目标形状"规划（旧版，留档）

> **这是旧版内容，2026-11-16 起整体移到 `shape_control/legacy/`。** 下面的说明是当时写的，没有改动；
> 现在运行这些脚本要把路径里的 `shape_control/` 换成 `shape_control/legacy/`，
> 例如 `python shape_control/legacy/cs_plan_solver.py`。图和模型也都在 `legacy/outputs/`、`legacy/models/` 下。
>
> 旧版的两个前提和现在不同：喷嘴半径改成了 2 mm（实际是 `Parameter.ini` 里的 8 mm），
> 以及"一个仿真步"没有换算成真实的走速。当前的规划脚本见上一级目录的 README。

给定一个**目标横截面形状**（半圆、方块、任意轮廓），算出**喷涂方案**（每个位置喷多少），
并在原有 2D 冷喷涂仿真里验证。

## ⚠️ 依赖说明(重要)

**本仓库不能独立运行。** 它是 `cs_simulation` 项目的一个子模块，依赖上级目录的仿真代码：
`read_parameters` / `creat_geometry` / `get_nozzle_trajectory` / `simulationCore_2d` 和 `Parameter.ini`。

正确的放置位置：

```
cs_simulation/                 ← 主项目(含 Parameter.ini 和上述模块)
├── read_parameters.py
├── simulationCore_2d.py
├── Parameter.ini
└── shape_control/             ← 本仓库放这里
    ├── cs_plan_solver.py
    └── ...
```

`_paths.py` 会自动把上级目录加入 `sys.path` 并切换工作目录，所以放对位置后即可直接运行。

> 本文件夹**不修改**上级目录的任何原有代码，只调用它们。

## 依赖

`numpy` `scipy` `matplotlib` `torch`（RL 部分另需 `stable-baselines3` `gymnasium`）

## 怎么跑

```bash
# 1) 激活项目虚拟环境
source "../../cs/bin/activate"

# 2) 直接运行(在哪个目录都行, 脚本会自己找上级的 Parameter.ini)
python shape_control/cs_plan_solver.py        # 自检: 解一个半圆
```

图存到 `outputs/`，模型存到 `models/`。

## 核心结论

| 目标 | 最好方法 | 误差 rmse |
|------|---------|-----------|
| 半圆 | 细喷斑 + NNLS | **0.005 mm** |
| 方块 | 细喷斑 + NNLS | 0.026 mm |
| 任意形状"秒出" | 监督网络(模仿 NNLS) | < 0.01 mm |

**两个关键**：
1. **喷斑要细**：默认 `nozzle_r=8mm`(喷斑 FWHM 3.6mm)比目标特征还宽 → 边缘只能是模糊圆角。
   改到 `nozzle_r=2mm` 才能做出锐利边缘。
2. **用对算法**：「做某个指定形状」是**静态优化/反卷积**问题，NNLS 毫秒级最优。
   **不要用 RL** —— 试了 9 版，又慢又反复陷入"站边缘斜喷"的局部最优。
   RL 只在需要**在线闭环抗扰动**(有实时测量)时才值得。

## 文件说明

### 主线：形状规划
| 文件 | 作用 |
|------|------|
| `cs_plan_solver.py` | **核心求解器**。建喷斑基一次，`solve(target)` 用 NNLS 秒出方案，`execute(w)` 在真实仿真验证 |
| `cs_plan_train.py` | 训练"形状→方案"监督网络(约1分钟) → `models/cs_plan_net.pt`, `outputs/cs_plan_generalization.png` |
| `demo_semicircle_nnls.py` | 半圆完美复现(rmse 0.005) |
| `demo_cube.py` | 方块/正方体(NNLS vs 神经网络对比) |

### 分析实验
| 文件 | 作用 |
|------|------|
| `demo_angle_effect.py` | 固定位置只变入射角 → 越斜沉积越少、越低矮 |
| `compare_incidence_angles.py` | 不同入射角的涂层对比 |

### RL 那条线（已被取代，保留备查）
| 文件 | 作用 |
|------|------|
| `cs_rl_env.py` | Gymnasium 环境(喷嘴位姿=动作, 涂层剖面=状态) |
| `cs_rl_train.py` | PPO 训练 |
| `cs_rl_animate.py` | 把策略喷涂过程做成 gif |

> 注意：RL 模型 `.zip` 已被删除，`cs_rl_animate.py` 需要先重新训练才有模型可加载。
> `outputs/cs_rl_animation*.gif` 是之前训练结果的留档。

## 用你自己的目标形状

```python
from cs_plan_solver import SprayPlanSolver
import numpy as np

solver = SprayPlanSolver()          # 首次会建喷斑基(几秒)
x = solver.x_roi                    # 横坐标网格
target = 0.25 * np.exp(-0.5*(x/2)**2)   # ← 换成任意目标高度曲线

w = solver.solve(target)            # 喷涂方案: 每个位置喷多少(>=0)
real = solver.execute(w)            # 真实非线性仿真执行
print("rmse =", solver.rmse(real, target))
```

关键参数在 `SprayPlanSolver(...)`：
- `nozzle_r=2.0` —— 喷斑大小，**越小边缘越锐**
- `pos_half=6.0` / `n_positions=61` —— 候选喷嘴位置范围与数量
- `domain_x=15.0` —— 基体域半宽，**必须比目标宽出足够余量**，否则喷斑溢出边界会产生假象

## 原理(NNLS)

涂层 = 各位置喷斑的叠加 → `A · w = target`
（`A` 每列 = 某位置喷一单位的剖面，`w` = 各位置喷多少）

已知 `target` 反解 `w`，且**只能加料不能减料**（`w ≥ 0`）：

```
minimize ‖A·w − target‖²   subject to   w ≥ 0      ← 这就是 NNLS
```

`scipy.optimize.nnls` 毫秒级给出最优解。解出的方案会在**边缘多喷**，
用额外的料对抗喷斑模糊、把边缘"顶"起来 —— 这正是反卷积的精髓。
