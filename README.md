# shape_control —— 冷喷涂目标形状规划

给定目标形状（公式或 STL），用运动规划算出一条喷嘴轨迹（喷涂点位置、走速、喷嘴高度和喷头方向），并用仿真验证。

**本仓库不能独立运行。** 它放在 `cs_simulation/shape_control/` 下，只调用上级目录的仿真代码和参数文件。

## 文件

三维规划的代码都在 `plan3d/` 文件夹里；`cs_process.py`、`_paths.py` 二维和三维共用，留在本层。

| 文件 | 作用 |
|------|------|
| `cs_process.py` | 参数和实验数据的统一入口（二维和三维共用）。规划器用到的物理量都从这里读，文件头写了每个量的来源 |
| `plan3d/cs_plan3d.py` | 三维规划的入口：规划器 `Planner3D`（参数、网格、统计）和命令行 |
| `plan3d/plan3d_route.py` | 从形状生成初始路线：轮廓、平行笔画、笔画方向、排序和连接、初始走速 |
| `plan3d/plan3d_motion.py` | 运动规划：B 样条轨迹、起点选择、"优化 → 仿真 → 更新模型"、喷嘴抬高/转头的平滑 |
| `plan3d/plan3d_deposit.py` | 沉积模型：逐点的 `Sim3D`（numpy）、成批的 `Sim3DTorch`（GPU）、优化用的线性 FFT 模型 |
| `plan3d/plan3d_io.py` | 示例形状、STL 读取、存轨迹和路线表、出总图 |
| `plan3d/plan3d_check.py` | 核对：单道截面 vs 实测、一小段轨迹 vs 三维主仿真（`--core`） |
| `plan3d/cs_plan3d_animate.py` | 三维喷涂过程动画 |
| `plan3d/cs_nc_dryrun.py` | 喷涂房的空跑程序（ISG 内核的 NC 程序，不开枪、不送粉）：检验姿态约定、TCP、控制器是否按 G93 给的时间走 |
| `cs_track_planner.py`、`cs_track_animate.py` | 二维（截面）规划和动画 |
| `paper/` | 论文材料：技术路线、算法、局限性和复现说明（`paper/README.md`），论文图和结果表；`run_plans.py` 跑算例，`make_figures.py` 出图 |
| `outputs/` | 图、动画、轨迹和路线表 |
| `legacy/` | 旧版内容，留档备查（见最后一节） |

## 怎么跑

环境：`requirements.txt`（Python 3.14.4，Linux/WSL2，用 `python -m pip freeze > requirements.txt` 导出）。新建：`python3.14 -m venv cs && cs/bin/pip install -r shape_control/requirements.txt`。装了新包以后重新导出一次。

```bash
cd cs_simulation
source ../../cs/bin/activate

python shape_control/cs_process.py                 # 打印读到的全部参数
python shape_control/plan3d/cs_plan3d.py                  # 规划默认的 5 个示例, 出总图 outputs/plan3d_demo.png
python shape_control/plan3d/cs_plan3d.py berlin_bear      # 只规划指定的示例(可写几个名字)
python shape_control/plan3d/cs_plan3d.py --core           # 另外核对快速模型(单道截面 vs 实测, 一小段轨迹 vs 三维主仿真)
python shape_control/plan3d/cs_plan3d.py --feed 5         # 送粉率 1/min(默认 Parameter_3d.ini 里的 4; 实验做过 5 和 7)
python shape_control/plan3d/cs_plan3d.py --vertical       # 喷嘴竖直(默认喷头跟随涂层表面法向)
python shape_control/plan3d/cs_plan3d.py --backend numpy  # 仿真逐点用 numpy 算(默认 auto: 有 CUDA GPU 就用 PyTorch 成批算)
python shape_control/plan3d/cs_plan3d.py --no-edge-weight # 不加权(默认竖直墙附近的误差权重降低, 见"方法"第 3 条); 输出文件名带 _noweight
python shape_control/plan3d/cs_plan3d.py tian_40x6x1 --start rings   # 指定起点: rings 一圈圈 / passes 平行笔画 / auto(默认, 自动选); 文件名带 _rings/_passes
python shape_control/plan3d/cs_plan3d.py frustum_45x4 --layers 2     # 指定错位叠加层数(默认按推进前沿瞬态坡度 <= 45° 自动决定); 文件名带 _L<层数>
python shape_control/plan3d/cs_plan3d_animate.py berlin_bear   # 动画, 选项同上
python shape_control/plan3d/cs_nc_dryrun.py --ref <实验室平板程序.NC> --archive <控制柜备份> --out <输出父目录>
```

### 2026-12-14 · 空跑程序 v4.1 / v4.2（离线复核）

v4.2 与 v4.1 的运动段逐行相同（行号不变），只把两个结果文件写到控制器固定目录 `/CIFSDev/ROBOTER/Isgnc/diagnose/`（Windows `C:\KRC\Roboter\Isgnc\diagnose\`，与内核报错日志 `cnc_err.txt` 同目录）。下文的 v4.1 说明同样适用于 v4.2。

默认生成 `Trockenlauf_v4_2_max500mm_s/`，遇到同名目录会退出。参考件和备份可用环境变量
`CS_LAB_REF_NC`、`CS_CELL_ARCHIVE` 指定。`--plan` 默认取 `outputs/plan3d_tian_40x6x1_vertical_traj.npy`。

- `_T1` 含包络、姿态、C0 和 D0，随后退场并结束。对比程序 `_C1_D2` 单独包含 C1、C2、D1、D2，入口检查减速信号。两个程序均有计时版与 `_ohne_Timer` 版，文件名不切换模式。
- 仅提取参考件的指定程序头、姿态及几何，不再带入机床数据写入和增量动作。首层以沿 X 往返的第一组长道拟合。D0 按实际段速慢放，C 组对齐单程时间后再计算加速段。按写入 NC 的坐标和 G93 时长复核平移段速度、差分加速度和时间。
- `Steuerung_lesen_v4_1.NC` 通过刀具表取 T6、T1 数据，单列当前生效的总偏置。旧版数据采集文件含 M6，不能按无状态变更的程序处理。新版运动程序仍有 M6，需核对 M07 和现场外设状态。

文件夹速度仅指计时平移段的指令峰值。离线检查不能证明 G0、HSC、KRL 预定位、外部轴及工具扫过范围的实机安全。核对启动程序、BASE、TCP、完整进退场和夹具后再由现场负责人评估。

在 `shape_control/` 下用 `python -m unittest discover -s tests -p test_nc_dryrun.py -v` 运行回归测试。设置两个环境变量并备好默认轨迹后，测试会在临时目录重新生成文件，从 NC 中独立复算。

示例：`dome_30x20x3`、`wedge_30x16x2.5`、`two_bumps`、`tian_40x6x1`、`frustum_45x4`、`berlin_bear`（一只直立的熊的浮雕）。

依赖：`numpy` `scipy` `matplotlib` `pillow` `icecream` `shapely` `contourpy`；读 STL 要 `trimesh`；GPU 仿真要 `torch`（没有就自动用 numpy）；
`--core` 还要三维主仿真的依赖（`trimesh` `shapely` `alphashape` `imageio` `pyrender` `open3d`）。

## 用自己的形状

**STL（推荐）**

```bash
python shape_control/plan3d/cs_plan3d.py --stl ../stl_file/my_part.stl
python shape_control/plan3d/cs_plan3d.py --stl gate.stl --rot-x -90 --size 90 --height 3   # 立着的模型放倒, 做成 90 mm 宽、3 mm 高的浮雕
```

- 单位 mm，z 轴垂直基板朝上。目标高度 = 顶面到模型最低点的距离（`--base-z Z` 指定基板上表面的 z）。
- 只认顶面：每个 (x, y) 一个高度，悬垂和空腔当成实心，运行时会提示多出的体积。
- 位置：xy 已在基板范围（x 0–110、y 0–110 mm）内就保持原位，否则放到基板中心；`--at X Y` 指定包围盒中心放哪。
- `--rot-x/--rot-y/--rot-z` 先旋转，`--size W` 等比缩放到平面里大的那边 W mm，`--height H` 只压缩高度到 H mm。
- WSL 里 Windows 盘的路径是 `/mnt/d/...`。

**公式（Python）**

```python
import sys; sys.path.insert(0, "shape_control/plan3d")
import numpy as np, cs_plan3d, plan3d_io                    # 先 import cs_plan3d(它会把上一层的 _paths、cs_process 加进路径)

pl = cs_plan3d.Planner3D()                                  # 可选 feed_rpm=5, tilt=False, start="rings", edge_weight=False ...
dome = lambda X, Y: 2.0 * np.clip(1 - (np.hypot(X - 55, Y - 55) / 15) ** 2, 0, None)   # 基板坐标 mm -> 高度 mm
plan = pl.plan(dome)
plan3d_io.save(pl, "my_dome", plan)
plan3d_io.figure(pl, {"my_dome": plan}, "plan3d_my_dome")
```

**容易做好的形状**：最窄处不小于约 9 mm（喷斑直径）；坡度不超过 45°（喷头最大倾斜）；边缘圆滑（竖直的墙会被喷成 2–3 mm 宽的斜坡，
墙边的误差加权也去不掉，加权只让它不再连累内部）。

## 输出（`outputs/`）

- `plan3d_<名字>_traj.npy`：1 ms 一个点的完整轨迹，6 × N：喷嘴位置 x、y、z（mm）和转角（主仿真的欧拉角 ZYX，度），三维主仿真能直接读。
- `plan3d_<名字>_route.csv`：每 10 ms 一行：时刻、喷涂点 x、y、喷嘴位置 x、y、z、转角、走速，适合机械臂按固定周期接收。
- `plan3d_<名字>.npz`：仿真高度图、目标高度图和路线。
- `plan3d_demo.png` 或 `plan3d_<名字>_overview.png`：目标、仿真结果、误差、截面、轨迹；`plan3d_anim_<名字>.gif`：动画。

## 方法：运动规划

轨迹本身是优化变量，一次求出一条轨迹，不在几种走法之间挑。

1. **轨迹的表示**：时间上的均匀三次 B 样条，控制点每 10 ms 一个，再加一个整条轨迹的时间尺度，所以路径怎么走、哪里快慢、
   整体喷多久是一起定的。控制点的二阶差分 / dt² 就是曲线在节点处的加速度，节点之间是线性插值，所以约束住控制点
   就约束住了整条曲线，转弯也在里面。
2. **约束**：喷嘴端点的真实加速度（路径 + 喷嘴抬高 + 转喷头，喷距 30 mm 是转头的力臂）不超过 0.97 × 2 m/s²，
   路径本身也不超过。仿真时再把抬高/转头只在超限的地方局部平滑，直到 1 ms 轨迹上喷嘴位置的二阶差分处处 ≤ 2 m/s²（不留余量，打印的 `tip accel` 一般就是 2.00；2026-11-23 起，之前是 0.98 × 2）。
   运行时打印的 `tip accel` 就是直接对输出轨迹算的。
   速度同样约束（2026-12-11 起）：喷头（喷嘴端点）和喷涂点的速度都不超过 0.97 × 500 mm/s。B 样条的速度是以控制点
   一阶差分 / dt 为控制点的二次 B 样条，落在它们的凸包里，所以约束一阶差分就约束住了整条曲线；初始路线也按 0.97 × 500 定速度。
   平滑抬高/转头时，喷头速度超过 500 的地方也一起平滑。打印的 `tip v` 是对输出轨迹直接算的喷头最高速度，超过上限会提示。
3. **目标**：仿真高度和目标的加权均方误差（加权最小二乘）。优化用平基板上的线性沉积模型（停留时间卷积喷斑核，FFT，梯度解析），乘上增益图、
   加上残差场，让它和上一次非线性仿真完全一致（斜面、喷头倾斜、入射角效率、沿法向生长都在仿真里）。
   求解：增广拉格朗日 + L-BFGS-B；整条轨迹的时间尺度变量放大 √(变量数) 倍再交给优化器（它的梯度是所有点的和，
   不放大的话 L-BFGS 收敛极慢，见下面的更正记录）。
   **权重**（`plan3d_motion.edge_weights`）：坡度超过 60° 的竖直墙喷斑做不出来（单道半高宽约 3 mm，墙会被喷成 2–3 mm 宽的斜坡），
   墙边的误差躲不掉；不加权时优化为了少欠一点墙边，会把整个内部喷高。离墙一个喷斑半径以内，权重 = 1 / (1 + (r / r0)²)：
   r 是目标被喷斑核抹平后和目标的差（喷斑本身做不到的那部分），r0 让和整个目标一样高的竖直墙在墙根、墙顶的权重是 0.2；
   矮的墙降得少（穹顶边缘 0.4 mm 高的竖直边最低 0.64）。没有这种墙的形状（楔形、双峰、台、自带的熊）权重全是 1，结果不变。
   墙在 0.1 mm 的仿真网格上找（0.5 mm 的求解网格上 1 mm 高的台阶算出来不到 60°）。初始走速、起点比较、各轮取最好的一轮
   都用加权误差；打印的 rmse 仍不加权，和以前可比。
   效果（2026-11-22，GPU，每种各跑一次）：rmse 都没变（Buddy Bear 浮雕 0.134，田字 0.112–0.117 对 0.111–0.113，
   穹顶 0.053 对 0.054），误差在区域之间重新分配。Buddy Bear 轮廓内 3 mm 以外的误差降了约 20%（>6 mm：0.057 → 0.043，
   3–6 mm：0.099 → 0.081），墙边 3 mm 内、墙外、落到目标外的材料不变；田字笔画顶部（离墙 1 mm 以上）的误差降了 20–30%
   （平行笔画 0.065–0.069 → 0.055，一圈圈 0.057 → 0.040），墙外多溢出一点，目标加外 5 mm 的总误差 0.184 → 0.188–0.189。
4. **起点**：三条初始路线各在线性模型上优化一次（不仿真，几秒），取模型误差最小的：
   - 横跨形状长轴的平行笔画（间距 2 mm，只在目标轮廓里）；
   - 掉头次数最少方向的平行笔画；
   - 一圈圈沿轮廓走（轮廓逐层往里缩 2 mm，每层的边界是一圈，几乎没有掉头）。
   笔画之间、圈之间都在目标内部走最短路，顺着切线从基板边进出；笔画的先后和方向用贪心 + 2-opt/or-opt 排。
   和横跨长轴的相差不到 5% 时取横跨长轴的（线性模型不含斜坡效应，而斜坡效应偏向笔画横穿斜坡；这个 5% 是从
   6 个测试形状的结果定的）。等高、肢体多的形状（熊）选中的是一圈圈：熊从折线的 0.041–0.050 mm 降到 0.036 mm。
   田字不加权时按这条规则选的是平行笔画，两种起点的 rmse 差不多（0.113 对一圈圈的 0.111），但平行笔画的端点和掉头
   都在墙边，笔画顶部最高 1.28 mm（目标 1 mm）、顶部误差 0.065–0.069，一圈圈是 1.21 mm、0.057（2026-11-22 的对比）。
   在笔画里掉头，减速、加速多停的时间约 v/a，多喷的材料约 Q·v/a（田字 40 mm/s、2 m/s² 时约 1.6 mm³，摊在喷斑里约 0.2 mm），
   加速度有上限就躲不掉。线性模型的排序也会错：送粉率 5 时它给平行笔画 0.073、一圈圈 0.078，仿真后反过来，
   平行笔画 0.126、一圈圈 0.115。所以可以用 `--start rings|passes`（`Planner3D(start=...)`）直接指定，只试那一类起点。
   但一圈圈也有自己的毛病：圈往里缩到形状中线时会起皱。Buddy Bear 浮雕（宽、内部高度有起伏）用一圈圈是 0.149，
   平行笔画是 0.134，轮廓内 6 mm 以外的误差 0.100 对 0.043。所以不能简单地"有墙就用一圈圈"。
   **自适应多层错位**（`plan3d_motion.choose_layers`）：单遍在 2 mm 道距上硬堆超过约 2.84 mm 时，先喷出的推进前沿会在未喷一侧
   立起超过 45° 的瞬态陡坡（按 `sim.flat` 与道距直接算出临界单层高度 $H_{\text{crit}} = \tan 45^\circ / s_{\text{front}} \approx 2.84$ mm），
   导致后续道超过喷头最大倾角并触发 316L 入射角效率骤降，产生 2 mm 周期的锯齿波纹（4 mm 高的 `frustum_45x4` 单层瞬态坡度达 65–74°）。
   当目标内 90% 分位高度超过 $H_{\text{crit}}$ 时，自动分为 $L = \lceil H_{90} / H_{\text{crit}} \rceil$ 层，第 $l$ 层偏移 $l / L$ 个道距并在目标内部直接衔接，
   合成一条连续轨迹交给同一套 B 样条运动规划优化（总喷涂时间基本不变，仍严格满足端点加速度 ≤ 2 m/s²）。
   效果（2026-11-23，GPU）：`frustum_45x4` 从单层 rmse 0.120 mm（max 1.51 mm）降到 **0.076 mm（max 0.75 mm，约 -37%）**，目标外落料降到 3%；
   `dome_30x20x3` 保持 0.053 mm 且时间更短；较薄的形状（楔形、双峰、田字、熊）自动保持 1 层不变。也可用 `--layers N` 手动指定层数。
5. **校正**：仿真起点，然后 3 轮"按当前模型优化 → 仿真 → 更新增益图、残差场和喷嘴的抬高/转头运动"。保留（加权）误差最小的一轮；
   某一轮变差就回到最好的一轮、模型修正取平均再试。共 4 次仿真。

误差（rmse）在目标附近算：沿 y 是目标外扩一个喷斑半径加 3 mm，沿 x 是整块基板。仿真整块基板，`off target` 统计整块基板上落在目标外的材料。

## 约定和限制

- 机械臂限制是使用者给定的（项目文件里没有），写在 `cs_process.py`：喷嘴端点加速度 ≤ 2 m/s²（`ROBOT_ACCEL_MAX_M_S2`），
  喷头（喷嘴端点）和喷涂点的速度 ≤ 500 mm/s（`ROBOT_SPEED_MAX_MM_S`；使用者 2026-12-11 定的，暂定，之前是 1500），初始路线的笔画间距 2 mm（`TRACK_STEP_MM`，实验只做过 0.5–1.5 mm）。
- 喷嘴随涂层抬高，始终保持 30 mm 喷距（模型只在这个喷距上核对过）。喷头默认跟随喷斑中心一带涂层的平均法向，最大倾斜 45°
  （按角度辨识的实验只做到 45°）。
- 送粉一直开着（启停有较长的过渡），所以不在基板上启停，进出基板、掉头、连接时的沉积都算进仿真。
- 入射角效率来自参数辨识里每个喷射角（0/15/30/45°）单独拟合的参数（`cs_process.angle_efficiency`）：316L 为
  0.83 / 0.70 / 0.14，铜为 0.74 / 0.58 / 0.38；45° 以上按 30°→45° 的斜率外推到 0（假设）。三维用 `Parameter_3d.ini` 的粉末材料。
- 沉积模型只用 250–500 mm/s 的单道实验核对过；规划出的走速 96–99% 的时间低于这个范围，这部分的沉积量是外推的。
- GPU 仿真每 16 个 1 ms 点一批：同一批里的点用批开始时的高度算法向和喷嘴抬高，和逐点算相比高度差约 0.001 mm。
  GPU 上累加的顺序不固定，结果每次略有不同；要完全可复现用 `--backend numpy`。
- 优化对很小的扰动敏感：同一个形状，后端不同或数值舍入不同，最终 rmse 可能差约 10%（例如双峰 0.028–0.031 mm）。
- 1 个仿真步 = 1 ms。主仿真 `simulationCore_3d.py` 的倾斜喷嘴公式和 NaN 问题在使用者同意后于 2026-11-16/17 修过
  （只改了 `simulation_start_3d` 和 `triangle_normal`）。

## 更正记录

- **2026-11-18**：之前的走法（现在在 `legacy/` 里）只在 1 mm 一个的路线节点上检查加速度，并把 √(1.6² + 1.2²) = 2 当作
  喷嘴端点的上界打印。这不是上界：节点之间是折线，掉头处是尖角，两部分的方向也不垂直。对当时输出的轨迹直接算，
  喷嘴端点加速度 21 ms 平滑后 99% 分位 1.8–2.7 m/s²、最大 3.2–7.8 m/s²，超过了 2 m/s²，所以当时的 rmse 偏乐观
  （把节点加速度降一半、让实际轨迹落在限值内，楔形从 0.033 变成 0.054 mm，双峰从 0.034 变成 0.069 mm）。
- **2026-11-19**：运动规划的时间尺度变量原来没有缩放，L-BFGS 每一步都用完迭代次数也没收敛，结果靠拉长整体时间来满足
  加速度约束、到处多喷（熊多喷 15%）。缩放后熊从 0.112 降到约 0.05 mm。
- **2026-12-11**：之前的走速上限 1500 mm/s 只用在初始路线上，优化器里没有速度约束，所以它对最终轨迹并不起作用；当时各示例的喷头最高速度是 two_bumps 435、dome 377、wedge 376、disk 364 mm/s，其余更低，都碰巧在 500 以内。现在上限改成 500，并加了真正的速度约束（见上）。验证：two_bumps 把上限设成 200 / 300 时，喷头最高 192 / 278 mm/s；梯度和有限差分一致。规划器在 GPU 上每次运行的结果不完全一样（这一点新旧代码都有）：two_bumps 新上限跑四次 rmse 0.031–0.036 mm，旧上限跑三次 0.030–0.034 mm，看不出差别。田字竖直（`--vertical`）自动选的起点从一圈圈变成了平行笔画（初始路线的过渡段变慢，线性模型给候选的排序变了），rmse 从 0.114 变成 0.116–0.119；用 `--start rings` 强制一圈圈，新上限下仍是 0.114。所以限速本身没有让结果变差，变差的是线性模型选起点。本 README 里 2026-12-11 以前记录的结果是按旧设置算的。

## 旧版（`legacy/`）

- `cs_plan3d_all_modes.py`：整理代码前的完整版（2026-11-19），含已删掉的走法：`routes`（几种由形状生成的路线都算一遍、取最好的）、
  `path`（沿 x 来回扫描）、`passes`（每一遍横穿基板，走速在实验范围内）、`gated`（假设能随时停粉）。不再维护，
  运行要复制回 `shape_control/`。`outputs/` 里文件名带 `_routes`、`_path`、`_passes`、`_gated` 的是这些走法当时的输出。
- `cs_plan3d_torch_optimizer.py`：轨迹优化放到 GPU 上的尝试（整体只快约 1.5 倍，结果每次略有不同，所以主程序没用）。
- 更早的 2 mm 喷嘴 NNLS 求解器、监督网络、RL，有自己的 README。
