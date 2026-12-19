# 冷喷涂增材制造：由目标形状一次求出喷嘴轨迹（论文材料）

本文件夹整理论文要用的材料：技术路线、算法、局限性、复现方法，以及可直接放进论文的图和结果表。
文中的公式、参数和数字都取自本仓库的代码（`plan3d/`、`cs_process.py`）和本文件夹里跑出的数据（`data/`、`results.md`），
没有另行假设。**目前只有仿真结果，还没有喷涂实验验证。**

| 文件 | 内容 |
|---|---|
| `README.md` | 本说明 |
| `run_plans.py` | 跑论文用的全部算例，把出图要用的数据存到 `data/`（不改任何规划代码和参数） |
| `make_figures.py` | 只读 `data/`，生成 `figures/` 里的图和 `results.md`、`results.csv` |
| `figures/` | 论文图，每张一份 PDF（矢量）和一份 300 dpi PNG；图上文字为英文 |
| `results.md`、`results.csv` | 结果表（自动生成，勿手改） |
| `data/` | 每个算例的 `.json`（统计、设置、运行环境）和 `.npz`（网格、目标、仿真高度、1 ms 轨迹等；体积大，不进 git） |

---

## 1. 问题

**输入**：目标高度图 $T(x,y)$（解析式或 STL 的顶面），以及工艺和机器限制。

**输出**：一条连续的喷嘴轨迹，1 ms 一个点，包括
- 喷涂点（喷流轴线打到涂层表面的点）在基板上的位置 $(x,y)$；
- 走速，即沿途每一点停留多久；
- 喷嘴抬高量和喷流方向，使喷距始终为 30 mm、喷头跟随涂层表面法向；
- 由此得到的喷嘴端点位置和姿态，格式与三维主仿真相同。

**目标**：沉积后的高度 $h(x,y)$ 与 $T$ 的（加权）均方误差最小。

**约束**（在 1 ms 的输出轨迹上逐点检验）：

| 约束 | 数值 | 来源 |
|---|---|---|
| 喷嘴端点总加速度（路径 + 抬高 + 转头） | ≤ 2 m/s² | 使用者给定（`cs_process.ROBOT_ACCEL_MAX_M_S2`） |
| 喷嘴端点和喷涂点速度 | ≤ 500 mm/s | 使用者给定，暂定（`ROBOT_SPEED_MAX_MM_S`） |
| 喷头倾斜 | ≤ 45° | 入射角效率只辨识到 45°（`plan3d_deposit.TILT_MAX`） |
| 送粉 | 全程开着，不在基板上启停 | 工艺约定；所以掉头、连接、进出基板时的沉积都算进去 |

难点有三个：
1. 送粉不能断，整条路线必须一笔画完，转弯和连接处的多余沉积躲不掉，只能靠规划把它算进去。
2. 厚度靠停留时间控制，而停留时间又受加速度限制。掉头时减速再加速，多停的时间约 $v/a$。
3. 斜面上的沉积是非线性的：入射角效率、沿法向生长、喷嘴随涂层抬高和倾斜都会影响结果，不能直接放进梯度优化。

## 2. 技术路线

![pipeline](figures/fig01_pipeline.png)

**图 1**：方法流程。上排是从几何到轨迹优化，下排是"仿真 → 校正模型"的循环。

核心思路：**把整条轨迹当作优化变量，一次求出来。**不在几种走法里逐个仿真、再挑最好的。

1. **几何预处理**：从 $T$ 得到目标轮廓，找出喷斑做不出来的竖直墙并给出误差权重 $W$，再决定要不要分层错位堆叠。
2. **起点**：生成最多三条候选路线，分别是两个方向的平行笔画和一圈圈沿轮廓走（两个笔画方向相同时只有两条）。每条路线都串成一笔画，在平基板上解一次走速，拟合成 B 样条。
3. **轨迹优化**：变量是 B 样条的全部控制点加一个全局时间尺度，所以路径形状、沿途快慢、总时长一起优化。优化时用平基板上的线性沉积模型，它可导、速度快；约束用增广拉格朗日处理，内层用 L-BFGS-B。每条候选各优化一次（不仿真），取模型误差最小的那条往下做。
4. **仿真校正**：用完整的非线性模型仿真当前轨迹，再用增益图和残差场把线性模型校正到和这次仿真完全一致，然后重新优化。共做 3 轮，保留误差最小的一轮。
5. **输出**：1 ms 轨迹、喷嘴位姿和仿真高度图。

## 3. 沉积模型

### 3.1 喷斑核

公式与三维主仿真 `simulationCore_3d.simulation_start_3d` 相同：圆锥喷流，截断高斯分布。喷嘴竖直、在平基板上停留一个时间步（$\Delta t = 1$ ms）时，离喷斑中心 $r$ 处的增高为

$$
\Delta h(r)=s_0\,g(r)\,\frac{d}{\sqrt{r^2+d^2}},\qquad
g(r)=\frac{e^{-k_2 r^2/R_0^2}-e^{-k_2}}{1-e^{-k_2}}\quad (r<R_0),
$$

$$
R_0=\sqrt{r_0^2+(d\tan\theta)^2},\qquad s_0=a\,n\,V .
$$

参数原样读自 `Parameter_3d.ini`（`cs_process.params_3d`）：
- 喷嘴半径 $r_0=3.2$ mm，扩散角 $\theta=0.1$ rad，$k_2=5.7$，$a=0.05$；
- 送粉率 $n=4$ /min，`volumen` $V=2.3$，喷距 $d=30$ mm。

由此得到：
- 喷斑半径 $R_0=4.39$ mm；
- 喷斑中心每步增高 $s_0=7.67\times10^{-3}$ mm（喷嘴停住时为 7.7 mm/s）；
- 平基板上的沉积体积流量 $Q=79.9$ mm³/s。

粉末材料按 `Parameter_3d.ini` 取 316L。

### 3.2 非线性仿真（`Sim3D` / `Sim3DTorch`）

- **离散**：每个时间步对应轨迹上的一个点，在 0.1 mm 网格上累加高度。
- **喷嘴随涂层抬高**：抬高量取喷斑中心 $R_0/2$ 以内涂层的平均高度，所以喷距始终是 30 mm。
- **喷头跟随法向**：喷流方向取同一区域的平均表面法向，倾斜不超过 45°。
- **倾斜喷流**：圆锥的截面半径 $R(z_a)=\sqrt{r_0^2+(z_a\tan\theta)^2}$ 随轴向距离 $z_a$ 变化，截面上的分布与竖直时相同。竖直方向的增高为

$$
\Delta h = s_0\,g(\rho)\,\frac{z_a}{|\mathbf v|}\,\cos\alpha\;\frac{1}{\cos\beta}\;\eta(\alpha),
$$

  其中：
  - $\rho$ 为到喷流轴线的距离，$\mathbf v$ 为喷嘴到该点的射线；
  - $\alpha$ 为入射角，$\beta$ 为表面坡角；$1/\cos\beta$ 把沿法向的生长换成竖直增高，坡角最多按 80° 算；
  - $\eta(\alpha)$ 为入射角效率。
- **入射角效率** $\eta(\alpha)$：来自参数辨识中每个喷射角单独拟合的参数，$\eta=(a_\alpha/a_0)\sqrt{k_{2,0}/k_{2,\alpha}}$（`cs_process.angle_efficiency`）。

  | 入射角 | 0° | 15° | 30° | 45° | 外推到 0 |
  |---|---|---|---|---|---|
  | 316L | 1.00 | 0.83 | 0.70 | 0.14 | 48.7° |
  | Cu | 1.00 | 0.74 | 0.58 | 0.38 | 73.1° |

  45° 以上没有实验，按 30°→45° 的斜率线性外推（假设）。
- **GPU 版**：每 16 个点一批，同一批内用批开始时的高度计算法向和抬高。与逐点计算相比，高度相差约 0.001 mm。

### 3.3 线性模型（`GridDeposit`，优化时用）

只考虑平基板、喷嘴竖直，高度是停留时间和喷斑核的卷积：

$$
H_\text{lin}(\mathbf x)=\sum_j \Delta t_j\,G(\mathbf x-\mathbf p_j),\qquad G=\Delta h/\Delta t\ \ [\text{mm/s}] .
$$

- 每个轨迹点按三次 B 样条权重摊到 0.5 mm 的求解网格上，再用 FFT 卷积。
- 对点的位置可导，梯度解析给出。

### 3.4 模型核对

![model](figures/fig02_deposition_model.png)

**图 2**：沉积模型。
- (a) 喷斑核；(b) 规划所用送粉率（4 /min）下模型的单道稳态截面。
- (c)–(e) 峰高、半高宽、截面积，模型与实测对比（AP1 单道，喷距 30 mm，数据见 `cs_process.PEAK_CSV`）。实测做过送粉率 5 和 7 /min 两档；模型按同样的送粉率各算一条线，点和线同色表示同一送粉率；灰色点线是规划用的 4 /min。
- (f) 入射角效率，灰色区域为外推。

每条实测对应的送粉率：`PEAK_CSV` 里没有这一列，但记了当时辨识用的二维仿真峰高 `peak_sim`。用未改动的二维主仿真按 5 和 7 /min 各重跑一次，取和 `peak_sim` 对得上的那个（`run_plans.ap1_feeds`，和 `cs_process.verify_step_time` 同一方法）。对上的误差都小于 1%，另一档差 29–41%，所以没有歧义：`_1`–`_3` 为 5 /min，`_7`–`_9` 为 7 /min。

如实说明：
- 三维参数集（`Parameter_3d.ini`）没有用这些单道数据单独辨识（`cs_process.py` 文件头写明）。
- 模型的 $1/v$ 规律与实测一致。按同一送粉率比较，三维模型的材料 316L：峰高 −4% 到 +15%，截面积偏低 7–20%，半高宽偏窄 13–18%（模型 3.04 mm，与走速、送粉率无关；实测 3.50–3.70 mm）。也就是模型的单道比实测窄而尖。
- Cu 实测只作参考（模型参数是 316L 的）：峰高 −23% 到 +3%，截面积偏低 17–38%，半高宽偏窄 16–26%。
- 规划用的送粉率 4 /min 低于实验做过的 5–7 /min，沉积量随送粉率成正比是外推的。
- 所以本文的成形精度是**相对于这个模型**而言的。

## 4. 算法

### 4.1 几何预处理

- **目标轮廓** `footprint`：高度超过最高处 10% 的区域，做成 shapely 多边形，可以带洞，也可以分成几块。
- **墙和误差权重** `edge_weights`：
  - 在 0.1 mm 网格上，坡度超过 60° 的地方算作"墙"。喷斑做不出竖直墙：单道半高宽约 3 mm，墙会被喷成 2–3 mm 宽的斜坡。
  - 离墙 $R_0$ 以内，权重 $W=1/(1+(r/r_0)^2)$。其中 $r=|G*T/G*1-T|$ 估计喷斑本身就做不到的那部分误差，$r_0=0.25\,H$，使和整个目标一样高的竖直墙在墙根、墙顶的权重为 0.2。
  - 其余地方 $W=1$。这样优化不会为了追墙在墙边堆料，把内部也带坏。
- **分层** `choose_layers`：
  - 单遍在 2 mm 道距上堆得太高时，先喷的前沿会在未喷一侧立起陡坡。由喷斑轮廓和道距可以直接算出前沿最大坡度为 $s_\text{front}H$。令它不超过 45°，得单层临界高度 $H_\text{crit}=\tan45°/s_\text{front}=2.84$ mm。它只取决于喷斑形状和道距，与送粉率无关（道距 1.5 mm 时为 3.02 mm）。
  - 目标内 90% 分位高度超过 $H_\text{crit}$ 时，分 $L=\lceil H_{90}/H_\text{crit}\rceil$ 层。第 $l$ 层横向错开 $l/L$ 个道距，各层在目标内部直接衔接，串成一条连续轨迹。

### 4.2 起点：初始路线（`plan3d_route.py`）

**三条候选**，道距 2 mm（`TRACK_STEP_MM`，使用者给定）：
1. 横跨形状长轴的平行笔画，长轴取最小外接矩形的长边；
2. 笔画段数最少（掉头最少）方向的平行笔画，每隔 5° 试一次；
3. 一圈圈沿轮廓走：轮廓逐层往里缩一个道距，每层的边界是一圈。

**串成一笔画** `build_route`：
- 顺着切线从基板边直线进出，选直线短、经过目标少的那条：经过目标 1 mm，按多走 10 mm 计。
- 段与段之间在目标内部走最短路（网格上的 Dijkstra），不跨空白处。
- 笔画的先后和方向：代价 = 长度 + 3 mm/rad × 转角，先贪心排，再用 2-opt 和 or-opt 改进。
- 圈接最近的下一圈，斜着接上。

**初始走速** `solve_speeds`：路线几何固定，未知量是各节点走速的平方 $w=v^2$。
- 每段停留时间 $u=2L/(v_a+v_b)$（段内匀加速）。
- 目标 $\|W^{1/2}(Ku-T)\|^2$ 加两项小的平滑项。$K$ 的每一列是喷嘴沿这一段匀速走过、共停留 1 s 时在平基板上留下的高度。
- 约束：$|w_b-w_a|\le 2a_tL$；$2\le v\le 0.97\cdot500$ mm/s；弯道上 $v^2\le0.8\,a\,r$（$r$ 为曲率半径）。这里 $a=0.8\times2$ m/s²，初始路线只用端点上限的 80%，其余留给抬高和转头；曲率半径小于 30 mm 的弯道上切向加速度 $a_t$ 再降到 $0.6a$。
- 解法：高斯-牛顿，每步解一个 QP（ADMM）。这里的加速度只在 1 mm 一个的节点上检查，掉头处其实会超，所以它只作起点。

**拟合与筛选**：
- 路线按解出的速度生成 1 ms 点列，再最小二乘拟合成 B 样条，首尾各 2 个控制点固定在基板外。
- 每条候选在线性模型上按 4.3 节优化一次（不仿真），取模型误差最小的。
- 与横跨长轴的那条相差不到 5% 时，取横跨长轴的（`DIR_TIE`），因为线性模型不含斜坡效应。

### 4.3 轨迹优化（`plan3d_motion._optimize`）

**表示**：时间上的均匀三次 B 样条

$$
\mathbf p(t)=\sum_i B_3\!\left(t/\Delta-i\right)\mathbf q_i,\qquad \Delta=\Delta_0 e^{\lambda},\ \Delta_0\approx 10\ \text{ms}.
$$

- 变量是全部自由控制点 $\mathbf q_i$ 和对数时间尺度 $\lambda$。
- 走速不是单独的变量：控制点在时间上等距，相邻控制点靠得近的地方走得慢、停得久，喷得就厚。

**目标**（加权最小二乘，$N$ 为目标内的网格点数）：

$$
F=\frac{1}{2N}\sum_{\mathbf x} W(\mathbf x)\,\bigl(\eta(\mathbf x)\,H_\text{lin}(\mathbf x;\mathbf q,\lambda)+\delta(\mathbf x)-T(\mathbf x)\bigr)^2 .
$$

**约束**：记 $\delta\mathbf q_i=\mathbf q_{i+1}-\mathbf q_i$、$\delta^2\mathbf q_i=\mathbf q_i-2\mathbf q_{i+1}+\mathbf q_{i+2}$。
喷嘴端点相对喷涂点多出来的运动是 $\mathbf E(t)=(0,0,z_\text{rise})-d\,\mathbf a_\text{jet}$（抬高量和喷流方向，$d=30$ mm），
$\delta\mathbf E_i$、$\delta^2\mathbf E_i$ 是它在节点处的一阶、二阶差分，取自上一次仿真。每个节点、每一段各两条约束，一条管喷嘴端点，一条管路径本身：

$$
\bigl|[\delta^2\mathbf q_i,\,0]+\delta^2\mathbf E_i\bigr|\le 0.97\,a_\text{max}\Delta^2,\qquad
\bigl|\delta^2\mathbf q_i\bigr|\le 0.97\,a_\text{max}\Delta^2,
$$

$$
\bigl|[\delta\mathbf q_i,\,0]+\delta\mathbf E_i\bigr|\le 0.97\,v_\text{max}\Delta,\qquad
\bigl|\delta\mathbf q_i\bigr|\le 0.97\,v_\text{max}\Delta .
$$

**为什么约束控制点就够了**：
- 均匀三次 B 样条的二阶导数在每段内是线性的，节点处的值就是上面的二阶差分除以 $\Delta^2$，所以每段内的最大值出现在节点上。
- 一阶导数是二次 B 样条，它的控制点就是一阶差分除以 $\Delta$，曲线落在这些控制点的凸包里。
- 所以约束住控制点，整条曲线上的速度和加速度都受约束，转弯处也不例外。

**求解**：增广拉格朗日。对 $c_k=|\mathbf a_k|^2/(0.97a_\text{max})^2$ 和速度的同类量，

$$
\mathcal L=F+\frac{\rho}{2}\sum_k\max\!\bigl(0,\;c_k-1+\mu_k/\rho\bigr)^2+\dots
$$

- 内层用 L-BFGS-B（最多 3000 次迭代，有界）。
- 外层更新乘子：$\mu\leftarrow\max(0,\mu+\rho(c-1))$，$\rho\leftarrow4\rho$（初值 10），最多 10 次，约束超出不到 0.2% 时停止。
- 时间尺度变量放大 $\sqrt{2n_\text{free}}$ 倍再交给优化器：它的梯度是所有点的和，不放大的话比单个控制点大几千倍，L-BFGS 收敛极慢。
- 每轮时间尺度最多变 1.5 倍；控制点限制在基板外扩 $R_0+2$ mm 的范围内。

### 4.4 "仿真 → 校正"循环（`plan_motion`）

每次仿真之后，让线性模型在当前轨迹上与仿真完全一致：
- **增益图** $\eta=h_\text{sim}/H_\text{lin}$：只在有沉积的地方算，平滑约 1 mm，限制在 0.3–2。
- **残差场** $\delta=h_\text{sim}-\eta H_\text{lin}$。
- **喷嘴运动项** $\delta^2\mathbf E$、$\delta\mathbf E$。

斜面、倾斜、入射角效率、沿法向生长这些效应都通过这三项进入下一轮优化。

循环共做 3 轮，加上起点一共仿真 4 次。保留加权误差最小的一轮；某一轮变差，就回到最好的一轮，模型修正取两轮的平均再试。

### 4.5 喷嘴运动的平滑（`smooth_nozzle_motion`）

仿真时喷嘴跟着涂层抬高、转向，涂层高度或法向在喷嘴下方变化太快时，机械臂跟不上。处理办法：
- 在 1 ms 轨迹上，喷嘴端点加速度或速度超限的地方（前后各 25 ms，再往外 50 ms 内逐渐过渡），对抬高曲线和喷流方向做 21 ms 滑动平均，反复做到处处不超。
- 400 次还不行，就整条平滑。
- 喷流方向平均后再归一化，倾斜角不会超过原来的上限。

### 4.6 评价指标

- **RMSE**：在目标附近计算，沿 $y$ 取目标外扩 $R_0+3$ mm，沿 $x$ 取整块基板，求解网格 0.5 mm。表里的 RMSE 不加权。
- **加速度、速度**：直接对 1 ms 输出轨迹做差分得到。
- **其他**：体积比、落在目标外的材料比例、走速落在实验范围（250–500 mm/s）之外的时间比例。

## 5. 结果

算例都是自带的示例形状，放在 110 × 110 mm 基板的中心，见 `plan3d_io.demo_targets`：

| 算例 | 形状 | 尺寸 |
|---|---|---|
| Dome | 椭圆穹顶 | 30 × 20 mm，高 3 mm |
| Wedge | 楔形，沿 x 升到 2.5 mm 再陡降 | 30 × 16 mm |
| Two bumps | 两个高斯峰 | 高 2.5 mm 和 1.5 mm |
| Grid | 田字形，竖直墙，等高 | 外框 40 mm，笔画宽 6 mm，高 1 mm |
| Frustum | 四面 45° 坡的台 | 顶 30 × 4 mm，高 4 mm |
| Bear | 熊形浮雕 | 约 44 × 76 mm，高 2 mm |

每个算例在 GPU 上跑 3 次。GPU 上累加顺序不固定，结果每次略有不同，所以表里给出平均值和范围。
完整的表见 [results.md](results.md)；下面是主要数字。

**主算例**（默认设置，3 次运行；RMSE 后括号里是范围）：

| 形状 | 层数 L | 选中的起点 | RMSE / mm | RMSE / H | 只用初始路线的 RMSE / mm | 初始路线端点加速度最大 / m s⁻² | 喷涂时间 / s | 规划时间 / s |
|---|---|---|---|---|---|---|---|---|
| Dome | 2 | 一圈圈 | 0.049（0.048–0.050） | 1.6% | 0.104 | 2.73 | 13.9 | 53 |
| Wedge | 1 | 平行笔画 90° | 0.035（0.034–0.036） | 1.4% | 0.071 | 3.09 | 7.5 | 36 |
| Two bumps | 1 | 平行笔画 115° | 0.031（0.029–0.033） | 1.2% | 0.047 | 3.24 | 5.6 | 27 |
| Grid | 1 | 一圈圈 | 0.112（0.112–0.112） | 11.2% | 0.119 | 3.41 | 17.3 | 50 |
| Frustum | 2 | 一圈圈 | 0.079（0.076–0.080） | 2.0% | 0.212 | 3.05 | 18.1 | 175 |
| Bear | 1 | 一圈圈 | 0.040（0.039–0.040） | 2.0% | 0.108 | 2.84 | 39.4 | 208 |

"只用初始路线"是对照：用选中的那条初始路线（几何路线 + 平基板上解的走速）直接仿真，不做轨迹优化。

**主要结论**
1. **约束在输出轨迹上处处满足。**主算例和对比算例的全部 33 次运行中，按 1 ms 输出直接算出的喷嘴端点最大加速度都不超过 2 m/s²（最大值正好 2.00），各次运行的喷头最高速度在 220–397 mm/s 之间（上限 500）。
   对照的初始路线超出加速度上限，达到 2.3–3.4 m/s²（图 6c）。
2. **误差比初始路线小 34–63%**，同时满足约束。没有竖直墙的形状，RMSE 在目标高度的 1.2–2.0% 之间。
   有竖直墙的田字只降了 6%，RMSE 为高度的 11%：误差集中在墙边，墙内离墙一个喷斑半径以外的 RMSE 只有 0.046 mm（见 `results.md` 末表）。
3. **改善主要来自仿真校正。**只在线性模型上优化（"start"）时，误差和初始路线差不多；第 1 轮仿真校正之后误差大幅下降，第 2、3 轮只再降一点（图 7）。
   初始路线在斜面上普遍喷得偏少（图 5），线性模型不含入射角效率，这部分要靠校正补回来。
4. **材料利用**：仿真体积为目标的 1.01–1.12 倍，落在目标外的材料占 2–15%（田字最多）。

**对比实验**（图 8，每项只改一个开关，3 次运行的平均值）：

| 对比 | 默认 | 改后 | 说明 |
|---|---|---|---|
| 分层（Frustum，高 4 mm） | 自动 L = 2：0.079 mm，最大误差 0.84 mm | 单层：0.122 mm（0.117–0.131），最大误差 1.77 mm | 单层时前沿陡坡造成周期性的起伏（图 8b） |
| 喷头跟随法向（Dome） | 0.049 mm | 喷嘴竖直：0.060 mm | 跟随法向使 RMSE 降低约 18% |
| 起点类型（Grid） | 自动（选中一圈圈）：0.112 mm | 只用平行笔画：0.118 mm；只用一圈圈：0.112 mm | 自动选择选对了 |
| 墙边降权（Grid） | 0.112 mm | 不降权：0.111 mm | **当前设置下没有可测的改善**，见下 |

关于墙边降权：不降权时选中的起点变成了平行笔画，两者的差别没法单独归因于权重。按区域看（`results.md` 末表）：
- 墙内离墙一个喷斑半径以外：降权 0.046 mm，不降权 0.038 mm（0.034–0.042）；
- 墙边：0.181 mm 对 0.179 mm。

也就是说，在本次的 500 mm/s 设置下，田字上看不出降权的好处。上一级 README 里 2026-11-22 记录的改善是在旧设置下得到的，不应引用到论文里。

**送粉率和道距**（图 9，`results.md` 末表）

默认送粉率 4 /min 来自 `Parameter_3d.ini`，不在单道实验做过的 5–7 /min 之内；初始路线的道距 2 mm 是使用者定的（掉头少），也不在多道实验做过的 0.5–1.5 mm 之内。为此另外规划了三组，每组 6 个形状各跑 3 次，其余设置不变：5 /min + 2 mm、7 /min + 2 mm，以及两个参数都在实验范围内的 5 /min + 1.5 mm。

| 形状 | 4 /min, 2 mm（默认） | 5 /min, 2 mm | 7 /min, 2 mm | 5 /min, 1.5 mm |
|---|---|---|---|---|
| Dome | 0.049 | 0.053 | 0.059 | 0.075（L = 1） |
| Wedge | 0.035 | 0.042 | 0.062 | 0.054 |
| Two bumps | 0.031 | 0.046 | 0.066 | 0.051 |
| Grid | 0.112 | 0.120 | 0.130 | 0.120 |
| Frustum | 0.079 | 0.120 | 0.154 | 0.115 |
| Bear | 0.040 | 0.045 | 0.070 | 0.043 |
| 走速中位数 / mm s⁻¹ | 17–35 | 21–60 | 29–78 | 17–69 |
| 低于 250 mm/s 的时间 | 96–100% | 95–100% | 94–100% | 95–100% |

（RMSE 单位 mm，3 次运行的平均值；范围和其余各列见 `results.md`。）

1. **送粉率越高，误差越大。**7 /min 时 RMSE 是 4 /min 的 1.16–2.12 倍。有的形状换送粉率后选中的起点变了，但起点不变的形状也是同样的趋势（Dome 三档都是 2 层一圈圈：0.049 → 0.053 → 0.059；Bear 都是一圈圈：0.040 → 0.045 → 0.070）。
   规划器确实按比例走得更快了：7 /min 的喷涂时间是 4 /min 的 0.54–0.61 倍（4/7 = 0.57），走速中位数是 1.72–2.39 倍（送粉率比 1.75），仿真体积与目标体积之比基本不变。误差变大的原因还没有单独验证，可能有两个：
   - 掉头和小半径转弯所需的时间由加速度和道距决定，不随送粉率变，而这段时间里送粉不停，多出的料与送粉率成正比；为了让总时间仍按 4/7 缩短，直线段要加速到 1.75 倍以上（实测中位数 1.9–2.4 倍）；
   - B 样条节点固定每 10 ms 一个，轨迹缩短到 0.57 倍，控制点也少了约 43%，轨迹能表达的变化变少。
2. **道距从 2 mm 改成 1.5 mm（同为 5 /min）没有一致的改善。**只有 Two bumps 和 Bear 两档的起点类型和层数相同，可以直接比较：Two bumps 0.046 → 0.051、Bear 0.045 → 0.043，都在运行间波动之内。其余四个形状换道距后起点或层数也变了，差别不能单独归因于道距：Dome 0.053 → 0.075，层数从 2 层变成 1 层（单层临界高度从 2.84 变成 3.02 mm，见 4.1 节）；Wedge 0.042 → 0.054、Grid 0.120 → 0.120、Frustum 0.120 → 0.115，起点都从平行笔画变成一圈圈。（各算例 3 次运行选中的起点和层数都相同。）
3. **道距 0.5 和 1.0 mm 没有做完整规划**，因为只看初始路线就已经不行。做法：生成初始路线，在平基板上解一次走速（走速 QP 在加速度和曲率限制下拟合目标，不优化轨迹），算"这条路线的喷涂时间 ÷ 喷完目标体积所需的时间"。下表是 6 个形状、两类起点上的范围。2 mm 时已是 1.04–1.10（进出基板、落在目标外的材料）；比这个基线高出越多，说明加速度限制下走不完路线、多喷越多：

   | 道距 | 0.5 mm | 1.0 mm | 1.5 mm | 2 mm |
   |---|---|---|---|---|
   | 4 /min | 1.10–2.24 | 1.06–1.45 | 1.05–1.22 | 1.04–1.10 |
   | 7 /min | 1.45–3.76 | 1.11–2.17 | 1.09–1.68 | 1.06–1.42 |

   道距 0.5 mm 时路线长度是 2 mm 时的 1.8–3.5 倍。
4. **小结**：把送粉率和道距都放进实验范围（5 /min + 1.5 mm），RMSE 是默认设置的 1.07–1.62 倍，走速仍有 95–100% 低于 250 mm/s。两个参数对走速的作用不同：
   - 提高送粉率，走速按比例提高，但要把现在 17–35 mm/s 的中位数提到 250 mm/s，送粉率要提高约 7–15 倍，远超实验范围，而且误差随送粉率变大；
   - 缩小道距（或分更多层）会让路线变长，本应提高走速，但在 2 m/s² 和 30–45 mm 的形状上走不完（第 3 点）。
   所以在当前的加速度上限和形状尺寸下，走速进不了 250–500 mm/s；这需要更大的零件（更长的笔画）或更高的加速度上限。本文件夹的主算例（图 3–8）仍用 4 /min + 2 mm。
5. **约束**：这 54 次运行中有 3 次（都是 Frustum）喷嘴端点加速度最大值略超 2 m/s²，最多 2.010 m/s²（超出 0.5%）；主算例和对比算例的 33 次运行都不超过 2.000。

### 图

| 图 | 文件 | 内容 |
|---|---|---|
| 1 | `fig01_pipeline` | 方法流程 |
| 2 | `fig02_deposition_model` | 沉积模型：喷斑核、单道截面、与实测对比、入射角效率 |
| 3 | `fig03_start_candidates` | 起点候选：田字和熊各三条初始路线及其线性模型误差，标出选中的那条 |
| 4 | `fig04_results_gallery` | 六个形状的目标、仿真结果、误差（都除以目标高度 $H$）和喷涂点路径（按走速着色，对数色阶） |
| 5 | `fig05_sections` | 过形状内部最深点的截面：目标、只用初始路线、优化后 |
| 6 | `fig06_constraints` | 熊：喷头和喷涂点速度、喷嘴端点加速度（优化后 vs 初始路线）、喷头倾斜、喷嘴抬高随时间的变化 |
| 7 | `fig07_convergence` | 各轮 RMSE / H：初始路线 → 起点（线性模型优化后）→ 第 1–3 轮，竖线为 3 次运行的范围 |
| 8 | `fig08_ablation` | 对比实验：起点类型、墙边降权、分层、喷头倾斜；台形单层与分层的截面；田字的墙边权重图 |
| 9 | `fig09_feed_spacing` | 送粉率和道距：四种设置下各形状的 RMSE 和走速中位数 |

**图注草稿（英文，可直接改用）**

- **Fig. 1** Planning pipeline. A single continuous trajectory is optimised directly; a linear deposition model is used inside the optimiser and corrected after each nonlinear simulation.
- **Fig. 2** Deposition model. (a) Spot kernel of a stationary nozzle on a flat plate. (b) Steady single-track cross-sections of the model at the planning feed rate (4 min⁻¹). (c–e) Peak height, FWHM and cross-section area versus traverse speed: model at the two tested feed rates (lines) versus measured single tracks (markers; colour = feed rate, shape = powder; standoff 30 mm); dotted: model at the planning feed rate. Blue encodes feed rate only. (f) Incidence-angle efficiency identified at 0–45°, extrapolated beyond 45° (grey).
- **Fig. 3** Start candidates for the grid and the bear relief: parallel passes in two directions and contour rings, each joined into one powder-on route and optimised once on the linear model. The candidate with the lowest model RMSE (orange frame) is refined further.
- **Fig. 4** Target, simulated height and error, normalised by the target height H, and the planned spray-point path coloured by speed (log scale) for six target shapes.
- **Fig. 5** Height profiles through the deepest interior point of each target: target, initial route with QP speeds only, and optimised trajectory.
- **Fig. 6** Kinematics of the optimised trajectory for the bear relief, sampled at 1 ms: speeds, nozzle-tip acceleration compared with the initial route, nozzle tilt and nozzle rise. Dashed lines: limits of 500 mm/s and 2 m/s². Grey band: speed range covered by the calibration experiments.
- **Fig. 7** RMSE (relative to target height) after each stage; vertical bars span three GPU runs.
- **Fig. 8** Ablations. (a) RMSE of the default planner and of single-switch variants (each dot one run). (b) Frustum profile with one layer and with the automatically chosen number of layers. (c) Edge weights for the grid target.
- **Fig. 9** Effect of feed rate and initial track spacing. (a) RMSE of the six shapes for the default setting (4 min⁻¹, 2 mm) and three alternatives (each dot one run). (b) Median spray-point speed; the grey band marks the speed range of the single-track calibration (250–500 mm/s).

## 6. 局限性

论文里应如实写明以下几点。括号里是本文件夹数据给出的量值。

**模型**
1. **沉积模型没有对三维工况标定。**`Parameter_3d.ini` 的参数没有用单道实验单独辨识。按同一送粉率和 316L 单道（AP1）比，峰高 −4% 到 +15%，截面积偏低 7–20%，半高宽偏窄 13–18%（图 2）：模型的喷斑比实测窄。截面积的偏差如果近似是一个常数因子，规划出的路线形状基本不变，主要是整体时间按比例变化；喷斑宽度的偏差则会改变能做出的最小特征和墙边坡度。这两点都没有验证。另外，规划用的送粉率 4 /min 不在实验做过的 5–7 /min 之内，沉积量与送粉率成正比是外推的；改用 5 或 7 /min 规划可以避开这一外推，但误差会变大（第 5 节）。
2. **走速大多在标定范围之外。**单道实验只做过 250–500 mm/s，而规划出的走速中位数只有 17–35 mm/s，96–100% 的喷涂时间低于 250 mm/s（`results.md` 的 "t outside 250–500 mm/s" 列）。在这个区间，"厚度 ∝ 停留时间"是外推的。这是目前最大的不确定性。改送粉率或道距都解决不了：提高送粉率时走速按比例提高，但要到 250 mm/s 需要现在的 7–15 倍；缩小道距使路线变长，在 2 m/s² 下走不完。5–7 /min、1.5 mm 时仍有 94–100% 的时间低于 250 mm/s（第 5 节）。
3. **道距 2 mm 也在实验范围（0.5–1.5 mm）之外**，是使用者定的。1.5 mm 时结果没有一致的变化；0.5 和 1.0 mm 时在 2 m/s² 下走不完路线，必然多喷（第 5 节）。
4. **入射角效率在 45° 以上是线性外推的**；316L 在 30°→45° 之间骤降（0.70 → 0.14），这一段对斜面结果影响很大。喷头倾斜因此限制在 45° 以内。
5. **只核对过 30 mm 喷距。**
6. **没有模拟孔隙率、沉积效率随温度或层数的变化、基板变形和粉末回弹。**沉积量只取决于停留时间、入射角和喷距。

**形状**
7. **只处理高度图**，每个 $(x,y)$ 一个高度，悬垂和空腔当成实心。适合浮雕和薄壁以下的形状，不适合高的竖直墙或内腔。
8. **坡度超过 60° 的竖直墙做不出来**（单道半高宽约 3 mm），墙边会留下 2–3 mm 宽的斜坡和溢出。墙边降权只是让它不连累内部，误差本身去不掉（田字的 RMSE 主要来自墙边）。
9. **最窄处应不小于约 9 mm**（喷斑直径）。

**算法**
10. **起点选择是启发式的。**线性模型不含斜坡效应，按它排出的候选顺序可能和仿真结果相反；"相差 5% 以内取横跨长轴的"这条规则来自 6 个测试形状。墙边降权在本次算例里也没有显示出好处（第 5 节）。
11. **结果不完全可复现。**GPU 上累加顺序不固定，同一形状 3 次运行的 RMSE 最多相差约 13%（Two bumps；单层台形约 11%，其余不到 7%，见 `results.md` 的 RMSE range 列）。对比实验里小于这个量级的差别不能当作结论。要完全可复现用 `--backend numpy`，但慢得多。
12. **局部最优。**目标非凸，L-BFGS-B 只保证局部最优；结果依赖起点。
13. **计算时间**：每个形状在笔记本 GPU（RTX 3060 Laptop）上 27–208 s（`results.md` 的 plan time 列），还不能实时规划。

**机器**
14. **只约束了喷嘴端点的笛卡尔速度和加速度**，没有约束加加速度，也没有做机器人逆运动学：关节限位、奇异点、碰撞、关节速度和加速度都没有检查。
15. **假设控制器严格按给定时间走完每一段。**实际控制器可能在拐角或密集小段处自行减速，这会直接改变厚度。还没有在机器上验证。
16. **没有喷涂实验验证。**所有结果都是相对于第 3 节沉积模型的仿真结果。

## 7. 怎么跑

**环境**：Python 3.14.4，Linux/WSL2，依赖见上一级的 `requirements.txt`。有 CUDA GPU 时自动用 PyTorch 成批仿真，否则用 numpy 逐点仿真（慢很多）。
本仓库放在 `cs_simulation/shape_control/` 下，需要上级目录的仿真代码和参数文件（`Parameter_3d.ini`、`simulationCore_3d.py` 等）以及参数辨识数据，不能单独运行。

```bash
cd cs_simulation
source ../../cs/bin/activate          # 或者直接用虚拟环境里的 python

# 1. 规划全部算例，每个跑 3 次，结果写到 shape_control/paper/data/
#    （本机 GPU 上：主算例和对比算例约 50 分钟，送粉率和道距对比再加约 2.5 小时；数据共约 370 MB）
python shape_control/paper/run_plans.py --repeat 3

#    其他用法
python shape_control/paper/run_plans.py --list                 # 列出算例
python shape_control/paper/run_plans.py tian_40x6x1 two_bumps  # 只跑指定算例
python shape_control/paper/run_plans.py --model                # 只算沉积模型核对数据（约 1 分钟，含二维主仿真反推送粉率）
python shape_control/paper/run_plans.py --backend numpy        # 完全可复现，但慢

# 2. 出图和结果表（只读 data/，约 1 分钟）
python shape_control/paper/make_figures.py
```

**算例**（`run_plans.py` 里的 `CASES`）：

| 类别 | 算例 |
|---|---|
| 主算例，默认设置 | `dome_30x20x3`、`wedge_30x16x2.5`、`two_bumps`、`tian_40x6x1`、`frustum_45x4`、`berlin_bear` |
| 对比算例，只改一个开关 | `tian_40x6x1_noweight`（墙边不降权）、`tian_40x6x1_rings` / `_passes`（只用一类起点）、`frustum_45x4_L1`（不分层）、`dome_30x20x3_vertical`（喷嘴竖直） |
| 送粉率和道距 | 每个主算例加后缀 `_f5`、`_f7`（送粉率 5、7 /min，道距 2 mm）和 `_f5_s1.5`（5 /min，道距 1.5 mm） |

**单独规划一个形状**，用主程序（输出在 `shape_control/outputs/`）：

```bash
python shape_control/plan3d/cs_plan3d.py tian_40x6x1
python shape_control/plan3d/cs_plan3d.py --stl my_part.stl --size 60 --height 3   # 自己的 STL，做成 60 mm 宽、3 mm 高的浮雕
```

**`data/` 里存了什么**（每个算例）：

| 内容 | 键名 |
|---|---|
| 网格和目标 | `fx, fy`（0.1 mm 仿真网格）、`cx, cy`（0.5 mm 求解网格）、`T_fine, T`、`band` |
| 结果 | 仿真高度 `h`、误差权重 `weights` |
| 轨迹 | 1 ms 轨迹 `pts`（N × 7：x、y、层号、喷嘴抬高、喷流方向）、喷嘴端点轨迹 `tip`（6 × N，主仿真格式）、B 样条节点 `knots, knot_v, knot_t` |
| 收敛 | 各轮 RMSE `history` |
| 对照 | 只用初始路线时的轨迹和仿真高度 `baseline_*`、起点候选的初始路线 `cand*_xy` |
| 统计和环境 | `.json`：各项统计、起点、层数、规划参数、git 版本、后端、GPU、日期 |

## 8. 代码导读

| 文件 | 看什么 |
|---|---|
| `cs_process.py` | 参数和实验数据的入口，文件头写了每个量的来源 |
| `plan3d/cs_plan3d.py` | `Planner3D`：参数、网格、统计；命令行入口 |
| `plan3d/plan3d_motion.py` | `plan_motion`（主流程）、`_optimize`（第 4.3 节）、`edge_weights`、`choose_layers`、`simulate`、`smooth_nozzle_motion` |
| `plan3d/plan3d_route.py` | 初始路线：`pass_lines`、`ring_paths`、`build_route`、`solve_speeds`、`initial_trajectory` |
| `plan3d/plan3d_deposit.py` | `Sim3D`（非线性仿真）、`GridDeposit`（线性模型）、`bspline_matrix` |
| `plan3d/plan3d_io.py` | 示例形状、STL 读取、输出格式 |

建议先读 `plan_motion`（约 60 行），再读 `_optimize` 的说明和 `fun` 里的误差项，弄清"线性模型优化 ↔ 仿真校正"这个循环；其余部分需要时再看。
