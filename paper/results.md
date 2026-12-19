# 结果表（由 make_figures.py 从 data/ 生成，勿手改）

规划代码版本 `841fc1f`，规划代码有未提交改动：False；后端 torch（NVIDIA GeForce RTX 3060 Laptop GPU）；日期 2026-12-19。
RMSE 和其余各列是每个算例全部重复运行的平均值；max tip v / max tip a / initial-route max tip a 取所有运行里的最大值。

| case | shape | H / mm | L | start | RMSE / mm | RMSE range | max err / mm | time / s | median v / mm s⁻¹ | max tip v / mm s⁻¹ | max tip a / m s⁻² | max tilt / ° | V_sim / V_target | off target | t outside 250–500 mm/s | initial-route RMSE / mm | initial-route max tip a / m s⁻² | runs | plan time / s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dome_30x20x3 | Dome 30×20×3 | 3 | 2 | 2 staggered layers × contour rings (5 rings) | 0.049 | 0.048–0.050 | 0.48 | 13.9 | 22 | 378 | 2.00 | 31 | 1.05 | 5% | 98% | 0.104 | 2.73 | 3 | 53 |
| wedge_30x16x2.5 | Wedge 30×16×2.5 | 2.5 | 1 | parallel passes 90° (14 strokes) | 0.035 | 0.034–0.036 | 0.37 | 7.5 | 22 | 381 | 2.00 | 31 | 1.07 | 6% | 97% | 0.071 | 3.09 | 3 | 36 |
| two_bumps | Two bumps | 2.5 | 1 | parallel passes 115° (15 strokes) | 0.031 | 0.029–0.033 | 0.32 | 5.6 | 35 | 397 | 2.00 | 29 | 1.07 | 7% | 96% | 0.047 | 3.24 | 3 | 27 |
| tian_40x6x1 | Grid 40×6×1 | 1 | 1 | contour rings (11 rings) | 0.112 | 0.112–0.112 | 0.80 | 17.3 | 31 | 325 | 2.00 | 14 | 1.12 | 15% | 99% | 0.119 | 3.41 | 3 | 50 |
| frustum_45x4 | Frustum 45°, h 4 | 4 | 2 | 2 staggered layers × contour rings (3 rings) | 0.079 | 0.076–0.080 | 0.84 | 18.1 | 17 | 312 | 2.00 | 45 | 1.01 | 3% | 99% | 0.212 | 3.05 | 3 | 175 |
| berlin_bear | Bear relief | 2 | 1 | contour rings (7 rings) | 0.040 | 0.039–0.040 | 0.34 | 39.4 | 17 | 228 | 2.00 | 27 | 1.01 | 2% | 100% | 0.108 | 2.84 | 3 | 208 |
| tian_40x6x1_rings | Grid 40×6×1 | 1 | 1 | contour rings (11 rings) | 0.112 | 0.112–0.112 | 0.81 | 17.3 | 31 | 325 | 2.00 | 13 | 1.12 | 15% | 99% | 0.119 | 3.41 | 3 | 33 |
| tian_40x6x1_passes | Grid 40×6×1 | 1 | 1 | parallel passes 0° (42 strokes) | 0.118 | 0.117–0.119 | 0.82 | 16.7 | 32 | 328 | 2.00 | 14 | 1.08 | 15% | 99% | 0.128 | 2.31 | 3 | 43 |
| tian_40x6x1_noweight | Grid 40×6×1 | 1 | 1 | parallel passes 0° (42 strokes) | 0.111 | 0.111–0.112 | 0.69 | 17.7 | 30 | 315 | 2.00 | 14 | 1.14 | 15% | 99% | 0.124 | 2.38 | 3 | 71 |
| frustum_45x4_L1 | Frustum 45°, h 4 | 4 | 1 | parallel passes 90° (19 strokes) | 0.122 | 0.117–0.131 | 1.77 | 20.1 | 7 | 322 | 2.00 | 45 | 0.98 | 5% | 99% | 0.265 | 2.32 | 3 | 127 |
| dome_30x20x3_vertical | Dome 30×20×3 | 3 | 2 | 2 staggered layers × contour rings (5 rings) | 0.060 | 0.060–0.061 | 0.77 | 15.2 | 21 | 346 | 1.99 | 0 | 1.04 | 6% | 99% | 0.136 | 2.74 | 3 | 38 |

## 田字：墙边与内部的误差（求解网格 0.5 mm）

内部 = 目标内、离墙超过一个喷斑半径（默认算例里权重 W = 1 的点）；墙边 = 目标内其余的点。三次运行的平均值和范围。

| case | start | interior RMSE / mm | near-wall RMSE / mm | in-target RMSE / mm |
|---|---|---|---|---|
| tian_40x6x1 | contour rings (11 rings) | 0.046 (0.046–0.047) | 0.181 (0.180–0.181) | 0.168 (0.168–0.168) |
| tian_40x6x1_rings | contour rings (11 rings) | 0.046 (0.046–0.046) | 0.181 (0.180–0.181) | 0.168 (0.168–0.168) |
| tian_40x6x1_passes | parallel passes 0° (42 strokes) | 0.030 (0.025–0.035) | 0.209 (0.204–0.212) | 0.194 (0.190–0.197) |
| tian_40x6x1_noweight | parallel passes 0° (42 strokes) | 0.038 (0.034–0.042) | 0.179 (0.174–0.186) | 0.167 (0.162–0.173) |

## 送粉率和道距对比（主算例）

默认送粉率 4 /min ，单道实验做过 5–7 /min ；初始路线道距默认 2 mm，实验做过 0.5–1.5 mm。这里按 5、7 /min（道距 2 mm）和 5 /min + 1.5 mm 重新规划，其余设置不变。各列是全部重复运行的平均值（RMSE 带范围），max tip v / a 取最大值。

| shape | feed / min⁻¹ | spacing / mm | L | start | RMSE / mm | spray time / s | median v / mm s⁻¹ | t outside 250–500 mm/s | max tip v / mm s⁻¹ | max tip a / m s⁻² | V_sim/V_target | off-target | plan time / s | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dome 30×20×3 | 4 | 2 | 2 | 2 staggered layers × contour rings (5 rings) | 0.049 (0.048–0.050) | 13.9 | 22 | 98% | 378 | 2.00 | 1.05 | 5% | 53 | 3 |
| Dome 30×20×3 | 5 | 2 | 2 | 2 staggered layers × contour rings (5 rings) | 0.053 (0.052–0.055) | 11.2 | 31 | 98% | 381 | 2.00 | 1.05 | 6% | 94 | 3 |
| Dome 30×20×3 | 7 | 2 | 2 | 2 staggered layers × contour rings (5 rings) | 0.059 (0.057–0.060) | 8.0 | 53 | 97% | 392 | 2.00 | 1.07 | 7% | 130 | 3 |
| Dome 30×20×3 | 5 | 1.5 | 1 | contour rings (7 rings) | 0.075 (0.073–0.077) | 12.8 | 17 | 99% | 338 | 2.00 | 1.06 | 7% | 54 | 3 |
| Wedge 30×16×2.5 | 4 | 2 | 1 | parallel passes 90° (14 strokes) | 0.035 (0.034–0.036) | 7.5 | 22 | 97% | 381 | 2.00 | 1.07 | 6% | 36 | 3 |
| Wedge 30×16×2.5 | 5 | 2 | 1 | parallel passes 90° (14 strokes) | 0.042 (0.041–0.045) | 6.1 | 28 | 96% | 393 | 2.00 | 1.09 | 7% | 31 | 3 |
| Wedge 30×16×2.5 | 7 | 2 | 1 | contour rings (4 rings) | 0.062 (0.061–0.063) | 4.6 | 42 | 96% | 354 | 2.00 | 1.13 | 10% | 110 | 3 |
| Wedge 30×16×2.5 | 5 | 1.5 | 1 | contour rings (6 rings) | 0.054 (0.051–0.057) | 6.3 | 38 | 97% | 355 | 2.00 | 1.11 | 8% | 131 | 3 |
| Two bumps | 4 | 2 | 1 | parallel passes 115° (15 strokes) | 0.031 (0.029–0.033) | 5.6 | 35 | 96% | 397 | 2.00 | 1.07 | 7% | 27 | 3 |
| Two bumps | 5 | 2 | 1 | contour rings (6 rings) | 0.046 (0.040–0.055) | 4.3 | 60 | 95% | 394 | 2.00 | 1.05 | 8% | 72 | 3 |
| Two bumps | 7 | 2 | 1 | contour rings (6 rings) | 0.066 (0.062–0.072) | 3.4 | 78 | 94% | 410 | 2.00 | 1.14 | 9% | 139 | 3 |
| Two bumps | 5 | 1.5 | 1 | contour rings (8 rings) | 0.051 (0.046–0.056) | 4.4 | 69 | 95% | 409 | 2.00 | 1.09 | 7% | 89 | 3 |
| Grid 40×6×1 | 4 | 2 | 1 | contour rings (11 rings) | 0.112 (0.112–0.112) | 17.3 | 31 | 99% | 325 | 2.00 | 1.12 | 15% | 50 | 3 |
| Grid 40×6×1 | 5 | 2 | 1 | parallel passes 0° (42 strokes) | 0.120 (0.115–0.122) | 13.7 | 40 | 99% | 326 | 2.00 | 1.10 | 15% | 41 | 3 |
| Grid 40×6×1 | 7 | 2 | 1 | parallel passes 0° (42 strokes) | 0.130 (0.130–0.130) | 9.4 | 62 | 98% | 374 | 2.00 | 1.06 | 17% | 159 | 3 |
| Grid 40×6×1 | 5 | 1.5 | 1 | contour rings (11 rings) | 0.120 (0.118–0.123) | 13.8 | 54 | 99% | 352 | 2.00 | 1.13 | 17% | 34 | 3 |
| Frustum 45°, h 4 | 4 | 2 | 2 | 2 staggered layers × contour rings (3 rings) | 0.079 (0.076–0.080) | 18.1 | 17 | 99% | 312 | 2.00 | 1.01 | 3% | 175 | 3 |
| Frustum 45°, h 4 | 5 | 2 | 2 | 2 staggered layers × parallel passes 0° (6 strokes) | 0.120 (0.113–0.128) | 13.7 | 22 | 98% | 403 | 2.00 | 0.97 | 3% | 166 | 3 |
| Frustum 45°, h 4 | 7 | 2 | 2 | 2 staggered layers × contour rings (3 rings) | 0.154 (0.130–0.170) | 10.1 | 29 | 98% | 391 | 2.01 | 0.96 | 5% | 160 | 3 |
| Frustum 45°, h 4 | 5 | 1.5 | 2 | 2 staggered layers × contour rings (4 rings) | 0.115 (0.115–0.116) | 14.3 | 22 | 99% | 306 | 2.01 | 0.99 | 4% | 203 | 3 |
| Bear relief | 4 | 2 | 1 | contour rings (7 rings) | 0.040 (0.039–0.040) | 39.4 | 17 | 100% | 228 | 2.00 | 1.01 | 2% | 208 | 3 |
| Bear relief | 5 | 2 | 1 | contour rings (7 rings) | 0.045 (0.044–0.046) | 31.6 | 21 | 100% | 230 | 2.00 | 1.02 | 2% | 198 | 3 |
| Bear relief | 7 | 2 | 1 | contour rings (7 rings) | 0.070 (0.062–0.075) | 23.0 | 32 | 100% | 235 | 2.00 | 1.05 | 3% | 169 | 3 |
| Bear relief | 5 | 1.5 | 1 | contour rings (9 rings) | 0.043 (0.040–0.047) | 31.7 | 28 | 100% | 234 | 2.00 | 1.03 | 2% | 264 | 3 |
