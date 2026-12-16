# G1 三项操作的双画面回放

[项目主页](https://samdianj.github.io/hybrid-solver/#compare)　·　[方法篇](https://samdianj.github.io/hybrid-solver/blog/methods/#compare)　·　[工程篇](https://samdianj.github.io/hybrid-solver/blog/#compare)

每行对应一对完整运行，左侧为基线，右侧为 `--fixed-rt`。点击场景进入交互播放器，末列可直接打开无声 MP4。建议先在「速度对比」里跳到右侧完成的时刻，再到「动作对齐」里查看位置差峰值附近的画面。

以双手叠碗为例，打开[优化后刚完成的画面](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=hydro&view=wall&t=22.64#compare)，可以同时读到橙色的 8.640 s 和绿色的 24.600 s。打开[松手时的画面](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=hydro&view=sync&t=23.52#compare)，可查看同一仿真时刻的碗心位置差。链接里的 `t` 表示视频时间，单位为秒。

| 场景与接触 | 左 / 右试验 | 实测耗时 / s | 提速 | RMS 差 / mm | 峰值 / mm | MP4 |
|---|---|---:|---:|---:|---:|---|
| [双手叠碗 · 水弹性](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=hydro&view=wall#compare) | fresh1 / fixedRt3 | 77.72 → 22.62 | 3.44× | 0.071 | 3.178 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-hydro-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-hydro-sync.mp4) |
| [双手叠碗 · SDF](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=sdf&view=wall#compare) | fresh3 / fixedRt3 | 51.51 → 24.94 | 2.07× | 0.042 | 10.192 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-sdf-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-sdf-sync.mp4) |
| [双手叠碗 · 凸分解](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=convex&view=wall#compare) | fresh3 / fixedRt3 | 56.33 → 27.09 | 2.08× | 0.010 | 11.985 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-convex-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/bowls-convex-sync.mp4) |
| [L1 原位旋拧 · 水弹性](https://samdianj.github.io/hybrid-solver/?task=l1&contact=hydro&view=wall#compare) | fresh3 / fixedRt2 | 41.30 → 19.87 | 2.08× | 0.018 | 0.214 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l1-hydro-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l1-hydro-sync.mp4) |
| [L1 原位旋拧 · SDF](https://samdianj.github.io/hybrid-solver/?task=l1&contact=sdf&view=wall#compare) | fresh3 / fixedRt2 | 26.62 → 16.92 | 1.57× | 0.004 | 0.056 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l1-sdf-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l1-sdf-sync.mp4) |
| [L1 原位旋拧 · 凸分解](https://samdianj.github.io/hybrid-solver/?task=l1&contact=convex&view=wall#compare) | fresh3 / fixedRt3 | 76.30 → 15.87 | 4.81× | 0.002 | 0.040 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l1-convex-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l1-convex-sync.mp4) |
| [L2 取料装配 · 水弹性](https://samdianj.github.io/hybrid-solver/?task=l2&contact=hydro&view=wall#compare) | fresh3 / fixedRt2 | 43.28 → 23.72 | 1.82× | 0.090 | 0.473 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l2-hydro-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l2-hydro-sync.mp4) |
| [L2 取料装配 · SDF](https://samdianj.github.io/hybrid-solver/?task=l2&contact=sdf&view=wall#compare) | fresh3 / fixedRt2 | 35.16 → 21.85 | 1.61× | 0.139 | 0.388 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l2-sdf-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l2-sdf-sync.mp4) |
| [L2 取料装配 · 凸分解](https://samdianj.github.io/hybrid-solver/?task=l2&contact=convex&view=wall#compare) | fresh3 / fixedRt1 | 91.07 → 18.80 | 4.84× | 0.210 | 0.812 | [速度](https://samdianj.github.io/hybrid-solver/blog/replays/l2-convex-wall.mp4) · [动作](https://samdianj.github.io/hybrid-solver/blog/replays/l2-convex-sync.mp4) |

## 两种时间轴

英文版可在[交互播放器](https://samdianj.github.io/hybrid-solver/en/#compare)里查看。[英文说明](../../README.en.md#replay-timing)列出了时间轴和指标定义。播放器使用同一批 MP4 和逐帧读数，下载的源视频保留中文标注。

两侧的控制周期都为 5 ms，每个周期执行 10 个 0.5 ms 物理步。两次独立运行使用同一初态、接触模型和控制器。按任务和接触模型分组，在 seed 3 的 `fresh1–3` 与 `fixedRt1–3` 中各选一次完整循环 RTF 居中的运行。九组共选出 18 条轨迹。每条轨迹的状态和计时来自同一次试验。

- **速度对比**（`wall`）按 [逐周期记录](../../mesh_tasks/results/rt/periods.npz) 累加实测耗时。时间到达每个视频帧时，两侧各自显示该时刻已完成的最新控制周期。右侧完成后保持终态，左侧继续运行。图上的折线每 10 个控制周期取一个点。
- **动作对齐**（`sync`）按同一仿真时刻、同一机位比较两组状态。两侧每帧都前进 8 个控制周期。叠碗近景的相机跟随左侧目标，右侧也用这个机位。螺纹任务保留全景小窗。阶段名称由控制计划确定，位置和圈数读取回放姿态。
- **计时范围**包括控制、物理步、同步、读回和在线诊断。RTF = 仿真时长 / 完整循环耗时。硬件为 RTX 5070 Ti Laptop GPU，单环境。离线渲染、编码和浏览器播放均不计入。RTF 达到 1× 仍可能有控制周期超时，详见[实时性报告](../../mesh_tasks/realtime/README.md)。

视频为 1600 × 800、25 帧/秒的 H.264，最后一帧显示完整终态。点击进度条后，可用左右方向键逐帧查看，每帧相隔 40 ms。编码时长包含最后一帧及边界取整，计算 RTF 请使用[原始计时表](../../mesh_tasks/realtime/measurements.csv)。[首页动图](overview.gif)依次节选三段水弹性速度视频，保留原速。

## 怎样读位置差

播放器直接配对表中左、右两条轨迹，按 200 Hz 原始状态计算。方法篇表 1 以独立参考轨迹为基准，数值会有差异。位置指标描述仿真之间的偏差，无法替代接触力对照或实物验证。

| 任务 | RMS 差的统计范围 | 曲线和峰值的统计范围 |
|---|---|---|
| 双手叠碗 | 四轮各自第 3.32 秒至 4.86 秒前，当前目标碗的三维碗心距离 | 全程逐时刻取五只碗中最大的三维碗心距离，包含释放和落碗 |
| 原位旋拧 | 全程螺母沿导向轴的位置差 | 同左，取绝对值 |
| 取料装配 | 全程自由螺母三维中心距离 | 同左，按螺母朝向将局部轴上 28 mm 处变换到场景坐标 |

例如，水弹性叠碗的搬运 RMS 差为 0.071 mm，五只碗的全程峰值为 3.178 mm，出现在 23.520 s。图上每 50 ms 保留区间内的最大值。视频底部显示当前帧的瞬时差，定位按钮跳到最接近原始峰值的编码帧，短于 40 ms 的尖峰可能落在两帧之间。

## 离线查看与复算

克隆后直接打开根目录的 [index.html](../../index.html)。[回放姿态](../../mesh_tasks/realtime/replay_poses.npz) 只保留用于渲染和计算位置的关节与物体状态，键名为 `试验/任务/接触/种子`。不需要重新运行物理仿真即可复算。下面的命令从仓库根目录运行，覆盖同名输出。

```bash
# 用 Python、NumPy 和 SciPy 从姿态、计时和测量表重新生成 runs.js 和英文逐帧标注 labels.js
python mesh_tasks/replay_data.py

# 重绘一组的两段视频及封面，省略两个选项可以重绘九组
python mesh_tasks/replay_video.py --task bowls --mode hydro
```

重绘另需 MuJoCo（此处离线渲染用 3.11.0）、可用的 EGL 上下文、Pillow、带 libx264 的 FFmpeg、Noto Sans CJK Medium/Bold 和 DejaVu Sans Mono Bold。可用 `FFMPEG` 环境变量指定可执行文件。`--task` 可取 `bowls`、`l1`、`l2`，`--mode` 可取 `hydro`、`sdf`、`convex`。

只有从完整试验目录重新抽取姿态时才使用 `python mesh_tasks/replay_data.py --collect`。该命令需要本机的原始轨迹和 `metrics.json`，并核对关节和物体记录与测量表。仿真配置见[复现实验协议](../../mesh_tasks/realtime/PROTOCOL.md)。
