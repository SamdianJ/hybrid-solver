# Hybrid Solver · G1 桌面操作物理基准

简体中文　|　[English README](README.en.md) · [English project page](https://samdianj.github.io/hybrid-solver/en/)

**[项目主页与交互回放](https://samdianj.github.io/hybrid-solver/)**　·　[九组实测](https://samdianj.github.io/hybrid-solver/#results)　·　[全部 18 段视频](blog/replays/README.md)　·　[复现实验](mesh_tasks/realtime/PROTOCOL.md)

同样的 24.6 秒双手叠碗动作，优化前耗时 77.72 秒，优化后只需 22.62 秒。三项任务均由 Newton 检测碰撞，MJWarp 在 GPU 上求解动力学。控制周期为 5 ms，每个周期执行 10 个 0.5 ms 的物理步。

[![点击并排观看三项任务。左侧优化前，右侧优化后，按实测耗时回放](blog/replays/overview.gif)](https://samdianj.github.io/hybrid-solver/#compare)

**速度对比**按两次独立运行的实际耗时回放。**动作对齐**让两侧停在同一仿真时刻，可慢放或定位到位置差峰值附近。下表默认打开水弹性接触，也可切换 SDF 和凸分解。

| 任务 | 完整循环耗时 | 提速 | 双画面回放 |
|---|---:|---:|---|
| G1 + Wuji 双手叠碗 | 77.72 → 22.62 s | 3.44× | [看速度](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=hydro&view=wall#compare) · [看动作](https://samdianj.github.io/hybrid-solver/?task=bowls&contact=hydro&view=sync#compare) |
| G1 + Sharpa 原位旋拧 | 41.30 → 19.87 s | 2.08× | [看速度](https://samdianj.github.io/hybrid-solver/?task=l1&contact=hydro&view=wall#compare) · [看动作](https://samdianj.github.io/hybrid-solver/?task=l1&contact=hydro&view=sync#compare) |
| G1 + Sharpa 取料装配 | 43.28 → 23.72 s | 1.82× | [看速度](https://samdianj.github.io/hybrid-solver/?task=l2&contact=hydro&view=wall#compare) · [看动作](https://samdianj.github.io/hybrid-solver/?task=l2&contact=hydro&view=sync#compare) |

## 文章与实验

**[方法篇 · 刚体求解器的场景级优化与单环境实时性](blog/methods/README.md)**　从接触几何和稀疏求解讲到自适应归约、神经热启动与 FlashNeRD，附十六组摆位配对、逐周期延迟分析和[图表复算脚本](blog/methods/reproduce.py)。

**[工程篇 · G1 双手叠碗仿真，从 77.72 秒到 22.62 秒](blog/README.md)**　记录凸分解修正、CPU/GPU 混合求解与 MJWarp 优化过程。

在 RTX 5070 Ti Laptop GPU 上，保留 0.5 ms 步长与每步碰撞的九组配置各复测三次，27/27 次通过任务且完整循环实时倍数达到 0.8×，其中 21 次达到 1×。按实际时钟逐周期交付仍有超时，详见[实时性与精度对照](mesh_tasks/realtime/README.md)。

| 任务 | 运行入口 | 初始验收记录 |
|---|---|---|
| [G1 + Sharpa 原位旋拧 M20](mesh_tasks/SHARPA.md) | `run_sharpa.py` | [sharpa](mesh_tasks/results/baseline/sharpa/checks.json) |
| [G1 + Sharpa 桌面取料与装配](mesh_tasks/L2.md) | `l2.py` | [l2](mesh_tasks/results/baseline/l2/checks.json) |
| [G1 + Wuji 矩形桌双手叠碗](mesh_tasks/G1_BOWLS.md) | `run_bowls.py` | [table_bowls](mesh_tasks/results/baseline/table_bowls/checks.json) |

## 刚体场景优化 Skill

[下载 Skill ZIP](https://samdianj.github.io/hybrid-solver/downloads/rigid-scene-optimize.zip) · [在线比较两种误差口径](https://samdianj.github.io/hybrid-solver/blog/methods/#skill)

[rigid-scene-optimize](skills/rigid-scene-optimize/SKILL.md) 将模块剖析、候选筛选和物理验收打包成 Codex Skill 与 Python 模块。用 Python 3.10 以上版本即可离线查询九组场景。

```bash
python skills/rigid-scene-optimize/scripts/rigid-opt.py profile bowls --mode hydro
python skills/rigid-scene-optimize/scripts/rigid-opt.py recommend bowls --scope stress \
  --metric window --target-rtf 0.8 --allow-contact-reduction --max-carry-rms-mm 0.4 --out decision
```

把整个 Skill 目录复制到 `~/.codex/skills/` 下即可通过 `$rigid-scene-optimize` 调用。用 `python -m pip install ./skills/rigid-scene-optimize` 安装独立的 `rigid-opt` 命令和 Python API。[本机 GPU 复测](skills/rigid-scene-optimize/references/g1.md) 需要下方的仿真环境。[场景适配器](skills/rigid-scene-optimize/references/adapter.md) 用于接入其他任务。

更新实验表格或 Skill 后，用 `python tools/build_rigid_skill.py` 重建离线数据和网站的 ZIP。添加 `--dist dist/rigid-optimizer` 可同时构建 wheel，需安装 build、setuptools 和 wheel。运行 `python -m unittest discover -s tests` 验证。

## 复现

保留 `mesh_tasks` 与 `mjwarp_tasks` 的相对位置。仿真使用 CUDA、Python 3.12、Newton 1.6.0.dev0（`d37f4d3d341ccce1e06a1dff21e9a054759b4855`）、Warp 1.17.0、MuJoCo 与 mujoco-warp 3.12.0、NumPy 2.5.0、SciPy 1.17.1 和 trimesh 4.12.2。各任务文档列出了本机环境、对照组与渲染命令。

在上述环境中从仓库根目录执行以下命令，可分别生成并检查三项 SDF 试验。

```bash
cd mesh_tasks
python run_sharpa.py --mode sdf
python check_sharpa.py
python l2.py --mode sdf
python check_l2.py
python run_bowls.py --mode sdf --seed 3
python check_bowls.py
```

接触模式可选 `convex`、`sdf`、`hydro`。叠碗还记录了种子 101、102、103、499。检查脚本读取对应任务目录中已有的全部 NPZ，首次检出须先生成轨迹。任务文档中的回放和诊断链接指向本地文件。

## 对照实验

[三项任务的实时配置与精度对照](mesh_tasks/realtime/README.md) 提供保留 0.5 ms 和全部原生接触的 `--fixed-rt`、统一预计算的 `--baked`、按场景分配步数的 `--preset` 和低延迟 `--low-latency` 配置，包含逐步溢出检查、神经模型权重和复测命令。水弹性叠碗可加 `--cache-patches`，只缓存待检查的碗间体素，每步仍重算接触。[本机实时性报告](mesh_tasks/results/rt/index.html) 可按任务、接触、步长和摆位查看整段 RTF、控制周期 P95、精度与 GPU 负载。

要让仿真按 0.8× 或 1× 实际推进，在 `mesh_tasks` 中运行 `python rt_pace.py demo bowls --mode hydro --fixed-rt --target 0.8 --no-progress`，或[切换任务与倍速](mesh_tasks/realtime/PROTOCOL.md#按实际时钟运行)。报告中的“按实际时钟运行”显示每一项的按期率和累计延迟曲线。

[G1 + Wuji 水弹性叠碗](mesh_tasks/bowl_experiments/README.md) 分别测量额外接触归约和求解器热启动烘焙的速度、轨迹偏差及同状态单步误差。

[九组 GPU 性能剖析](mesh_tasks/profiling/README.md) 包含模块占比、分动作计时、任务验收以及复测命令。[本机交互报告](mesh_tasks/results/profile/index.html) 可切换统计口径和估算各模块的加速收益。

Git 标签 `baseline-v1` 对应优化前的代码、资产和 [JSON 快照](mesh_tasks/results/baseline/)。重跑会更新 `mesh_tasks/results/<任务名>/` 中的同名文件。完整原始轨迹、运行缓存和整套工程的压缩包留在实验机器上。

## 离线查看与复算

克隆仓库后，用浏览器打开 [项目主页](index.html)、[方法篇](blog/methods/index.html) 或 [工程篇](blog/index.html) 即可离线查看。播放器从 `blog/replays/` 读取视频与曲线，请保留目录结构。仓库提供 [18 次运行的回放姿态](mesh_tasks/realtime/replay_poses.npz) 和[视频生成方法](blog/replays/README.md)。

`mesh_tasks/results/rt/index.html` 和 `mesh_tasks/results/profile/index.html` 两份交互报告都内嵌了数据。在仓库根目录运行以下命令，只需 Python 和 NumPy，可从每个控制周期的记录重新计算 RTF、延迟和按期率。

```bash
python mesh_tasks/rt_periods.py
```

[补充实验包](mesh_tasks/results/rt/experiments.zip)中包含额外的消融脚本、测量摘要和计时记录。按[复现实验协议](mesh_tasks/realtime/PROTOCOL.md)运行仿真会生成新的轨迹。完整复算几何与任务验收需要对应的原始轨迹。

初始基线中，两项螺纹任务的 CoACD 凸分解试验均未通过，取料装配使用较低水弹性刚度的试验也未通过。后续对比请固定任务、种子、接触参数和步长，分别记录任务验收结果、GPU 实时倍数和完整循环实时倍数。原叠碗试验存在 GPU 并发负载，测量加速比前应在相同负载条件下重测基线。

仓库保留 [Unitree G1](mjwarp_tasks/unitree_g1/LICENSE) 与 [Factory](mesh_tasks/assets/Factory_LICENSE.txt) 的许可文件。Sharpa、Wuji 和碗资产的再分发许可尚未核实，复用或再分发前请核对各自的授权范围。
