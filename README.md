# G1 桌面操作物理基准

三项任务共用 Newton 碰撞检测和 MJWarp GPU 动力学求解器。控制周期为 5 ms，物理步长为 0.5 ms。

| 任务 | 运行入口 | 初始验收记录 |
|---|---|---|
| [G1 + Sharpa 原位旋拧 M20](mesh_tasks/SHARPA.md) | `run_sharpa.py` | [sharpa](mesh_tasks/results/baseline/sharpa/checks.json) |
| [G1 + Sharpa 桌面取料与装配](mesh_tasks/L2.md) | `l2.py` | [l2](mesh_tasks/results/baseline/l2/checks.json) |
| [G1 + Wuji 矩形桌双手叠碗](mesh_tasks/G1_BOWLS.md) | `run_bowls.py` | [table_bowls](mesh_tasks/results/baseline/table_bowls/checks.json) |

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

Git 标签 `baseline-v1` 对应优化前的代码、资产和 [JSON 快照](mesh_tasks/results/baseline/)。重跑会更新 `mesh_tasks/results/<任务名>/` 中的同名文件。轨迹、渲染、缓存和压缩包不纳入版本控制。

两项螺纹任务的凸分解试验均未通过，取料装配使用较低水弹性刚度的试验也未通过。后续对比请固定任务、种子、接触参数和步长，分别记录任务验收结果、GPU 实时倍数和完整循环实时倍数。原叠碗试验存在 GPU 并发负载，测量加速比前应在相同负载条件下重测基线。

保留 Unitree G1 与 Factory 的许可文件。Sharpa、Wuji 和碗资产的外部分发许可尚未核实，当前仓库用于本地实验。
