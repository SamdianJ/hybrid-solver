# G1 与 Wuji 双手在矩形桌上叠碗

[错开摆位回放](results/table_bowls/g1_wuji_499.mp4) · [默认布局回放](results/table_bowls/g1_wuji.mp4) · [五组摆位与终态](results/table_bowls/layouts.png) · [验收结果](results/table_bowls/checks.json)

## 摆位与泛化范围

普通四腿矩形桌宽 1,000 mm，深 560 mm，高 665 mm。桌面使用厚 38 mm 的固定箱体，渲染与碰撞共用尺寸。腰轴投影为原点，正前方为 X，左侧为 Y。桌面覆盖 X 从 140 到 700 mm、Y 从 −500 到 500 mm 的范围。五只 Bowl016 均为自由刚体，各重 0.5 kg，口径约 140 mm。

[布局生成与双臂规划](bowl_plan.py) 用种子采样五个碗心。采样范围为 X 从 222 到 436 mm、Y 从 −380 到 380 mm，到腰轴距离不超过 436 mm。碗心间距要求超过 176 mm，并按每只碗各自的抓取方向为张开的双手预留空间。白碗是底碗，位置也参与采样。默认种子为 3，指定其他种子可以复现不同的初态。种子 0 至 999 均通过布局采样、桌边和间距检查，只有下表中的组合跑过完整动力学。

控制器利用已知初始位置，按青、黄、蓝、红顺序逐只搬运。腰部偏航对准碗心，前倾角随水平距离变化。逐段求解两只手腕的逆运动学，插值得到关节轨迹，并做重力和伺服滞后补偿。每轮 6 秒，最后保持 0.6 秒，总计 24.6 秒和 49,200 个物理步。不同种子使用相同的控制参数，随位置重新规划轨迹。没有在线视觉定位、滑移修正或扰动恢复。

## 机器人与接触

使用 Unitree G1 的腰部与双臂 MJCF 和 Wuji Hand v1.0.2 的左右 URDF。每只手安装在对应腕端局部 X 轴前方 46 mm，手指朝下，手掌相对。固定骨盆，下肢只在回放中显示。3 个腰部关节、两条 7 轴手臂、两只各 20 轴的手组成 57 轴伺服系统。五只独立自由碗再增加 30 个速度自由度。碗没有附着、焊接、位姿重设或直接驱动。

每只碗的凸分解使用 176 个 CoACD 凸块。SDF 和水弹性使用相同的闭合网格，碗和手的最大分辨率参数分别为 192 和 64。手采用本地 Wuji 资产中的连杆碰撞 STL，凸分解档对每个连杆取凸包，另外两档对未通过封闭体检查的连杆先取凸包。水弹性使用 kh = 2×10¹¹。

Newton CollisionPipeline 生成外部接触，MJWarp 在 GPU 上求解动力学，步长 0.5 ms，控制频率 200 Hz。每个试验的 JSON 保存种子、五个坐标、GPU 和循环实时倍数。多组试验及渲染共享 GPU，时间数据不宜用于横向比较。

## 实测

三档用种子 3 复现相同初态。三档使用逐帧相同的关节目标。凸分解档单独调整了碗的接触刚度与阻尼。

[凸分解首次试验](results/table_bowls/convex_first_attempt.log) 采用与 SDF 相同的松手高度，第三次放碗后碗被弹出，约 24.1 秒时触发运行时检查。[第二次试验](results/table_bowls/convex_low_release.log) 将首次松手掌心高度降到 231 mm，手指先与底碗接触，随后第一只搬运碗弹出。[第三次试验](results/table_bowls/convex_layer_test.log) 保留初始高度 256 mm，将层距增量从 20 mm 改为 16.5 mm，第三次放碗仍触发运行时检查。[第四次试验](results/table_bowls/convex_soft.log) 恢复原轨迹，将凸分解碗的接触参数从 ke = 2×10⁶、kd = 2500 调为 ke = 2.5×10⁵、kd = 950，完成 2/4。最终采用 ke = 8×10⁴、kd = 520，保留原来的手和桌面参数。表中列出最后一次的结果。凸分解对放置条件敏感，尚未验证其他种子。

种子 101、102、103 用于额外验证，499 用于展示不对称摆位。偏心为各碗最终中心相对底碗初始中心的最大水平距离。待抓位移为任意待抓碗在本轮合拢双手之前相对其初始位置的最大水平距离。

| 接触 | 种子 | 搬运 | 最大偏心 mm | 待抓位移 mm | 末段漂移 mm | 接触峰值 |
|---|---:|---:|---:|---:|---:|---:|
| convex | 3 | 4/4 | 2.55 | 0.069 | 0.028 | 130 |
| sdf | 3 | 4/4 | 4.11 | 0.029 | 0.005 | 65 |
| hydro | 3 | 4/4 | 2.54 | 0.029 | 0.005 | 249 |
| sdf | 101 | 4/4 | 3.21 | 0.060 | 0.012 | 63 |
| sdf | 102 | 4/4 | 3.03 | 0.039 | 0.010 | 69 |
| sdf | 103 | 4/4 | 3.27 | 0.026 | 0.014 | 77 |
| sdf | 499 | 4/4 | 2.63 | 0.016 | 0.011 | 87 |

## 验收与限制

[验收脚本](check_bowls.py) 从已实现的关节位置复算前向运动学，核对自由体位姿、关节限位、初始站位、接触记录及稳定性。每轮第 3.32 到 4.86 秒内，目标碗心须始终高于桌面 180 mm，双手同时接触目标碗的采样占比须超过 90%。待抓位移须小于 2 mm，双手不得与后续待搬运的碗接触。每轮最后 0.2 秒双手须与碗完全分离，已搬运的碗须形成有序堆叠。

五只碗最终偏心均须小于 25 mm，朝上向量 Z 分量大于 0.96，层距介于 7 与 26 mm 之间。底碗中心高 37.7 ± 2 mm，末 0.25 秒最大位移小于 2 mm。另测 SDF 张手一轮，手指碰到桌面，双手未接触碗且碗均未抬起。每行表示一次完整任务，4/4 表示同一段轨迹里的四次连续搬运。

仿真中考虑手与碗、碗与碗，以及手和碗与水平桌面的接触。回放里的桌腿、支架与地板是视觉几何。手部自碰撞、手间碰撞、手臂与环境的碰撞、整机平衡和视觉定位未纳入。关节伺服、安装位姿、摩擦和水弹性参数未用实机标定。

## 运行

保留同级的 mjwarp_tasks/unitree_g1。在 mesh_tasks 目录执行下列命令。重新仿真会覆盖该模式的结果，先执行离线检查可复核已有记录。

```bash
SIM=/home/lightwheel/Desktop/newton/SamiulJ/newton/.venv/bin/python
VIS=/home/lightwheel/.conda/envs/newton-dev/bin/python
"$SIM" check_bowls.py
"$SIM" -u run_bowls.py --mode sdf
for seed in 101 102 103 499
do
    "$SIM" -u run_bowls.py --mode sdf --seed "$seed"
done
"$SIM" -u run_bowls.py --mode hydro
"$SIM" -u run_bowls.py --mode convex
"$SIM" -u run_bowls.py --mode sdf --open --cycles 1
"$SIM" check_bowls.py
export FFMPEG=/home/lightwheel/.conda/envs/robofinals/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
"$VIS" show_bowls.py --preview
"$VIS" show_bowls.py
"$VIS" show_bowls.py --preview --seed 499
"$VIS" show_bowls.py --seed 499
```

[仿真入口](run_bowls.py) 复用 run_sharpa.py 的 GPU 管线及原 Wuji 的碰撞和碗建模。本机仿真使用 Python 3.12、Newton 1.6.0.dev0（d37f4d3d）、Warp 1.17.0、MuJoCo 和 mujoco-warp 3.12.0、NumPy、SciPy、trimesh。回放使用 MuJoCo 3.11.0、EGL、Pillow、DejaVu 字体和 ffmpeg。项目包包含工作区 G1、Wuji 和 Bowl016 资产，保留 G1 许可证。Wuji 和碗的对外分发许可未核实，供本地实验使用。

results/table_bowls 的 NPZ 用 stations 记录五个初始 XY 坐标，保存初态和每 5 ms 的状态。joint 前 57 列为关节位置，其余为每个碗的 xyz 和 xyzw 四元数。body 按 labels 排列，坐标原点在腰部轴线与桌面交点。targets 为机器人伺服目标。touch 依次按采样、左右手、碗编号记录接触数。stats 各列为 GPU 区间毫秒、Newton 接触数、正刚度接触数、MJWarp 接触数、约束行数、迭代数、手桌接触、碗桌接触及碗间接触数。除耗时外均取每 10 个物理步的最后一步。
