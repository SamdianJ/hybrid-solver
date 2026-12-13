# Unitree G1 与 Sharpa Wave 旋拧 M20 螺母

[双视角实测轨迹回放](results/sharpa/g1_sharpa.mp4) · [逐轮复核数据](results/sharpa/checks.json) · [驱动与接触代码](run_sharpa.py) · [手臂轨迹与抓姿](sharpa.py)

## 本次实验

G1 固定站姿，在装配台上旋拧已对中的 NVIDIA Factory M20 loose 螺母。螺栓固定。与原 Factory 实验相比，去掉了螺母的旋转电机。螺母沿 Z 轴的平移和转动独立，保留被动同轴导向、阻尼和等效转动惯量。控制器只给左臂和左手发送伺服目标并补偿重力。螺母没有电机、焊接、手指附着或按螺距编程的位移。

- Unitree G1 左臂 7 轴与 Sharpa Wave 左手 22 轴组成串联动力学模型。腕端沿本地 X 轴偏置 43 mm、绕 Y 轴旋转 90° 作为仿真安装位姿。仅仿真活动链和螺母的 31 个自由度。躯干、腿、右臂和台面用于展示工位。未验证实机法兰、整机平衡、自由找正、上料或最终锁紧扭矩。
- 拇指、食指和中指对准六角面的三个方向。预先计算腕部角度与轴向高度对应的逆运动学，再用插值生成控制目标。每个 1.6 s 周期先读取一次螺母高度，依次接近、捏合、旋转 60°、松开、抬手和回腕。旋转时手部目标下压 1.7 mm 以保持接触，轴向位移由动力学求得。14 个周期共 22.4 s，第一轮包含从 55 mm 高处接近。
- Newton 生成工件间、手和工件之间的外部接触，MJWarp 隐式快速积分，步长 0.5 ms，控制与记录频率 200 Hz。手部自碰撞在动力学中关闭，离线用原手部 MJCF 的碰撞几何复查，三档均无手部自接触采样。G1 手臂与环境的碰撞未建模。
- 螺栓和螺母沿用 meshbench.factory 的原版网格和材料。凸分解档每件 180 块，手部每个碰撞网格一个凸包。SDF 和水弹性档工件最大分辨率 256，手部 64。手部 26 个碰撞网格中的 9 个未通过闭合体检查，使用凸包封闭，五个指腹均保留原网格。水弹性接触采用 kh 为 2e11 的刚体接触近似。手部摩擦 1.4，驱动与接触参数尚未实物标定。
- 水弹性默认缓冲区在本次可用显存下分配失败。仅缩减总缓冲区的试验出现粗筛溢出，已舍弃该次轨迹。最终取 buffer_fraction=0.12 和 buffer_mult_broad=9，保留粗筛空间与原始 SDF 分辨率。最终运行无溢出警告，正刚度接触数采样峰值为 103。

## 结果

| 方法 | 转数 | 总进给 mm | 后 7 轮导程 mm/圈 | 三指同时接触比例 | GPU RTF | 仿真循环 RTF | 验收 |
|---|---:|---:|---:|---:|---:|---:|---|
| Convex decomposition | 0.795 | 1.487 | 转角不足 | 71.4% | 0.201× | 0.189× | 卡滞 |
| SDF | 2.370 | 5.544 | 2.500 | 95.9% | 0.729× | 0.622× | 通过 |
| Hydroelastic | 2.390 | 5.594 | 2.499 | 67.3% | 0.419× | 0.377× | 通过 |

总进给含起始落座。SDF 张手对照执行两个周期，无手指接触螺母，重力使螺母落座约 0.630 mm，转角绝对值仅 0.018°。SDF 正常旋拧的前两个周期累计约 128°，随后稳定进给。比较模型时应同时看圈数、释放后的轴向进给和导程。

[check_sharpa.py](check_sharpa.py) 根据实现的关节状态和接触对复算。每轮旋转窗口约 0.35 到 0.975 s，至少两指接触的采样比例须超过 80%，回腕窗口 1.30 到 1.55 s 必须完全释放。关节须在限位内，累计超过 2 圈，进给在 4.6 到 6 mm 之间，后半程每轮进给为正且平均导程为 2.5 ± 0.25 mm/圈。三指接触比例只作诊断。回放的灯号表示采样时该手指有几何接触，未测量逐指力矩。

RTF 为模拟时间除以实际耗时。GPU 计时涵盖碰撞和动力学，去掉首个采样区间。仿真循环含控制计算和数据读回，排除初始化、IK 预计算、保存和视频渲染。RTX 5070 Ti Laptop GPU 上单次运行，存在并发 GPU 负载，部分试验及渲染时间重合。此处只记录实际吞吐，不能用来断定三种算法的相对速度。

## 复现

在 mesh_tasks 下运行，保持同级 mjwarp_tasks/unitree_g1 目录。先运行离线检查即可验证随附轨迹。仿真会覆盖对应模式的结果。

```bash
SIM=/home/lightwheel/Desktop/newton/SamiulJ/newton/.venv/bin/python
VIS=/home/lightwheel/.conda/envs/newton-dev/bin/python
"$SIM" check_sharpa.py
"$SIM" -u run_sharpa.py --mode sdf
"$SIM" -u run_sharpa.py --mode hydro
"$SIM" -u run_sharpa.py --mode convex
"$SIM" -u run_sharpa.py --mode sdf --open --cycles 2
"$SIM" check_sharpa.py
export FFMPEG=/home/lightwheel/.conda/envs/robofinals/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
"$VIS" show_sharpa.py --preview
"$VIS" show_sharpa.py
```

本机使用 Python 3.12、Newton 1.6.0.dev0（d37f4d3d）、Warp 1.17.0、MuJoCo 和 mujoco-warp 3.12.0、SciPy、trimesh、NumPy。回放使用 MuJoCo 3.11.0、EGL、Pillow 和 ffmpeg。资产来自工作区 Unitree G1、本机 SamiulJ/assets/left_sharpa_wave 和 NVIDIA Factory。保留 G1 与 Factory 的许可证，Sharpa 资产的外部分发许可未核实。项目包供本地实验使用。

results/sharpa 下每组 NPZ 的 joint 前 29 列为 G1 左臂和手指，最后两列为螺母轴向坐标与绕轴角度。body 为螺栓坐标系下的刚体位姿，前两组序列含初态。targets 为机器人控制目标，touch 按 links 记录各手部几何与螺母的接触数。stats 依次为采样区间 GPU 毫秒、Newton 接触数、正刚度接触数、MJWarp 接触数、约束行数、迭代数、螺纹件间接触数和手与螺栓接触数。除耗时外均为每十个物理步中最后一步的采样值。
