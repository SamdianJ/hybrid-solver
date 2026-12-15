# G1 + Wuji 单环境 FlashNeRD 实验

[FlashNeRD 论文 §III-E、§IV-D](https://arxiv.org/html/2610.09130v1) 的双向耦合适用于这里固定骨盆的 G1。机器人预测的是接触求解前的自由加速度。碗、接触生成、接触反馈和约束求解仍由物理引擎计算。[官方耦合指南](https://github.com/newton-physics/newton-neural/blob/425de54d30850398f8bc468a3b2c3fda3ca6c727/docs/guide/coupling.rst) 预计双向耦合每步成本与一次 MJWarp 步进相近。论文的最高 55 倍提升只比较 GB200 上 FlashNeRD 和 Optimized NeRD 的模型吞吐量，不能直接外推到单环境 MJWarp 帧率。

使用 [newton-neural 提交 425de54](https://github.com/newton-physics/newton-neural/tree/425de54d30850398f8bc468a3b2c3fda3ca6c727) 的 `FlashNeRD`、`BackboneFlash`、`SystemArticulation` 和 `PredictionFreeMotion`，在本场景自行训练权重。两个流式注意力块的窗口分别为 3 和 2，2 个头、每头 32 维、FFN 128 维、读出 96 维，总计 135,296 参数。当前仿真环境为 Newton 1.6、MuJoCo/MJWarp 3.12、Warp 1.17，官方库要求 Newton ≥1.8 和 PyTorch ≥2.11。隔离 CPU 环境负责训练和官方推理验证，在线执行使用本地实现的单环境 Warp 流式推理。这些计时反映本地实现和机器人，未使用论文的专用推理内核。

## 数据与失效诊断

每个模型用 seed 3 前 3 次搬运训练，第 4 次搬运及静置 0.6 秒作为时间留出集。此划分没有检验不同摆放、控制器、物体质量或摩擦的泛化能力。标签为 `neural_capture.py` 每个物理步记录的 57 维机器人 `qacc_smooth`，与接触求解后的 `qacc` 不同。控制帧之间的关节角由半隐式积分重建，并检查回到下一控制帧的偏差。离线使用 convex 几何读取相同的机器人拓扑，补充扰动样本时关闭 CPU 碰撞。

| 权重 | 物理步长 | 原始训练帧 + 扰动帧 | 留出帧 | 自由加速度相对 L2 | 单步 Δv 误差 RMS | CPU Warp 与 PyTorch 的最大 Δv 差 |
|---|---:|---:|---:|---:|---:|---:|
| free | 0.5 ms | 36,000 + 0 | 13,200 | 4.11% | 0.00841 rad/s | 3.05e−5 rad/s |
| servo | 0.5 ms | 36,000 + 36,000 | 13,200 | 1.57% | 0.00321 rad/s | 1.84e−5 rad/s |
| servo4 | 1.25 ms | 14,400 + 14,400 | 5,280 | 7.54% | 0.03707 rad/s | 5.15e−5 rad/s |

Δv 按加速度差乘以步长估计，未经过隐式积分或约束修正。实现一致性检查使用 4 个互不重叠的 256 步留出片段。每个片段独立重置两边的时序缓存。

原模型输入为关节角、角速度、目标位置和外部补偿力矩。部分手指角度的训练标准差低至 0.00003 rad，直接预测对微小偏差很敏感。闭环失效可以在接触碗之前的 CPU 试验中复现。初始模型在 55 ms 时关节最大误差已超过 0.14 rad。新模型把目标位置改写成等价的 PD 误差 `target - q - (KD/KP) * v`，同时保留 q、v 和补偿力矩。对训练集每个状态独立扰动 q 和 v，再用原生 MuJoCo 重算自由加速度。两个改动一起评估。相同的 2.1 秒接近动作中，servo 与 servo4 的最大关节误差分别为 0.00187 和 0.00351 rad。

另用布局 101 和 499 的控制指令做 CPU 无接触闭环测试。取原 SDF 脚本初始姿态和目标序列，比较相同步长的原生 MuJoCo，自由接近阶段持续 2.1 秒。servo 的最大关节误差分别为 0.00330 和 0.00393 rad，servo4 分别为 0.00817 和 0.00907 rad。这两项只验证抓取前的反馈稳定性，未检验换布局后的实际抓取和堆叠。

## 端到端方法

[原始场景分阶段计时](profiling/stages.csv) 中，可跳过的 dynamics 为 123.25 µs，占 GPU 阶段总耗时的 7.755%。若其余开销和接触负载不变，完全省掉这个阶段、预测零开销的理想上限为 1 / (1 − 0.07755) ≈ 1.084 倍。位置、质量矩阵、接触与求解阶段仍需执行。实际轨迹会改变各阶段负载，单次跑得更快或更慢不能全归因于网络本身。

- `flash_run.py raw` 在 [官方分阶段耦合位置](https://github.com/newton-physics/newton-neural/blob/425de54d30850398f8bc468a3b2c3fda3ca6c727/newton_neural/_src/solvers/mujoco_staged_step.py) 注入机器人预测，保留原自由动力学，重算 `qfrc_smooth = M qacc_smooth` 后进入 MJWarp 约束求解。
- `guard` 只接受满足 `abs(pred - exact) <= 5 + 0.15 * abs(exact)` 的有限逐关节预测。保留解析计算使它适合作为精度对照。
- `flash_staged.py` 使用 servo 权重，省去 `fwd_velocity`、`fwd_actuation` 和 `fwd_acceleration`，保留位置、质量矩阵、Jacobian、约束求解和原 implicitfast 积分。五只碗的自由加速度用无外加力矩的欧拉方程计算，包含质心偏置。640 个随机姿态和角速度的最大分量误差约 1.69e−5，单位为平动 m/s² 或转动 rad/s²。此特化依赖本场景无风阻、碗无额外外力或阻尼、执行器无状态、未要求力传感器输出。切换到其他任务必须重新验证这些前提。
- `flash_staged.py` 的 0.5 ms 组与 `realtime.py io10` 采用相同设置，保留全部原生接触。`--adaptive4` 使用配套的 1.25 ms 权重，与 route4 比较，采用相同的自适应归约。两组控制周期均为 5 ms，每个物理步都更新碰撞。两组和各自对照均使用接触容量 384、批量读写、显式候选对、Hydroelastic 路由与 32,768 线程网格。
- `flash_staged.py --guard` 通过 Warp 条件分支选择解析动力学或模型预测。检测到任意手部接触、标准化特征绝对值达到 4.5、预测 Δv 绝对值达到 1 rad/s 或非有限数时，立即切换完整解析自由动力学，并从最后一次触发起维持至少 0.30 s。两条分支均按当前状态求解接触并积分，模型历史持续更新，共用同一状态，不重置或回放。
- `flash_hybrid.py` 另测完整解析计算。每个物理步将当前姿态送至 GPU，复用 Newton Hydroelastic 碰撞和 MJWarp 原生接触转换。CPU 先计算自由动力学，收到接触后调用 MuJoCo FP64 约束求解及 implicitfast 积分。保留控制器、接触读数和 `check_bowls.assess`。总墙钟 RTF 包括同步、传输和控制。这里 CUDA 事件之间也包含 CPU 等待，故结果以 `metrics.json` 的 `rtf` 为准。此路线不使用神经网络，也不是全 GPU 仿真。

两条新路径均在捕获前验证惯性。MuJoCo 模板与 MJWarp 可对等价惯性使用不同的主轴顺序。对每只碗计算机体坐标内的 R diag(I) Rᵀ，与 Newton 构建数据核对，再同步原生模型并复核执行器、质心与逆质量。矩阵对角线应为 0.00053747、0.00053997 和 0.00072920 kg·m²。

### 混合后端的物理检查

- 计时前预热一次碰撞图，不执行积分。每个计时物理步重新计算 Newton 碰撞，核对 contact_generation 增量、控制帧数、仿真时间和总墙钟。接触转为 MJWarp 参数后保留距离、包含边界、维度、几何编号、接触点、切向坐标系、摩擦和约束参数，再由 `mj_addContact` 注入。禁用 CPU 自生几何接触，保留椭圆摩擦锥和 Newton 约束求解。
- 严格审计版在每一步记录各岛最大迭代数、触顶次数、警告、原始与实际接触数以及约束行数。发生警告或触顶即判无效。采用自适应归约时从积分后的状态计算各刚体质心速度与完整角速度并拷回 GPU。速度更新成本计入墙钟。12 组随机状态中 74 个刚体的 6 维速度相对 Newton 的最大分量差为 1.55e−6。
- L1 使用未包裹的滑移与转角，核对 43.25 mm 的父坐标偏移。L2 保留 6 自由度和原始质心偏置，四元数由 wxyz 转为 xyzw。两种分别对比 40 组随机状态，广义坐标最大误差为 0，刚体位置分量误差小于 3e−7 m，速度分量误差小于 1.5e−6。复用各自 200 Hz 反馈控制、14 次旋紧和原验收条件。
- CPU 模板默认收敛容差为 1e−8，MJWarp 的实际值为 1e−6。`--match-tolerance` 直接读取 MJWarp 的值给 CPU 使用。记录模板值、MJWarp 值和实际使用值。两者使用不同的数值精度、约束分岛和求解实现，匹配容差不保证相同轨迹。
- `--routes` 采用显式候选形状对，所有 mesh/mesh 都使用 Hydroelastic，保留普通网格和桌面的碰撞。`--compact` 把网格与桌面的三角对缓冲从 1,000,000 缩到 32,768，按网格步幅遍历全部工作项。每步检查三角对数以及归约缓存、哈希占用和插入失败次数，分别对应 `hydro_peaks[2]` 和 `hydro_peaks[10:13]`。任何容量超限或插入失败都判为无效。

## 单环境实测

测试机使用 Ryzen 9 8945HX 和 GeForce RTX 5070 Ti Laptop GPU。下表以 `results/rt/ref/bowls/hydro/3` 为共同基线。每次从同一初态运行 24.6 s 模拟时间，物理步长 0.5 ms，控制频率 200 Hz。各项偏差为 RMS。全程位置与转角统计 5 个碗，搬运位置只统计当前被搬运的碗。所有完成的行都通过 4 次搬运验收。

| 方案 | 墙钟 RTF | 相对速度 | 全程位置 mm | 搬运位置 mm | 倾角 ° | 全姿态 ° | 机器人关节 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| MJWarp 共同基线 ref | 0.306 | 1.00× | — | — | — | — | — |
| 原物理重复运行 t1/base | 0.277 | 0.90× | 1.524 | 0.064 | 1.910 | 35.34 | 0.043 |
| FlashNeRD 逐关节筛选 t1/guard | 0.261 | 0.85× | 0.920 | 0.088 | 1.097 | 1.92 | 0.049 |
| 混合固定归约 native10fixed | 0.712 | 2.33× | 0.840 | 0.318 | 1.239 | 2.35 | 0.174 |
| 混合固定归约加 routes，稀疏 Jacobian | 0.738 | 2.41× | 0.970 | 0.318 | 1.210 | 1.87 | 0.173 |
| 混合自适应归约加 routes，稀疏 Jacobian | 0.656 | 2.14× | 0.914 | 0.247 | 1.115 | 4.25 | 0.147 |
| 混合固定归约加 routes，稠密 Jacobian | 0.816 | 2.66× | 1.117 | 0.288 | 1.460 | 10.02 | 0.168 |

逐关节筛选只采纳 7.69% 的预测分量，速度是同一脚本 t1/base 的 94.34%。初始权重直接替换、servo 和 servo4 无条件跳过解析阶段均出现闭环失稳。下文列出具体时刻和复现方式。原模型重复运行时单环境时延和碗自转已出现明显变化，不能从两条轨迹推断全部差异由网络引起。

混合稠密方案该次运行耗时 30.16 s，49,200 个物理步各自刷新碰撞。平均原始接触 131.14，归约后 41.73，峰值分别为 235 和 104。各岛求解迭代峰值 12，限制 30，警告和触顶次数均为 0。搬运位置偏差和关节偏差高于两次原始运行间的差异。控制周期耗时 p95 为 9.16 ms，76.9% 超过 5 ms。达到平均 RTF 目标仍不能保证每周期的实时性。

### 跳过部分自由动力学的 FlashNeRD

启用解析回退后，两个模型都通过 4 次搬运。以下为 t1 初测，0.5 ms 组当时沿用原场景接触容量 768。两次运行期间有并发 GPU 负载，计时排除。表中偏差相对同一个 0.5 ms 的 ref。模型每步更新历史，跳过的步骤只省去解析自由动力学，接触和约束依然计算。

| 模型 | 物理步长 | 预测步 / 总步 | 跳过比例 | 全程位置 mm | 搬运位置 mm | 倾角 ° | 全姿态 ° | 机器人关节 ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| servo | 0.5 ms | 14,491 / 49,200 | 29.45% | 1.091 | 0.051 | 1.125 | 1.372 | 0.049 |
| servo4 | 1.25 ms | 7,130 / 19,680 | 36.23% | 0.756 | 0.913 | 1.022 | 1.476 | 0.196 |

servo4 的原始接触峰值 263，容量 384，求解迭代峰值 13，未溢出。相对相同步长、相同自适应归约的 route4，碗心、搬运位置 RMS 差为 0.637 和 0.233 mm，倾角、完整姿态和关节 RMS 差分别为 0.930°、1.061° 和 0.080°。

### 与加速后的解析对照组配对

[双流版本](flash_overlap.py)为同一份状态捕获两张图。两张图采用相同的控制、碰撞、求解器和积分参数。有手部接触时下一控制帧直接走解析图。恢复预测时先重建时序历史并重新执行冷却期。预测图保留当前子步的风险判据和解析回退。两组均按实际跳过自由动力学的物理步计数。差值列对照同一行的纯解析自由动力学轨迹。

| 步长及设置 | 解析 RTF | FlashNeRD RTF | 跳过比例 | 全程碗心 RMS / mm | 搬运 RMS / mm | 碗轴倾角 RMS / ° | 全姿态 RMS / ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 ms，全接触，解析残差 | 0.620 | 0.640 | 29.45% | 0.792 | 0.106 | 1.124 | 4.150 |
| 1.25 ms，自适应归约，选择网络 | 1.811 | 1.744 | 36.26% | 1.314 | 0.210 | 2.072 | 3.954 |

四次都完成全程。两种步长下的 RTF 差方向相反，都检测到并发 GPU 上下文，不能归因为稳定加速。另用单流保护版在 seed 101 和 499 上复测 1.25 ms，分别达到 0.674× 和 0.657×，四次搬运均通过。具体参数见 [MJWarp 解析对照](realtime/measurements.csv) 的 `native4` 和 `native10`，以及 [FlashNeRD 明细](realtime/alternatives.csv) 的 `trial2/overlap`、`novel/staged_guard`。训练和推理的成功标准还包括保护回退时长、误差和轨迹稳定性。

```bash
opts=(bowls --batch --capacity 384 --broad explicit --hydro-routes --grid 32768
      --tile32 --overlap --compact --prefactor --split-table --ls-threads 128)
python realtime.py native10 "${opts[@]}" --steps 10 --residual
python flash_overlap.py trial2 --steps 10
python realtime.py native4 "${opts[@]}" --steps 4 --neural gate --reduction adaptive
python flash_overlap.py trial2 --steps 4
```

### G1 + Sharpa 螺纹装配

hy1 和 hy2 使用原始 0.5 ms 步长，保留所有 Newton 输出接触，两项都沿用反馈控制，因此按相同初态和相同反馈规则比较。运行时可观察到两个并发 GPU 计算上下文，这组记录只用于物理核验，排除其计时。

| 任务及方法 | 释放次数 | 圈数 | 进给 mm | 后半程螺距 mm | 最低双指抓持占比 |
|---|---:|---:|---:|---:|---:|
| L1 MJWarp 基线 | 14 | 2.3853 | 5.5911 | 2.5069 | 88.8% |
| L1 混合 hy1 | 14 | 2.3958 | 5.6090 | 2.5000 | 91.2% |
| L2 MJWarp 基线 | 14 | 2.3173 | 6.2231 | 2.4973 | 100% |
| L2 混合 hy2 | 14 | 2.3236 | 6.2389 | 2.4992 | 100% |

L1 和 L2 分别执行 44,800 和 49,600 个物理步，碰撞更新次数与步数相同，每步均未额外归约接触。各岛迭代峰值分别为 12 和 11，均无求解警告或迭代触顶。L2 通过拾取、对准和 14 次有支撑的释放，最终中心偏差 0.010 mm、倾角 0.028°。对照各自基线，L1 螺母轴向位置 RMS 差为 0.018 mm，L2 自由螺母三维中心位置 RMS 差为 0.141 mm。

## 复现

在 `mesh_tasks` 下运行。仅推理时可从仓库直接加载 `realtime/models/flash` 的 3 份冻结权重，跳过采集、训练与预检。若 `results/flash/` 下存在同名权重，则优先读取本地结果。SIM 指原仿真解释器，TRAIN 指独立 CPU 训练解释器。此次 TRAIN 额外安装了上述提交的 newton-neural、Newton 1.8.0、PyTorch 2.11.0+cpu、MuJoCo 和 MJWarp 3.17.0、Warp 1.19.0，未修改 SIM。仿真和训练都需要本仓库原有场景依赖。编译混合后端还需要 `cc` 和 MuJoCo wheel 中的 C 头文件。

`flash_tests.py` 在 CPU 上核对冻结权重加载、条件图回放、网格与桌面三角对配额，以及外接触注入。外接触测试在有自由体、铰链、限位和位置执行器的模型上执行 1,000 步，从相同状态出发对照原生 `mj_step`，校验位置、速度、热启动加速度、约束力、约束行数和时间。另用六维接触核对 Warp 打包到原生求解器的五个摩擦系数和独立摩擦参考参数 `solreffriction`。

```bash
"$SIM" flash_tests.py
"$SIM" neural_capture.py --seed 3
"$SIM" neural_capture.py --seed 3 --steps 4 --adaptive

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$TRAIN" flash_train.py
"$TRAIN" flash_check.py
"$TRAIN" flash_servo.py
"$TRAIN" flash_check.py --servo
"$TRAIN" flash_servo.py --adaptive4
"$TRAIN" flash_check.py --adaptive4
"$SIM" flash_preflight.py
# 以下两条还需原 SDF 轨迹文件 sdf_101.npz 和 sdf_499.npz
"$SIM" flash_preflight.py --seed 101
"$SIM" flash_preflight.py --seed 499

"$SIM" flash_run.py base t1
"$SIM" flash_run.py guard t1
"$SIM" realtime.py io10 bowls --steps 10 --capacity 384 --batch --broad explicit --hydro-routes --grid 32768
"$SIM" flash_staged.py test2 --guard
"$SIM" realtime.py route4 bowls --steps 4 --reduction adaptive --capacity 384 --batch --broad explicit --hydro-routes --grid 32768
"$SIM" flash_staged.py test2 --adaptive4 --guard
"$SIM" realtime.py ref bowls --steps 10
"$SIM" flash_hybrid.py native10fixed --reduce
"$SIM" flash_hybrid.py native10fast --reduce --routes
"$SIM" flash_hybrid.py native10dense --reduce --routes --jacobian dense
"$SIM" flash_hybrid.py native10adaptive --adaptive --routes
"$SIM" flash_hybrid.py native10compact --reduce --routes --jacobian dense --compact
"$SIM" flash_hybrid.py native10tol --reduce --routes --jacobian dense --match-tolerance
"$SIM" flash_hybrid.py hy1 --task l1 --routes
"$SIM" flash_hybrid.py hy2 --task l2 --routes
```

复现已知失效可单独运行 `"$SIM" flash_run.py raw t1`。当前原始运行在 0.195 秒、第 39 个控制读回时终止，接触数为 29，并有求解迭代上限警告。读回每 10 步执行一次，因此只能把失败定位到第 381–390 物理步，未给这条失败轨迹计算 RTF。

省去 `--guard` 可测试无回退的分阶段方案。t1 初测的 servo 于 5.620 秒首次放碗时触及求解迭代上限，读回原始接触 335 个，容量 768。servo4 在 5.700 秒已经出现 5.129 rad 关节跟踪偏差，运动碗高度异常增至 263.5 mm，5.715 秒读回时接触数 662 超出 384 的容量。失稳征兆出现在容量告警之前，因此仅扩大缓冲区无法解释之前的轨迹异常。这两次未完成的轨迹均未报告 RTF。

训练权重、训练和导出报告、轨迹放在 `results/flash/`。比较同一布局、同一指令和同一起点时使用 `bowl_compare.deviations`。碗绕自身轴的旋转可能很大，同时报告碗轴倾角和完整旋转，避免只看堆叠高度。

## 融合求解器启用后的单环境复测

`trial3`、`trial4` 和 `trial5` 各对比一次 0.5 ms 和 1.25 ms。两组都保留逐步碰撞、解析接触反馈、原收敛条件和风险回退。0.5 ms 保留全部原生点集并使用解析残差，1.25 ms 额外使用自适应点集归约和选择网络。各组对照采用相同的其余设置。

| 步长 | 解析对照标签 | 对照 RTF 中位数 | 双图 RTF 中位数 | 采用网络输出的物理步 | 搬运位置 RMS 差 | 全程碗轴 RMS 差 | 全程姿态 RMS 差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.50 ms | strict1、strict2、strict3 | 0.729 | 0.689 | 29.45% | 0.075–0.098 mm | 0.977–1.697° | 4.780–25.602° |
| 1.25 ms | latency1、fastset1、fastset2 | 1.838 | 1.711 | 36.14–36.29% | 0.196–0.362 mm | 1.634–4.584° | 5.612–16.551° |

六组成对的完整任务均通过。每组双图的整段实测 RTF 均低于其对照。其中部分运行有 GPU 并发，不能把这些差值直接当作网络推理开销。覆盖率只算实际替换机器人自由动力学的步数。碗轴夹角不计绕轴自转，因此搬运误差小的轨迹仍可能有很大的全姿态偏差。详见[完整轨迹和 5 ms 局部误差](realtime/DETAILS.md)。

```bash
for n in 3 4 5; do
  python flash_overlap.py "trial$n" --steps 10 --preset
  python flash_overlap.py "trial$n" --steps 4 --preset
done
```

额外摆位的试验名为 `flashhold`，10 子步对应 `holdResidual`，4 子步对应 `fast`。开启 `--baked` 后，4 和 10 子步分别匹配相同步数、同名标签的解析组。[复测命令](realtime/PROTOCOL.md)同时生成同种子、未改变步长的水弹性参考。
