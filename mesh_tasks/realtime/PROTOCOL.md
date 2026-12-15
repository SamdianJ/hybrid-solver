# 实时性试验的复现与验收

[结果总览](README.md) · [各方向的证据](DETAILS.md) · [逐次命令与测量](measurements.csv)

## 运行范围

以下命令从 `mesh_tasks` 执行，保留同级的 `mjwarp_tasks/unitree_g1`。本机单环境运行在 RTX 5070 Ti Laptop GPU。仿真链路由 Newton 生成外部接触，MuJoCo Warp 在 GPU 上求约束并以 implicitfast 积分。MuJoCo CPU 用于规划、反馈中的运动学和离线验收。完整 GPU 图依赖当前版本的内部接口。

| 软件 | 实测环境 |
|---|---|
| Python | 3.12 |
| Newton | 1.6.0.dev0，提交 `d37f4d3d341ccce1e06a1dff21e9a054759b4855` |
| Warp | 1.17.0 |
| MuJoCo 与 mujoco-warp | 3.12.0 |
| NumPy、SciPy、trimesh | 2.5.0、1.17.1、4.12.2 |

运行已训练的模型只需要随附的 [neural](models/neural) 与 [flash](models/flash) 权重及仿真依赖。重训使用单独环境，见[神经初值](../neural_notes.md)和 [FlashNeRD](../flash_notes.md)。如工作目录已有训练结果，请先核对权重哈希。旧的自训练文件可能优先于随包权重。

建议在新解压的副本内复测。在旧目录使用相同标签、任务、接触类型和种子会覆盖该条记录。重新汇总会用本机已有的完整轨迹更新表格。压缩包保留源码、资产、权重、测量摘要和离线页面。主实验的多 GB 轨迹保留在实验工作区。部分辅助探针及被复测替代的原始轮次使用本机临时分区存放大数组。工作区保留主实验采用的轨迹、受干扰轮次的轨迹哈希、逐周期计时和验收结果。补充包保留探针程序和测量摘要。

```bash
cd mesh_tasks
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python realtime.py demo bowls --mode hydro --baked
python realtime.py demo l1 --mode convex --preset
python realtime.py demo l2 --mode hydro --low-latency
```

`results/rt/<标签>/<任务>/<接触>/<种子>/` 下的 `metrics.json` 保存生效参数、计时、计数器和验收，`period_ms.npy` 保存每次控制耗时，NPZ 保存轨迹。变量步长另存 `substeps.npy`。首次构建 SDF 及捕获 CUDA Graph 可能耗时较长。所有计时组按顺序独占一个仿真进程。另开终端运行监视器，试验结束后按 Ctrl+C 关闭。

```bash
python -u rt_monitor.py > realtime/gpu_activity.csv
```

每 4 秒取一次设备利用率、温度、功耗、SM 时钟、显存和 GPU 计算进程数。时间戳落在主循环内的样本参与判定。任一样本有多个计算进程就标记并发。缺测记为空，短时工作、桌面图形负载及频率波动仍有可能漏检。

12 月 14 日 09:52 UTC 在同初态检查期间检测到其他 GPU 计算进程。此后完整循环计时若任一样本测到并发，先保存整轮原始数据，再用相同参数和摆位复测。采用第一轮有监测且未测到并发的结果，不按速度或验收结果选轮次。若始终未能获取独立计时则保留并发标记。在[并发的原始轮次](contended.csv)中，`path` 和 `start` 标识原始测量，`active_start` 指向最终采用的记录，`rtf` 与 `active_rtf` 分别为两轮结果。[完整原始统计](contended.json)附运行参数。[逐周期墙钟](contended.npz)按 `start` 取值，单位为 ms。之后启动的批次在每轮前检查 GPU 进程数，检测到其他进程时等待空闲，单轮最多等待 180 秒，每批合计最多等半小时。备选复测只在启动前没有其他 GPU 计算进程时进行。早期对照保留独立的 `shared_gpu` 字段。该规则不对独立计时中发生的失败进行替换。

重启前已复核当时的 77 对原始与复测记录。重启清除了其中 22 次受干扰的补充试验的临时轨迹。这些轮次保留了逐周期耗时、原始统计和轨迹 SHA-256，重启后可重新验算时间指标。全部 77 次对应的无并发复测都保留了轨迹。另外 44 次补充试验因临时轨迹被清除，保留原统计并独立复跑，两批分列。主表、摆位复核和实际时钟测量的轨迹均使用工作区内的持久存储。[补充包](../results/rt/experiments.zip)内的 `prior_restart` 保存重启前的记录与复核日志。第二次重启又影响 47 个辅助试验，按原顺序和参数全部重做。保留了 45 个可读的原摘要及复跑清单，位于同一补充包的 `restart2`。两个空摘要没有用于统计，涉及 SDF 原位旋拧第一轮的两种神经初值。[两批复测](DETAILS.md#第二次重启后的辅助复测)与主实验分开报告。

## 时钟和判据

每个控制周期推进 5 ms 仿真时间。RTF 等于总仿真秒数除以单环境墙钟秒数。每步耗时用总墙钟除以实际物理步数。GPU RTF 仅使用物理图两端的 CUDA 事件。主表使用整段墙钟，包含首个控制周期、在线目标生成和反馈、传输、逐步碰撞与求解、同步、状态读回与诊断。模型构建、离线 IK 规划、JIT、图捕获、保存、验收与渲染在计时外。

仿真时长 `sim_s` 按周期数乘以 0.005 s 计算。`device_s` 保存 MJWarp 在设备上以单精度逐步累加的时钟。以叠碗为例，49,200 步乘以 0.5 ms 对应 24.6 s，逐步单精度累加得到约 24.5923 s。验收会按实际步长顺序重算设备时钟，并同时核对步数与碰撞次数。

- 0.8× 允许每周期平均 6.25 ms。1× 对应 5 ms。用每次运行单独计算的 P95、P99 和两种超时率检查尾延迟。另将连续 200 个控制周期作为一秒窗口，每次移动 5 ms，取最慢窗口 RTF。即使整段快于 1×，单个控制周期也可能超时。
- `peak_lag_08_ms`、`peak_lag_10_ms` 是按实测逐周期耗时回算的最大累计延迟。假设控制目标到达之前等待，超时后继续串行追赶。每周期更新 `延迟 = max(0, 上次延迟 + 周期耗时 − 预算)`，分别使用 6.25 ms 与 5 ms 预算。未实际插入等待，未计周期之间的少量开销。整段墙钟与周期之和的差记作 `cycle_gap_ms`。整段 RTF 仍按总墙钟计算。
- 默认摆位编号为 3。每种正式配置独立启动三次，速度列取整段 RTF 的中位数，保留失败轮次。准确性只比较同几何、同摆位、验收通过的成对轨迹。原生复跑之间的偏差用于判断浮点顺序变化等带来的波动。
- 原步长是 0.5 ms，200 Hz 控制下每周期 10 步。各档都保持每物理步重新碰撞、椭圆摩擦锥、Newton 容差 1e−6、最大 30 次迭代。改变物理步长的结果包含步数减少带来的收益。
- [叠碗验收](../check_bowls.py)要求四次搬运的碗心高度、双手接触、完全松开、未碰待抓碗、每轮堆叠、最终稳定性和关节限位均合格。搬运期取各轮 3.32–4.86 s。在 6、12、18、24 s 分别检查底碗中心距 37.7 mm 的偏差严格小于 2 mm。另用每次验收时的位姿变换 Bowl016 原网格顶点，记录最低点相对桌面平面的高度和碗轴偏离竖直方向的角度，供检查倾斜或短暂离桌。最终漂移取最后 0.25 s 相对最后一帧的最大位移，上限 2 mm。碗轴夹角忽略绕自身轴的自转，全姿态角保留自转。
- [L1](../check_sharpa.py) 有被动同轴导向。[L2](../check_l2.py) 使用自由螺母并检查取料、对中、每轮松手期间的螺纹接触及偏心。两者均检查 14 轮抓放、转数大于 2、每轮后半程的正进给及后七轮平均导程 2.5 ± 0.25 mm/圈。L1 总进给范围为 4.6–6.0 mm，L2 为 4.6–6.5 mm。螺母位移误差分别是轴向位移差和三维中心差，转角使用连续展开的偏航角。
- 叠碗的布局、初始状态和每次控制目标逐项一致。装配采用反馈控制，只要求相同初态和控制律，目标随实际螺母姿态而变。将原控制器输入交给优化控制器的回归检查见 [controller.json](controller.json)。
- 位姿记录频率是 200 Hz，接触采样取每周期最后一步。另在每个物理步用 GPU 计数器检查碰撞刷新次数、峰值点数、约束行、迭代与溢出，按模型检查配置的内部队列。

## 按实际时钟运行

使用 `rt_pace.py` 并传入 `--target 0.8` 或 `--target 1`，其余参数与 `realtime.py` 相同，输出位于 `results/pace/<目标>/<标签>/<任务>/<接触>/<种子>`。每控制周期提前完成时用 CPU 休眠等待绝对截止时刻。落后时不等待，不丢帧。这里保留原有的控制和碰撞设置，另关闭循环内的进度打印。默认摆位首轮每项测一次。

```bash
for speed in 0.8 1
do
  for task in bowls l1 l2
  do
    for mode in hydro sdf convex
    do
      clock=("$task" --target "$speed" --no-progress --mode "$mode")
      extra=()
      if [[ $task == bowls && $mode == hydro ]]
      then extra=(--cache-patches)
      fi
      python rt_pace.py baked "${clock[@]}" --baked "${extra[@]}"
      python rt_pace.py quick "${clock[@]}" --low-latency
    done
  done
  fixed=(bowls --target "$speed" --no-progress --mode hydro --early-implicit --bake-jacobian
         --parallel-export --branches --cone-threads 384 --fold-iterations)
  python rt_pace.py fast "${fixed[@]}" --low-latency
  fixed=(bowls --target "$speed" --no-progress --mode hydro --baked --cache-patches)
  python rt_pace.py mixed "${fixed[@]}" --steps 10 --reduction adaptive
  python rt_pace.py nine "${fixed[@]}" --steps 9
  python rt_pace.py eight "${fixed[@]}" --steps 8
done
```

看到首轮低延迟的 18 次任务都通过后，固定下面的第二、三轮，验证实际时钟下的可重复性。第二轮逆序，第三轮正序，额外两轮同样保留全部结果。每个目标速度、每组低延迟共测三次，水弹性叠碗另加三次预计算与低延迟的组合。六步组合的三轮实际时钟另列于[六步对照](#保留全部接触的六步对照)。10 子步的[归约对照](#缓存与并行计算上的自适应归约)同样测三轮，其余配置每个目标速度各测一次。

```bash
for i in 2 3
do
  if [[ $i == 2 ]]
  then speeds=(1 0.8); tasks=(l2 l1 bowls); modes=(convex sdf hydro)
  else speeds=(0.8 1); tasks=(bowls l1 l2); modes=(hydro sdf convex)
  fi
  for speed in "${speeds[@]}"
  do
    for task in "${tasks[@]}"
    do
      for mode in "${modes[@]}"
      do
        clock=("$task" --mode "$mode" --target "$speed" --no-progress --low-latency)
        python rt_pace.py "quick$i" "${clock[@]}"
        if [[ $task == bowls && $mode == hydro ]]
        then
          python rt_pace.py "fast$i" "${clock[@]}" --early-implicit --bake-jacobian \
            --parallel-export --branches --cone-threads 384 --fold-iterations
        fi
      done
    done
  done
done
```

每次运行记录 `clock_ns.npy`，按周期保存实际开始和计算完成时刻，单位为距首周期起点的纳秒。`rt_summary.py` 会生成 [paced.csv](paced.csv)、[paced.json](paced.json) 和按运行路径索引的 [paced.npz](paced.npz)。读取任一条记录可用 `np.load("realtime/paced.npz")[run]`，其中 `run` 取 CSV 的首列。汇总的吞吐率表只使用未限速记录。`paced.csv` 中的位姿差直接按该次带等待的轨迹、相同几何和摆位的原始 0.5 ms 参考计算。两端都通过验收才报告，参考标签见 `reference`。叠碗比较搬运碗心 RMS 和全程五碗碗心距离峰值。L1 和 L2 分别比较螺母轴向与三维位置的全程 RMS 和峰值。

## 固定步长组合的独立确认

`--fixed-rt` 表示这批资产选定的 0.5 ms 组合，仍以 200 Hz 控制，每周期十次碰撞和求解。下表各行的短命令会展开为相同参数。所有试验沿用原验收条件。

| 场景 | 等效参数 |
|---|---|
| 水弹性叠碗 | `--baked --cache-patches --pipeline-dynamics` |
| 分段凸包叠碗 | `--keep-dt --contact-terms` |
| SDF 叠碗与两项装配的全部接触模式 | `--baked` |

选择前，统一采用 `--baked` 的九组各三轮中有 26 次通过。分段凸包叠碗在第三轮完成四次搬运，最后 0.25 秒顶碗相对终点漂移 2.840 mm，超过 2 mm 限值。另一种合并接触计算保留相同分段凸包、接触点和物理步长，此时默认摆位和 200–207 已通过 11/11 次。水弹性叠碗的并行顺序在探索集上已有 9 对加速记录。

固定上述选择后重新运行九组各三轮，轮换任务和接触模式。对分段凸包叠碗在新批次中加做三轮 `--baked`，并用 301–316 各运行两种配置，交替先后顺序。该批凸包的配对误差直接在两种已加速的实现之间计算。另在[补测原始轨迹](#分段凸包的原始轨迹补测)中复核两者相对同一参考的误差。最后分别以 0.8× 和 1× 各运行一次九组固定组合。标签 `fixedRt` 对应单独的时钟测试，`fixedRt1` 至 `fixedRt3` 是无等待的吞吐量测试。所有新批次的结果单独统计，保留此前失败。

```bash
tasks=(bowls l1 l2)
modes=(hydro sdf convex)
for i in 0 1 2
do
  for j in {0..8}
  do
    v=$(((4*j+3*i)%9))
    t=${tasks[v/3]}
    m=${modes[(v+v/3)%3]}
    cfg=("$t" --mode "$m")
    if [[ $t == bowls && $m == convex && $i == 1 ]]
    then python realtime.py "convexRepeat$((i+1))" "${cfg[@]}" --baked
    fi
    python realtime.py "fixedRt$((i+1))" "${cfg[@]}" --fixed-rt
    if [[ $t == bowls && $m == convex && $i != 1 ]]
    then python realtime.py "convexRepeat$((i+1))" "${cfg[@]}" --baked
    fi
  done
done
for k in {301..316}
do
  cfg=(bowls --mode convex --seed "$k")
  if (( k%2 ))
  then python realtime.py convexRepeatCheck "${cfg[@]}" --baked
  fi
  python realtime.py fixedRtCheck "${cfg[@]}" --fixed-rt
  if (( k%2 == 0 ))
  then python realtime.py convexRepeatCheck "${cfg[@]}" --baked
  fi
done
for i in 0 1
do
  speeds=(0.8 1.0)
  for j in {0..8}
  do
    v=$(((4*j+3*i)%9))
    t=${tasks[v/3]}
    m=${modes[(v+v/3)%3]}
    python rt_pace.py fixedRt "$t" --mode "$m" --fixed-rt --no-progress --target "${speeds[i]}"
  done
done
```

## 复测九组任务

下列命令是结果表标签的最小复现。正式测试轮换任务顺序。初版 CoACD 凸分解 `ref` 的几何与新版不同，Convex 用 `shape` 作为位置基准，计时对照 `fresh1` 至 `fresh3` 同样采用分段凸包。水弹性和 SDF 使用 `ref`。`keep` 和 `terms` 采用相同的原步长设置。后者开启合并计算，每个约束组一次累加广义力与海森矩阵。`baked` 也用 0.5 ms 步长，另加雅可比矩阵的列索引预计算与隐式矩阵的提前求解。水弹性任务还启用并行接触导出，水弹性叠碗同时合并迭代。另两档 `stable` 和 `quick` 调整每个控制周期的物理步数。在工作区复用旧标签前请备份已有测量。

```bash
for task in bowls l1 l2
do
  for mode in hydro sdf convex
  do
    common=("$task" --mode "$mode")
    extra=()
    python realtime.py ref "${common[@]}"
    if [[ $mode == convex ]]
    then
      if [[ $task == bowls ]]
      then
        extra=(--rings)
      else
        extra=(--swept)
      fi
      python realtime.py shape "${common[@]}" "${extra[@]}"
    fi
    for n in 1 2 3
    do
      python realtime.py "fresh$n" "${common[@]}" "${extra[@]}"
      python realtime.py "keep$n" "${common[@]}" --keep-dt
      python realtime.py "terms$n" "${common[@]}" --keep-dt --contact-terms
      python realtime.py "baked$n" "${common[@]}" --baked
      python realtime.py "stable$n" "${common[@]}" --preset
      python realtime.py "quick$n" "${common[@]}" --low-latency
    done
  done
done
```

### 区分原始 CoACD 和分段凸包

上述 Convex 组使用新的分段凸包。保留原始 CoACD 的复测命令如下。双臂的 32 列分块求解只适用于 87 自由度，Sharpa 使用稀疏雅可比。原始 CoACD 工件存在几何误差，两项旋拧会有失败记录。

```bash
flags=(--mode convex --batch --tree --fuse-solver --planes --hull-lut --certify)
for n in 1 2 3
do
  for task in bowls l1 l2
  do
    python realtime.py "legacy$n" "$task" --mode convex
    if [[ $task == bowls ]]
    then
      cfg=(--tile32 --ls-threads 128 --broad explicit --capacity 384)
    else
      cfg=(--jacobian sparse --broad nxn --capacity 192)
    fi
    python realtime.py "original$n" "$task" "${flags[@]}" "${cfg[@]}"
    if [[ $task == bowls ]]
    then
      python realtime.py "rawTerm$n" bowls "${flags[@]}" --contact-terms --branches --cone-threads 384 --broad explicit --capacity 384
    fi
  done
done
```

### 原步长的进一步对照

`--contact-terms` 对每组约束并行计算约束力与海森矩阵的贡献。`--fold-iterations` 还把停止测试并入方向求解。后者针对 87 自由度叠碗任务，需要分组消元和 384 线程的接触组线搜索。两者均保留接触点数和原有收敛判据。水弹性原步长选项还启用低速碗的反向初值。对 SDF 和 Convex，`fold` 同时更换方向求解与线搜索，不能把整段速度变化归给单一算子。

```bash
for n in 1 2 3
do
  python realtime.py "termsBase$n" bowls --mode hydro --keep-dt
  python realtime.py "foldBase$n" bowls --mode hydro --keep-dt --contact-terms
  python realtime.py "fold$n" bowls --mode hydro --keep-dt --fold-iterations
  for mode in convex sdf
  do
    python realtime.py "fold$n" bowls --mode "$mode" --keep-dt --branches --cone-threads 384 --fold-iterations
  done
  common=(bowls --mode hydro --branches --cone-threads 384)
  native=(--steps 10 --batch --tree --fuse-solver --ls-threads 128 --broad explicit
          --hydro-routes --grid 32768 --compact-hydro --refine native --compact --split-table --capacity 384)
  python realtime.py "mixNative$n" "${common[@]}" "${native[@]}" --contact-terms
  python realtime.py "foldNative$n" "${common[@]}" "${native[@]}" --fold-iterations
  python realtime.py "foldGate$n" "${common[@]}" "${native[@]}" --fold-iterations --neural gate
  python realtime.py "foldCore$n" "${common[@]}" --preset --steps 10 --fold-iterations
  python realtime.py "swift$n" "${common[@]}" --preset --fold-iterations
  python realtime.py "motionFold$n" "${common[@]}" --preset --steps 5 --fine-release motion --fold-iterations
  python realtime.py "mixCore$n" "${common[@]}" --preset --steps 10 --contact-terms
  python realtime.py "mixReduce$n" "${common[@]}" --preset --steps 10 --contact-terms --reduction adaptive
  python realtime.py "foldReduce$n" "${common[@]}" --preset --steps 10 --fold-iterations --reduction adaptive
  python realtime.py "foldBoth$n" "${common[@]}" --preset --steps 10 --fold-iterations --reduction adaptive --alternate-warm
  python realtime.py "mixBalanced$n" "${common[@]}" --preset --contact-terms
  python realtime.py "mixFast$n" "${common[@]}" --low-latency --contact-terms
  for task in bowls l1 l2
  do
    python realtime.py "silent$n" "$task" --mode hydro --low-latency --no-progress
  done
done
```

`--no-progress` 只跳过循环内的进度打印与格式化，计时、读回和保存内容保持不变。所有这些补充试验均单独标记。

### 预计算与接触策略的配对

`--baked` 预存刚体树、每对刚体的稀疏列与正负号。各步使用新的位姿、惯量、阻尼和接触，矩阵数值不跨步复用。水弹性筛选保持 `--refine native`。另一个名称相近的 `--refine baked` 是实验性的体素中心缓存，只用于早期测试。运行 `--baked` 需要本目录三套刚体模型的惯量树、固定增益与线性阻尼伺服、无等式约束和三维椭圆接触。并行导出要求 Newton 非确定性归约、法向匹配、未开启锚点和力矩匹配。更换模型、材料或求解器版本后应重新核对支持范围及误差。

下列试验都用同一版水弹性叠碗场景。每轮以主表对应的 `baked1` 至 `baked3` 为十子步默认配置，先单独改变一个计算步骤，再对比不同的初值和接触归约。四子步与十子步的 FlashNeRD 都用同配置的解析路径作对照。

```bash
for n in 1 2 3
do
  ref=(bowls --keep-dt --fold-iterations)
  python realtime.py "bakeRef$n" "${ref[@]}"
  python realtime.py "bakeJac$n" "${ref[@]}" --bake-jacobian
  python realtime.py "bakeEarly$n" "${ref[@]}" --early-implicit
  python realtime.py "bakeOut$n" "${ref[@]}" --parallel-export
  fixed=(--early-implicit --bake-jacobian --parallel-export --branches --cone-threads 384 --fold-iterations)
  all=(bowls --steps 10 --batch --tree --fuse-solver --ls-threads 128 --broad explicit
       --hydro-routes --grid 32768 --compact-hydro --refine native --compact --split-table --capacity 384
       "${fixed[@]}")
  python realtime.py "bakeRaw$n" "${all[@]}"
  python realtime.py "bakeRed$n" "${all[@]}" --reduction adaptive
  python realtime.py "bakeNet$n" "${all[@]}" --neural base
  python realtime.py "bakeGate$n" "${all[@]}" --neural gate
  python realtime.py "bakeRes$n" "${all[@]}" --residual
  python realtime.py "bakeMix$n" "${all[@]}" --reduction adaptive --alternate-warm
  python realtime.py "bakeEight$n" bowls --preset --steps 8 --alternate-warm "${fixed[@]}"
  python realtime.py "bakeNine$n" bowls --preset --steps 9 --alternate-warm "${fixed[@]}"
  python realtime.py "bakeFast$n" bowls --low-latency "${fixed[@]}"
  python flash_overlap.py "bakeFast$n" --baked --steps 4
  python flash_overlap.py "baked$n" --baked --steps 10
done
```

### 叠碗的接触区域缓存

`--baked --cache-patches` 默认每个控制周期 10 步，物理步长 0.5 ms。可以另加 `--steps 9`、`--steps 8` 或 `--steps 6`，保留全部原生接触，物理步长分别变为 0.556、0.625 或 0.833 ms。也可以保持 10 步且另加 `--reduction adaptive`。这些简写与试验使用的展开参数逐项等价。

在同一模型和 0.5 ms 步长下加 `--cache-patches`。这项设置限于 Bowl016 水弹性叠碗，要求五只碗使用同一份 SDF、零间距和零边界厚度。它只减少碗间等压面的搜索范围。每步重新检查相对位姿和有效域，重新计算候选接触、法向及压力。相对运动超出 40 μm 保护范围、旋转四元数模长误差超过 2 × 10⁻⁶ 或缓存未建好时，本步走原搜索。不会复用压力、约束行或接触力。

```bash
mix=(--preset --steps 10 --early-implicit --bake-jacobian --parallel-export
     --branches --cone-threads 384 --fold-iterations --reduction adaptive --alternate-warm)
for n in 1 2 3
do
  python realtime.py "patchBase$n" bowls --baked
  python realtime.py "patch$n" bowls --baked --cache-patches
  python realtime.py "patchMixBase$n" bowls "${mix[@]}"
  partial=(bowls --baked --cache-patches)
  python realtime.py "patchMix$n" "${partial[@]}" --reduction adaptive
  python realtime.py "patchNine$n" "${partial[@]}" --steps 9
  python realtime.py "patchEight$n" "${partial[@]}" --steps 8
done
for k in 3 200
do
  python rt_horizon.py --cache-patches --seed "$k"
  python rt_release.py --cache-patches --seed "$k"
  python rt_breakdown.py --baked --cache-patches --seed "$k"
done
for run in 2 3
do
  python rt_horizon.py --cache-patches --seed 3 --replicate "$run"
  python rt_release.py --baked --seed 3 --replicate "$run"
done
```

十子步的两组实验只改缓存开关。第一组保留原生接触数量，第二组在两侧都开启自适应归约。九子步、八子步保留原生接触，对照组分别用上文 `bakeNine` 和 `bakeEight`。5 ms 同状态对照有 10 条分支，1 秒窗口额外加入两次原生复跑。检查完整接触面的程序和位姿越界测试见[补充实验](../results/rt/experiments.zip)。

## 三个方向的独立对照

使用相同的 GPU 读写、碰撞、稀疏求解和 0.5 ms 步长，只改变额外点集归约与热启动。FlashNeRD 的 0.5 ms 对照是 `Residual`，1.25 ms 对照是 `Quick`。三次换序复测取 `proof3`、`proof4`、`proof5`。先前的调试和中断前试验保留在明细中。已完成的运行才可计算 RTF。

```bash
opts=(bowls --steps 10 --batch --tree --fuse-solver --tile32 --ls-threads 128
      --broad explicit --hydro-routes --grid 32768 --compact-hydro --refine native
      --compact --split-table --capacity 384)
for t in proof3 proof4 proof5
do
  python realtime.py "${t}Native" "${opts[@]}"
  python realtime.py "${t}Reduce" "${opts[@]}" --reduction adaptive
  python realtime.py "${t}Gate" "${opts[@]}" --neural gate
  python realtime.py "${t}Direct" "${opts[@]}" --neural base
  python realtime.py "${t}Both" "${opts[@]}" --residual --reduction adaptive
  python realtime.py "${t}Residual" bowls --preset --steps 10
  python flash_overlap.py "$t" --steps 10 --preset
  python realtime.py "${t}Quick" bowls --low-latency
  python flash_overlap.py "$t" --steps 4 --preset
done
python rt_methods.py
python rt_methods.py --reverse
python ls_probe.py --branches
python ls_probe.py --cones
python rt_horizon.py
python rt_horizon.py --seed 200
for k in 3 200
do
  python term_probe.py --seed "$k"
  python term_probe.py --fold --seed "$k"
  python rt_horizon.py --assembly --seed "$k"
  python rt_horizon.py --mode convex --seed "$k"
  python rt_horizon.py --mode sdf --seed "$k"
  python rt_release.py --seed "$k"
  python flash_budget.py --steps 10 --seed "$k"
  python flash_budget.py --steps 4 --seed "$k"
  for mode in hydro sdf convex
  do
    python rt_horizon.py --baked --mode "$mode" --seed "$k"
  done
  python rt_release.py --baked --seed "$k"
  python rt_breakdown.py --baked --seed "$k"
  for steps in 4 10
  do
    python flash_torque.py --baked --steps "$steps" --seed "$k"
    python flash_budget.py --baked --steps "$steps" --seed "$k"
  done
done
python resident_probe.py --seed 3
python resident_probe.py --seed 200 --reverse
python rt_breakdown.py
python rt_breakdown.py --seed 200
python rt_breakdown.py --mode sdf
python rt_breakdown.py --mode convex
for k in 3 200 207
do
  python flash_torque.py --steps 10 --seed "$k"
  python flash_torque.py --steps 4 --seed "$k"
done
for task in l1 l2
do
  for mode in hydro sdf convex
  do
    python thread_windows.py "$task" "$mode"
    python thread_windows.py "$task" "$mode" --baked
  done
done
```

[同状态计时](../rt_methods.py)在原生轨迹的不同时刻，复用同一份原始接触并轮换执行顺序。每个候选维护自己的历史，最终只积分原生重复结果。剔除开头 0.15 s 后，每轮保留 1,630 个样本。统计接触转换至求解完成的 GPU 时间，含候选自己的归约与初值推理。分母是同一状态首尾原生耗时的平均值，报告逐状态比值中位数。

[同窗口对照](../rt_horizon.py)让 27 条分支分别推进 5 ms，含原生和原生重复。各窗口开始时复制参考轨迹的位置、速度、时间、原生热启动、相关历史和控制命令。各预测器保留各自的跨周期缓存。仅原生轨迹推进下一窗口。每个摆位共有 4,920 个窗口，其中各轮 5.30–5.80 s 的 400 个窗口用于统计放下和松手。碗心与线速度取窗口终点，碗约束合力和手指约束力矩用该窗物理步平均值。它们反映局部差异，整段累计漂移另用完整运行测量。

[窗口参考轨迹的验收](window_checks.json)由 `rt_verify.py` 从原始叠碗轨迹重算。每次独立复跑用 `--replicate` 区分输出。若原生参考轨迹有一轮未通过验收，仍保留那一轮的局部对照并标出，独立复跑另列。

预计算对照使用相同的测量方法。水弹性叠碗包含参考在内共 19 条分支，SDF、Convex 和装配各 4 条，放碗窗口另含参考及三次原生重复，共 13 条。`flash_torque.py --baked` 对每一步额外记录隐式积分加速度在 MJWarp 原生矩阵下的残差。对 `efc.Ma` 的二范数归一化，分母下限为 10⁻¹²，最大相对残差要求小于 10⁻⁴。探针包含额外计算，不参与完整循环的速度对比。

[合并计算的单步计时](../term_probe.py)使用固定的初值和矩阵，顺序为原算法、合并计算、原算法。范围仅为 MJWarp 约束求解，不含接触转换和热启动。此处的逐状态加速比是首尾耗时平均值除以合并版本耗时。与上面三个方向统计的耗时比互为相反的比较口径。完整运行取相邻的 `termsBase1–3`（命令同 `keep`）与 `terms1–3` 的水弹性叠碗作配对。带 `--fold` 的计时用合并接触计算作为首尾对照，中间加入合并迭代。`foldBase1–3` 与 `fold1–3` 分别给出水弹性叠碗的完整循环测量。另一次 `--assembly` 窗口对照包含 13 条分支（含参考）。

[常驻状态计时](../resident_probe.py)在 384 点上限的 `--keep-dt` 图中，逐物理步复用同一个初值与接触输入，分别记录分开计算、合并计算、合并迭代和分开计算的重复。摆位 200 交换两个中间版本的顺序。预热 300 步后每个摆位留下 48,900 组对照。该图含计时和额外求解，不能直接用其运行时间计算生产配置的 RTF。

[自由动力学对照](../flash_budget.py)在每次积分前对同一组物理状态重复计时，不将测试分支的预测送入求解器。仅最后一个解析分支推进仿真。覆盖两种步长、两个摆位，第二个摆位交换中间分支的顺序，丢弃前 30 个控制周期。这里计时到碰撞与自由动力学两条流汇合为止，排除后续约束求解和积分。预测分支把自由运动预测和乘惯量矩阵放在第二条流，未加风险回退，完整速度与精度另以有回退的双图版为准。

[分段计时](../rt_breakdown.py)每四个控制周期抽样一次最后一个物理步。从第 32 到第 4,920 周期，共 1,223 步。使用 CUDA 事件，首次迭代单独展开，后续沿用原有停止条件。分段覆盖从启动自由动力学开始到更新 Newton 刚体状态结束，不含读回或主机控制。

SDF 和 Convex 的叠碗局部对照每组有 7 个分支，包括原生参考和一次重复。Convex 使用相同的环形凸包和指尖查找表。所有窗口参考都在 GPU 维持 MJWarp 状态，以 0.5 ms 步长和原求解器推进。完整计时基线 `fresh` 另行独立运行。

[放碗对照](../rt_release.py)保持参考轨迹推进 24.6 s。在每次搬运的第 5 秒，对候选分支同步位姿、速度、时钟和原生初值，清空预测器缓存。随后复制控制量，独立推进 200 个控制周期。验收只作用于整条参考轨迹，候选组单独比较所选时刻的误差。每个分支仍检查步数、碰撞计数、迭代与缓冲区。

[装配窗口对照](../thread_windows.py)在 L1、L2 分别对齐 4,480 和 4,960 个 5 ms 窗口。所有分支共享由参考状态计算的控制命令，各自执行完整碰撞与约束求解。L1 测量螺母轴向广义约束力、绕轴力矩和导向轴的位移。L2 采用自由螺母平移三分量、转动三分量和质心位置。手指误差用 Sharpa 的 22 个指关节。转角对照使用连续展开的偏航角。力与力矩均先对窗内各物理步取平均，再统计对应分支与参考之差。

[FlashNeRD 力矩检查](../flash_torque.py)逐步记录网络被采用时的关节位置、速度、控制和外力，结束后在完全相同的输入下重算解析自由动力学。记录外部笛卡尔力为零，等效驱动力矩按 `M @ qacc_smooth + qfrc_bias - qfrc_passive - qfrc_applied` 计算，对 57 个关节按其各自限值检查，保留原始最大超量，计数容差为 1 mN·m。这是离线诊断，未在线约束网络输出。此轮不参与计时。

## 额外摆位

下列八个种子与训练布局不同。各次重新规划手腕轨迹，保持控制参数、资产、材料和验收不变。每个摆位和选项运行一次。另对同一摆位的每种接触模型补一次不加速的原生复跑，记录基线自身的位置和姿态差异。两项装配使用已知固定工位。

```bash
for k in {200..207}
do
  python realtime.py ref bowls --seed "$k"
  python realtime.py hold bowls --seed "$k" --preset
  python realtime.py patchCheck bowls --seed "$k" --baked --cache-patches
  python realtime.py patchMixCheck bowls --seed "$k" --baked --cache-patches --reduction adaptive
  python realtime.py coneQuietCheck bowls --seed "$k" --keep-dt
  python realtime.py foldCheck bowls --seed "$k" --keep-dt --fold-iterations
  for mode in hydro sdf convex
  do
    python realtime.py termsCheck bowls --seed "$k" --mode "$mode" --keep-dt --contact-terms
    python realtime.py bakedCheck bowls --seed "$k" --mode "$mode" --baked
    python realtime.py fast bowls --seed "$k" --mode "$mode" --low-latency
  done
  opts=(bowls --seed "$k" --preset --steps 10 --reduction adaptive)
  python realtime.py fixedCheck "${opts[@]}"
  python realtime.py branchCheck "${opts[@]}" --branches
  python realtime.py coneCheck "${opts[@]}" --branches --cone-threads 384
  python realtime.py motionCheck bowls --seed "$k" --preset --steps 5 --fine-release motion
  python realtime.py motionFoldCheck bowls --seed "$k" --preset --steps 5 --fine-release motion --branches --cone-threads 384 --fold-iterations
  python flash_overlap.py bakedCheck --steps 10 --seed "$k" --baked
  python flash_overlap.py flashhold --steps 4 --seed "$k" --preset
  base=(bowls --seed "$k" --steps 10 --batch --tree --fuse-solver --tile32 --ls-threads 128
        --broad explicit --hydro-routes --grid 32768 --compact-hydro --refine native
        --compact --split-table --capacity 384)
  python realtime.py holdNative "${base[@]}"
  python realtime.py holdReduce "${base[@]}" --reduction adaptive
  python realtime.py holdDirect "${base[@]}" --neural base
  python realtime.py holdGate "${base[@]}" --neural gate
  python realtime.py holdResidual bowls --seed "$k" --preset --steps 10
  python flash_overlap.py flashhold --steps 10 --seed "$k" --preset
  python realtime.py ref bowls --mode sdf --seed "$k"
  python realtime.py holdS bowls --mode sdf --seed "$k" --preset
  python realtime.py shape bowls --mode convex --rings --seed "$k"
  python realtime.py holdC9 bowls --mode convex --seed "$k" --preset
done
```

摆位 203 的 FlashNeRD 原步长测试在第二次放下时未达标。按下列次序交替复测两种方法，单列结果。底碗高度另从保存的广义坐标独立核对。

```bash
for n in {1..4}
do
  a=(python realtime.py "confirm203r${n}Residual" bowls --preset --steps 10 --seed 203)
  b=(python flash_overlap.py "confirm203r$n" --steps 10 --preset --seed 203)
  if ((n % 2))
  then
    "${a[@]}" && "${b[@]}"
  else
    "${b[@]}" && "${a[@]}"
  fi
done
python flash_torque.py --steps 10 --seed 203
```

### 连续摆位的独立复核

水弹性叠碗另用连续的种子 301–316。仅提前检查规划可达性与命令的角度限位，选择模型和配置时不使用这些轨迹。[补充试验包](../results/rt/experiments.zip)提供 `pose_holdout.py` 和初始位置表。以下列出每个摆位的运行项，实测时按种子循环移位，每轮遍历所有起点后反转顺序。五种方案均沿用 200 Hz 控制和逐步碰撞。

```bash
for k in {301..316}
do
  python realtime.py ref bowls --mode hydro --seed "$k"
  python realtime.py bakedCheck bowls --mode hydro --seed "$k" --baked
  python realtime.py patchCheck bowls --mode hydro --seed "$k" --baked --cache-patches
  python realtime.py hold bowls --mode hydro --seed "$k" --preset
  python realtime.py fast bowls --mode hydro --seed "$k" --low-latency
done
```

在测量上述 16 个摆位之前，另固定三种方案用于补充复核。下列命令也列出对摆位 200–207 的补充测量。保留两种原步长方案的独立对照，9 子步与 8 子步的步长分别为 5/9 和 5/8 ms。后两项保持同样的接触模型、每步碰撞及 Newton 迭代上限。

```bash
for k in {200..207} {301..316}
do
  opts=(bowls --mode hydro --seed "$k" --baked --cache-patches)
  if (( k >= 301 ))
  then python realtime.py patchMixCheck "${opts[@]}" --steps 10 --reduction adaptive
  fi
  python realtime.py patchNineCheck "${opts[@]}" --steps 9
  python realtime.py patchEightCheck "${opts[@]}" --steps 8
done
```

`measurements.csv` 与 `alternatives.csv` 的 `bottom_*s_mm` 记录四轮结束的底碗中心高度。`stack_touch_*s` 统计当轮最后 1.14 秒里，任意手部和已叠好的碗有接触的控制周期数，依据每个周期末次碰撞采样。`base_rise_*s_mm` 为同步的步后底碗中心最大高度减去 37.7 mm。两项都是诊断，沿用原验收条件。

### 四个敏感摆位的重复试验

在其他设置的探索运行中，摆位 3、200、201、203 均曾出现放下第二只碗后底碗倾斜、中心高度超限的情况。为分开评估同一设置的波动和跨摆位的变化，预先固定四个摆位、六种方案和六次重复，另做 144 次完整运行。每个摆位内用平衡拉丁方轮换方案顺序，每种方案在每一位置出现一次。控制频率、碰撞频率和验收判据与上表相同。保留六次结果，即使末态恢复，中间轮次超限仍判为失败。这里主动选择过往出现问题的工况，不用这批样本估计随机摆位的成功率。

```bash
layouts=(3 200 201 203)
names=(Base Bake Cache Reduce Nine Eight)
opts=('' '--baked' '--baked --cache-patches' '--baked --cache-patches --reduction adaptive' '--baked --cache-patches --steps 9' '--baked --cache-patches --steps 8')
for i in {0..5}
do
  for j in {0..3}
  do
    n=$(((i+j)%4))
    k=${layouts[n]}
    for idx in 0 1 5 2 4 3
    do
      v=$(((idx+i+n)%6))
      read -ra flags <<< "${opts[v]}"
      python realtime.py "stress${names[v]}$((i+1))" bowls --mode hydro --seed "$k" "${flags[@]}"
    done
  done
done
```

### 并行导出状态和下一步的计算

额外对照采用 `--baked --cache-patches`，每个周期十个子步。在每步完成位置和速度积分后，尝试将下一步的自由动力学与当前状态导出并行。两条流只共同读取关节坐标和速度。捕获时检查没有导出加速度、父连杆六维力或执行器力。仅在同一控制周期内提前计算，第十步结束后才读回状态和计算新命令。

在摆位 3、200–203 上观察到初步提速后，于首次测量 301–316 的物理效果前固定这项补充试验。两种执行顺序轮换，单独保存新对照，主表和前述 16 个摆位的八组统计不变。还在每个 5 ms 窗口从相同输入起步，用没有改变执行顺序的缓存复跑估计数值波动。

```bash
for k in 3 200
do
  python rt_horizon.py --pipeline-dynamics --seed "$k"
done
i=0
for k in 3 3 3 {200..207} {301..316}
do
  (( ++i ))
  suffix=Check
  if (( k == 3 ))
  then suffix=$i
  fi
  order=(Base Next)
  if (( i%2 == 0 ))
  then order=(Next Base)
  fi
  for tag in "${order[@]}"
  do
    args=(bowls --mode hydro --seed "$k" --baked --cache-patches)
    if [[ $tag == Base ]]
    then python realtime.py "pipelineBase${suffix}" "${args[@]}"
    else python realtime.py "pipeline${suffix}" "${args[@]}" --pipeline-dynamics
    fi
  done
done
for speed in 0.8 1.0
do
  python rt_pace.py pipeline bowls --mode hydro --baked --cache-patches --pipeline-dynamics --no-progress --target "$speed"
done
```

## 保留全部接触的六步对照

在默认摆位的 4 子步试验观察到较大的搬运位置差后，增加 6 子步且不额外归约的设置。每个物理步都重新碰撞。比较对象是同为 6 子步的 `--preset`，它们的求解器和碰撞调度有多处差别。新配置在种子 301–316 的物理试验之前选定，使用相同的 3 次默认、8 个额外、16 个独立摆位，另按每个目标倍速对默认摆位各测三轮。上面的 `rt_horizon.py --pipeline-dynamics` 同时评估两组 6 子步的力与力矩误差。

```bash
cfg=(bowls --mode hydro --baked --cache-patches --steps 6 --pipeline-dynamics)
for i in 1 2 3
do
  python realtime.py "patchSix$i" "${cfg[@]}"
  suffix=$i
  if [[ $i == 1 ]]; then suffix=""; fi
  speeds=(0.8 1)
  if [[ $i == 2 ]]; then speeds=(1 0.8); fi
  for speed in "${speeds[@]}"
  do
    python rt_pace.py "six$suffix" "${cfg[@]}" --target "$speed" --no-progress
  done
done
for k in {200..207} {301..316}
do
  python realtime.py patchSixCheck "${cfg[@]}" --seed "$k"
done
```

## 缓存与并行计算上的自适应归约

在另外 48 次归约策略试验后，选取其中最快的标准自适应归约，与保留全点的提前启动组比较。两组均为 0.5 ms 物理步长、200 Hz 控制。运行下面的命令前先完成上面的六步对照。全点组与归约组分批测量，同轮同摆位配对。默认摆位各三次，额外 8 个摆位和独立 16 个摆位各一次。归约设置在摆位 301–316 的物理运行前确定。上面的 `rt_horizon.py --pipeline-dynamics` 同时比较两组从相同初态推进一个控制周期后的合力和手指关节力矩。

```bash
cfg=(bowls --mode hydro --baked --cache-patches --reduction adaptive --pipeline-dynamics)
for i in 1 2 3
do
  python realtime.py "patchMixPipe$i" "${cfg[@]}"
  suffix=$i
  if [[ $i == 1 ]]; then suffix=""; fi
  speeds=(0.8 1)
  if [[ $i == 2 ]]; then speeds=(1 0.8); fi
  for speed in "${speeds[@]}"
  do
    python rt_pace.py "reducedPipe$suffix" "${cfg[@]}" --target "$speed" --no-progress
  done
done
for k in {200..207} {301..316}
do
  python realtime.py patchMixPipeCheck "${cfg[@]}" --seed "$k"
done
```

### 三套候选配置的重复试验

第一批 144 次重复试验中有三次在第二次放置时未通过。保持相同的四个敏感摆位与任务判据，另对固定步长组合、该组合加归约、低延迟做六轮。执行顺序在三种候选各自的新一轮整段计时开始前确定。每个摆位覆盖三种设置的全部六种排列。这组在固定组合的独立确认与时钟试验之后执行，不并入新摆位统计。

```bash
layouts=(3 200 201 203)
names=(Pipe MixPipe Quick)
opts=("--fixed-rt" "--baked --cache-patches --reduction adaptive --pipeline-dynamics" "--low-latency")
orders=(012 120 201 210 102 021)
for i in {0..5}
do
  for j in {0..3}
  do
    n=$(((i+j)%4))
    order=${orders[(i+n)%6]}
    for t in 0 1 2
    do
      v=${order:t:1}
      read -ra flags <<< "${opts[v]}"
      python realtime.py "stress${names[v]}$((i+1))" bowls --mode hydro --seed "${layouts[n]}" "${flags[@]}"
    done
  done
done
```

实际运行时，`stressPipe5` 摆位 200 的首个进程在第一个进度点前报 CUDA 719，`stressMixPipe6` 摆位 203 也因会话中断而没有完成。两条按上述命令从初态重做。没有完成的进程保留单独的异常说明，所有完成但物理验收失败的运行保留在表中。额外的启动诊断见[补充试验包](../results/rt/experiments.zip)的 `launch` 目录。

看到六步全点组的三批整段测量和实际时钟结果后，按同样的摆位顺序增加 24 次重复。该批与上面三种方法分开运行。

```bash
layouts=(3 200 201 203)
for i in {0..5}
do
  for j in {0..3}
  do
    k=${layouts[(i+j)%4]}
    python realtime.py "stressSix$((i+1))" bowls --mode hydro --seed "$k" --baked --cache-patches --steps 6 --pipeline-dynamics
  done
done
```

### 分段凸包的原始轨迹补测

在 301–316 的两组加速测量中，摆位 311 的搬运碗心 RMS 差很小，松手后却出现了近 23 mm 的瞬时差异。为量化同条件复跑的波动，在敏感摆位复测完成后，补测所有 16 个摆位的原始实现及相同设置的第二次运行。均使用同一组 169 块凸包、0.5 ms 物理步长、200 Hz 控制，沿用全部验收限值。该批为事后分析，和前面预先选定的九组独立确认分开报告。

```bash
for k in {301..316}
do
  for tag in shape repeat1
  do
    python realtime.py "$tag" bowls --mode convex --rings --seed "$k"
  done
done
```

## 数据复核

```bash
python rt_depth.py all
python rt_grip.py all
python rt_summary.py
python rt_verify.py
python -m unittest adaptive_tests flash_tests hydro_cull_tests realtime_tests
python neural_test.py
python group_test.py
python term_test.py
python block_direction.py
python rt_rotation.py
```

[几何检查](../rt_depth.py)读取 200 Hz 位姿，用原始闭合 OBJ 在五只碗所有十对之间或螺母与螺栓间作双向顶点到三角面距离查询。用绕数判断内外，并以双精度重算每条轨迹报告的最深顶点到全部目标三角面的最短距离。哈希匹配的已完成条目可复用。[抓持几何检查](../rt_grip.py)在同一频率上双向检查手与碗或螺母，并在叠碗和 L2 中检查物体顶点低于桌面的深度。采用同一组手部闭合参考面，Wuji 的 52 份手部网格中有 19 份、Sharpa 的 26 份中有 9 份因原网格不是封闭体而使用凸包。离线绕数检查只对 Sharpa 四个近掌关节的凸包各补一个面积小于 1e−12 m² 的三角形，仿真几何没有随之修改。

[自转检查](../rt_rotation.py)使用 CPU 对 OBJ 做轴向旋转，抽检时需要 trimesh 的 R-tree 最近点查询。该程序不使用仿真轨迹。

这两项穿透检查无法覆盖两个采样点之间的瞬态、仅由棱边相交引起的穿透、自碰撞或手与桌面、螺栓间的误差。水弹性模型允许表面在受力时重叠。

只需 Python 与 NumPy 的 [计时复核](../rt_periods.py) 可以在解压目录运行。执行 `python rt_periods.py`，从[逐周期时间](../results/rt/periods.npz)和逐次记录的墙钟秒数复算 RTF、P95 和主实验的最慢一秒。覆盖有逐周期耗时的主实验及 FlashNeRD 双图运行。键名对应 `results/` 下的相对目录，数值单位为毫秒。同时从 [paced.npz](paced.npz) 的工作开始和结束纳秒时间复核主动等待测试的周期顺序、含等待 RTF、按期率、工作 P95 和延迟。只有在工作区已保留全部原始数据并重新汇总的情况下，才使用 `python rt_periods.py --pack` 生成新归档。

[汇总](../rt_summary.py)根据同几何参考计算 RMS，并生成 [离线页面](../results/rt/index.html)。[验证器](../rt_verify.py)从原始记录重新计算任务判据、时间步数、控制计时和误差，成功后写出 [复核清单](verified.json)。整套运行的正确性包括复现失败记录的判定，失败本身仍计为未通过。
