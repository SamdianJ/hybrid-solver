# 接入新场景

安装 wheel 后可直接导入 `rigid_optimizer`。也可用 `PYTHONPATH="$SKILL_DIR/scripts"` 运行项目自己的适配脚本。把场景相关的接入代码放在目标工程。不要把该工程的配置、资产或绝对路径写入共享 Skill。

## Python 接口

内置案例可直接运行以下代码。`workdir` 是新的原始记录目录，未指定时创建独立临时目录。`export` 导出判断和配置，保留原始记录以便核查。

```python
from rigid_optimizer import Objective, Optimizer

solver = Optimizer("bowls", mode="hydro")
goal = Objective(target_rtf=0.8, metric="window", allow_contact_reduction=True,
                 max_carry_rms_mm=0.4)
history = solver.recommend(goal, scope="stress")
print(history.selected)
history.export("decision")
```

在匹配的仿真环境和 hybrid-solver 根目录内，使用 `solver.optimize(goal, trials=2, only=["fixed", "adaptive-pipe"], seeds=(3,), repeats=1, workdir="raw")` 进行实测。也可以在构造 `Optimizer` 时传 `repo`、`python`。`result.report("comparison.html")` 只导出 HTML。

新场景把满足 `SceneAdapter` 协议的对象传给 `Optimizer(adapter)`，仅使用 `optimize` 或自定义 `profile(live=True)`。无需继承。先检查现有代码里能否直接用一个小函数返回实测数据，避免重写仿真主循环。

| 属性 | 值 |
|---|---|
| `scene`、`mode`、`geometry` | 标识任务、接触模型和本次固定的几何版本 |
| `control_hz` | 正整数，与 `Objective(control_hz=...)` 一致 |
| `baseline` | 例如 `Candidate("baseline", dt_ms=0.5)` |
| `candidates` | 不重复的 `Candidate(name, dt_ms, reduction, flags)` 列表。`reduction` 默认 `"off"`，`flags` 为参数字符串元组 |

实现 `run(candidate, seed, folder, reference, target) -> dict`。每次重置、预热、同步，用固定仿真时长测量完整控制循环。`folder` 是本次已创建的空目录，保存轨迹和原始计时。`reference` 在基线轮次为 `None`，否则指向同种子、同重复编号的基线目录。核对初态、资产、控制律和任务时长。开环比较相同控制输入，闭环允许控制器根据状态产生不同动作。`target=None` 表示不限速，数值表示另做绝对截止时钟复测。不要将未限速耗时的事后推算当成按期率。

返回 JSON 可序列化的原生标量，从实际运行读取以下字段。每次记录需要自洽。适配器负责判断发散、离散事件、任务是否完成和物理约束，模块只核对所返回的证据。

| 字段 | 要求 |
|---|---|
| `passed`、`valid`、`overflow` | 布尔任务成功、布尔数值与容量检查、整数溢出次数 |
| `dt_ms`、`reduction`、`steps`、`collision_updates` | 实际步长、归约策略、正整数物理步数和碰撞刷新次数 |
| `sim_s`、`wall_s`、`rtf` | 仿真秒数、墙钟秒数、两者之比。采用同步后的端到端耗时 |
| `monitor_samples`、`shared_gpu` | 实际采样次数与是否共享设备。无法确认时用 0 和 `None`，不能虚构空闲 |
| `position_rms_mm`、`carry_rms_mm` | 对指定对象与阶段计算对齐后的轨迹误差。对应阈值启用时必填 |
| `slowest_second_rtf`、`p95_period_ms` | 分别用于 `window` 和 `p95`。一秒窗口每个控制周期移动一次 |
| `on_time_pct`、`max_late_ms` | 在实际时钟复测中记录按期百分比与最大累计迟到毫秒数 |

如需分阶段分析，可实现 `profile(seed, folder)`，返回 `passed`、`gpu` 和 `phases`。每项含 `phase`、`loop_us`、`gpu_us` 和六个 GPU 模块百分比 `collision_pct`、`bridge_pct`、`forward_pct`、`constraint_pct`、`solver_pct`、`integration_pct`，必须包含 `phase="all"`。缺乏对应的分段计时就只做完整循环实测。

先验证一项近似无变化的对照，再引入单项改动。特定任务的接触力、穿透峰值、抖动、能量或装配公差应纳入适配器的 `passed` 和原始日志。不能靠通用位置 RMS 代替这些验收项。
