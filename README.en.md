# Hybrid Solver · G1 tabletop manipulation benchmarks

[简体中文](README.md) | English

**[Project page and interactive replays](https://samdianj.github.io/hybrid-solver/en/)** · [All nine comparisons](https://samdianj.github.io/hybrid-solver/en/#results) · [Methods](https://samdianj.github.io/hybrid-solver/en/blog/methods/) · [Engineering](https://samdianj.github.io/hybrid-solver/en/blog/) · [Reproduction](#reproduction)

Simulating 24.6 seconds of two-handed bowl stacking took **77.72 seconds before optimization and 22.62 seconds after**. All three tasks use Newton for collision detection and MuJoCo Warp (MJWarp) for dynamics on the GPU. Each 5 ms control cycle includes ten 0.5 ms physics steps.

[<img src="blog/replays/bowls.webp" alt="G1 with Wuji hands stacking five bowls" width="32%">](https://samdianj.github.io/hybrid-solver/en/?task=bowls&contact=hydro&view=wall#compare)
[<img src="blog/replays/l1.webp" alt="G1 with a Sharpa hand turning a guided nut" width="32%">](https://samdianj.github.io/hybrid-solver/en/?task=l1&contact=hydro&view=wall#compare)
[<img src="blog/replays/l2.webp" alt="G1 with a Sharpa hand picking up a nut for assembly" width="32%">](https://samdianj.github.io/hybrid-solver/en/?task=l2&contact=hydro&view=wall#compare)

**Speed** replays each run at its measured pace. **Motion** aligns the simulation clocks and cameras so you can slow down the replay or jump to the frame nearest the largest position difference. These links open the hydroelastic runs. The player also supports signed distance fields (SDF) and convex decomposition.

| Task | Full-loop wall time | Speedup | Paired replay |
|---|---:|---:|---|
| G1 + Wuji · Two-handed bowl stacking | 77.72 → 22.62 s | 3.44× | [Speed](https://samdianj.github.io/hybrid-solver/en/?task=bowls&contact=hydro&view=wall#compare) · [Motion](https://samdianj.github.io/hybrid-solver/en/?task=bowls&contact=hydro&view=sync#compare) |
| G1 + Sharpa · In-place threading (L1) | 41.30 → 19.87 s | 2.08× | [Speed](https://samdianj.github.io/hybrid-solver/en/?task=l1&contact=hydro&view=wall#compare) · [Motion](https://samdianj.github.io/hybrid-solver/en/?task=l1&contact=hydro&view=sync#compare) |
| G1 + Sharpa · Pick and thread (L2) | 43.28 → 23.72 s | 1.82× | [Speed](https://samdianj.github.io/hybrid-solver/en/?task=l2&contact=hydro&view=wall#compare) · [Motion](https://samdianj.github.io/hybrid-solver/en/?task=l2&contact=hydro&view=sync#compare) |

## Articles and experiments

**[Methods · Scene-level optimization for real-time rigid-body simulation](https://samdianj.github.io/hybrid-solver/en/blog/methods/)** covers contact geometry, sparse solves, adaptive reduction, neural warm starts and FlashNeRD. It includes 16 paired initial layouts, per-cycle latency analysis and a [script to reproduce the figures](blog/methods/reproduce.py).

**[Engineering · Simulating G1 bowl stacking in 22.62 seconds, down from 77.72](https://samdianj.github.io/hybrid-solver/en/blog/)** follows the geometry corrections, hybrid CPU/GPU solver and MJWarp optimizations.

On an RTX 5070 Ti Laptop GPU we repeated each of nine optimized configurations three times with the 0.5 ms step and collision detection at every step. All 27 trials passed the task checks and reached a full-loop real-time factor (RTF) of at least 0.8×. Of those, 21 reached 1×. Individual cycles still missed deadlines during paced execution. See the [measurements](mesh_tasks/realtime/measurements.csv) and [timing and accuracy report](mesh_tasks/realtime/README.md).

| Task guide | Entry point | Original validation |
|---|---|---|
| [Sharpa · M20 threading in place](mesh_tasks/SHARPA.md) | `run_sharpa.py` | [sharpa](mesh_tasks/results/baseline/sharpa/checks.json) |
| [Sharpa · Pick and thread](mesh_tasks/L2.md) | `l2.py` | [l2](mesh_tasks/results/baseline/l2/checks.json) |
| [Wuji · Stack five bowls on a rectangular table](mesh_tasks/G1_BOWLS.md) | `run_bowls.py` | [table_bowls](mesh_tasks/results/baseline/table_bowls/checks.json) |

## Rigid Scene Optimizer

[Download the Skill ZIP](https://samdianj.github.io/hybrid-solver/downloads/rigid-scene-optimize.zip) · [Compare the two error metrics](https://samdianj.github.io/hybrid-solver/en/blog/methods/#skill)

The [Codex Skill and Python module](skills/rigid-scene-optimize/SKILL.md) cover profiling, constrained selection and task checks. Query all nine archived cases with Python 3.10 or later, without a GPU.

```bash
python skills/rigid-scene-optimize/scripts/rigid-opt.py profile bowls --mode hydro
python skills/rigid-scene-optimize/scripts/rigid-opt.py recommend bowls --scope stress \
  --metric window --target-rtf 0.8 --allow-contact-reduction --max-carry-rms-mm 0.4 --out decision
```

Copy the entire Skill directory into `~/.codex/skills/` to use `$rigid-scene-optimize`. Run `python -m pip install ./skills/rigid-scene-optimize` to install the standalone `rigid-opt` CLI and Python API. [Live GPU benchmarks](skills/rigid-scene-optimize/references/g1.md) require the simulation environment below. Other tasks can use a [scene adapter](skills/rigid-scene-optimize/references/adapter.md).

After changing the experiment tables or Skill, run `python tools/build_rigid_skill.py` to refresh the snapshot and website ZIP. Add `--dist dist/rigid-optimizer` to build a wheel using build, setuptools and wheel. Run `python -m unittest discover -s tests` to verify the package.

## Reproduction

Keep `mesh_tasks` and `mjwarp_tasks` side by side. The simulation environment used CUDA, Python 3.12, Newton 1.6.0.dev0 (`d37f4d3d341ccce1e06a1dff21e9a054759b4855`), Warp 1.17.0, MuJoCo and mujoco-warp 3.12.0, NumPy 2.5.0, SciPy 1.17.1 and trimesh 4.12.2. The task guides and detailed lab notes are in Chinese. They include environment details, controls and rendering commands.

Run these commands from the repository root to generate and check the three SDF trials.

```bash
cd mesh_tasks
python run_sharpa.py --mode sdf
python check_sharpa.py
python l2.py --mode sdf
python check_l2.py
python run_bowls.py --mode sdf --seed 3
python check_bowls.py
```

Use `convex`, `sdf` or `hydro` for the contact model. The bowl experiments also include seeds 101, 102, 103 and 499. Each checker reads all existing NPZ files for its task. Generate the trajectories first on a fresh checkout. Some diagnostic and replay links in the task guides refer to local files.

## Controlled comparisons

The [configuration guide](mesh_tasks/realtime/README.md) describes `--fixed-rt` (0.5 ms with all native contacts), `--baked` (shared precomputation), `--preset` (task-specific step counts) and `--low-latency`. It covers per-step overflow checks, neural model weights and repeat runs. For hydroelastic bowl stacking, `--cache-patches` caches candidate voxels between bowls and still recomputes contacts at every step. Open the [local timing report](mesh_tasks/results/rt/index.html) to inspect full-loop RTF, 95th-percentile control periods, accuracy and GPU load by task, contact, step size and layout.

To pace the simulation at 0.8× wall time, run the following command from `mesh_tasks`. Set `--target 1` for real time. The [protocol](mesh_tasks/realtime/PROTOCOL.md) covers the other tasks. The pacing section of the local report shows deadline hit rates and accumulated lag.

```bash
python rt_pace.py demo bowls --mode hydro --fixed-rt --target 0.8 --no-progress
```

The [hydroelastic bowl experiments](mesh_tasks/bowl_experiments/README.md) measure runtime, trajectory differences and one-step errors from identical states for extra contact reduction and baked solver warm starts. The [nine GPU profiles](mesh_tasks/profiling/README.md) break down time by module and motion phase. The [local profiling report](mesh_tasks/results/profile/index.html) lets you explore potential speedups.

The `baseline-v1` tag preserves the original code, assets and [JSON snapshots](mesh_tasks/results/baseline/). Rerunning a task overwrites matching files under `mesh_tasks/results/<task>/`. The checkout includes selected replay states and timing data. Full trial trajectories and runtime caches are local to the experiment machine.

## Replay timing

After cloning, open the [English homepage](en/index.html), [methods article](en/blog/methods/index.html) or [engineering article](en/blog/index.html) in your browser. Keep `blog/replays/` in place. English text overlays the original footage during playback. The [18 downloadable MP4s](blog/replays/) retain Chinese labels.

Each pair shows independent baseline and optimized trials at seed 3, selected by median full-loop RTF within each group of three. RTF is simulated time divided by elapsed control-loop time, including control, physics, synchronization, readback and online diagnostics. Offline rendering and encoding are excluded.

- **Speed** shows the last completed 200 Hz control update at each video frame. The faster run freezes at its final pose. At [22.64 s of wall time](https://samdianj.github.io/hybrid-solver/en/?task=bowls&contact=hydro&view=wall&t=22.64#compare), the two clocks read 8.640 s and 24.600 s.
- **Motion** advances both sides by eight control cycles per frame. The plot retains the largest offset in each 50 ms window. The peak comes from the original 200 Hz samples, so it can fall between frames of the 25 fps video. Inspect [the final bowl release at 23.52 s](https://samdianj.github.io/hybrid-solver/en/?task=bowls&contact=hydro&view=sync&t=23.52#compare).
- **Position** compares the two runs on screen. Bowl RMS covers the target center during four carries, from 3.32 s up to 4.86 s in each cycle. The plot takes the largest offset among all five centers over the entire run. L1 tracks axial nut position and L2 tracks the 3D nut center. Table 1 in the methods article uses an independent reference.

The two local reports embed their data. From the repository root, use Python and NumPy to recompute RTF, latency and deadline hit rates. Add SciPy to regenerate the replay curves and English labels from the [saved poses](mesh_tasks/realtime/replay_poses.npz) and [cycle timings](mesh_tasks/results/rt/periods.npz).

```bash
python mesh_tasks/rt_periods.py
python mesh_tasks/replay_data.py
```

The [supplementary archive](mesh_tasks/results/rt/experiments.zip) contains additional ablations, summaries and timing records. Follow the [experiment protocol](mesh_tasks/realtime/PROTOCOL.md) to generate new trajectories. Full geometry and task validation require the corresponding raw trajectories. The [rendering guide](blog/replays/README.md) documents video generation.

## Baseline limitations and licenses

Both original CoACD threading trials failed, as did L2 with lower hydroelastic stiffness. Hold the task, seed, contact parameters and step size fixed when comparing results. Report task success, GPU RTF and full-loop RTF separately. The original bowl trials shared the GPU with another workload, so remeasure the baseline under matched load before computing speedups.

The repository includes the [Unitree G1](mjwarp_tasks/unitree_g1/LICENSE) and [Factory](mesh_tasks/assets/Factory_LICENSE.txt) licenses. Redistribution terms for the Sharpa, Wuji and bowl assets remain unverified. Check the applicable permissions before reuse or redistribution.
