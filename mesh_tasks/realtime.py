"""Single-world end-to-end speed tests. One fresh simulation and audit per invocation."""

import argparse
import json
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from unittest.mock import patch

import newton as nt
import numpy as np
import warp as wp
from mujoco_warp._src import constraint, forward, smooth, solver, types

import check_bowls
import check_l2
import check_sharpa
import l2
import run_bowls
import run_sharpa
from sharpa import PERIOD, ROOT

OUT = ROOT / "results/rt"
TASKS = {"bowls": (run_bowls, check_bowls), "l1": (run_sharpa, check_sharpa), "l2": (l2, check_l2)}


def release_multiplier(tick):
    # From lowering the bowl through release, before the next six-second transfer.
    cycle = round(run_bowls.CYCLE / PERIOD)
    return 2 if tick < 4 * cycle and tick % cycle >= round(5.20 / PERIOD) else 1


def preset(task, mode):
    bowls = task == "bowls"
    first = task == "l1"
    steps = {
        "bowls": {"hydro": 6, "convex": 9, "sdf": 7},
        "l1": {"hydro": 8, "convex": 10, "sdf": 10},
        "l2": {"hydro": 8, "convex": 10, "sdf": 8},
    }
    n = steps[task][mode]
    common = f"--steps {n} --batch --tree --fuse-solver"
    common += " --tile32 --ls-threads 128" if bowls else " --jacobian sparse"
    if mode == "convex":
        flags = common + " --planes --hull-lut --certify"
        if bowls:
            return flags + " --rings --broad explicit --capacity 384"
        return flags + " --swept --broad nxn --capacity 192"
    common += " --broad explicit"
    if mode == "sdf":
        flags = common + " --compact"
        if bowls:
            return flags + " --capacity 256 --residual"
        return flags + " --capacity 160 --ls-threads 64" + ("" if first else " --residual")
    flags = common + " --hydro-routes --grid 32768 --compact-hydro --refine native"
    if first:
        return flags + " --capacity 160 --ls-threads 128"
    flags += " --compact --split-table"
    if bowls:
        return flags + " --capacity 384 --residual"
    return flags + " --capacity 160 --ls-threads 64"


def start_dynamics(m, d, stream):
    # Here all actuators are joint servos and free dynamics do not read contacts.
    with wp.ScopedStream(stream):
        forward.fwd_kinematics(m, d)
        smooth.crb(m, d)
        smooth.transmission(m, d)
        forward.fwd_velocity(m, d)
        forward.fwd_actuation(m, d)
        forward.fwd_acceleration(m, d, factorize=True)


def finish_dynamics(m, d, stream, prefactor=False, paths=None):
    wp.wait_stream(stream)
    if prefactor:
        # Implicitfast's matrix depends on M and the force derivatives, but
        # only the back substitution needs the constraint solve's final Ma.
        assert m.opt.solver == types.SolverType.NEWTON and m.nu and not m.na
        with wp.ScopedStream(stream, sync_enter=False):
            temp = copy(d)
            temp.M = wp.empty_like(d.M)
            temp.qLD = wp.empty_like(d.qLD)
            temp.qLDiagInv = wp.empty_like(d.qLDiagInv)
            forward.derivative.deriv_smooth_vel(m, d, temp.M)
            smooth.factor_m(m, temp)
    if paths is None:
        constraint.make_constraint(m, d)
    else:
        from baked_jac import bake

        with bake(m, d, paths):
            constraint.make_constraint(m, d)
    if prefactor:
        # CUDA graph conditionals require all streams to join before capture_while.
        wp.wait_stream(stream)
    solver.solve(m, d)
    if prefactor:
        qacc = wp.empty_like(d.qacc)
        smooth.solve_m(m, temp, qacc, d.efc.Ma)
        forward._advance(m, d, qacc)
    else:
        forward.implicit(m, d)


@contextmanager
def split_table(narrow):
    # After the primitive pass, the table and hydroelastic routines have
    # separate inputs and reducers. Join before exporting to shared contacts.
    h = narrow.hydroelastic_sdf
    assert narrow.has_meshes and h and narrow.mesh_mesh_contacts_kernel is None
    table, hydro = wp.get_stream(), wp.Stream()
    launch, run, export = wp.launch, h.launch, h.contact_reduction.export
    pending = False

    def dispatch(*args, **kw):
        nonlocal pending
        result = launch(*args, **kw)
        if kw.get("kernel") is narrow.primitive_kernel:
            assert not pending
            hydro.wait_stream(table)
            pending = True
        return result

    def parallel(*args, **kw):
        assert pending
        with wp.ScopedStream(hydro, sync_enter=False, sync_exit=True):
            run(*args, **kw)
        assert not pending

    def join(*args, **kw):
        nonlocal pending
        hydro.wait_stream(table)
        pending = False
        export(*args, **kw)

    with (
        patch.object(wp, "launch", dispatch),
        patch.object(h, "launch", parallel),
        patch.object(h.contact_reduction, "export", join),
    ):
        yield


@contextmanager
def tiled_solve(m):
    # Only change the search-direction solve. Keep inertia and contact buffers unchanged.
    assert (m.nv, m.nv_pad) == (87, 96)
    blocked = solver._update_gradient_cholesky_blocked

    def factor(tile_size, matrix_size, vector_size):
        assert (tile_size, matrix_size, vector_size) == (16, 96, 87)
        return blocked(32, matrix_size, vector_size)

    with (
        patch.object(m.block_dim, "update_gradient_cholesky_blocked", 128),
        patch.object(solver, "_update_gradient_cholesky_blocked", factor),
    ):
        yield


@wp.kernel
def monitor(
    raw: wp.array[int],
    used: wp.array[int],
    rows: wp.array[int],
    niter: wp.array[int],
    overflow: wp.array[int],
    counters: wp.array[int],
):
    # Include all physics steps, including those between control readbacks.
    counters[0] += 1
    counters[1] = wp.max(counters[1], raw[0])
    counters[2] = wp.max(counters[2], used[0])
    counters[3] = wp.max(counters[3], rows[0])
    counters[4] += niter[0]
    counters[5] += used[0]
    counters[6] = counters[6] | overflow[0]
    counters[7] = wp.max(counters[7], niter[0])


@wp.kernel
def audit_hydro(
    mesh_pairs: wp.array[int],
    plane_pairs: wp.array[int],
    triangles: wp.array[int],
    broad: wp.array[int],
    iso0: wp.array[int],
    iso1: wp.array[int],
    iso2: wp.array[int],
    voxels: wp.array[int],
    faces: wp.array[int],
    failed: wp.array[int],
    peaks: wp.array[int],
):
    peaks[0] = wp.max(peaks[0], mesh_pairs[0])
    peaks[1] = wp.max(peaks[1], plane_pairs[0])
    peaks[2] = wp.max(peaks[2], triangles[0])
    peaks[3] = wp.max(peaks[3], broad[0])
    peaks[4] = wp.max(peaks[4], iso0[0])
    peaks[5] = wp.max(peaks[5], iso1[0])
    peaks[6] = wp.max(peaks[6], iso2[0])
    peaks[7] = wp.max(peaks[7], voxels[0])
    peaks[8] = wp.max(peaks[8], faces[0])
    peaks[9] = wp.max(peaks[9], failed[0])


@wp.kernel
def audit_table(contacts: wp.array[int], slots: wp.array[int], failed: wp.array[int], peaks: wp.array[int]):
    peaks[10] = wp.max(peaks[10], contacts[0])
    peaks[11] = wp.max(peaks[11], slots[slots.shape[0] - 1])
    peaks[12] = wp.max(peaks[12], failed[0])


@wp.kernel
def audit_sdf(
    mesh: wp.array[int],
    mesh_mesh: wp.array[int],
    mesh_plane: wp.array[int],
    triangles: wp.array[int],
    contacts: wp.array[int],
    slots: wp.array[int],
    failed: wp.array[int],
    peaks: wp.array[int],
):
    peaks[0] = wp.max(peaks[0], mesh[0])
    peaks[1] = wp.max(peaks[1], mesh_mesh[0])
    peaks[2] = wp.max(peaks[2], mesh_plane[0])
    peaks[3] = wp.max(peaks[3], triangles[0])
    peaks[4] = wp.max(peaks[4], contacts[0])
    peaks[5] = wp.max(peaks[5], slots[slots.shape[0] - 1])
    peaks[6] = wp.max(peaks[6], failed[0])


def compact_mesh(narrow):
    # Mesh/box and reducer export use grid-stride loops. Leave the independently
    # allocated mesh/mesh and mesh/plane tiled work queues at their full widths.
    assert narrow.has_meshes and narrow.max_triangle_pairs == 32768
    narrow.num_tile_blocks = 4096 // narrow.block_dim
    narrow.total_num_threads = narrow.num_tile_blocks * narrow.block_dim


def setup_hydro(model, narrow, routes, grid, compact):
    h = narrow.hydroelastic_sdf
    if grid:
        h.grid_size = min(h.grid_size, grid)
    # All mesh/mesh pairs in these scenes go through HydroelasticSDF.
    # The table still needs the ordinary mesh/plane or mesh/box pipeline.
    limits = [
        narrow.shape_pairs_mesh_mesh.shape[0],
        narrow.max_mesh_plane_pairs,
        narrow.max_triangle_pairs,
        h.max_num_blocks_broad,
        *h.iso_max_dims,
        h.max_num_face_contacts,
        0,
    ]
    if routes:
        hydro = model.shape_flags.numpy() & int(nt.ShapeFlags.HYDROELASTIC) != 0
        assert hydro[model.shape_type.numpy() == int(nt.GeoType.MESH)].all()
        narrow.mesh_mesh_contacts_kernel = None
        limits[0] = 0
        if hydro.all():
            narrow.has_meshes = False
            limits[1:3] = [0, 0]
    if compact:
        compact_mesh(narrow)
        r = narrow.global_contact_reducer
        limits.extend([r.capacity, r.hashtable.capacity, 0])
    return limits


def record_hydro(narrow, peaks):
    h = narrow.hydroelastic_sdf
    wp.launch(
        audit_hydro,
        1,
        inputs=[
            narrow.shape_pairs_mesh_mesh_count,
            narrow.shape_pairs_mesh_plane_count,
            narrow.triangle_pairs_count,
            *h.iso_buffer_counts,
            h.contact_reduction.contact_count,
            h.contact_reduction.reducer.ht_insert_failures,
            peaks,
        ],
    )
    if peaks.shape[0] == 13:
        r = narrow.global_contact_reducer
        wp.launch(
            audit_table, 1, inputs=[r.contact_count, r.hashtable.active_slots, r.ht_insert_failures, peaks]
        )


class Impact:
    """Choose the next tick from the last observed poses and hand contacts."""

    def __init__(self):
        self.z = None
        self.hold = round(0.15 / PERIOD)
        self.left = self.hold  # Initial settling on the table.

    def __call__(self, poses, touch):
        z = poses[-5:, 2]
        descending = self.z is not None and np.min(z - self.z) < -0.05 * PERIOD
        grasp = np.any((z < 0.055) & touch.any(axis=0))
        self.left = self.hold if descending or grasp else max(0, self.left - 1)
        self.z = z.copy()


class Trial:
    def __init__(self, args):
        self.args = args
        self.batch = args.batch
        self.no_progress = args.no_progress
        self.dt = PERIOD / args.steps
        self.counters = wp.zeros(8, dtype=int)
        self.hydro_peaks = wp.zeros(13 if args.compact else 10, dtype=int)
        self.ticks = 0
        self.probe_collisions = 0
        self.period_ms = []
        self.observe_bowls = Impact() if args.fine_release == "motion" else None
        self.rates = []
        self.tree_schedule = None
        self.early = None
        self.prepared = False
        self.paths = None
        self.refined = None

    def capture(self, model, mode, mx):
        a = self.args
        self.max_contacts = a.capacity or mx
        components = run_sharpa.pipeline(
            model,
            mode,
            self.max_contacts,
            jacobian=a.jacobian,
            iterations=a.iterations,
            tolerance=a.tolerance,
            broad_phase=a.broad,
            compact=a.compact,
            compact_hydro=a.compact_hydro,
        )
        pipe, engine, contacts, ctrl, s, t = components
        self.generation = contacts.contact_generation
        self.initial_generation = int(self.generation.numpy()[0])
        if a.ls_threads:
            engine.mjw_model.block_dim.linesearch_iterative = a.ls_threads
        if a.filter or a.planes:
            import convex_filter

            convex_filter.install(pipe, tiled=a.planes)
        if a.certify:
            import convex_certify

            self.certify = convex_certify.install(pipe)
        narrow = pipe.narrow_phase
        h = narrow.hydroelastic_sdf
        if h:
            self.limits = setup_hydro(model, narrow, a.hydro_routes, a.grid, a.compact)
            if a.refine and self.refined is not h:
                import hydro_cull

                hydro_cull.install(pipe, bake=a.refine == "baked", native=a.refine == "native")
                if a.cache_patches:
                    import patch_cache

                    patch_cache.install(pipe)
                if a.parallel_export:
                    import hydro_export

                    assert not pipe._speculative_enabled
                    hydro_export.install(h)
                self.refined = h
        if mode == "sdf":
            if a.compact:
                compact_mesh(narrow)
            r = narrow.global_contact_reducer
            self.sdf_peaks = wp.zeros(7, dtype=int)
            self.sdf_limits = [
                narrow.shape_pairs_mesh.shape[0],
                narrow.shape_pairs_mesh_mesh.shape[0],
                narrow.max_mesh_plane_pairs,
                narrow.max_triangle_pairs,
                r.capacity,
                r.hashtable.capacity,
                0,
            ]
            sdf_counts = [
                narrow.shape_pairs_mesh_count,
                narrow.shape_pairs_mesh_mesh_count,
                narrow.shape_pairs_mesh_plane_count,
                narrow.triangle_pairs_count,
                r.contact_count,
                r.hashtable.active_slots,
                r.ht_insert_failures,
                self.sdf_peaks,
            ]
        d = engine.mjw_data
        self.data = d
        print(
            "MJWarp sparse", engine.mjw_model.is_sparse, "naconmax", d.naconmax, "njmax", d.njmax, flush=True
        )
        self.sparse = bool(engine.mjw_model.is_sparse)
        self.tolerance = float(engine.mjw_model.opt.tolerance.numpy()[0])
        # Repeat the shortest graph covering both buffer swaps and collision cadence.
        count = a.steps if a.steps % (2 * a.refresh) else 2 * a.refresh
        resident = a.resident
        if a.overlap:
            m = engine.mjw_model
            if a.bake_jacobian and self.paths is None:
                from baked_jac import plan

                self.paths = plan(m)
            assert not (
                engine.enable_sleeping or m.nacttrnbody or m.ntendon or m.nsensor or m.callback.control
            )
            assert m.opt.integrator == types.IntegratorType.IMPLICITFAST
            # Build the static Newton-to-MJWarp shape map once for both native and learned graphs.
            if engine.newton_shape_to_mjc_geom is None:
                assert not int(contacts.rigid_contact_count.numpy()[0])
                engine._convert_contacts_to_mjwarp(model, s, contacts)
            self.side = wp.Stream(device=model.device)
        if resident:
            # These controllers only set revolute targets/forces at 200 Hz. No external
            # body forces, resets or changes to the generalized state occur mid-tick.
            assert d.nworld == 1 and not engine.mjw_model.opt.run_collision_detection
            count = a.steps
            s.clear_forces()
            t.clear_forces()
            engine._update_mjc_data(d, model, s)
            self.timestep = engine.mjw_model.opt.timestep
            self.timestep.fill_(self.dt)
            self.rate = 1
        self.repeats = a.steps // count
        config = engine._scoped_mujoco_warp_execution() if resident else nullcontext()
        tile = tiled_solve(engine.mjw_model) if a.tile32 else nullcontext()
        if a.branches:
            from block_direction import block_direction

            tile = block_direction(engine.mjw_model, a.branches)
        table = split_table(narrow) if a.split_table else nullcontext()
        kernels = nullcontext()
        if a.fold_iterations:
            from folded import solve

            kernels = patch.object(solver, "_solve", solve)
        elif a.fuse_solver:
            from sparse_fused import fused

            kernels = fused(engine.mjw_model, a.contact_terms)
        line = nullcontext()
        if a.cone_threads:
            from functools import partial

            from group_search import grouped

            line = patch.object(solver, "_linesearch_iterative", partial(grouped, threads=a.cone_threads))
        inertia = nullcontext()
        if a.tree:
            from tree_inertia import body_plan, setup, tree_solve

            # Both FlashNeRD graphs reference these same tables after capture.
            if self.tree_schedule is None:
                self.tree_schedule = setup(m), body_plan(m)
            if a.early_implicit:
                from tree_inertia import workspace

                if self.early is None:
                    self.early = workspace(self.tree_schedule[0])
                inertia = tree_solve(m, self.tree_schedule, self.early, prepared=self.prepared)
            else:
                inertia = tree_solve(m, self.tree_schedule)
        pipeline = getattr(a, "pipeline_dynamics", False)
        if pipeline:
            # Concurrent export must read only qpos/qvel, not the next step's derived forces.
            for dst in (s, t):
                if (
                    dst.body_qdd is not None
                    or dst.body_parent_f is not None
                    or (getattr(getattr(dst, "mujoco", None), "qfrc_actuator", None) is not None)
                ):
                    raise ValueError("Pipelining requires position and velocity export only")
        with config, tile, table, inertia, kernels, line, wp.ScopedCapture() as cap:
            if resident:
                engine._apply_mjc_control(model, s, ctrl, d)
            for j in range(count):
                src, dst = (s, t) if j % 2 == 0 else (t, s)
                if not resident:
                    src.clear_forces()
                if a.overlap and (j == 0 or not pipeline):
                    start_dynamics(m, d, self.side)
                if j % a.refresh == 0:
                    pipe.collide(src, contacts)
                    if h:
                        record_hydro(narrow, self.hydro_peaks)
                    if mode == "sdf":
                        wp.launch(audit_sdf, 1, inputs=sdf_counts)
                if resident:
                    engine._convert_contacts_to_mjwarp(model, src, contacts)
                    if a.overlap:
                        finish_dynamics(m, d, self.side, a.prefactor, self.paths)
                    else:
                        engine._mujoco_warp_step()
                    if pipeline and j + 1 < count:
                        # Both streams read the just-integrated state under unchanged control.
                        start_dynamics(m, d, self.side)
                    engine._update_newton_state(model, dst, d, state_prev=src)
                else:
                    engine.step(src, dst, ctrl, contacts, self.dt)
                wp.launch(
                    monitor,
                    1,
                    inputs=[
                        contacts.rigid_contact_count,
                        d.nacon,
                        d.nefc,
                        d.solver_niter,
                        d.overflow,
                        self.counters,
                    ],
                )
            if count % 2:
                s.assign(t)
        return (*components, cap)

    def prepare(self, *components):
        pass

    def begin(self):
        if not self.ticks:
            self.wall_start = time.time()
        self.start = time.perf_counter()

    def step_count(self):
        rate = 1
        if self.args.fine_release:
            if self.observe_bowls is not None:
                rate = 1 + int(self.observe_bowls.left > 0)
            else:
                rate = release_multiplier(self.ticks)
            self.rates.append(rate)
            if rate != self.rate:
                self.timestep.fill_(self.dt / rate)
                self.rate = rate
        return self.repeats * rate

    def launch(self, graph, events):
        wp.record_event(events[0])
        for _ in range(self.step_count()):
            wp.capture_launch(graph)
        wp.record_event(events[1])

    def end(self):
        self.ticks += 1
        self.period_ms.append((time.perf_counter() - self.start) * 1000)


def experiment(a, *, save_metrics=True):
    task, checker = TASKS[a.task]
    out = OUT / a.trial / a.task / a.mode / str(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    rt = Trial(a)
    with ExitStack() as cx:
        cx.enter_context(patch.object(task, "OUT", out))
        cx.enter_context(patch.object(task, "DT", rt.dt))
        cx.enter_context(patch.object(task, "capture", rt.capture))
        if a.swept or a.rings:
            import meshbench

            if a.swept:
                from convex_threads import shapes
            else:
                from convex_bowl import shapes
            cx.enter_context(patch.object(meshbench, "shapes", shapes))
        if a.hull_lut:
            import convex_support

            if a.task == "bowls":
                cx.enter_context(patch.object(task, "build", convex_support.bowls))
            else:
                cx.enter_context(patch.object(task, "robot", convex_support.robot))
        if a.neural or a.residual:
            from neural_start import ADAPTIVE4_MODEL, BASE_MODEL, NeuralStart, ResidualStart

            if a.alternate_warm:
                from neural_start import AlternatingStart

                guess = AlternatingStart(a.steps)
            elif a.residual:
                guess = ResidualStart(a.steps, {"bowls": 87, "l1": 31, "l2": 35}[a.task])
            elif a.neural == "gate":
                from neural_gate import GatedStart

                guess = GatedStart(a.steps)
            else:
                guess = NeuralStart(a.steps, ADAPTIVE4_MODEL if a.neural == "adaptive4" else BASE_MODEL)
            original = solver.solve

            def solve(model, data):
                guess(data)
                original(model, data)

            cx.enter_context(patch.object(solver, "solve", solve))
        if a.reduction != "off":
            engine = run_sharpa.nt.solvers.SolverMuJoCo
            convert = engine._convert_contacts_to_mjwarp
            if a.reduction == "fixed":
                from bowl_reduction import reduced_conversion

                reduced = reduced_conversion(convert)
            else:
                from adaptive_contact import reduced_conversion

                reduced = reduced_conversion(convert, keep_fingers=a.reduction == "stack")
            cx.enter_context(patch.object(engine, "_convert_contacts_to_mjwarp", reduced))
        if a.task == "bowls":
            task.run(a.mode, 4, False, a.seed, profile=rt)
        elif a.task == "l1":
            task.run(a.mode, 14, False, profile=rt)
        else:
            task.run(a.mode, 14, False, False, profile=rt)
    path = out / (a.mode + (f"_{a.seed}" if a.task == "bowls" and a.seed != 3 else "") + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as traj:
        stats = traj["stats"]
    if a.neural or a.residual:
        assert np.all(guess.tick.numpy() == rt.ticks * a.steps)
    np.save(out / "period_ms.npy", rt.period_ms)
    report = checker.assess(checker.scene(), path)
    steps, peak_raw, peak_used, peak_rows, nit, used, overflow, max_it = map(int, rt.counters.numpy())
    updates = int(rt.generation.numpy()[0]) - rt.initial_generation - rt.probe_collisions
    sim_s = PERIOD * rt.ticks
    device_s = float(rt.data.time.numpy()[0])
    substeps = np.full(rt.ticks, a.steps)
    if a.fine_release:
        substeps *= rt.rates
        np.save(out / "substeps.npy", substeps)
        info.update(steps=steps, dt=None, dt_ms=[1000 * rt.dt, 500 * rt.dt])
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    # The simulator clock accumulates timesteps in fp32, including at rate switches.
    expected_s = np.repeat(PERIOD / substeps, substeps).astype("f").cumsum()[-1]
    assert len(stats) == rt.ticks and steps == substeps.sum() and device_s == float(expected_s)
    gpu = stats[:, 0] * 1000 / substeps
    valid = (
        not overflow
        and updates * a.refresh == steps
        and peak_raw < rt.max_contacts
        and peak_used < rt.data.naconmax
        and peak_rows < rt.data.njmax
    )
    peaks = rt.hydro_peaks.numpy().tolist() if a.mode == "hydro" else []
    limits = list(map(int, getattr(rt, "limits", [])))
    valid = valid and all(count <= limit for count, limit in zip(peaks, limits, strict=True))
    sdf_peaks = rt.sdf_peaks.numpy().tolist() if a.mode == "sdf" else []
    sdf_limits = list(map(int, getattr(rt, "sdf_limits", [])))
    valid = valid and all(n <= limit for n, limit in zip(sdf_peaks, sdf_limits, strict=True))
    queues = rt.certify.report() if hasattr(rt, "certify") else {}
    if queues:
        valid = valid and queues["valid"] and queues["refreshes"] * a.refresh == steps
    result = {
        "convex_queues": queues,
        "hydro_peaks": peaks,
        "hydro_limits": limits,
        "sdf_peaks": sdf_peaks,
        "sdf_limits": sdf_limits,
        "args": vars(a),
        "sim_s": sim_s,
        "device_s": device_s,
        "wall_start_unix": rt.wall_start,
        "wall_s": info["wall_s"],
        "warp_pool_peak_mib": wp.get_mempool_used_mem_high("cuda:0") / 2**20,
        "rtf": sim_s / info["wall_s"],
        "dt_ms": 1000 * sim_s / steps,
        "p95_period_ms": np.percentile(rt.period_ms, 95),
        "over_5ms_pct": 100 * np.mean(np.array(rt.period_ms) > 5.0),
        "steps": steps,
        "collision_updates": updates,
        "gpu_us": stats[:, 0].sum() * 1000 / steps,
        "gpu_p95_us": np.percentile(gpu, 95),
        "loop_us": info["wall_s"] * 1e6 / steps,
        "contacts": used / steps,
        "iterations": nit / steps,
        "peak_raw": peak_raw,
        "peak_used": peak_used,
        "peak_rows": peak_rows,
        "peak_iterations": max_it,
        "overflow": overflow,
        "valid": valid,
        "sparse": rt.sparse,
        "tolerance": rt.tolerance,
        "passed": bool(report["passed"] and valid),
        "audit": report,
    }
    if save_metrics:
        (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print("RESULT", json.dumps({k: v for k, v in result.items() if k != "audit"}), flush=True)
    return result


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("task", choices=TASKS)
    p.add_argument("--mode", choices=["hydro", "sdf", "convex"], default="hydro")
    settings = p.add_mutually_exclusive_group()
    settings.add_argument("--preset", action="store_true", help="Use the real-time task settings")
    settings.add_argument(
        "--low-latency",
        dest="preset",
        action="store_const",
        const="fast",
        help="Use fewer substeps and the adaptive reducer with neural selection for hydroelastic bowls",
    )
    settings.add_argument(
        "--keep-dt",
        dest="preset",
        action="store_const",
        const="keep",
        help="Keep the original 0.5 ms physics step and all native contacts",
    )
    settings.add_argument(
        "--baked",
        dest="preset",
        action="store_const",
        const="baked",
        help="Bake Jacobian paths and overlap implicit integration, default 0.5 ms and all contacts",
    )
    settings.add_argument(
        "--fixed-rt",
        dest="preset",
        action="store_const",
        const="fixed",
        help="Use task-specific accelerations at 0.5 ms with every native contact",
    )
    warm = p.add_mutually_exclusive_group()
    warm.add_argument("--neural", choices=["base", "adaptive4", "gate"])
    warm.add_argument(
        "--residual", action="store_true", help="Transport the preceding period's contact correction"
    )
    p.add_argument("--alternate-warm", action="store_true", help="Flip the initial guess for quiet bowls")
    p.add_argument("--swept", action="store_true", help="Use thread-profile convex proxies")
    p.add_argument("--rings", action="store_true", help="Use sectional bowl convex hulls from Bowl016")
    cull = p.add_mutually_exclusive_group()
    cull.add_argument("--planes", action="store_true", help="Cull separated pairs including fingertip hulls")
    cull.add_argument("--filter", action="store_true", help="Cull separated bolt/nut hulls before GJK")
    p.add_argument(
        "--hull-lut", action="store_true", help="Enable hand support lookups on unchanged vertices"
    )
    p.add_argument("--certify", action="store_true", help="Prove convex separation before GJK fallback")
    p.add_argument("--broad", choices=["sap", "explicit", "nxn"], default="sap")
    p.add_argument("--hydro-routes", action="store_true", help="Remove empty ordinary mesh-mesh launches")
    p.add_argument("--compact", action="store_true", help="Reduce the mesh/table queue and launch grid")
    p.add_argument("--compact-hydro", action="store_true", help="Reduce hydroelastic work queue capacities")
    p.add_argument(
        "--refine", choices=["native", "ordered", "baked"], help="Compact SDF candidates by ordered scan"
    )
    p.add_argument("--grid", type=int, choices=[4096, 8192, 16384, 32768, 65536, 131072])
    p.add_argument(
        "--cache-patches",
        action="store_true",
        help="Cull hydroelastic Bowl016 cells. With --baked, optionally use --steps 6/8/9 or --reduction adaptive",
    )
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--steps", type=int, choices=range(1, 11), default=10)
    p.add_argument(
        "--fine-release",
        nargs="?",
        choices=("scheduled", "motion"),
        const="scheduled",
        default=False,
        help="Halve the physics step on a schedule or from descending bowls and low grasps",
    )
    p.add_argument("--refresh", type=int, default=1)
    p.add_argument(
        "--resident", action="store_true", help="Keep generalized state in MJWarp between substeps"
    )
    p.add_argument("--overlap", action="store_true", help="Overlap GPU collision with MJWarp free dynamics")
    p.add_argument(
        "--pipeline-dynamics",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Start the next substep's free dynamics while exporting the current state",
    )
    p.add_argument("--tree", action="store_true", help="Use baked tree elimination for both inertia solves")
    p.add_argument(
        "--early-implicit",
        action="store_true",
        help="Prepare the implicit inertia solve alongside the unconstrained acceleration",
    )
    p.add_argument(
        "--parallel-export", action="store_true", help="Export all hydroelastic winners in parallel"
    )
    p.add_argument(
        "--bake-jacobian", action="store_true", help="Precompute active columns by rigid body pair"
    )
    p.add_argument("--prefactor", action="store_true", help="Factor implicitfast while building constraints")
    p.add_argument("--split-table", action="store_true", help="Overlap table and hydroelastic narrow phases")
    p.add_argument(
        "--batch", action="store_true", help="Capture pinned readbacks and synchronize once per 5 ms tick"
    )
    p.add_argument("--capacity", type=int)
    p.add_argument("--jacobian", choices=["sparse", "dense"])
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument(
        "--ls-threads", type=int, choices=(32, 64, 128, 256), help="Threads per MJWarp line search"
    )
    p.add_argument(
        "--cone-threads",
        type=int,
        choices=(128, 256, 384, 512),
        help="Use one lane per sparse elliptic group in the Newton line search",
    )
    p.add_argument("--tile32", action="store_true", help="Use 32-by-32 tiles for the 87-DoF Newton solve")
    p.add_argument(
        "--branches",
        type=int,
        choices=(512, 1024),
        nargs="?",
        const=1024,
        help="Solve the 87-DoF Newton system using the hand and arm branches",
    )
    p.add_argument("--fuse-solver", action="store_true", help="Fuse sparse products and Newton assembly")
    p.add_argument("--contact-terms", action="store_true", help="Assemble force and curvature per contact")
    p.add_argument("--fold-iterations", action="store_true", help="Fuse the stop test with the 87-DoF solve")
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable periodic console formatting inside the control loop",
    )
    p.add_argument("--tolerance", type=float)
    p.add_argument("--reduction", choices=["off", "fixed", "adaptive", "stack"], default="off")
    a = p.parse_args(argv)
    if a.preset:
        defaults = preset(a.task, a.mode).split()
        fixed = a.preset == "fixed"
        if fixed:
            a.preset = "baked"
            if a.task == "bowls" and a.mode == "hydro":
                defaults.extend(["--cache-patches", "--pipeline-dynamics"])
            if a.task == "bowls" and a.mode == "convex":
                a.preset = "keep"
                defaults.append("--contact-terms")
        if a.preset in ("keep", "baked"):
            choices = {(10, "off")}
            if a.preset == "baked" and a.cache_patches and not fixed:
                choices.update({(6, "off"), (8, "off"), (9, "off"), (10, "adaptive")})
            if (a.steps, a.reduction) not in choices or a.fine_release or a.refresh != 1:
                p.error("Use --preset for a different step, collision frequency or extra reduction")
            defaults[defaults.index("--steps") + 1] = str(a.steps)
            if a.task == "bowls" and a.mode == "hydro":
                defaults.extend(["--branches", "--cone-threads", "384"])
                if a.preset == "keep" or not (a.neural or a.residual):
                    defaults.append("--alternate-warm")
            if a.preset == "baked":
                defaults.extend(["--early-implicit", "--bake-jacobian", "--contact-terms"])
                if a.mode == "hydro":
                    defaults.append("--parallel-export")
                    if a.task == "bowls":
                        defaults.append("--fold-iterations")
        elif a.preset == "fast":
            steps = {"bowls": 5, "l1": 6, "l2": 6}[a.task]
            if a.task == "bowls" and a.mode == "hydro":
                steps = 4
                defaults.extend(["--neural", "gate", "--reduction", "adaptive"])
            elif a.task == "l1" and a.mode == "hydro":
                steps = 5
            elif a.task == "l2" and a.mode == "hydro":
                defaults.extend(["--cone-threads", "128"])
            defaults[defaults.index("--steps") + 1] = str(steps)
        if (a.neural or a.fine_release or "--neural" in defaults) and "--residual" in defaults:
            defaults.remove("--residual")
        if a.prefactor and "--tree" in defaults:
            defaults.remove("--tree")
        a = p.parse_args([*defaults, *argv])
        a.preset = True
    if a.alternate_warm:
        if a.task != "bowls" or a.mode != "hydro" or a.neural:
            p.error("Alternating residuals require hydroelastic bowls without a network")
        a.residual = True
    if a.fine_release and (a.task != "bowls" or a.neural or a.residual or a.refresh != 1):
        p.error("Fine release requires bowls with native warm start and fresh collisions")
    if a.early_implicit and not a.tree:
        p.error("Early implicit integration needs the tree solve")
    if a.cache_patches and (a.task != "bowls" or a.mode != "hydro" or a.refine != "native" or a.refresh != 1):
        p.error("Region masks require native hydroelastic refinement and fresh collisions for Bowl016")
    if a.parallel_export and (a.refine != "native" or not a.compact_hydro):
        p.error("Parallel export needs native refinement and compact hydroelastic buffers")
    if a.bake_jacobian and not (a.tree and a.fuse_solver):
        p.error("Baked Jacobian paths need the fused sparse tree solver")
    if a.tree and a.prefactor:
        p.error("The fused tree solve includes implicitfast factorization")
    if a.prefactor or a.tree:
        a.overlap = True
    if a.overlap or a.fine_release:
        a.resident = True
    if getattr(a, "pipeline_dynamics", False) and not (a.overlap and a.batch and a.steps > 1):
        p.error("Pipelining needs multiple substeps in a single graph with --batch --overlap")
    if a.refresh < 1 or a.steps % a.refresh or a.iterations < 1:
        p.error("Use a positive collision interval dividing steps, and positive solver iterations")
    if a.task != "bowls" and a.seed != 3:
        p.error("Only the bowl layout uses a random seed")
    if a.fuse_solver and (a.jacobian == "dense" or (a.task == "l1" and a.jacobian != "sparse")):
        p.error("Fused Newton products require a sparse Jacobian")
    if a.fold_iterations:
        if a.cone_threads != 384 or a.branches != 1024 or a.task != "bowls" or not a.fuse_solver:
            p.error("Folded iterations require the bowl branch solve with 384 line search threads")
        a.contact_terms = True
    if a.contact_terms and not a.fuse_solver:
        p.error("Contact-wise assembly requires fused sparse Newton products")
    if a.cone_threads and not a.fuse_solver:
        p.error("Contact-wise line search requires fused sparse Newton assembly")
    if a.branches:
        if a.task != "bowls" or not a.fuse_solver:
            p.error("The branch solver requires 87 DoFs and fused sparse Newton assembly")
        a.tile32 = False
    if a.tile32 and a.task != "bowls":
        p.error("The 32-wide blocked solve requires the 96-wide padded bowl Hessian")
    if a.reduction != "off" and (a.task != "bowls" or a.mode != "hydro"):
        p.error("The bowl reducer requires hydroelastic bowls")
    if a.neural and (a.task != "bowls" or a.mode != "hydro" or a.steps < 3):
        p.error("The neural warm start requires hydroelastic bowls and at least 3 steps per period")
    if a.reduction == "fixed" and (a.refresh != 1 or a.capacity not in (768, None)):
        p.error("The fixed reducer requires a fresh contact list and capacity 768")
    if (a.swept or a.filter) and (a.mode != "convex" or a.task == "bowls"):
        p.error("Thread proxies and workpiece filtering apply only to convex assembly")
    if a.rings and (a.task != "bowls" or a.mode != "convex"):
        p.error("Sectional bowl proxies apply only to convex bowls")
    if (a.planes or a.certify or a.hull_lut) and a.mode != "convex":
        p.error("Separating planes, support lookups and GJK certificates require convex geometry")
    if a.certify and a.swept and a.broad == "explicit":
        p.error("Swept explicit pairs use a combined kernel. Use SAP or NXN to certify the GJK queue")
    if a.residual and a.steps < 2:
        p.error("Residual transport needs at least two steps per period")
    if a.compact and a.mode != "sdf" and (a.task == "l1" or not a.hydro_routes):
        p.error("Compact mesh queues require SDF or a table with hydro routes")
    if a.split_table and (not a.hydro_routes or a.task == "l1"):
        p.error("Table overlap requires a table and hydro routes")
    if (a.hydro_routes or a.grid or a.refine or a.compact_hydro) and a.mode != "hydro":
        p.error("Hydroelastic options require --mode hydro")
    if a.neural == "gate" and (a.steps, a.reduction) not in ((4, "adaptive"), (10, "off")):
        p.error("Use the gate at its training settings, 4 adaptive or 10 original substeps")
    if a.neural == "adaptive4" and (a.steps != 4 or a.reduction != "adaptive"):
        p.error("The adaptive4 model expects four substeps and adaptive reduction")
    if a.neural == "base" and (a.steps != 10 or a.reduction != "off"):
        p.error("The original model expects ten substeps and no secondary reduction")
    if a.capacity is not None and not 0 < a.capacity <= (768 if a.task == "bowls" else 512):
        p.error("Use a positive capacity up to the task's original contact limit")
    if a.tolerance is not None and not (0 < a.tolerance < np.inf):
        p.error("Solver tolerance must be finite and positive")
    return a


if __name__ == "__main__":
    a = parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    experiment(a)
