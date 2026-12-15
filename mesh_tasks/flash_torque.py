"""Log every accepted FlashNeRD step, then replay free dynamics on the same inputs.

Run with --steps 4 or --steps 10. This is an accuracy probe, not a timing run.
"""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import flash_overlap as flash
from tree_inertia import tree_solve


@wp.kernel
def save_step(
    count: wp.array[int],
    q: wp.array2d[float],
    v: wp.array2d[float],
    ctrl: wp.array2d[float],
    applied: wp.array2d[float],
    external: wp.array2d[wp.spatial_vector],
    acc: wp.array2d[float],
    force: wp.array2d[float],
    rows: wp.array3d[float],
    mask: wp.array[int],
):
    j = wp.tid()
    t = count[0]  # monitor() advances this after integration.
    if j == 0:
        wp.atomic_max(mask, t, 1)
    if j < 75 and wp.dot(external[0, j], external[0, j]) != 0.0:
        wp.atomic_max(mask, t, 2)
    rows[t, 0, j] = q[0, j]
    if j < 87:
        rows[t, 1, j] = v[0, j]
        rows[t, 3, j] = applied[0, j]
        rows[t, 4, j] = acc[0, j]
        rows[t, 5, j] = force[0, j]
    if j < 57:
        rows[t, 2, j] = ctrl[0, j]


@wp.kernel
def save_implicit(
    count: wp.array[int],
    projected: wp.array2d[float],
    rhs: wp.array2d[float],
    prediction_graph: int,
    graph: wp.array[int],
    values: wp.array3d[float],
):
    j, t = wp.tid(), count[0]
    values[t, 0, j] = projected[0, j]
    values[t, 1, j] = rhs[0, j]
    if j == 0:
        graph[t] = 1 + prediction_graph


def check_implicit(graph, values, mask, info, out):
    assert np.isin(graph, (1, 2)).all() and np.all(graph[mask > 0] == 2)
    assert (graph == 1).sum() == info["skipped_inference_steps"]
    resumed = np.flatnonzero(np.diff(graph) == 1) + 1
    guard = 60 * info["args"]["steps"] + 3
    assert len(resumed) == info["resumes"]
    assert all(not mask[i : i + guard].any() for i in resumed)
    lhs, rhs = values.astype(float).transpose(1, 0, 2)
    error = np.linalg.norm(lhs - rhs, axis=1)
    scale = np.linalg.norm(rhs, axis=1)
    relative = error / np.maximum(scale, 1e-12)
    assert np.isfinite(relative).all() and relative.max() < 1e-4
    np.savez_compressed(out / "implicit.npz", graph=graph, error=error, scale=scale)
    result = {}
    for label, ix in (
        ("accepted", mask > 0),
        ("fallback", (graph == 2) & (mask == 0)),
        ("physics", graph == 1),
        ("resumed_first_step", resumed),
    ):
        r = relative[ix]
        result[label] = {"steps": len(r), "p99": float(np.percentile(r, 99)), "maximum": float(r.max())}
    return result


@wp.kernel
def restore(
    i: wp.array[int],
    rows: wp.array3d[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    ctrl: wp.array2d[float],
    applied: wp.array2d[float],
    pred: wp.array2d[float],
):
    j = wp.tid()
    t = i[0]
    q[0, j] = rows[t, 0, j]
    if j < 87:
        v[0, j] = rows[t, 1, j]
        applied[0, j] = rows[t, 3, j]
        pred[0, j] = rows[t, 4, j]
    if j < 57:
        ctrl[0, j] = rows[t, 2, j]


@wp.kernel
def record(
    i: wp.array[int],
    smooth: wp.array2d[float],
    actuator: wp.array2d[float],
    passive: wp.array2d[float],
    bias: wp.array2d[float],
    acc: wp.array2d[float],
    m_pred: wp.array2d[float],
    m_exact: wp.array2d[float],
    out: wp.array3d[float],
):
    j = wp.tid()
    t = i[0]
    out[t, 0, j] = smooth[0, j]
    out[t, 1, j] = actuator[0, j]
    out[t, 2, j] = passive[0, j]
    out[t, 3, j] = bias[0, j]
    out[t, 4, j] = acc[0, j]
    out[t, 5, j] = m_pred[0, j]
    out[t, 6, j] = m_exact[0, j]


def replay(trial, engine, samples):
    # The measured rollout is already finished and saved. Do not integrate or solve contacts here.
    m, d = engine.mjw_model, engine.mjw_data
    rows = wp.array(samples, dtype=float)
    out = wp.empty((len(samples), 7, 87), dtype=float)
    pred, m_pred, m_exact = [wp.empty_like(d.qacc_smooth) for _ in range(3)]
    i = wp.zeros(1, dtype=int)
    d.xfrc_applied.zero_()
    with (
        engine._scoped_mujoco_warp_execution(),
        tree_solve(m, trial.tree_schedule),
        wp.ScopedCapture() as cap,
    ):
        wp.launch(restore, 92, inputs=[i, rows, d.qpos, d.qvel, d.ctrl, d.qfrc_applied, pred])
        f = flash.rt.forward
        f.fwd_kinematics(m, d)
        flash.rt.smooth.crb(m, d)
        flash.rt.smooth.transmission(m, d)
        f.fwd_velocity(m, d)
        f.fwd_actuation(m, d)
        f.fwd_acceleration(m, d, factorize=True)
        flash.mjw.mul_m(m, d, m_pred, pred)
        flash.mjw.mul_m(m, d, m_exact, d.qacc_smooth)
        wp.launch(
            record,
            87,
            inputs=[
                i,
                d.qfrc_smooth,
                d.qfrc_actuator,
                d.qfrc_passive,
                d.qfrc_bias,
                d.qacc_smooth,
                m_pred,
                m_exact,
                out,
            ],
        )
    for t in range(len(samples)):
        i.fill_(t)
        wp.capture_launch(cap.graph)
    return out.numpy()


def stats(x):
    p95, p99 = np.percentile(np.abs(x), [95, 99])
    return {
        "rms": float(np.sqrt(np.mean(x**2))),
        "p95_abs": float(p95),
        "p99_abs": float(p99),
        "max_abs": float(np.max(np.abs(x))),
    }


def analyze(samples, exact, steps, limits, names, out):
    assert np.isfinite(samples).all() and np.isfinite(exact).all() and not samples[:, 3, 57:].any()
    native, actuator, passive, bias, acc, m_pred, m_exact = exact.astype(float).transpose(1, 0, 2)
    predicted = samples[:, 5, :87].astype(float)
    # With zero Cartesian wrench, smooth = passive - bias + actuator + applied.
    offset = bias - passive - samples[:, 3, :87]
    check = native + offset - actuator
    np.testing.assert_allclose(check, 0, atol=1e-4)
    np.testing.assert_allclose(m_pred, predicted, rtol=2e-5, atol=5e-4)
    np.testing.assert_allclose(m_exact, native, rtol=2e-5, atol=5e-4)
    tau = (predicted + offset)[:, :57]
    lo, hi = limits.T
    assert (lo < 0).all() and (hi > 0).all()

    def excess(t):
        return np.maximum(0, np.maximum(lo - t, t - hi))

    native_excess = excess(actuator[:, :57])
    assert native_excess.max() <= 1e-5
    over = excess(tau)
    hit = over > 0.001  # 1 mNm absolute tolerance, report raw excess as well.
    ratio = np.maximum(tau / hi, tau / lo)
    row, j = np.unravel_index(over.argmax() if over.max() else ratio.argmax(), over.shape)
    bowls = (samples[:, 4, 57:87] - acc[:, 57:]).reshape(-1, 6)
    np.savez(
        out / "torque.npz",
        step=steps,
        joint=names,
        range_nm=limits,
        predicted_nm=tau,
        native_nm=actuator[:, :57],
        predicted_smooth=predicted,
        native_smooth=native,
        qpos=samples[:, 0],
        qvel=samples[:, 1, :87],
        ctrl=samples[:, 2, :57],
        qfrc_applied=samples[:, 3, :87],
        predicted_acc=samples[:, 4, :87],
        native_acc=exact[:, 4],
    )
    return {
        "native_inverse_error_nm": stats(check[:, :57]),
        "native_peak_excess_nm": float(native_excess.max()),
        "native_Ma_error_nm": stats((m_exact - native)[:, :57]),
        "predicted_Ma_error_nm": stats((m_pred - predicted)[:, :57]),
        "torque_error_nm": stats(tau - actuator[:, :57]),
        "robot_acc_error_rad_s2": stats(samples[:, 4, :57] - acc[:, :57]),
        "bowl_linear_acc_error_m_s2": stats(bowls[:, :3]),
        "bowl_angular_acc_error_rad_s2": stats(bowls[:, 3:]),
        "above_1mNm_steps": int(hit.any(1).sum()),
        "above_1mNm_step_fraction": float(hit.any(1).mean()),
        "above_1mNm_joint_samples": int(hit.sum()),
        "above_1mNm_joint_sample_fraction": float(hit.mean()),
        "above_one_percent_steps": int((ratio > 1.01).any(1).sum()),
        "max_limit_ratio": float(ratio.max()),
        "peak_excess_nm": float(over.max()),
        "peak_joint": names[j],
        "peak_step": int(steps[row]),
        "peak_predicted_nm": float(tau[row, j]),
        "peak_native_nm": float(actuator[row, j]),
        "peak_range_nm": limits[j].tolist(),
        "hits_by_joint": dict(zip(names, hit.sum(0).tolist(), strict=True)),
    }


def run(args):
    if args.baked:
        args.trial += "_baked"
    base = flash.rt.ROOT / "results/streams"
    total = round((4 * flash.rt.run_bowls.CYCLE + 0.6) / flash.rt.PERIOD) * args.steps
    rows = wp.zeros((total, 6, 92), dtype=float)
    mask = wp.zeros(total, dtype=int)
    capture, mul_m = flash.Overlap.capture, flash.mjw.mul_m
    trial = engine = None
    advance = flash.rt.forward._advance
    if args.baked:
        graph = wp.zeros(total, dtype=int)
        values = wp.empty((total, 2, 87), dtype=float)

    def observe_advance(m, d, x):
        # Independently form the stock implicitfast matrix at the actual integration point.
        matrix, lhs = wp.empty_like(d.M), wp.empty_like(x)
        flash.rt.forward.derivative.deriv_smooth_vel(m, d, matrix)
        mul_m(m, d, lhs, x, M=matrix)
        wp.launch(
            save_implicit,
            m.nv,
            inputs=[trial.counters, lhs, d.efc.Ma, int(trial.prepared), graph, values],
        )
        advance(m, d, x)

    def tap(m, d, force, acc):
        mul_m(m, d, force, acc)
        wp.launch(
            save_step,
            92,
            inputs=[
                trial.counters,
                d.qpos,
                d.qvel,
                d.ctrl,
                d.qfrc_applied,
                d.xfrc_applied,
                acc,
                force,
                rows,
                mask,
            ],
        )

    def observe(self, *parts):
        nonlocal trial, engine
        trial = self
        result = capture(self, *parts)
        engine = result[1]
        return result

    # Replace only the learned call site's module reference. No changes to MJWarp itself.
    with (
        patch.object(flash, "OUT", base),
        patch.object(flash.rt.forward, "_advance", observe_advance if args.baked else advance),
        patch.object(flash.Overlap, "capture", observe),
        patch.object(flash, "mjw", SimpleNamespace(mul_m=tap)),
    ):
        flash.run(args)
    variant = "adaptive4" if args.steps == 4 else "full10"
    out = base / args.trial / "overlap" / variant / "bowls/hydro" / str(args.seed)
    info = json.loads((out / "metrics.json").read_text())
    flags = mask.numpy()
    ids = np.flatnonzero(flags)
    assert flags.max() == 1 and len(ids) == total - info["analytical_steps"]
    assert info["valid"] and total == info["steps"] == info["collision_updates"]
    samples = rows.numpy()[ids]
    m = engine.mjw_model
    joint = m.dof_jntid.numpy()[:57]
    assert m.jnt_actfrclimited.numpy()[joint].all() and len(np.unique(joint)) == 57
    limits = m.jnt_actfrcrange.numpy()[0, joint]
    names = [engine.mj_model.joint(int(j)).name or f"joint_{j}" for j in joint]
    report = analyze(samples, replay(trial, engine, samples), ids, limits, names, out)
    report.update(
        steps=total,
        accepted=len(ids),
        seed=args.seed,
        dt_ms=info["dt_ms"],
        scope="Torque covers accepted pre-contact free dynamics only. Step indices start at zero.",
        equivalent_torque="M @ qacc_smooth + qfrc_bias - qfrc_passive - qfrc_applied",
        task_passed=info["passed"],
        timing_valid=False,
        zero_external_wrench=True,
    )
    if args.baked:
        report["implicit_relative_residual"] = check_implicit(graph.numpy(), values.numpy(), flags, info, out)
    suffix = "_baked" if args.baked else ""
    dest = flash.rt.ROOT / f"realtime/torque{suffix}_{args.steps}_{args.seed}.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(dest, json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=(4, 10), required=True)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--baked", action="store_true")
    parser.set_defaults(trial="flash_torque", preset=True)
    options = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(options)
