"""Interleave reducer and warm-start timings at the same 0.5 ms Hydroelastic bowl states."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import constraint, solver

import run_bowls
from adaptive_contact import reduced_conversion
from check_bowls import assess, scene
from neural_gate import GatedStart
from neural_probe import Probe
from neural_start import AlternatingStart, ResidualStart
from realtime import ROOT, tiled_solve
from sparse_fused import fused

NAMES = ("native", "adaptive", "neural", "gate", "residual", "alternating", "repeat")


class Methods(Probe):
    batch = True

    def __init__(self, reverse):
        super().__init__()
        self.reverse = reverse
        self.guesses = {
            "neural": self.model,
            "gate": GatedStart(10),
            "residual": ResidualStart(10),
            "alternating": AlternatingStart(10),
        }
        self.counts = []
        self.samples = []

    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        np.testing.assert_array_equal(engine.mjc_dof_to_newton_dof.numpy()[0], np.arange(87))
        np.testing.assert_array_equal(engine.mj_model.jnt_dofadr[-5:], np.arange(57, 87, 6))
        self.full = type(engine)._convert_contacts_to_mjwarp
        self.reduce = reduced_conversion(self.full)

        def remember(model, src, pts):
            self.inputs = engine, model, src, pts
            self.full(*self.inputs)

        with patch.object(engine, "_convert_contacts_to_mjwarp", remember):
            super().prepare(pipe, engine, contacts, ctrl, s, t)

    def solve(self, m, d):
        m.block_dim.linesearch_iterative = 128
        warm = wp.clone(d.qacc_warmstart)
        with tiled_solve(m), fused(m):
            if not self.sampling:
                # Advance all histories with the same original solution, even between probes.
                for guess in self.guesses.values():
                    guess(d)
                    wp.copy(d.qacc_warmstart, warm)
                self.original(m, d)
                return

            # Alternate forward and reverse order on consecutive sampled steps.
            reverse = bool(self.records) != self.reverse
            order = ("native", *NAMES[-2:0:-1], "repeat") if reverse else NAMES
            for name in order:
                wp.copy(d.qacc_warmstart, warm)
                self.inputs[0]._invalidate_contact_fast_path()
                self.mark()
                (self.reduce if name == "adaptive" else self.full)(*self.inputs)
                constraint.make_constraint(m, d)
                if name in self.guesses:
                    self.guesses[name](d)
                self.original(m, d)
                self.mark()
                self.records.append((wp.clone(d.solver_niter), wp.clone(d.qfrc_constraint)))
                self.counts.append(wp.clone(d.nacon))
            # Only the final full-contact native solution reaches the integrator.

    def end(self):
        if self.tick % 6 == 0:
            self.samples.append([int(n.numpy()[0]) for n in self.counts])
        super().end()


def report(probe):
    for guess in probe.guesses.values():
        assert np.all(guess.tick.numpy() == probe.tick * probe.period)
    keep = np.array(probe.steps) >= 300
    us, nit, forces, contacts = [
        np.asarray(a).reshape(len(keep), len(NAMES), -1)[keep] for a in (*zip(*probe.data), probe.samples)
    ]
    flip = slice(0 if probe.reverse else 1, None, 2)
    for x in (us, nit, forces, contacts):
        x[flip, 1:-1] = x[flip, -2:0:-1].copy()
        assert np.isfinite(x).all()
    assert nit.max() < 30 and np.all(contacts[:, 2:] == contacts[:, :1])
    assert np.all(contacts[:, 1] <= contacts[:, 0]) and us.min() > 0
    phase = np.array(probe.steps)[keep] % 12000
    release = (phase >= 10600) & (phase < 11600)
    np.savez_compressed(
        run_bowls.OUT / "samples.npz",
        steps=np.array(probe.steps)[keep],
        names=NAMES,
        us=us[..., 0],
        iterations=nit[..., 0],
        contacts=contacts[..., 0],
        forces=forces,
        release=release,
    )
    return summarize(run_bowls.OUT)


def summarize(folder):
    with np.load(folder / "samples.npz") as samples:
        np.testing.assert_array_equal(samples["names"], NAMES)
        us, nit, forces, contacts = (samples[k] for k in ("us", "iterations", "forces", "contacts"))
        release = samples["release"]
        phase = samples["steps"] % 12000
    ref = (us[:, :1] + us[:, -1:]) / 2
    force = (forces[:, :, 57:] - forces[:, :1, 57:]).reshape(len(us), len(NAMES), 5, 6)
    diffs = np.linalg.norm(force[..., :3], axis=-1)
    carry = (phase >= 6640) & (phase < 9720)
    fingers = forces[:, :, np.r_[10:30, 37:57]].astype(float)
    torque = fingers - fingers[:, :1]
    result = {
        "samples": len(us),
        "release": int(release.sum()),
        "carry": int(carry.sum()),
        "native_finger_rms_nm": float(np.sqrt(np.mean(fingers[:, 0] ** 2))),
        "passed": assess(scene(), folder / "hydro.npz")["passed"],
    }
    for i, name in enumerate(NAMES):
        result[name] = {
            "us": float(us[:, i].mean()),
            "median_us": float(np.median(us[:, i])),
            "paired_median_ratio": float(np.median(us[:, i] / ref[:, 0])),
            "iterations": float(nit[:, i].mean()),
            "contacts": float(contacts[:, i].mean()),
            "force_rms_n": float(np.sqrt(np.mean(diffs[:, i] ** 2))),
            "release_force_rms_n": float(np.sqrt(np.mean(diffs[release, i] ** 2))),
            "finger_rms_nm": float(np.sqrt(np.mean(torque[:, i] ** 2))),
            "carry_finger_rms_nm": float(np.sqrt(np.mean(torque[carry, i] ** 2))),
        }
    return result


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true", help="Swap the candidate orders on each pair")
    probe = Methods(parser.parse_args().reverse)
    name = "methods_reverse" if probe.reverse else "methods"
    run_bowls.OUT = ROOT / "results/streams" / name
    run_bowls.OUT.mkdir(exist_ok=True, parents=True)
    with patch.object(solver, "solve", probe.solve):
        run_bowls.run("hydro", 4, False, 3, profile=probe)
    summary = report(probe)
    (ROOT / f"realtime/{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
