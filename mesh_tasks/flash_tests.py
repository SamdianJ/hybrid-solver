"""CPU regressions for external contacts, the learned-to-analytic switch and packaged weights."""

import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import newton as nt
import numpy as np
import warp as wp

import flash_run
from flash_hybrid import pack, vec5
from flash_native import native
from flash_staged import Servo, detect_risk, select_solver
from flash_warp import Streaming
from realtime import audit_table, compact_mesh
from run_sharpa import pipeline


@wp.kernel
def branch(out: wp.array[int], analytic: int):
    out[0] = analytic


class TestFlash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        wp.set_device("cpu")

    def test_frozen_fallback(self):
        with patch.object(flash_run, "OUT", Path("missing_experiment")):
            models = Streaming(flash_run.checkpoint("free.npz")), Servo(), Servo(True)
            for model in models:
                prediction = model.predict(*[wp.zeros((1, n), dtype=float) for n in (92, 87, 57, 87)])
                self.assertTrue(np.isfinite(prediction.numpy()).all())
                self.assertEqual(model.step.numpy()[0], 1)

    def test_guard(self):
        for dt in (0.0005, 0.00125):
            self.check_switch(dt)

    def check_switch(self, dt):
        n, a, b, state, mask = [wp.zeros(t, dtype=int) for t in (1, 384, 384, 2, 1)]
        x, p = [wp.zeros(t, dtype=float) for t in (228, 57)]
        n.numpy()[0] = 2
        a.numpy()[:2] = [52, 54]
        b.numpy()[:2] = [53, 55]

        output = wp.zeros(1, dtype=int)
        with wp.ScopedCapture(device="cpu") as capture:
            wp.launch(detect_risk, 384, inputs=[n, a, b, x, p, dt, state])
            wp.launch(select_solver, 1, inputs=[state, mask])
            wp.capture_if(
                mask,
                on_true=lambda: wp.launch(branch, 1, inputs=[output, 1]),
                on_false=lambda: wp.launch(branch, 1, inputs=[output, -1]),
            )

        def check(expected):
            wp.capture_launch(capture.graph)
            self.assertEqual(output.numpy()[0], 1 if expected else -1)

        check(False)
        a.numpy()[0] = 1
        check(True)
        a.numpy()[0] = 52
        for _ in range(round(0.3 / dt)):
            check(True)
        check(False)
        x.numpy()[210] = -4.51
        check(True)
        state.zero_()
        x.zero_()
        p.numpy()[34] = np.nan
        check(True)

    def test_external_contacts(self):
        xml = """<mujoco><option timestep="0.0005" integrator="implicitfast" cone="elliptic"/>
            <worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .09"><freejoint/>
            <geom type="sphere" size=".1" mass=".5"/></body><body pos=".9 0 .05">
            <joint name="j1" type="hinge" axis="0 1 0" limited="true" range="-1 1" damping=".03"/>
            <geom type="box" pos=".07 0 0" size=".05 .03 .052" mass=".4"/></body></worldbody>
            <actuator><position joint="j1" kp="8" kv="1"/></actuator></mujoco>"""
        ref, m = [mj.MjModel.from_xml_string(xml) for _ in range(2)]
        truth, d = mj.MjData(ref), mj.MjData(m)
        for mask in (m.geom_contype, m.geom_conaffinity, m.body_contype, m.body_conaffinity):
            mask.fill(0)
        lib = native()
        buf = np.empty((769, 32), "f")
        poses, twists = np.empty(14, "f"), np.empty(12, "f")
        audit = np.zeros(10, dtype=np.int64)
        ptr = m._address, d._address
        buffers = buf.ctypes.data, poses.ctypes.data, twists.ctypes.data, audit.ctypes.data
        for i in range(1000):
            truth.qpos[:] = d.qpos
            truth.qvel[:] = d.qvel
            truth.qacc_warmstart[:] = d.qacc_warmstart
            truth.xfrc_applied[1, 0] = d.xfrc_applied[1, 0] = 1.2
            truth.ctrl[0] = d.ctrl[0] = -0.3 if i < 500 else 0.3
            mj.mj_step(ref, truth)
            buf[0, :3] = [truth.ncon, truth.ncon, 768]
            for j, c in enumerate(truth.contact):
                buf[j + 1, :31] = np.r_[
                    c.dist,
                    c.includemargin,
                    c.dim,
                    c.geom,
                    c.pos,
                    c.frame,
                    c.friction,
                    c.solimp,
                    c.solref,
                    c.solreffriction,
                ]
            lib.prepare(*ptr)
            self.assertEqual(lib.finish(*ptr, *buffers), truth.ncon)
            self.assertEqual(d.nefc, truth.nefc)
            self.assertEqual(d.time, truth.time)
            np.testing.assert_allclose(truth.qpos, d.qpos, atol=2.0e-6)
            np.testing.assert_allclose(truth.qvel, d.qvel, atol=2.0e-6)
            np.testing.assert_allclose(truth.qacc_warmstart, d.qacc_warmstart, rtol=3.0e-5, atol=3.0e-4)
            np.testing.assert_allclose(truth.qfrc_constraint, d.qfrc_constraint, rtol=5.0e-5, atol=3.0e-4)
        self.assertEqual(audit[0], 1000)
        self.assertEqual(audit[2] + audit[3], 0)
        lib.prepare(*ptr)
        buf[0, 1] = 768
        self.assertLess(lib.finish(*ptr, *buffers), 0)

    def test_friction_transport(self):
        # Nonzero and distinct rolling, torsion and friction reference parameters.
        m = mj.MjModel.from_xml_string("""<mujoco><option integrator="implicitfast" cone="elliptic"/>
            <default><geom contype="0" conaffinity="0"/></default>
            <worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .09"><freejoint/>
            <geom type="sphere" size=".1" mass=".5"/></body></worldbody></mujoco>""")
        d = mj.MjData(m)
        friction = [0.72, 0.36, 0.04, 0.003, 0.002]
        reference = [0.018, 0.6]
        fields = [
            (1, int),
            (1, int),
            (37, int),
            (52, int),
            (100, float),
            (-0.01, float),
            (0, float),
            (6, int),
            ([0, 1], wp.vec2i),
            ([0, 0, 0], wp.vec3),
            ([[0, 0, 1], [1, 0, 0], [0, 1, 0]], wp.mat33),
            (friction, vec5),
            ([0.9, 0.95, 0.001, 0.5, 2], vec5),
            ([0.02, 1], wp.vec2),
            (reference, wp.vec2),
        ]
        packet = wp.zeros((513, 32), dtype=float)
        wp.launch(pack, 1, inputs=[wp.array([x], dtype=t) for x, t in fields] + [packet])
        self.assertEqual(packet.numpy()[1, 31], 1 + 64 * 37 + 52)
        lib = native()
        ptr = m._address, d._address
        poses, twists = np.empty(7, "f"), np.empty(6, "f")
        audit = np.zeros(10, dtype=np.int64)
        lib.prepare(*ptr)
        self.assertEqual(
            lib.finish(*ptr, packet.ptr, poses.ctypes.data, twists.ctypes.data, audit.ctypes.data), 1
        )
        self.assertEqual(d.nefc, 6)
        np.testing.assert_allclose(d.contact[0].friction, friction)
        np.testing.assert_allclose(d.contact[0].solreffriction, reference)

    def test_table_queue(self):
        b = nt.ModelBuilder()
        b.add_shape_box(-1, hx=0.2, hy=0.2, hz=0.05)
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.146), wp.quat_identity()))
        b.add_shape_mesh(body, mesh=nt.Mesh.create_sphere(0.1))
        model = b.finalize()
        samples = []
        for compact in (False, True):
            pipe, _, contacts, _, s, _ = pipeline(
                model, "convex", 768, broad_phase="explicit", compact=compact
            )
            narrow = pipe.narrow_phase
            self.assertEqual(narrow.max_triangle_pairs, 32768 if compact else 1000000)
            if compact:
                compact_mesh(narrow)
            pipe.collide(s, contacts)
            r = narrow.global_contact_reducer
            peaks = wp.zeros(13, dtype=int)
            wp.launch(
                audit_table,
                1,
                inputs=[r.contact_count, r.hashtable.active_slots, r.ht_insert_failures, peaks],
            )
            count = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(count, 0)
            self.assertEqual(peaks.numpy()[-1], 0)
            samples.append(sorted(map(tuple, contacts.rigid_contact_point0.numpy()[:count])))
        np.testing.assert_allclose(*samples)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    unittest.main()
