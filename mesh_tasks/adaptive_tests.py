"""Run on CPU with the same Warp version as the CUDA graph."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from adaptive_contact import reduced_conversion


class TestReduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        wp.set_device("cpu")

    def setUp(self):
        self.state = SimpleNamespace(
            body_q=wp.array([wp.transform_identity()] * 58, dtype=wp.transform),
            body_qd=wp.zeros(58, dtype=wp.spatial_vector),
        )
        self.model = SimpleNamespace(
            shape_count=58, shape_body=wp.array(range(58), dtype=int), body_com=wp.zeros(58, dtype=wp.vec3)
        )
        self.convert = reduced_conversion(lambda _, m, s, c: setattr(self, "out", c))

    def test_in_place_reduction_runs_last(self):
        from bowl_probe import Probe

        for forces in (False, True):
            probe = Probe(3, adaptive=not forces, forces=forces)
            self.assertEqual(probe.modes[-1], "reduce")
            self.assertEqual("stack" in probe.modes, forces)

    def contacts(self, pairs, normals=None):
        n = len(pairs)
        normal = np.array(normals if normals is not None else [[0, 0, 1]] * n)
        depth = 0.001 * (1 + np.arange(n)).reshape(-1, 1)
        p = np.stack((np.full(n, 0.05), 0.002 * (np.arange(n) + 1), np.zeros(n)), axis=1)
        self.c = SimpleNamespace(
            rigid_contact_max=n,
            rigid_contact_count=wp.array([n], dtype=int),
            contact_generation=wp.array([1], dtype=int),
            rigid_contact_shape0=wp.array([a for a, _ in pairs], dtype=int),
            rigid_contact_shape1=wp.array([b for _, b in pairs], dtype=int),
            rigid_contact_point0=wp.array(p + 0.5 * depth * normal, dtype=wp.vec3),
            rigid_contact_point1=wp.array(p - 0.5 * depth * normal, dtype=wp.vec3),
            rigid_contact_normal=wp.array(normal, dtype=wp.vec3),
            rigid_contact_stiffness=wp.array([1000.0] * n, dtype=float),
        )

    def apply(self, velocities=None, refresh=True):
        v = np.zeros((58, 6), np.float32)
        for i, twist in (velocities or {}).items():
            v[i] = twist
        self.state.body_qd.assign(v)
        if refresh:
            self.c.contact_generation.fill_(self.c.contact_generation.numpy()[0] + 1)
        self.convert(None, self.model, self.state, self.c)
        return np.sum(self.out.rigid_contact_shape0.numpy() >= 0)

    def test_balanced_wrench(self):
        self.contacts([(53, 54)] * 2, [[0.0, 0.0, 1.0], [0.0, 0.1, np.sqrt(0.99)]])
        self.assertEqual(self.apply(), 1)

        def wrench(c):
            active = c.rigid_contact_shape0.numpy() >= 0
            p, q = (x.numpy()[active] for x in (c.rigid_contact_point0, c.rigid_contact_point1))
            f = (p - q) * c.rigid_contact_stiffness.numpy()[active, None]
            return f.sum(axis=0), np.cross(0.5 * (p + q), f).sum(axis=0)

        np.testing.assert_allclose(wrench(self.c), wrench(self.out), atol=3e-6)
        np.testing.assert_array_equal(self.c.rigid_contact_shape0.numpy(), [53, 53])
        np.testing.assert_array_equal(self.c.rigid_contact_stiffness.numpy(), [1000, 1000])

    def test_impact_protects_stack_and_cache_expires(self):
        self.contacts([(53, 54)] * 2 + [(56, 57)] * 2)
        self.assertEqual(self.apply(), 2)
        self.assertEqual(self.apply({57: [0.0, 0.0, -0.4, 0.0, 0.0, 0.0]}, refresh=False), 2)
        self.assertEqual(self.apply({57: [0.0, 0.0, -0.4, 0.0, 0.0, 0.0]}), 4)
        self.assertEqual(self.apply({53: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}), 4)
        self.assertEqual(self.apply(), 2)
        self.convert.reuse(None, self.model, self.state, self.c)
        self.assertEqual(np.sum(self.out.rigid_contact_shape0.numpy() >= 0), 2)

    def test_finger_relative_speed_and_table(self):
        self.contacts([(3, 53)] * 2 + [(52, 53)] * 2)
        fast = [0.4, 0, 0, 0, 0, 0]
        self.assertEqual(self.apply({3: fast, 53: fast}), 3)
        self.assertEqual(self.apply({3: fast}), 4)
        self.assertEqual(self.apply({3: [0.0, 0.0, 0.0, 0.0, 0.0, 2.0]}), 4)

    def test_opposed_normals_and_order(self):
        self.contacts([(53, 54)] * 2 + [(56, 55), (55, 56)], [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertEqual(self.apply(), 4)

    def test_stack_only_keeps_every_finger_point(self):
        self.convert = reduced_conversion(lambda _, m, s, c: setattr(self, "out", c), keep_fingers=True)
        self.contacts([(3, 53)] * 2 + [(53, 54)] * 2)
        self.assertEqual(self.apply(), 3)
        np.testing.assert_array_equal(self.out.rigid_contact_shape0.numpy()[:2], [3, 3])


if __name__ == "__main__":
    unittest.main()
