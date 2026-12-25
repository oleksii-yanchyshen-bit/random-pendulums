import unittest

import numpy as np
import matplotlib.pyplot as plt

from elastic_scenes import RING_SHAPES
from elastic_previews import mechanical_energy, mesh_scene, ring_scene, pendulum_ring_scene
from pendulum_system import _spring_forces, animate_network, simulate_network


class ElasticTests(unittest.TestCase):
    def test_hooke_force_stretches_compresses_and_balances(self):
        for distance, expected in ((3.0, 4.0), (2.0, 0.0), (1.0, -4.0)):
            force = _spring_forces(np.array([[0., 0.], [distance, 0.]]), 4, 2)
            np.testing.assert_allclose(force, [[expected, 0], [-expected, 0]], atol=1e-12)

    def test_pairwise_force_matches_potential_gradient(self):
        points = np.array([[0.1, -0.4], [0.7, 1.2], [2.3, -0.5]])
        k, rest = 3.5, 1.4

        def potential(p):
            return sum(0.5 * k * (np.sqrt(np.sum((p[i] - p[j]) ** 2)
                                         + (1e-9 * rest) ** 2) - rest) ** 2
                       for i in range(len(p)) for j in range(i + 1, len(p)))

        expected = np.empty_like(points)
        for i in range(len(points)):
            for axis in (0, 1):
                plus, minus = points.copy(), points.copy()
                plus[i, axis] += 1e-6
                minus[i, axis] -= 1e-6
                expected[i, axis] = -(potential(plus) - potential(minus)) / 2e-6
        actual = _spring_forces(points, k, rest)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-12)
        self.assertTrue(np.isfinite(_spring_forces(np.zeros((2, 2)), k, rest)).all())

    def test_zero_rest_length_preserves_centroid_force(self):
        points = np.array([[1., 3.], [-2., 0.], [3., -4.]])
        expected = -2.5 * (3 * points - points.sum(axis=0))
        np.testing.assert_array_equal(_spring_forces(points, 2.5, 0), expected)

    def test_ring_conserves_energy_and_momentum_without_damping(self):
        params = ring_scene()
        params["d"] = 0
        result = simulate_network(**params, t_max=4, n_frames=120, rtol=1e-9, atol=1e-11)
        energy = mechanical_energy(result, g=0)
        self.assertLess(np.max(np.abs(energy - energy[0])) / abs(energy[0]), 1e-7)
        momentum = sum(cd["pivot_mass"] * vel for cd, vel in
                       zip(result["chains"], result["pivot_velocities"]))
        np.testing.assert_allclose(momentum, np.broadcast_to(momentum[:, :1], momentum.shape),
                                   atol=1e-9, rtol=0)

    def test_every_ring_shape_stays_whole_and_in_the_picture(self):
        for shape in RING_SHAPES:
            with self.subTest(shape=shape):
                params = ring_scene(np.random.default_rng(3), shape=shape)
                self.assertEqual(params["chains"][0]["shape"], shape)
                joined = {0}
                pairs = [(a["chain"], b["chain"]) for a, b in zip(params["connections"][::2], params["connections"][1::2])]
                for _ in params["chains"]:
                    joined |= {n for pair in pairs if joined & set(pair) for n in pair}
                self.assertEqual(len(joined), len(params["chains"]))
                self.assertEqual(len({frozenset(p) for p in pairs}), len(pairs))
                points = np.array(simulate_network(**params, t_max=5, n_frames=60)["pivots"])
                self.assertLess(np.abs(points).max(), 7)

    def test_two_springs_on_one_chain_joint_conserve_energy(self):
        params = dict(
            chains=[{"N": 2, "pivot": (0, 0), "alpha0": 0.3, "omega0": 0.4,
                     "l": 0.8, "masses": [0.4, 0.8]},
                    {"N": 0, "pivot": (-1.5, -1), "free_pivot": False},
                    {"N": 0, "pivot": (1.5, -1), "free_pivot": False}],
            springs=[{"kappa": 7, "rest_length": 1.2},
                     {"kappa": 9, "rest_length": 1.3}],
            connections=[{"chain": 0, "joint": 2, "spring": 0},
                         {"chain": 1, "joint": 0, "spring": 0},
                         {"chain": 0, "joint": 2, "spring": 1},
                         {"chain": 2, "joint": 0, "spring": 1}],
            d=0, g=9.8,
        )
        result = simulate_network(**params, t_max=3, n_frames=100, rtol=1e-9, atol=1e-11)
        energy = mechanical_energy(result, params["g"])
        self.assertLess(np.max(np.abs(energy - energy[0])) / max(abs(energy[0]), 1), 1e-7)

    def test_driven_mesh_support_follows_requested_path(self):
        params = mesh_scene(supports="mffm")
        result = simulate_network(**params, t_max=0.25, n_frames=8)
        for i in (0, 3):
            spec = params["chains"][i]["pivot_drive"]
            expected = np.asarray(spec["centre"])[:, None] + np.asarray(spec["amp"])[:, None] * np.sin(
                2 * np.pi * np.asarray(spec["freq"])[:, None] * result["t"]
                + np.asarray(spec["phase"])[:, None])
            np.testing.assert_allclose(result["pivots"][i], expected, atol=1e-12)
        for i in (1, 2):
            np.testing.assert_allclose(
                result["pivots"][i],
                np.repeat(np.array(params["chains"][i]["pivot"])[:, None], 8, axis=1))

    def test_point_and_chain_scenes_render_finite_springs(self):
        for build in (ring_scene, pendulum_ring_scene):
            with self.subTest(scene=build.__name__):
                result = simulate_network(**build(), t_max=0.15, n_frames=4)
                fig, animation, _ = animate_network(result, dpi=30, figsize=6, show_date=False)
                try:
                    animation._func(3)
                    fig.canvas.draw()
                    self.assertTrue(any(len(line.get_xdata()) > 10 for line in fig.axes[0].lines))
                finally:
                    plt.close(fig)

    def test_invalid_rest_lengths_and_duplicate_connections_rejected(self):
        for rest in (-1, float("nan"), float("inf")):
            params = ring_scene()
            params["springs"][0]["rest_length"] = rest
            with self.assertRaisesRegex(ValueError, "rest_length"):
                simulate_network(**params)
        params = ring_scene()
        params["connections"].append(params["connections"][0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            simulate_network(**params)


if __name__ == "__main__":
    unittest.main()
