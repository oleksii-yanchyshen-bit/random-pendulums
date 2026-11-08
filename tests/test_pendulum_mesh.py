import unittest

import matplotlib.pyplot as plt
import numpy as np

from elastic_previews import mechanical_energy
from elastic_scenes import ELASTIC_SCENES, pendulum_mesh_scene
from pendulum_mesh_previews import VARIANTS
from pendulum_system import _link_positions, animate_network, simulate_network


class PendulumMeshTests(unittest.TestCase):
    def test_mesh_corners_are_shared_chain_tips(self):
        params = pendulum_mesh_scene(rows=3, cols=4, links=(5, 7))
        self.assertEqual(len(params["chains"]), 12)
        self.assertEqual([i for i, ch in enumerate(params["chains"]) if ch["N"]], [0, 3])
        for corner, count in ((0, 5), (3, 7)):
            ch = params["chains"][corner]
            self.assertFalse(ch["free_pivot"])
            self.assertEqual(ch["masses"][-1], 0.32)
            attached = [c for c in params["connections"] if c["chain"] == corner]
            self.assertGreaterEqual(len(attached), 2)
            self.assertEqual({c["joint"] for c in attached}, {count})
        self.assertNotIn("pendulum_mesh", ELASTIC_SCENES)

    def test_initial_mesh_matches_pendulum_endpoints_and_drive_velocity(self):
        params = pendulum_mesh_scene(rows=3, cols=4, lengths=(3, 5), links=(4, 6),
                                     angles=(0.2, 0.3), drive_amplitude=0.4)
        result = simulate_network(**params, t_max=0.05, n_frames=3)
        endpoints = []
        for cd, angles, pivots in zip(result["chains"], result["angles"], result["pivots"]):
            x, y = _link_positions(angles, cd["l"], pivots)
            endpoints.append([x[-1, 0], y[-1, 0]])
        endpoints = np.array(endpoints)
        for row in range(3):
            for col in range(4):
                expected = (1 - col / 3) * endpoints[0] + col / 3 * endpoints[3] + [0, -row * 1.2]
                np.testing.assert_allclose(endpoints[row * 4 + col], expected, atol=1e-12)
        self.assertTrue(result["chains"][0]["driven"])
        self.assertFalse(result["chains"][3]["driven"])
        left_speed = 2 * np.pi * 0.28 * 0.4
        np.testing.assert_allclose(result["pivot_velocities"][0][:, 0], [left_speed, 0])
        np.testing.assert_allclose(result["pivot_velocities"][1][:, 0], [left_speed * 2 / 3, 0])

    def test_undamped_combined_system_conserves_energy(self):
        params = pendulum_mesh_scene(rows=2, cols=3, links=(3, 4),
                                     lengths=(2.5, 3), angles=(0.2, 0.3), d=0)
        result = simulate_network(**params, t_max=2, n_frames=60, rtol=1e-9, atol=1e-11)
        energy = mechanical_energy(result, params["g"])
        drift = np.max(np.abs(energy - energy[0])) / max(abs(energy[0]), 1)
        self.assertLess(drift, 1e-7)

    def test_mesh_pushes_back_on_the_pendulums(self):
        params = pendulum_mesh_scene(rows=2, cols=3, links=(3, 3))
        coupled = simulate_network(**params, t_max=1, n_frames=20)
        for spring in params["springs"]:
            spring["kappa"] = 0
        disconnected = simulate_network(**params, t_max=1, n_frames=20)
        self.assertGreater(np.max(np.abs(coupled["angles"][0] - disconnected["angles"][0])), 0.02)

    def test_all_preview_variants_integrate(self):
        for name, (_, options) in VARIANTS.items():
            with self.subTest(variant=name):
                params = pendulum_mesh_scene(**options, rng=np.random.default_rng(42))
                result = simulate_network(**params, t_max=0.2, n_frames=6)
                for key in ("angles", "pivots", "angular_velocities", "pivot_velocities"):
                    self.assertTrue(all(np.isfinite(a).all() for a in result[key]))

    def test_individual_stiffnesses_are_seeded_and_preserve_geometry(self):
        def build(seed):
            return pendulum_mesh_scene(stiffness_range=(10, 110), rng=np.random.default_rng(seed))

        a, b, other = build(42), build(42), build(43)
        stiffness = np.array([s["kappa"] for s in a["springs"]])
        self.assertTrue(np.all((stiffness >= 10) & (stiffness < 110)))
        self.assertEqual(len(np.unique(stiffness)), len(stiffness))
        np.testing.assert_array_equal(stiffness, [s["kappa"] for s in b["springs"]])
        self.assertFalse(np.array_equal(stiffness, [s["kappa"] for s in other["springs"]]))
        rng = np.random.default_rng(42)
        plain = pendulum_mesh_scene(rng=rng)
        self.assertEqual(rng.random(), np.random.default_rng(42).random())
        self.assertEqual(plain["connections"], a["connections"])
        self.assertEqual([s["rest_length"] for s in plain["springs"]],
                         [s["rest_length"] for s in a["springs"]])
        for original, randomized in zip(plain["chains"], a["chains"]):
            for key in original:
                np.testing.assert_array_equal(original[key], randomized[key])

    def test_random_stiffnesses_stay_constant_and_conserve_energy(self):
        params = pendulum_mesh_scene(rows=2, cols=3, links=(3, 3), d=0,
                                     stiffness_range=(10, 110), rng=np.random.default_rng(42))
        stiffness = [s["kappa"] for s in params["springs"]]
        result = simulate_network(**params, t_max=2, n_frames=60, rtol=1e-9, atol=1e-11)
        self.assertEqual(stiffness, [s["kappa"] for s in result["springs"]])
        energy = mechanical_energy(result, params["g"])
        self.assertLess(np.max(np.abs(energy - energy[0])) / max(abs(energy[0]), 1), 1e-7)

    def test_optional_spring_widths_match_stiffness(self):
        params = pendulum_mesh_scene(rows=2, cols=3, links=(3, 3),
                                     stiffness_range=(10, 110), rng=np.random.default_rng(42))
        stiffness = np.array([s["kappa"] for s in params["springs"]])
        result = simulate_network(**params, t_max=0.1, n_frames=3)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                fig, animation, _ = animate_network(
                    result, dpi=30, figsize=6, energy_color=False,
                    trails=False, show_date=False, spring_width_by_stiffness=enabled,
                )
                try:
                    animation._func(2)
                    fig.canvas.draw()
                    widths = [line.get_linewidth() for line in fig.axes[0].lines
                              if len(line.get_xdata()) > 10]
                    expected = (0.8 + 2.2 * (stiffness - stiffness.min()) / np.ptp(stiffness)
                                if enabled else np.full(len(stiffness), 1.8))
                    np.testing.assert_allclose(widths, expected)
                    labels = [label.get_text() for label in fig.axes[0].get_legend().get_texts()]
                    self.assertEqual("stiffer spring" in labels, enabled)
                finally:
                    plt.close(fig)

    def test_hybrid_legend_describes_both_masses_and_tips(self):
        result = simulate_network(**pendulum_mesh_scene(rows=2, cols=3, links=(3, 3)),
                                  t_max=0.1, n_frames=3)
        fig, animation, _ = animate_network(result, dpi=30, figsize=6,
                                           energy_color=False, trails=False, show_date=False)
        try:
            animation._func(2)
            fig.canvas.draw()
            labels = [label.get_text() for label in fig.axes[0].get_legend().get_texts()]
            self.assertIn("mass / chain tip", labels)
        finally:
            plt.close(fig)

    def test_invalid_parameters_rejected(self):
        for options in ({"rows": 1}, {"cols": 2.5}, {"links": (2, 0)},
                        {"lengths": (2, -1)}, {"angles": (0, float("nan"))},
                        {"stiffness": 0}, {"node_mass": -1}, {"drive_amplitude": -1},
                        {"stiffness_range": (0, 10)}, {"stiffness_range": (10, 1)},
                        {"stiffness_range": (10, 10)}, {"stiffness_range": (1,)},
                        {"stiffness_range": (1, float("nan"))},
                        {"stiffness_range": (1, float("inf"))}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                pendulum_mesh_scene(**options)


if __name__ == "__main__":
    unittest.main()
