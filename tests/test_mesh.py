import unittest
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
from elastic_scenes import MESH_TOP, mesh_scene
from pendulum_system import animate_network, simulate_network


def support_kinds(params):
    return "".join("m" if "pivot_drive" in c else "f" if c.get("free_pivot") is False else "-"
                   for c in params["chains"][:4])


class MeshSceneTests(unittest.TestCase):
    def test_four_supports_on_top_and_the_rest_free(self):
        for seed in range(20):
            params = mesh_scene(np.random.default_rng(seed))
            with self.subTest(seed=seed):
                kinds = support_kinds(params)
                self.assertRegex(kinds, r"^[mf]{4}$")
                self.assertIn("m", kinds)                       # never all fixed
                tops = np.array([c["pivot"] for c in params["chains"][:4]])
                self.assertTrue(np.allclose(tops[:, 1], MESH_TOP))
                self.assertTrue(np.all(np.diff(tops[:, 0]) > 0))  # left to right
                self.assertTrue(all(c.get("free_pivot") is not False
                                    for c in params["chains"][4:]))
                self.assertGreater(len(params["chains"]), 85)
                self.assertIsNotNone(params["repulsion"])

    def test_supports_can_be_forced_and_are_validated(self):
        for kinds in ("mmmm", "fmmf", "mfff", "ffff"):
            self.assertEqual(support_kinds(mesh_scene(np.random.default_rng(1), supports=kinds)),
                             kinds)
        for bad in ("mmm", "mmxm"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "supports"):
                mesh_scene(np.random.default_rng(1), supports=bad)

    def test_grid_nodes_form_a_regular_block(self):
        params = mesh_scene(np.random.default_rng(4))
        grid = np.array([c["pivot"] for c in params["chains"] if c.get("grid")])
        xs, ys = np.unique(grid[:, 0].round(9)), np.unique(grid[:, 1].round(9))
        self.assertEqual(len(grid), len(xs) * len(ys))
        self.assertGreaterEqual(min(len(xs), len(ys)), 4)

    def test_springs_start_at_rest_and_supports_in_place(self):
        params = mesh_scene(np.random.default_rng(2), supports="mmmm")
        pts = np.array([c["pivot"] for c in params["chains"]])
        for index, spring in enumerate(params["springs"]):
            a, b = (c["chain"] for c in params["connections"] if c["spring"] == index)
            self.assertAlmostEqual(np.hypot(*(pts[a] - pts[b])), spring["rest_length"])
        result = simulate_network(**params, t_max=0.1, n_frames=2)
        np.testing.assert_allclose(np.stack(result["pivots"])[:4, :, 0], pts[:4], atol=1e-12)

    def test_mesh_hangs_without_tangling(self):
        params = mesh_scene(np.random.default_rng(3))
        result = simulate_network(**params, t_max=4, n_frames=40)
        P = np.stack(result["pivots"])
        self.assertTrue(np.isfinite(P).all())
        self.assertLess(P[4:, 1, -1].mean(), P[4:, 1, 0].mean())   # it sags

    def test_render_marks_grid_nodes_in_the_legend(self):
        params = mesh_scene(np.random.default_rng(5))
        result = simulate_network(**params, t_max=0.1, n_frames=2)
        fig, animation, _ = animate_network(result, dpi=30, figsize=6, show_date=False,
                                            **gen._node_style(params))
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        self.assertIn("grid node", labels)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_title_names_moving_and_fixed_supports(self):
        params = mesh_scene(np.random.default_rng(1), supports="fmmf")
        self.assertEqual(gen.scene_title("mesh", params),
                         f"Suspended elastic mesh\n{len(params['chains'])} nodes | "
                         "2 moving, 2 fixed supports")
        params = mesh_scene(np.random.default_rng(1), supports="mmmm")
        self.assertTrue(gen.scene_title("mesh", params).endswith("| 4 moving supports"))
        params = mesh_scene(np.random.default_rng(1), supports="mmmf")
        self.assertTrue(gen.scene_title("mesh", params).endswith("| 3 moving, 1 fixed supports"))


if __name__ == "__main__":
    unittest.main()
