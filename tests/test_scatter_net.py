import unittest
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
from elastic_scenes import net_normal_modes, scatter_net_scene
from pendulum_system import simulate_network


def supports(params):
    driven = [i for i, ch in enumerate(params["chains"]) if "pivot_drive" in ch]
    fixed = [i for i, ch in enumerate(params["chains"])
             if ch.get("free_pivot") is False and "pivot_drive" not in ch]
    return driven, fixed


class ScatterNetTests(unittest.TestCase):
    def test_net_has_two_moving_supports_one_fixed_and_repulsion(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                params = scatter_net_scene(np.random.default_rng(seed))
                driven, fixed = supports(params)
                self.assertEqual((len(driven), len(fixed)), (2, 1))
                self.assertEqual(params["g"], 0.0)
                self.assertGreater(params["repulsion"]["range"], 0)
                masses = [ch["pivot_mass"] for ch in params["chains"]]
                self.assertTrue(all(0.3 <= m <= 3.0 for m in masses))
                self.assertTrue(all(ch["N"] == 0 for ch in params["chains"]))

    def test_supports_sit_on_the_outer_rim(self):
        for seed in range(20):
            params = scatter_net_scene(np.random.default_rng(seed), hole=True)
            radius = np.hypot(*np.array([ch["pivot"] for ch in params["chains"]]).T)
            driven, fixed = supports(params)
            with self.subTest(seed=seed):
                self.assertTrue(all(radius[i] >= np.quantile(radius, 0.6) for i in driven + fixed))

    def test_every_spring_starts_at_rest_and_supports_start_in_place(self):
        params = scatter_net_scene(np.random.default_rng(3))
        pts = np.array([ch["pivot"] for ch in params["chains"]])
        for index, spring in enumerate(params["springs"]):
            a, b = [c["chain"] for c in params["connections"] if c["spring"] == index]
            self.assertAlmostEqual(np.hypot(*(pts[a] - pts[b])), spring["rest_length"])
        result = simulate_network(**params, t_max=0.1, n_frames=3)
        for i in supports(params)[0]:
            np.testing.assert_allclose(result["pivots"][i][:, 0], pts[i], atol=1e-12)

    def test_hole_and_resonance_can_be_forced_and_both_occur_at_random(self):
        hole = scatter_net_scene(np.random.default_rng(1), hole=True)
        solid = scatter_net_scene(np.random.default_rng(1), hole=False)
        pts = np.array([ch["pivot"] for ch in hole["chains"]])
        self.assertGreater(np.min(np.hypot(*pts.T)), 1.0)       # nothing in the hole
        self.assertLess(np.min(np.hypot(*np.array([c["pivot"] for c in solid["chains"]]).T)), 1.0)
        kinds = {(len(p["chains"]) > 22, self.is_resonant(p))
                 for p in (scatter_net_scene(np.random.default_rng(s)) for s in range(20))}
        self.assertIn(True, {r for _, r in kinds})
        self.assertIn(False, {r for _, r in kinds})

    @staticmethod
    def is_resonant(params):
        drives = [ch["pivot_drive"] for ch in params["chains"] if "pivot_drive" in ch]
        return max(max(d["amp"]) for d in drives) <= 0.2

    def test_resonant_supports_drive_a_low_normal_mode(self):
        params = scatter_net_scene(np.random.default_rng(2), resonant=True)
        pts = np.array([ch["pivot"] for ch in params["chains"]])
        masses = np.array([ch["pivot_mass"] for ch in params["chains"]])
        c = params["connections"]
        edges = [(a["chain"], b["chain"]) for a, b in zip(c[::2], c[1::2])]
        driven, fixed = supports(params)
        modes = net_normal_modes(pts, masses, edges, [s["kappa"] for s in params["springs"]],
                                 driven + fixed)
        freqs = {params["chains"][i]["pivot_drive"]["freq"] for i in driven}
        self.assertEqual(len(freqs), 1)
        self.assertTrue(np.isclose(modes[:5], freqs.pop()[0]).any())

    def test_net_is_never_drawn_at_random_yet(self):
        self.assertEqual(gen.SCENE_WEIGHTS["net"], 0)
        rng = np.random.default_rng(11)
        self.assertNotIn("net", {gen.select_scene(rng) for _ in range(3000)})

    def test_existing_seeds_keep_their_family(self):
        old = {"pendulum": 0.5, "ring": 1 / 6, "mesh": 1 / 6, "pendulum_ring": 1 / 6}
        # The trampoline took over pendulum_ring's share, and exactly its seeds.
        renamed = {"pendulum_ring": "trampoline"}
        for seed in range(200):
            spawn = np.random.SeedSequence(seed).spawn(1)[0]
            expected = np.random.default_rng(spawn).choice(list(old), p=list(old.values()))
            self.assertEqual(gen.select_scene(np.random.default_rng(spawn)),
                             renamed.get(str(expected), expected))

    def test_cli_renders_net_without_trails_with_matching_caption(self):
        with patch.object(gen, "simulate_network", return_value={}) as simulate, \
             patch.object(gen, "animate_network", return_value=(None, None, "t.mp4")) as render, \
             patch.object(gen, "post_to_telegram") as post, \
             patch.dict("os.environ", {"TG_TOKEN": "x", "TG_CHANNEL": "@y"}):
            self.assertEqual(gen.main(["--scene", "net", "--seed", "4", "-o", "t.mp4"]), 0)
        self.assertFalse(render.call_args.kwargs["trails"])
        self.assertIn("2 moving supports, 1 fixed", render.call_args.kwargs["title"])
        caption = post.call_args.args[3]
        self.assertIn("Elastic net", caption)
        self.assertIn("masses (2 driven)", caption)
        self.assertIn("Horizontal plane", caption)
        self.assertIsNotNone(simulate.call_args.kwargs["repulsion"])


if __name__ == "__main__":
    unittest.main()
