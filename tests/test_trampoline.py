import unittest
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
from elastic_scenes import TRAMPOLINE_PRESTRESS, trampoline_scene
from pendulum_system import simulate_network


def chains_and_masses(params):
    chains = [c for c in params["chains"] if c["N"] > 0]
    return chains, [c for c in params["chains"] if c["N"] == 0]


class TrampolineTests(unittest.TestCase):
    def test_chains_point_inward_and_tips_carry_the_membrane(self):
        for seed in range(5):
            params = trampoline_scene(np.random.default_rng(seed))
            chains, masses = chains_and_masses(params)
            self.assertTrue(10 <= len(chains) <= 14)
            self.assertGreaterEqual(len(masses), 15)
            self.assertEqual(params["g"], 0.0)
            for c in chains:
                pivot = np.asarray(c["pivot"])
                # alpha measured from straight down (0, -1): the first link
                # points at the centre.
                link = np.array([np.sin(c["alpha0"]), -np.cos(c["alpha0"])])
                self.assertAlmostEqual(float(link @ -pivot / np.hypot(*pivot)), 1.0)
            for conn in params["connections"]:
                expected = params["chains"][conn["chain"]]["N"]
                self.assertEqual(conn["joint"], expected)   # chain tip or free mass

    def test_membrane_is_prestressed_and_free_masses_lie_inside(self):
        params = trampoline_scene(np.random.default_rng(1))
        chains, masses = chains_and_masses(params)
        radius = np.hypot(*np.asarray(chains[0]["pivot"]))
        tips = min(radius - c["l"] * c["N"] for c in chains)
        self.assertTrue(all(np.hypot(*m["pivot"]) < tips for m in masses))
        positions = [np.asarray(c["pivot"]) + c["l"] * c["N"] *
                     np.array([np.sin(c["alpha0"]), -np.cos(c["alpha0"])]) for c in chains]
        positions += [np.asarray(m["pivot"]) for m in masses]
        ends = {}
        for conn in params["connections"]:
            ends.setdefault(conn["spring"], []).append(positions[conn["chain"]])
        for index, (a, b) in ends.items():
            self.assertAlmostEqual(params["springs"][index]["rest_length"],
                                   TRAMPOLINE_PRESTRESS * np.hypot(*(a - b)))

    def test_driven_supports_start_at_rest_and_are_spread(self):
        for driven in (2, 3):
            params = trampoline_scene(np.random.default_rng(4), driven=driven)
            moving = [c for c in params["chains"] if "pivot_drive" in c]
            self.assertEqual(len(moving), driven)
            for c in moving:
                drive = c["pivot_drive"]
                start = np.asarray(drive["centre"]) + np.asarray(drive["amp"]) * np.sin(drive["phase"])
                np.testing.assert_allclose(start, c["pivot"], atol=1e-12)
            angles = sorted(np.arctan2(c["pivot"][1], c["pivot"][0]) for c in moving)
            gaps = np.diff(angles + [angles[0] + 2 * np.pi])
            self.assertGreater(gaps.min(), np.pi / 2)

    def test_short_run_stays_finite_and_repels(self):
        params = trampoline_scene(np.random.default_rng(2))
        result = simulate_network(**params, t_max=1.0, n_frames=11)
        self.assertTrue(all(np.isfinite(a).all() for a in result["angles"]))
        self.assertTrue(result["repulsion"]["pairs"][0].size > 0)

    def test_title_and_caption(self):
        params = gen.sample_scene(np.random.default_rng(7), "trampoline")
        chains, masses = chains_and_masses(params)
        title = gen.scene_title("trampoline", params)
        self.assertIn("Trampoline on pendulums", title)
        self.assertIn(f"{len(chains)} chains, {len(masses)} masses", title)
        caption = gen.build_caption("trampoline", params, 7)
        self.assertIn(f"{len(chains)} chains + {len(masses)} masses (", caption)
        self.assertIn("Horizontal plane (g=0)", caption)
        self.assertIn("scene=trampoline, seed=7", caption)

    def test_cli_renders_without_trails_and_with_smaller_dots(self):
        with patch.object(gen, "simulate_network", return_value={}) as simulate, \
             patch.object(gen, "animate_network", return_value=(None, None, "t.mp4")) as render:
            self.assertEqual(gen.main(["--scene", "trampoline", "--seed", "3",
                                       "--no-post", "--look", "classic", "-o", "t.mp4"]), 0)
        self.assertEqual(simulate.call_args.kwargs["g"], 0.0)
        self.assertIsNotNone(simulate.call_args.kwargs["repulsion"])
        self.assertFalse(render.call_args.kwargs["trails"])
        self.assertIn("moving supports", render.call_args.kwargs["title"])


if __name__ == "__main__":
    unittest.main()
