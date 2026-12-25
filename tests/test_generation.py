import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen


def config(n):
    return {"chains": [{"N": n, "pivot": (0, 0)}],
            "springs": [{"anchor": (1, -1), "kappa": 1}],
            "connections": [{"chain": 0, "joint": n, "spring": 0}], "d": 0.001}


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"TG_TOKEN": "", "TG_CHANNEL": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        # An ordinary day: CI also runs on birthdays and holidays, when a
        # random run would pick a painted scene (see test_occasions.py).
        ordinary = patch.object(gen, "occasions_for", return_value=[])
        ordinary.start()
        self.addCleanup(ordinary.stop)

    def run_main(self, samples, outcomes, args):
        with patch.object(gen, "sample_parameters", side_effect=samples) as sample, \
             patch.object(gen, "simulate_network", side_effect=outcomes) as simulate, \
             patch.object(gen, "animate_network", return_value=(None, None, "test.mp4")) as render:
            code = gen.main(["--seed", "0", "--scene", "pendulum", "--look", "classic",
                             "-o", "test.mp4", *args])
        return code, sample, simulate, render

    def test_size_rejections_do_not_spend_simulation_attempts(self):
        code, sample, simulate, render = self.run_main(
            [config(500), config(600), config(10)], [{}],
            ["--max-attempts", "1", "--max-links", "280"],
        )
        self.assertEqual(code, 0)
        self.assertEqual(sample.call_count, 3)
        self.assertEqual(simulate.call_count, 1)
        self.assertEqual(simulate.call_args.kwargs["n_frames"], 360)
        self.assertEqual(simulate.call_args.kwargs["rtol"], 1e-7)
        self.assertEqual(simulate.call_args.kwargs["atol"], 1e-9)
        self.assertEqual(render.call_args.kwargs["dpi"], 200)
        self.assertEqual(render.call_args.kwargs["figsize"], 10)
        self.assertEqual(render.call_args.kwargs["fps"], 24)
        self.assertTrue(render.call_args.kwargs["trails"])

    def test_timeout_and_numerical_failure_retry_then_succeed(self):
        code, _, simulate, render = self.run_main(
            [config(10)] * 3, [gen._SimTimeout(), RuntimeError("ODE failed"), {}],
            ["--max-attempts", "3"],
        )
        self.assertEqual(code, 0)
        self.assertEqual(simulate.call_count, 3)
        render.assert_called_once()

    def test_failed_simulations_stop_at_budget(self):
        code, _, simulate, render = self.run_main(
            [config(10)] * 2, [gen._SimTimeout(), gen._SimTimeout()],
            ["--max-attempts", "2"],
        )
        self.assertEqual(code, 1)
        self.assertEqual(simulate.call_count, 2)
        render.assert_not_called()

    def test_impossible_size_limit_terminates(self):
        code, sample, simulate, render = self.run_main(
            [config(10)] * 100, [], ["--max-attempts", "1", "--max-links", "1"],
        )
        self.assertEqual(code, 1)
        self.assertEqual(sample.call_count, 100)
        simulate.assert_not_called()
        render.assert_not_called()

    def test_bad_arguments_fail_before_simulation(self):
        for args in (["--fps", "0"], ["--n-frames", "1"], ["--t-max", "nan"],
                     ["--max-attempts", "0"], ["--token", "only-token"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    gen.parse_args(args)
                self.assertEqual(exc.exception.code, 2)

    def test_environment_credentials_and_cli_override(self):
        with patch.dict(os.environ, {"TG_TOKEN": "env-token", "TG_CHANNEL": "@env"}):
            args = gen.parse_args([])
            self.assertEqual((args.token, args.channel), ("env-token", "@env"))
            args = gen.parse_args(["-T", "cli-token", "-N", "@cli"])
            self.assertEqual((args.token, args.channel), ("cli-token", "@cli"))

    def test_random_is_default_and_selection_matches_weights(self):
        self.assertEqual(gen.parse_args([]).scene, "random")
        rng = np.random.default_rng(73)
        selected = [gen.select_scene(rng) for _ in range(6000)]
        for scene, weight in gen.SCENE_WEIGHTS.items():
            self.assertAlmostEqual(selected.count(scene) / len(selected), weight, delta=0.025)

    def test_family_does_not_change_after_failed_attempt(self):
        params = gen.sample_scene(np.random.default_rng(4), "ring")
        with patch.object(gen, "select_scene", return_value="ring") as select, \
             patch.object(gen, "sample_scene", return_value=params) as sample, \
             patch.object(gen, "simulate_network", side_effect=[gen._SimTimeout(), {}]), \
             patch.object(gen, "animate_network", return_value=(None, None, "test.mp4")):
            self.assertEqual(gen.main(["--seed", "4", "--look", "classic", "-o", "test.mp4"]), 0)
        select.assert_called_once()
        self.assertEqual(sample.call_count, 2)
        self.assertTrue(all(call.args[1] == "ring" for call in sample.call_args_list))

    def test_elastic_gravity_title_and_local_only_mode(self):
        with patch.dict(os.environ, {"TG_TOKEN": "test-token", "TG_CHANNEL": "@test"}):
            for scene in gen.ELASTIC_SCENES:
                with self.subTest(scene=scene), \
                     patch.object(gen, "simulate_network", return_value={}) as simulate, \
                     patch.object(gen, "animate_network", return_value=(None, None, "test.mp4")) as render, \
                     patch.object(gen, "post_to_telegram") as post:
                    code = gen.main(["--scene", scene, "--seed", "5", "--no-post",
                                     "--look", "classic", "-o", "test.mp4"])
                    self.assertEqual(code, 0)
                    post.assert_not_called()
                    self.assertEqual(simulate.call_args.kwargs["g"],
                                     0 if scene in ("ring", "net", "trampoline") else 9.8)
                    self.assertEqual(simulate.call_args.kwargs["repulsion"] is not None,
                                     scene in ("net", "mesh", "trampoline"))
                    self.assertIn(gen.SCENE_NAMES[scene], render.call_args.kwargs["title"])
                    self.assertEqual(render.call_args.kwargs["trails"], scene == "pendulum_ring")
        with patch.dict(os.environ, {"TG_TOKEN": "only-token", "TG_CHANNEL": ""}):
            self.assertTrue(gen.parse_args(["--no-post"]).no_post)

    def test_telegram_receives_matching_elastic_caption(self):
        with patch.dict(os.environ, {"TG_TOKEN": "test-token", "TG_CHANNEL": "@test"}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "animate_network", return_value=(None, None, "test.mp4")), \
             patch.object(gen, "post_to_telegram") as post:
            self.assertEqual(gen.main(["--scene", "mesh", "--seed", "5",
                                       "--look", "classic", "-o", "test.mp4"]), 0)
        post.assert_called_once()
        caption = post.call_args.args[3]
        self.assertIn("Suspended elastic mesh", caption)
        self.assertRegex(caption, r"nodes \([1-4] driven\)")
        self.assertIn("scene=mesh, seed=5", caption)
        self.assertLess(len(caption), 1024)

    def test_uniform_elastic_stiffness_is_shown_once(self):
        params = gen.sample_scene(np.random.default_rng(3), "pendulum_ring")
        kappa = f"{params['springs'][0]['kappa']:.1f}"
        caption = gen.build_caption("pendulum_ring", params, 3)
        self.assertIn(f"κ={kappa}\n", caption)
        self.assertNotIn("..", caption)
        mesh = gen.build_caption("mesh", gen.sample_scene(np.random.default_rng(3), "mesh"), 3)
        self.assertRegex(mesh, r"κ=\d+\.\d\.\.\d+\.\d\n")

    def test_energy_colour_flag_reaches_renderer(self):
        self.assertEqual(gen.parse_args([]).energy_color, gen.ENABLE_ENERGY_COLOR)
        for flag, expected in (("--energy-color", True), ("--no-energy-color", False)):
            with self.subTest(flag=flag), \
                 patch.object(gen, "simulate_network", return_value={}), \
                 patch.object(gen, "animate_network",
                              return_value=(None, None, "test.mp4")) as render:
                self.assertEqual(gen.main(["--scene", "pendulum", "--seed", "0",
                                           "--look", "classic", "-o", "test.mp4", flag]), 0)
                self.assertIs(render.call_args.kwargs["energy_color"], expected)

    def test_help_describes_the_generator(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, \
             self.assertRaises(SystemExit):
            gen.parse_args(["--help"])
        self.assertIn("Generate a chain-pendulum-network animation", out.getvalue())
        self.assertIn("--energy-color", out.getvalue())

    def test_random_and_explicit_scene_reproduce_identical_parameters(self):
        def signature(value):
            return json.dumps(value, sort_keys=True, default=lambda v: v.tolist())

        for scene in gen.SCENE_WEIGHTS:
            params = []
            with self.subTest(scene=scene), \
                 patch.object(gen, "select_scene", return_value=scene), \
                 patch.object(gen, "simulate_network", side_effect=lambda **kw: params.append(kw) or {}), \
                 patch.object(gen, "animate_network", return_value=(None, None, "test.mp4")):
                for requested in ("random", scene):
                    self.assertEqual(gen.main(["--scene", requested, "--seed", "8",
                                               "--look", "classic", "-o", "test.mp4"]), 0)
                self.assertEqual(signature(params[0]), signature(params[1]))


if __name__ == "__main__":
    unittest.main()
