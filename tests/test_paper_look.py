import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
from paper_look import SIDE, PaperLook, _paper
from painting import W
from pendulum_system import _find_ffmpeg, simulate_network


def simulate(params, frames=6):
    return simulate_network(chains=params["chains"], springs=params["springs"],
                            connections=params["connections"], d=params["d"],
                            g=params.get("g", 9.8), repulsion=params.get("repulsion"),
                            t_max=0.2, n_frames=frames, rtol=1e-4, atol=1e-6)


class PaperLookTests(unittest.TestCase):
    def test_every_ordinary_scene_fits_and_accumulates_trails(self):
        for scene in gen.SCENE_WEIGHTS:
            with self.subTest(scene=scene):
                params = gen.sample_scene(np.random.default_rng(4), scene)
                look = PaperLook(simulate(params), gen.scene_title(scene, params))
                z = np.concatenate([p.ravel() for p in look.z])
                self.assertGreaterEqual(min(z.real.min(), z.imag.min()), SIDE - 1e-6)
                self.assertLessEqual(z.real.max(), W - SIDE + 1e-6)
                blank = look.sheet.image
                pictures = list(look.frames())
                self.assertEqual(len(pictures), 6)
                self.assertEqual(pictures[0].shape, (W, W, 3))
                self.assertGreater(np.abs(pictures[0].astype(int) - blank).sum(), 0)
                # The trails stay on the sheet, and only ever darken it.
                trails = look.sheet.image.astype(int) - blank
                self.assertLess(trails.sum(), 0)

    def test_title_stands_clear_of_the_drawing(self):
        params = gen.sample_scene(np.random.default_rng(4), "ring")
        look = PaperLook(simulate(params), gen.scene_title("ring", params))
        rows = np.where((look.sheet.image != _paper()).any((1, 2)))[0]
        self.assertGreater(len(rows), 0)
        highest = W - max(p.imag.max() for p in look.z)
        self.assertLess(rows.max(), highest - look.r)

    def test_trails_can_be_switched_off(self):
        params = gen.sample_scene(np.random.default_rng(4), "ring")
        look = PaperLook(simulate(params), trails=False)
        blank = look.sheet.image
        list(look.frames())
        np.testing.assert_array_equal(look.sheet.image, blank)

    @unittest.skipIf(_find_ffmpeg() is None, "needs ffmpeg")
    def test_video_is_written(self):
        params = gen.sample_scene(np.random.default_rng(4), "net")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "paper.mp4")
            self.assertEqual(gen.render_paper(simulate(params), path), path)
            seen = subprocess.run([_find_ffmpeg(), "-i", path], capture_output=True, text=True).stderr
        self.assertIn(f"{W}x{W}", seen)
        self.assertIn("h264", seen)


class LookChoiceTests(unittest.TestCase):
    def run_main(self, *args, paper=None, output="test.mp4"):
        with patch.dict(os.environ, {"TG_TOKEN": "", "TG_CHANNEL": ""}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_paper", side_effect=paper, return_value=output) as drawn, \
             patch.object(gen, "animate_network", return_value=(None, None, output)) as plot:
            code = gen.main(["--scene", "mesh", "--seed", "5", "--no-post", "-o", output, *args])
        self.assertEqual(code, 0)
        return drawn, plot

    def test_paper_is_the_default_and_keeps_the_title(self):
        drawn, plot = self.run_main()
        plot.assert_not_called()
        options = drawn.call_args.kwargs
        self.assertIn(gen.SCENE_NAMES["mesh"], options["title"])
        self.assertTrue(options["trails"] and options["show_date"] and options["grid"])

    def test_classic_look_on_request_and_for_gifs(self):
        for args, output in ((["--look", "classic"], "test.mp4"), ([], "test.gif")):
            with self.subTest(output=output):
                drawn, plot = self.run_main(*args, output=output)
                drawn.assert_not_called()
                plot.assert_called_once()

    def test_a_failing_paper_look_does_not_cost_the_post(self):
        with self.assertLogs("pendulum-bot", "ERROR"):
            drawn, plot = self.run_main(paper=RuntimeError("no ffmpeg"))
        drawn.assert_called_once()
        plot.assert_called_once()


if __name__ == "__main__":
    unittest.main()
