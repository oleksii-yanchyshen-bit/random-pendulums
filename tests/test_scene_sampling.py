import json
import unittest

import numpy as np

from elastic_scenes import ELASTIC_SCENES
from generate_pendulum_simulation import sample_parameters, sample_scene
from pendulum_system import simulate_network


def signature(params):
    return json.dumps(params, sort_keys=True, default=lambda value: value.tolist())


class SceneSamplingTests(unittest.TestCase):
    def test_classic_sampling_preserves_historical_seed(self):
        direct = sample_parameters(np.random.default_rng(233448924))
        wrapped = sample_scene(np.random.default_rng(233448924), "pendulum")
        self.assertEqual(signature(direct), signature(wrapped))

    def test_elastic_samples_vary_and_are_reproducible(self):
        for scene, build in ELASTIC_SCENES.items():
            with self.subTest(scene=scene):
                a = build(np.random.default_rng(42))
                b = build(np.random.default_rng(42))
                c = build(np.random.default_rng(43))
                self.assertEqual(signature(a), signature(b))
                self.assertNotEqual(signature(a), signature(c))
                self.assertTrue(all(s["rest_length"] > 0 and s["kappa"] > 0 for s in a["springs"]))
                self.assertLessEqual(sum(ch["N"] for ch in a["chains"]), 98)
                # The suspended mesh has ~100 nodes; repulsion uses a neighbour
                # list, so that stays fast.
                self.assertLessEqual(len(a["chains"]),
                                     {"mesh": 120, "trampoline": 50}.get(scene, 30))
                for index in range(len(a["springs"])):
                    self.assertEqual(sum(c["spring"] == index for c in a["connections"]), 2)

    def test_randomized_elastic_samples_integrate(self):
        for scene, build in ELASTIC_SCENES.items():
            for seed in range(3):
                with self.subTest(scene=scene, seed=seed):
                    result = simulate_network(**build(np.random.default_rng(seed)),
                                              t_max=0.2, n_frames=6)
                    for key in ("angles", "pivots", "angular_velocities", "pivot_velocities"):
                        self.assertTrue(all(np.isfinite(a).all() for a in result[key]))


if __name__ == "__main__":
    unittest.main()
