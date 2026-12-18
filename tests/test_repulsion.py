import unittest
from unittest.mock import patch

import numpy as np

from elastic_previews import mechanical_energy, ring_scene
import pendulum_system
from pendulum_system import _link_positions, _repulsion, simulate_network


def repulsion_energy(result):
    """Contact energy per frame, from the pairs the simulator used."""
    info = result["repulsion"]
    rows = []
    for ci, j in info["attach_keys"]:
        cd = result["chains"][ci]
        x, y = _link_positions(result["angles"][ci], cd["l"], result["pivots"][ci])
        rows.append(np.stack([x[j], y[j]], axis=1))
    points = np.stack(rows, axis=1)                    # (T, n_attach, 2)
    return np.array([_repulsion(p, *info["pairs"], info["range"], info["stiffness"])[1]
                     for p in points])


def segment_scene(speed, repulsion=None):
    """A mass fired head-on at a spring stretched between two fixed nodes."""
    return dict(
        chains=[{"N": 0, "pivot": (-1, 0), "free_pivot": False},
                {"N": 0, "pivot": (1, 0), "free_pivot": False},
                {"N": 0, "pivot": (0.2, 1), "pivot_mass": 0.5,
                 "pivot_velocity0": (0, -speed)},
                {"N": 0, "pivot": (0.2, 3), "pivot_mass": 0.5}],
        springs=[{"kappa": 5, "rest_length": 2}, {"kappa": 0.01, "rest_length": 2}],
        connections=[{"chain": 0, "joint": 0, "spring": 0},
                     {"chain": 1, "joint": 0, "spring": 0},
                     {"chain": 2, "joint": 0, "spring": 1},
                     {"chain": 3, "joint": 0, "spring": 1}],
        g=0, d=0, repulsion=repulsion,
    )


class RepulsionTests(unittest.TestCase):
    def test_forces_are_the_energy_gradient_and_balance(self):
        rng = np.random.default_rng(1)
        points = rng.uniform(-1, 1, (6, 2))
        rp, ra, rb = np.array([0, 1, 2, 5]), np.array([3, 3, 4, 0]), np.array([4, 5, 5, 1])
        forces, energy = _repulsion(points, rp, ra, rb, 1.5, 7.0)
        self.assertGreater(energy, 0)
        expected = np.empty_like(points)
        for i in range(len(points)):
            for axis in (0, 1):
                plus, minus = points.copy(), points.copy()
                plus[i, axis] += 1e-6
                minus[i, axis] -= 1e-6
                expected[i, axis] = -(_repulsion(plus, rp, ra, rb, 1.5, 7.0)[1]
                                      - _repulsion(minus, rp, ra, rb, 1.5, 7.0)[1]) / 2e-6
        np.testing.assert_allclose(forces, expected, atol=1e-6)
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)

    def test_mass_bounces_off_an_edge_instead_of_passing_through(self):
        free = simulate_network(**segment_scene(2.0), t_max=2, n_frames=50)
        self.assertLess(free["pivots"][2][1].min(), -1.0)
        bounced = simulate_network(**segment_scene(2.0, {"range": 0.4, "stiffness": 60}),
                                   t_max=2, n_frames=50)
        self.assertGreater(bounced["pivots"][2][1].min(), 0.0)
        self.assertGreater(bounced["pivot_velocities"][2][1, -1], 0.0)

    def test_undamped_contacts_conserve_energy(self):
        params = ring_scene()
        params.update(d=0, repulsion={"range": 0.9, "stiffness": 40})
        for chain in params["chains"]:          # strong inward kicks force contacts
            chain["pivot_velocity0"] = -1.5 * np.asarray(chain["pivot"])
        result = simulate_network(**params, t_max=3, n_frames=150, rtol=1e-10, atol=1e-12)
        contact = repulsion_energy(result)
        self.assertGreater(contact.max(), 1e-3)
        energy = mechanical_energy(result, g=0) + contact
        self.assertLess(np.max(np.abs(energy - energy[0])) / abs(energy[0]), 1e-7)

    def test_neighbour_list_matches_checking_every_pair(self):
        class EverySegment:
            """Stands in for the k-d tree: every segment is a candidate."""
            def __init__(self, mids):
                self.n = len(mids)

            def query_ball_point(self, points, r):
                return [list(range(self.n)) for _ in points]

        params = ring_scene()
        params.update(d=0, repulsion={"range": 0.9, "stiffness": 40})
        for chain in params["chains"]:          # contacts, and nodes travel far
            chain["pivot_velocity0"] = -1.5 * np.asarray(chain["pivot"])
        run = lambda: simulate_network(**params, t_max=3, n_frames=60, rtol=1e-10, atol=1e-12)
        fast = run()
        with patch.object(pendulum_system, "cKDTree", EverySegment):
            every = run()
        self.assertGreater(repulsion_energy(fast).max(), 1e-3)
        np.testing.assert_allclose(np.stack(fast["pivots"]), np.stack(every["pivots"]),
                                   rtol=0, atol=1e-9)

    def test_without_repulsion_results_report_none(self):
        self.assertIsNone(simulate_network(**ring_scene(), t_max=0.1, n_frames=3)["repulsion"])

    def test_invalid_repulsion_rejected(self):
        for setting in ({"range": 0, "stiffness": 1}, {"range": 1, "stiffness": -1},
                        {"range": float("nan"), "stiffness": 1}):
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "repulsion"):
                simulate_network(**ring_scene(), repulsion=setting, t_max=0.1, n_frames=3)


if __name__ == "__main__":
    unittest.main()
