"""Elastic scene builders shared by daily generation and local previews."""

from __future__ import annotations

import numpy as np


def _edge(springs, connections, a, b, length, stiffness, joint=0):
    index = len(springs)
    springs.append({"kappa": float(stiffness), "rest_length": float(length)})
    connections.extend([{"chain": a, "joint": joint, "spring": index},
                        {"chain": b, "joint": joint, "spring": index}])


def ring_scene(rng: np.random.Generator | None = None):
    count, radius, rotation = 12, 2.7, 0.0
    stretch, spin, kick = (1.24, 0.83), 0.24, (0.45, -0.2)
    mass, stiffness, brace, damping = 1.0, 9.0, 2.5, 0.012
    if rng is not None:
        count = int(rng.integers(8, 17))
        radius, rotation = rng.uniform(2.2, 3.6), rng.uniform(0, 2 * np.pi)
        stretch = (rng.uniform(1.12, 1.42), rng.uniform(0.72, 0.98))
        spin = rng.choice([-1, 1]) * rng.uniform(0.12, 0.38)
        kick = rng.uniform(-0.6, 0.6, size=2)
        mass, stiffness = rng.uniform(0.75, 1.25), rng.uniform(6, 16)
        brace, damping = stiffness * rng.uniform(0.15, 0.4), rng.uniform(0.005, 0.018)
    theta = np.arange(count) * 2 * np.pi / count + rotation
    rest = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    initial = rest * stretch
    initial[2] += [0.15, 0.22]
    velocity = spin * np.column_stack([-initial[:, 1], initial[:, 0]])
    velocity[1] += kick
    velocity -= velocity.mean(axis=0)
    chains = [{"N": 0, "pivot": p, "pivot_mass": float(mass),
               "pivot_velocity0": v} for p, v in zip(initial, velocity)]
    springs, connections = [], []
    for i in range(count):
        for step, kappa in ((1, stiffness), (2, brace)):
            j = (i + step) % count
            _edge(springs, connections, i, j, np.linalg.norm(rest[i] - rest[j]), kappa)
    return dict(chains=chains, springs=springs, connections=connections, g=0, d=float(damping))


def mesh_scene(rng: np.random.Generator | None = None):
    rows, cols, sx, sy = 4, 5, 1.3, 1.3
    mass, horizontal, vertical, diagonal = 0.38, 32, 48, 12
    amplitude, frequency, kick = (0.30, 0.16), (0.32, 0.24), (-0.9, 1.0)
    damping, parity = 0.025, 0
    if rng is not None:
        rows, cols = int(rng.integers(3, 6)), int(rng.integers(4, 7))
        sx, sy = rng.uniform(1.0, 1.6, size=2)
        mass = rng.uniform(0.28, 0.48)
        horizontal, vertical, diagonal = rng.uniform(24, 50), rng.uniform(40, 75), rng.uniform(10, 22)
        amplitude = (rng.uniform(0.18, 0.55), rng.uniform(0.08, 0.28))
        frequency = tuple(rng.uniform(0.18, 0.42, size=2))
        kick = (rng.uniform(-1.2, 1.2), rng.uniform(0.5, 1.3))
        damping, parity = rng.uniform(0.012, 0.035), int(rng.integers(2))
    rest = np.array([((c - (cols - 1) / 2) * sx, ((rows - 1) / 2 - r) * sy)
                     for r in range(rows) for c in range(cols)])
    initial = rest.copy()
    initial[(rows // 2) * cols + cols // 2] += [0.55, 0.1]
    initial[(rows - 1) * cols + 1] += [-0.3, -0.25]
    chains = [{"N": 0, "pivot": p, "pivot_mass": float(mass)} for p in initial]
    chains[0].update(free_pivot=False, pivot_drive={
        "centre": rest[0], "amp": amplitude, "freq": frequency, "phase": (0, 0),
    })
    chains[cols - 1]["free_pivot"] = False
    chains[-1]["pivot_velocity0"] = kick
    springs, connections = [], []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                _edge(springs, connections, i, i + 1, sx, horizontal)
            if r + 1 < rows:
                _edge(springs, connections, i, i + cols, sy, vertical)
            if r + 1 < rows and c + 1 < cols:
                a, b = (i, i + cols + 1) if (r + c + parity) % 2 == 0 else (i + 1, i + cols)
                _edge(springs, connections, a, b, np.hypot(sx, sy), diagonal)
    return dict(chains=chains, springs=springs, connections=connections, g=9.8, d=float(damping))


def pendulum_ring_scene(rng: np.random.Generator | None = None):
    count, links, radius, reach, rotation = 10, 6, 4.4, 2.0, np.pi / 2
    link_mass, tip_mass, stiffness, rest_ratio = 0.045, 0.6, 18, 0.96
    amplitude, frequency, kick, damping = (0.42, 0.18), (0.29, 0.21), 0.7, 0.018
    if rng is not None:
        count, links = int(rng.integers(8, 13)), int(rng.integers(4, 9))
        radius, rotation = rng.uniform(4.2, 5.6), rng.uniform(0, 2 * np.pi)
        reach = radius * rng.uniform(0.36, 0.48)
        link_mass, tip_mass = rng.uniform(0.035, 0.065), rng.uniform(0.45, 0.85)
        stiffness, rest_ratio = rng.uniform(12, 28), rng.uniform(0.88, 1.08)
        amplitude = (rng.uniform(0.25, 0.65), rng.uniform(0.10, 0.30))
        frequency = tuple(rng.uniform(0.16, 0.34, size=2))
        kick = rng.choice([-1, 1]) * rng.uniform(0.45, 1.1)
        damping = rng.uniform(0.012, 0.028)
    theta = np.arange(count) * 2 * np.pi / count + rotation
    pivots = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    tips = (radius - reach) * np.column_stack([np.cos(theta), np.sin(theta)])
    chains = []
    for i, (pivot, tip) in enumerate(zip(pivots, tips)):
        delta = tip - pivot
        angle = float(np.arctan2(delta[0], -delta[1]))
        masses = np.full(links, link_mass)
        masses[-1] = tip_mass
        ch = {"N": links, "pivot": pivot, "l": reach / links,
              "alpha0": angle, "masses": masses}
        if i in (0, count // 2):
            ch["pivot_drive"] = {"centre": pivot, "amp": amplitude,
                                 "freq": frequency, "phase": (0, 0)}
        if i == 2:
            ch["omega0"] = float(kick)
        chains.append(ch)
    springs, connections = [], []
    for i in range(count):
        j = (i + 1) % count
        _edge(springs, connections, i, j, rest_ratio * np.linalg.norm(tips[i] - tips[j]),
              stiffness, joint=links)
    return dict(chains=chains, springs=springs, connections=connections, g=9.8, d=float(damping))


def pendulum_mesh_scene(*, rows=4, cols=5, spacing=1.2, lengths=(4.0, 4.0),
                        links=(12, 12), angles=(0.5, 0.5), stiffness=40.0,
                        diagonal_ratio=0.35, node_mass=0.32, d=0.012,
                        drive_amplitude=0.0, drive_frequency=0.28,
                        stiffness_range=None, rng: np.random.Generator | None = None):
    """An experimental mesh whose upper corners are two chain tips.

    The tips replace the corner masses, so there is no duplicate point or
    artificial stiff connector. This scene is not in the daily registry.
    ``drive_amplitude`` moves only the left upper pivot horizontally.
    ``stiffness_range=(low, high)`` replaces the directional stiffnesses
    with independent uniform draws, fixed for the whole simulation.
    """
    for name, value in (("rows", rows), ("cols", cols)):
        if not np.isfinite(value) or value < 2 or int(value) != value:
            raise ValueError(f"{name} must be an integer of at least 2")
    rows, cols = int(rows), int(cols)
    lengths = np.asarray(lengths, dtype=float)
    links = np.asarray(links, dtype=float)
    angles = np.asarray(angles, dtype=float)
    for name, value in (("lengths", lengths), ("links", links), ("angles", angles)):
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must be a finite pair")
    if np.any(lengths <= 0) or np.any(links < 1) or np.any(links != np.floor(links)):
        raise ValueError("lengths must be positive and links must be positive integers")
    links = links.astype(int)
    for name, value in (("spacing", spacing), ("stiffness", stiffness),
                        ("diagonal_ratio", diagonal_ratio), ("node_mass", node_mass),
                        ("drive_frequency", drive_frequency)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not np.isfinite(d) or d < 0 or not np.isfinite(drive_amplitude) or drive_amplitude < 0:
        raise ValueError("d and drive_amplitude must be finite and non-negative")
    if stiffness_range is not None:
        stiffness_range = np.asarray(stiffness_range, dtype=float)
        if (stiffness_range.shape != (2,) or not np.isfinite(stiffness_range).all()
                or not 0 < stiffness_range[0] < stiffness_range[1]):
            raise ValueError("stiffness_range must be a finite pair with 0 < low < high")

    width = (cols - 1) * spacing
    pivots = np.array([[-width / 2, max(lengths)], [width / 2, max(lengths)]])
    tips = pivots + lengths[:, None] * np.column_stack([np.sin(angles), -np.cos(angles)])
    tip_velocities = np.array([[2 * np.pi * drive_frequency * drive_amplitude, 0], [0, 0]])
    fractions = np.linspace(0, 1, cols)
    top = (1 - fractions[:, None]) * tips[0] + fractions[:, None] * tips[1]
    top_velocity = (1 - fractions[:, None]) * tip_velocities[0]
    chains = [{"N": 0, "pivot": top[c] + [0, -r * spacing],
               "pivot_mass": float(node_mass), "pivot_velocity0": top_velocity[c]}
              for r in range(rows) for c in range(cols)]

    corners = (0, cols - 1)
    for side, index in enumerate(corners):
        count = int(links[side])
        masses = np.full(count, 0.04)
        masses[-1] = node_mass
        chains[index] = {"N": count, "l": float(lengths[side] / count),
                         "pivot": pivots[side], "free_pivot": False,
                         "alpha0": float(angles[side]), "masses": masses}
    if drive_amplitude:
        chains[0]["pivot_drive"] = {
            "centre": pivots[0], "amp": (float(drive_amplitude), 0),
            "freq": (float(drive_frequency), 0), "phase": (0, 0),
        }

    springs, connections = [], []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                _edge(springs, connections, i, i + 1, spacing, stiffness)
            if r + 1 < rows:
                _edge(springs, connections, i, i + cols, spacing, 1.5 * stiffness)
            if r + 1 < rows and c + 1 < cols:
                a, b = (i, i + cols + 1) if (r + c) % 2 == 0 else (i + 1, i + cols)
                _edge(springs, connections, a, b, spacing * np.sqrt(2),
                      diagonal_ratio * stiffness)
    if stiffness_range is not None:
        rng = np.random.default_rng() if rng is None else rng
        values = rng.uniform(*stiffness_range, size=len(springs))
        for spring, value in zip(springs, values):
            spring["kappa"] = float(value)
    # Every spring incident to a corner acts directly on that chain's tip.
    for connection in connections:
        connection["joint"] = chains[connection["chain"]]["N"]
    return dict(chains=chains, springs=springs, connections=connections, g=9.8, d=float(d))


ELASTIC_SCENES = {"ring": ring_scene, "mesh": mesh_scene, "pendulum_ring": pendulum_ring_scene}
