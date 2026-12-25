"""Elastic scene builders shared by daily generation and local previews."""

from __future__ import annotations

import numpy as np


def _edge(springs, connections, a, b, length, stiffness, joint=0):
    index = len(springs)
    springs.append({"kappa": float(stiffness), "rest_length": float(length)})
    connections.extend([{"chain": a, "joint": joint, "spring": index},
                        {"chain": b, "joint": joint, "spring": index}])


RING_SHAPES = ("circle", "star", "wheel", "double ring", "figure eight", "three rings")


def _circle(count, radius, rotation=0.0, centre=(0.0, 0.0)):
    theta = np.arange(count) * 2 * np.pi / count + rotation
    return np.array(centre) + radius * np.column_stack([np.cos(theta), np.sin(theta)])


def _ring_layout(rng, shape, stiffness, brace):
    """Rest positions, masses and (a, b, stiffness) edges of one ring shape."""
    rotation = rng.uniform(0, 2 * np.pi)
    edges = []

    def hoop(first, count, k, k2):
        for i in range(count):
            for step, kappa in ((1, k), (2, k2)):
                edges.append((first + i, first + (i + step) % count, kappa))

    if shape == "star":
        tips = int(rng.integers(4, 8))
        rest = _circle(2 * tips, 1.0, rotation)
        rest *= np.where(np.arange(2 * tips) % 2, rng.uniform(1.3, 1.8), rng.uniform(3.1, 3.7))[:, None]
        rest = np.vstack([rest, [[0.0, 0.0]]])
        for i in range(2 * tips):
            edges.append((i, (i + 1) % (2 * tips), stiffness))
            if i % 2:                                # the inner corners hold the shape
                edges += [(i, (i + 2) % (2 * tips), stiffness), (i, 2 * tips, stiffness)]
    elif shape == "wheel":
        count = int(rng.integers(9, 15))
        rest = np.vstack([_circle(count, rng.uniform(2.6, 3.4), rotation), [[0.0, 0.0]]])
        hoop(0, count, stiffness, brace)
        edges += [(i, count, 0.6 * stiffness) for i in range(count)]
    elif shape == "double ring":
        count, radius = int(rng.integers(8, 13)), rng.uniform(3.0, 3.6)
        rest = np.vstack([_circle(count, radius, rotation),
                          _circle(count, radius * rng.uniform(0.45, 0.6), rotation + np.pi / count)])
        hoop(0, count, stiffness, brace)
        hoop(count, count, stiffness, brace)
        for i in range(count):                       # a zigzag between the two rings
            edges += [(i, count + i, 0.5 * stiffness), ((i + 1) % count, count + i, 0.5 * stiffness)]
    elif shape == "figure eight":
        count, radius = int(rng.integers(8, 13)), rng.uniform(1.6, 2.0)
        shift = radius * np.array([np.cos(rotation), np.sin(rotation)])
        a = _circle(count, radius, rotation + np.pi, shift)   # both start at the shared bead
        b = _circle(count, radius, rotation, -shift)
        rest = np.vstack([a, b[1:]])
        hoop(0, count, stiffness, brace)
        loop = [0, *range(count, 2 * count - 1)]
        for i in range(count):
            for step, kappa in ((1, stiffness), (2, brace)):
                edges.append((loop[i], loop[(i + step) % count], kappa))
    elif shape == "three rings":
        count, radius = int(rng.integers(7, 10)), rng.uniform(1.0, 1.25)
        centres = _circle(3, radius * rng.uniform(1.75, 2.0), rotation)
        rest = np.vstack([_circle(count, radius, rng.uniform(0, 2 * np.pi), c) for c in centres])
        for n in range(3):
            hoop(n * count, count, stiffness, brace)
        for n in range(3):                           # three links between each pair of rings
            a, b = np.arange(count) + n * count, np.arange(count) + (n + 1) % 3 * count
            gap = np.linalg.norm(rest[a][:, None] - rest[b][None], axis=2)
            for flat in np.argsort(gap, axis=None)[:3]:
                i, j = np.unravel_index(flat, gap.shape)
                edges.append((int(a[i]), int(b[j]), 1.5 * stiffness))
        centre = len(rest)                           # and a hub, or they fold onto each other
        rest = np.vstack([rest, [[0.0, 0.0]]])
        inward = np.linalg.norm(rest[:-1], axis=1).reshape(3, count).argmin(axis=1)
        edges += [(int(i) + n * count, centre, 1.5 * stiffness) for n, i in enumerate(inward)]
    else:
        count = int(rng.integers(10, 21))
        rest = _circle(count, rng.uniform(2.4, 3.6), rotation)
        hoop(0, count, stiffness, brace)
    masses = np.full(len(rest), rng.uniform(0.75, 1.25))
    if shape == "wheel":
        masses[-1] *= rng.uniform(2, 4)
    elif rng.random() < 0.5:                         # one or two heavy beads break the symmetry
        masses[rng.choice(len(rest), int(rng.integers(1, 3)), replace=False)] *= rng.uniform(2.5, 4)
    return rest, masses, edges


def ring_scene(rng: np.random.Generator | None = None, *, shape: str | None = None):
    """Free elastic rings in a horizontal plane.

    Without ``rng``: the fixed 12-mass preview. Otherwise one of RING_SHAPES,
    squeezed, spinning and ringing in a random mode, so that it changes shape.
    """
    if rng is None:
        rest = _circle(12, 2.7)
        initial = rest * (1.24, 0.83)
        initial[2] += [0.15, 0.22]
        velocity = 0.24 * np.column_stack([-initial[:, 1], initial[:, 0]])
        velocity[1] += (0.45, -0.2)
        velocity -= velocity.mean(axis=0)
        shape, masses, damping = "circle", np.ones(12), 0.012
        edges = [(i, (i + step) % 12, k) for i in range(12) for step, k in ((1, 9.0), (2, 2.5))]
    else:
        shape = str(rng.choice(RING_SHAPES)) if shape is None else shape
        stiffness = rng.uniform(8, 18)
        rest, masses, edges = _ring_layout(rng, shape, stiffness, stiffness * rng.uniform(0.2, 0.45))
        initial = rest * (rng.uniform(1.08, 1.3), rng.uniform(0.75, 0.95))
        radius, angle = np.hypot(*initial.T), np.arctan2(initial[:, 1], initial[:, 0])
        spin = rng.choice([-1, 1]) * rng.uniform(0.15, 0.5)
        velocity = spin * np.column_stack([-initial[:, 1], initial[:, 0]])
        mode, phase = int(rng.integers(2, 6)), rng.uniform(0, 2 * np.pi)
        swing = rng.uniform(0.6, 1.2) if shape == "three rings" else rng.uniform(1.0, 2.2)
        kick = swing * np.cos(mode * angle + phase) * (radius > 1e-6)
        velocity += kick[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        velocity -= np.average(velocity, axis=0, weights=masses)   # it stays in the picture
        damping = rng.uniform(0.005, 0.015)
    chains = [{"N": 0, "pivot": p, "pivot_mass": float(m), "pivot_velocity0": v, "shape": shape}
              for p, m, v in zip(initial, masses, velocity)]
    springs, connections = [], []
    for a, b, kappa in edges:
        _edge(springs, connections, a, b, np.linalg.norm(rest[a] - rest[b]), kappa)
    return dict(chains=chains, springs=springs, connections=connections, g=0, d=float(damping))


MESH_MOVING_PROBABILITY = 0.5   # chance that each top support moves (never all fixed)
MESH_IN_PHASE_PROBABILITY = 0.5  # chance that the moving supports share one drive
MESH_WIDTH, MESH_TOP, MESH_BOTTOM = 6.0, 3.0, -3.6


def mesh_scene(rng: np.random.Generator | None = None, *, supports: str | None = None):
    """A random triangulated mesh with a regular grid inside, hung from 4 supports.

    The first four chains are the supports along the top edge, left to right;
    ``supports`` fixes which move (``"m"``) and which stay put (``"f"``), e.g.
    ``"fmmf"``. The grid nodes are marked ``"grid": True`` in their chains so
    the animation can colour them. Springs start at rest; higher springs carry
    more of the weight and are stiffer.
    """
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(0) if rng is None else rng
    if supports is None:
        moving = rng.random(4) < MESH_MOVING_PROBABILITY
        if not moving.any():
            moving[rng.integers(4)] = True
        supports = "".join("m" if m else "f" for m in moving)
    if len(supports) != 4 or set(supports) - {"m", "f"}:
        raise ValueError("supports must be 4 letters, each 'm' (moving) or 'f' (fixed)")
    width, top, bottom = MESH_WIDTH, MESH_TOP, MESH_BOTTOM

    # Inner regular grid.
    rows, cols = int(rng.integers(4, 7)), int(rng.integers(4, 7))
    gw, gh = width * rng.uniform(0.38, 0.5), (top - bottom) * rng.uniform(0.38, 0.5)
    gx0 = rng.uniform(-width / 2 + 1.2, width / 2 - 1.2 - gw)
    gy0 = rng.uniform(bottom + 1.2, top - 1.2 - gh)
    grid = np.array([[gx0 + gw * c / (cols - 1), gy0 + gh * (1 - r / (rows - 1))]
                     for r in range(rows) for c in range(cols)])
    border = [r * cols + c for r in range(rows) for c in range(cols)
              if r in (0, rows - 1) or c in (0, cols - 1)]

    # Supports on top, then random points kept clear of the grid.
    xs = np.linspace(-width / 2, width / 2, 4) + rng.uniform(-0.2, 0.2, 4)
    outer = [np.array([x, top]) for x in xs]
    n_outer = int(rng.integers(63, 77))
    spacing = 0.8 * np.sqrt((width * (top - bottom) - gw * gh) / n_outer)
    margin = 0.6 * spacing
    for _ in range(400 * n_outer):
        if len(outer) == 4 + n_outer:
            break
        p = np.array([rng.uniform(-width / 2, width / 2), rng.uniform(bottom, top)])
        if gx0 - margin < p[0] < gx0 + gw + margin and gy0 - margin < p[1] < gy0 + gh + margin:
            continue
        if all(np.hypot(*(p - q)) >= spacing for q in outer):
            outer.append(p)
    outer = np.array(outer)
    n_out = len(outer)
    pts = np.vstack([outer, grid])

    # Outer springs: triangulate the random points with the grid border,
    # skipping the grid's interior and edges the grid already has.
    tri_pts = np.vstack([outer, grid[border]])
    tri_index = list(range(n_out)) + [n_out + b for b in border]
    outer_edges = set()
    for simplex in Delaunay(tri_pts).simplices:
        c = tri_pts[simplex].mean(axis=0)
        if gx0 < c[0] < gx0 + gw and gy0 < c[1] < gy0 + gh:
            continue
        for k in range(3):
            a, b = sorted((tri_index[simplex[k]], tri_index[simplex[(k + 1) % 3]]))
            if (a >= n_out and b >= n_out) or (a < 4 and b < 4):
                continue
            outer_edges.add((a, b))
    outer_edges = sorted(outer_edges)
    lengths = np.array([np.hypot(*(pts[a] - pts[b])) for a, b in outer_edges])
    outer_edges = [e for e, l in zip(outer_edges, lengths) if l <= 2.2 * np.median(lengths)]
    grid_edges = []
    for r in range(rows):
        for c in range(cols):
            i = n_out + r * cols + c
            if c + 1 < cols:
                grid_edges.append((i, i + 1))
            if r + 1 < rows:
                grid_edges.append((i, i + cols))
            if r + 1 < rows and c + 1 < cols:
                grid_edges.append((i, i + cols + 1) if (r + c) % 2 == 0 else (i + 1, i + cols))
    edges = outer_edges + grid_edges
    rest = np.array([np.hypot(*(pts[a] - pts[b])) for a, b in edges])
    stiffness = np.concatenate([rng.uniform(18, 30, len(outer_edges)),
                                np.full(len(grid_edges), rng.uniform(30, 55))])
    height = (np.array([0.5 * (pts[a, 1] + pts[b, 1]) for a, b in edges]) - bottom) / (top - bottom)
    stiffness = stiffness * (1 + 1.6 * height)
    mass = float(rng.uniform(11, 17)) / len(pts)

    chains = [{"N": 0, "pivot": p, "pivot_mass": mass} for p in pts]
    for i in range(n_out, len(pts)):
        chains[i]["grid"] = True
    drive_amp = (rng.uniform(0.4, 0.8), rng.uniform(0.1, 0.3))
    base_f = rng.uniform(0.2, 0.42)
    in_phase = bool(rng.random() < MESH_IN_PHASE_PROBABILITY)
    for i, kind in enumerate(supports):
        chains[i]["free_pivot"] = False
        if kind == "m":
            amp = np.array([drive_amp[0] * rng.uniform(0.7, 1.3), drive_amp[1] * rng.uniform(0.7, 1.3)])
            freq = (base_f, base_f) if in_phase else tuple(rng.uniform(0.18, 0.42, 2))
            phase = np.zeros(2) if in_phase else rng.uniform(0, 2 * np.pi, 2)
            chains[i]["pivot_drive"] = {"centre": tuple(pts[i] - amp * np.sin(phase)),
                                        "amp": tuple(amp), "freq": tuple(freq),
                                        "phase": tuple(phase)}
    springs, connections = [], []
    for (a, b), length, k in zip(edges, rest, stiffness):
        _edge(springs, connections, a, b, length, k)
    return dict(chains=chains, springs=springs, connections=connections, g=9.8,
                d=float(rng.uniform(0.018, 0.032)),
                repulsion={"range": 0.35 * float(np.median(rest)), "stiffness": 120.0})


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


# --------------------------------------------------------------------------- #
# Random elastic net: scattered masses, triangulated, on moving supports      #
# --------------------------------------------------------------------------- #

NET_RESONANCE_PROBABILITY = 0.4   # share of nets whose supports drive a normal mode
NET_HOLE_PROBABILITY = 0.5        # share of nets with a hole (an irregular ring)


def _scatter(rng, count, r_in, r_out, min_dist, centre=(0.0, 0.0), hole=0.0):
    """Up to ``count`` points, uniform over an annulus, at least min_dist apart."""
    points = []
    for _ in range(200 * count):
        if len(points) == count:
            break
        r = np.sqrt(rng.uniform(r_in ** 2, r_out ** 2))
        a = rng.uniform(0, 2 * np.pi)
        p = np.array([r * np.cos(a), r * np.sin(a)])
        if np.hypot(*(p - centre)) <= hole:
            continue
        if all(np.hypot(*(p - q)) >= min_dist for q in points):
            points.append(p)
    return np.array(points)


def _triangulated_edges(points, hole_centre=None, hole_radius=0.0, max_ratio=2.2):
    """Delaunay edges, minus triangles inside the hole and long hull slivers."""
    from scipy.spatial import Delaunay

    edges = set()
    for simplex in Delaunay(points).simplices:
        if hole_centre is not None and \
                np.hypot(*(points[simplex].mean(axis=0) - hole_centre)) < hole_radius:
            continue
        for k in range(3):
            a, b = sorted((int(simplex[k]), int(simplex[(k + 1) % 3])))
            edges.add((a, b))
    edges = sorted(edges)
    lengths = np.array([np.hypot(*(points[a] - points[b])) for a, b in edges])
    keep = lengths <= max_ratio * np.median(lengths)
    return [e for e, k in zip(edges, keep) if k]


def _supports(points, count):
    """Points on the outer rim, spread roughly evenly by angle (360/count apart).

    Only the outer 40% of points by radius qualify, so a support never sits
    on the inner edge of a ring.
    """
    angle = np.arctan2(points[:, 1], points[:, 0])
    radius = np.hypot(points[:, 0], points[:, 1])
    start = angle[np.argmax(radius)]
    inner = radius < np.quantile(radius, 0.6)
    chosen = []
    for k in range(count):
        gap = np.abs((angle - start - 2 * np.pi * k / count + np.pi) % (2 * np.pi) - np.pi)
        score = gap - 0.15 * radius
        score[inner] = np.inf
        score[chosen] = np.inf
        chosen.append(int(np.argmin(score)))
    return chosen


def net_normal_modes(points, masses, edges, stiffness, clamped):
    """Small-oscillation frequencies (Hz) about the rest shape, supports clamped."""
    from scipy.linalg import eigh

    free = [i for i in range(len(points)) if i not in set(clamped)]
    slot = {node: k for k, node in enumerate(free)}
    K = np.zeros((2 * len(free), 2 * len(free)))
    for (a, b), k in zip(edges, stiffness):
        u = (points[b] - points[a]) / np.hypot(*(points[b] - points[a]))
        block = k * np.outer(u, u)
        for i, j, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            if i in slot and j in slot:
                K[2 * slot[i]:2 * slot[i] + 2, 2 * slot[j]:2 * slot[j] + 2] += sign * block
    eigenvalues = eigh(K, np.diag(np.repeat(masses[free], 2)), eigvals_only=True)
    return np.sqrt(np.maximum(eigenvalues, 0.0)) / (2 * np.pi)


def scatter_net_scene(rng: np.random.Generator | None = None, *, hole: bool | None = None,
                      resonant: bool | None = None):
    """Randomly scattered masses joined by a triangulated spring net.

    Sometimes the net has a hole and reads as an irregular ring. It lies in
    a horizontal plane; two supports on its rim move sinusoidally and a third
    is fixed. With probability NET_RESONANCE_PROBABILITY both supports drive
    one of the net's five lowest normal modes with a small amplitude, so the
    motion builds up. Masses repel springs they do not belong to, so the net
    cannot fold through itself. Every spring starts at its rest length.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    if hole is None:
        hole = bool(rng.random() < NET_HOLE_PROBABILITY)
    if resonant is None:
        resonant = bool(rng.random() < NET_RESONANCE_PROBABILITY)
    if hole:
        hole_centre = rng.uniform(-0.4, 0.4, 2)
        points = _scatter(rng, int(rng.integers(22, 29)), 1.6, 4.0, 0.8,
                          centre=hole_centre, hole=1.4)
        edges = _triangulated_edges(points, hole_centre, 1.9)
    else:
        points = _scatter(rng, int(rng.integers(16, 23)), 0.0, 3.4, 0.85)
        edges = _triangulated_edges(points)
    masses = np.exp(rng.uniform(np.log(0.3), np.log(3.0), len(points)))
    rest = np.array([np.hypot(*(points[a] - points[b])) for a, b in edges])
    stiffness = rng.uniform(10, 18, len(edges))

    driven, fixed = (lambda s: (s[:2], s[2]))(_supports(points, 3))
    chains = [{"N": 0, "pivot": p, "pivot_mass": float(m)} for p, m in zip(points, masses)]
    chains[fixed]["free_pivot"] = False
    if resonant:
        modes = net_normal_modes(points, masses, edges, stiffness, [*driven, fixed])
        frequency = float(modes[int(rng.integers(0, 5))])
    for n, i in enumerate(driven):
        radial = points[i] / np.hypot(*points[i])
        direction = radial if n == 0 else np.array([-radial[1], radial[0]])
        amplitude = np.abs(direction) * (rng.uniform(0.12, 0.2) if resonant
                                         else rng.uniform(0.35, 0.6))
        freq = frequency if resonant else float(rng.uniform(0.3, 0.6))
        phase = rng.uniform(0, 2 * np.pi, 2)
        chains[i].update(free_pivot=False, pivot_drive={
            # Centred so that the support starts exactly at its rest point.
            "centre": tuple(points[i] - amplitude * np.sin(phase)),
            "amp": tuple(amplitude), "freq": (freq, freq), "phase": tuple(phase)})

    springs, connections = [], []
    for (a, b), length, k in zip(edges, rest, stiffness):
        _edge(springs, connections, a, b, length, k)
    return dict(chains=chains, springs=springs, connections=connections, g=0.0, d=0.04,
                repulsion={"range": 0.35 * float(np.median(rest)), "stiffness": 80.0})


# --------------------------------------------------------------------------- #
# Trampoline on pendulums: chains around a circle hold a prestressed membrane #
# --------------------------------------------------------------------------- #

TRAMPOLINE_PRESTRESS = 0.92   # membrane springs start stretched by 1/0.92


def trampoline_scene(rng: np.random.Generator | None = None, *, driven: int | None = None):
    """A trampoline on pendulums, in a horizontal plane (g = 0).

    Chains hang inward from pivots on a circle, at slightly uneven angles and
    with different lengths. Their tips and randomly scattered free masses inside
    are joined by a triangulated spring membrane. The springs start a little
    stretched, so the membrane pulls the chains taut toward the centre. Two or
    three pivots, spread evenly around the circle, move mostly along their
    chains. Free masses repel springs they do not belong to.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    if driven is None:
        driven = int(rng.integers(2, 4))
    count, links = int(rng.integers(10, 15)), int(rng.integers(4, 8))
    radius = rng.uniform(4.6, 5.4)
    step = 2 * np.pi / count
    theta = np.sort(np.arange(count) * step + rng.uniform(-0.25, 0.25, count) * step) \
        + rng.uniform(0, 2 * np.pi)
    reach = radius * rng.uniform(0.28, 0.4, count)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    pivots = radius * unit
    tips = (radius - reach)[:, None] * unit
    inner = _scatter(rng, int(rng.integers(22, 34)), 0.0, (radius - reach).min() - 0.5, 0.75)
    points = np.vstack([tips, inner])                 # tips first, then free masses
    edges = _triangulated_edges(points, max_ratio=2.0)

    link_mass, tip_mass = rng.uniform(0.03, 0.06), rng.uniform(0.4, 0.8)
    chains = []
    for i in range(count):
        masses = np.full(links, link_mass)
        masses[-1] = tip_mass
        chains.append({"N": links, "pivot": pivots[i], "l": float(reach[i] / links),
                       "alpha0": float(np.arctan2(-unit[i, 0], unit[i, 1])),  # inward
                       "masses": masses})
    inner_mass = np.exp(rng.uniform(np.log(0.3), np.log(2.0), len(inner)))
    chains += [{"N": 0, "pivot": p, "pivot_mass": float(m)} for p, m in zip(inner, inner_mass)]

    start = int(rng.integers(count))
    for i in sorted({(start + k * count // driven) % count for k in range(driven)}):
        tangent = np.array([-unit[i, 1], unit[i, 0]])
        amplitude = rng.uniform(0.35, 0.7) * unit[i] + rng.uniform(0.0, 0.35) * tangent
        freq = float(rng.uniform(0.3, 0.7))
        chains[i]["pivot_drive"] = {      # starts at the pivot: sin(0) = sin(pi) = 0
            "centre": tuple(pivots[i]), "amp": tuple(np.abs(amplitude)),
            "freq": (freq, freq), "phase": tuple(np.where(amplitude < 0, np.pi, 0.0))}

    kappa = rng.uniform(10, 20)
    springs, connections = [], []
    for a, b in edges:
        rest = TRAMPOLINE_PRESTRESS * float(np.hypot(*(points[a] - points[b])))
        springs.append({"kappa": float(kappa * rng.uniform(0.8, 1.2)), "rest_length": rest})
        for node in (a, b):
            connections.append({"chain": node, "joint": links if node < count else 0,
                                "spring": len(springs) - 1})
    rest = [s["rest_length"] for s in springs]
    return dict(chains=chains, springs=springs, connections=connections, g=0.0, d=0.03,
                repulsion={"range": 0.3 * float(np.median(rest)), "stiffness": 80.0})


ELASTIC_SCENES = {"ring": ring_scene, "mesh": mesh_scene, "pendulum_ring": pendulum_ring_scene,
                  "net": scatter_net_scene, "trampoline": trampoline_scene}
