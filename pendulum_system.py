"""
pendulum_system.py — Chain-pendulum network.

A network of K chain pendulums coupled by M springs. The model
generalizes coupled_pendulums.py (two chains, one spring) in two
directions:

1.  Multiple springs (M ≥ 1), each tying together ≥ 2 chain joints with
    pairwise potential

        U_spring = (κ/2) Σ_{i<j ∈ spring} (|r_i − r_j| - L0)²

    with rest length L0 = 0 by default (the original centroid coupling).
    Positive rest lengths support elastic rings and meshes.

2.  A chain may itself be a "bridge" between two springs.  In that case
    its pivot is no longer a fixed point in space — it becomes a
    dynamical degree of freedom (the pivot can move) that's tied to one
    spring, while another joint of the same chain is tied to a second
    spring.

A "connection" record is just (chain index, joint index, spring index).
Joint indexing convention:

    joint = 0   →  the chain's pivot (start)
    joint = k   →  the hinge after link k − 1, i.e. point reached after
                   k links from the pivot
    joint = N   →  the chain's tip (end)

By default, a chain is "free-pivot" if it has a connection at joint 0;
an explicit free_pivot flag overrides this for anchored mesh nodes.
The state vector for a free chain is (x_p, y_p, α₁, …, α_N);
otherwise just (α₁, …, α_N).  At every step we build the appropriate
extended (2 + N) × (2 + N) mass matrix per chain, including the
cross-coupling terms between pivot motion and angles, and solve it.

Undriven networks with d = 0 conserve energy up to integration error.
Regression tests cover energy conservation with free-pivot bridges and
trajectory agreement with high-precision reference integrations.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from datetime import date


CHAIN_COLORS = [
    "royalblue", "seagreen", "darkorange", "purple", "teal",
    "crimson", "olive", "saddlebrown", "deeppink", "navy",
]


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _chain_matrices(N: int, masses: np.ndarray):
    """Pre-compute M̃[i,j] = Σ_{k≥max(i,j)} m_k and M̂[i] = Σ_{k≥i} m_k."""
    M_hat = np.cumsum(masses[::-1])[::-1]
    i_idx, j_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    M_tilde = M_hat[np.maximum(i_idx, j_idx)]
    return M_hat, M_tilde


def _reach_config(pivot, target, n_links: int):
    """A bar of n_links rigid links from pivot straight to target.

    Returns (link_length, angle).  All n_links share the same angle.
    """
    dx = target[0] - pivot[0]
    dy = target[1] - pivot[1]
    D = float(np.hypot(dx, dy))
    if D == 0.0 or n_links == 0:
        raise ValueError("target coincides with pivot, or n_links=0")
    return D / n_links, float(np.arctan2(dx, -dy))


def _link_positions(angles: np.ndarray, l: float, pivots: np.ndarray):
    """(N, T) angles + (2, T) per-frame pivots → (N+1, T) point arrays."""
    sin_a, cos_a = np.sin(angles), np.cos(angles)
    x = pivots[0:1] + np.cumsum(l * sin_a, axis=0)
    y = pivots[1:2] - np.cumsum(l * cos_a, axis=0)
    x = np.vstack([pivots[0:1], x])
    y = np.vstack([pivots[1:2], y])
    return x, y


def _spring_forces(points: np.ndarray, kappa: float, rest_length: float):
    """Equal-and-opposite pair forces, with a smooth norm at coincidence.

    For L0 > 0 the potential uses sqrt(distance**2 + epsilon**2),
    epsilon = 1e-9 * L0. This removes the undefined direction at zero
    separation while changing ordinary spring lengths below roundoff.
    """
    if rest_length == 0:
        return -kappa * (len(points) * points - points.sum(axis=0))
    delta = points[:, None, :] - points[None, :, :]
    distance = np.sqrt(np.sum(delta * delta, axis=2) + (1e-9 * rest_length) ** 2)
    scale = -kappa * (1.0 - rest_length / distance)
    return np.sum(scale[:, :, None] * delta, axis=1)


def _spring_curve(start, end, coils=7, width=0.08):
    """A drawn coil; only its endpoints enter the physical model."""
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 1e-12:
        return np.stack([start, end])
    along = np.linspace(0.0, 1.0, 4 * coils + 1)
    taper = np.minimum(1.0, np.minimum(along, 1.0 - along) / 0.12)
    side = np.sin(2 * np.pi * coils * along) * taper * min(width, length * 0.12)
    normal = np.array([-delta[1], delta[0]]) / length
    return start + along[:, None] * delta + side[:, None] * normal


def _initial_vector(value, size, name):
    try:
        result = np.broadcast_to(np.asarray(value, dtype=float), (size,)).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must be a scalar or have shape ({size},)") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _repulsion(points, rp, ra, rb, reach, stiffness):
    """Soft node-segment contact forces and their potential energy.

    For each (node p, segment a-b) pair at distance d < reach the potential
    is stiffness * (reach - d)**3 / (3 * reach): zero, with zero force and
    zero curvature, at the edge of its range. The closest point on the
    segment is c = a + t (b - a); by the envelope theorem the gradient of d
    is n = (p - c) / d for p, -(1 - t) n for a and -t n for b, so the
    forces are equal and opposite and conserve energy.
    """
    forces = np.zeros_like(points)
    if rp.size == 0:
        return forces, 0.0
    a, b, x = points[ra], points[rb], points[rp]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", x - a, ab)
                / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0.0, 1.0)
    gap = x - (a + t[:, None] * ab)
    d = np.sqrt(np.einsum("ij,ij->i", gap, gap) + (1e-9 * reach) ** 2)
    active = d < reach
    if not active.any():
        return forces, 0.0
    t, gap, d = t[active], gap[active], d[active]
    overlap = reach - d
    push = (stiffness * overlap ** 2 / reach / d)[:, None] * gap
    n_points = len(points)
    for idx, weight in ((rp[active], 1.0), (ra[active], -(1.0 - t)), (rb[active], -t)):
        f = push * (weight[:, None] if np.ndim(weight) else weight)
        forces[:, 0] += np.bincount(idx, f[:, 0], n_points)
        forces[:, 1] += np.bincount(idx, f[:, 1], n_points)
    return forces, float(np.sum(stiffness * overlap ** 3 / (3.0 * reach)))


def _find_ffmpeg():
    """Locate the ffmpeg binary, with fallbacks for macOS conda envs.

    GUI-launched and conda-shipped Pythons sometimes get a $PATH that
    doesn't include /opt/homebrew/bin or /usr/local/bin, so plain
    ``shutil.which`` returns None even when ffmpeg is installed.  We
    look in the standard install locations as a fallback.
    """
    import os
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found

    candidates = [
        "/opt/homebrew/bin/ffmpeg",   # Apple Silicon Homebrew
        "/usr/local/bin/ffmpeg",      # Intel Homebrew, manual installs
        "/usr/bin/ffmpeg",            # Linux
        "/opt/local/bin/ffmpeg",      # MacPorts
    ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _make_driver(spec: dict):
    """Build pivot driver functions from a spec dict.

    Returns (pos_fn, vel_fn, acc_fn), each taking time t (scalar) and
    returning a length-2 numpy array.  Defaults: amp=0, freq=0, phase=0.
    """
    centre = np.asarray(spec["centre"], dtype=float)
    amp = np.asarray(spec.get("amp", (0.0, 0.0)), dtype=float)
    freq = np.asarray(spec.get("freq", (0.0, 0.0)), dtype=float)
    phase = np.asarray(spec.get("phase", (0.0, 0.0)), dtype=float)
    omega = 2.0 * np.pi * freq

    def pos(t):
        return centre + amp * np.sin(omega * t + phase)

    def vel(t):
        return amp * omega * np.cos(omega * t + phase)

    def acc(t):
        return -amp * omega ** 2 * np.sin(omega * t + phase)

    return pos, vel, acc


# --------------------------------------------------------------------------- #
# Simulation                                                                  #
# --------------------------------------------------------------------------- #

def simulate_network(
    chains: list[dict],
    springs: list[dict],
    connections: Iterable[dict],
    g: float = 9.8,
    d: float = 1.0,
    t_max: float = 10.0,
    n_frames: int = 240,
    method: str = "DOP853",
    rtol: float = 1.0e-8,
    atol: float = 1.0e-10,
    repulsion: dict | None = None,
):
    """Simulate a network of chain pendulums coupled by springs.

    Parameters
    ----------
    chains : list of dicts.  Each dict has:
        ``N``        — number of links; 0 represents a point at the pivot
        ``pivot``    — (x, y) pivot location.  Required if no connection
                       at joint 0 and no ``pivot_drive``.
        ``pivot_drive`` — optional dict for a *driven* (time-dependent)
                       pivot.  Mutually exclusive with a connection at
                       joint 0.  Keys:
                            ``centre`` : (x0, y0) — equilibrium position
                            ``amp``    : (ax, ay) — oscillation amplitude
                            ``freq``   : (fx, fy) — frequency in Hz
                            ``phase``  : (px, py) — phase in radians
                       The pivot then moves as
                            x(t) = x0 + ax · sin(2π·fx·t + px)
                            y(t) = y0 + ay · sin(2π·fy·t + py)
                       The chain's equations of motion gain a fictitious
                       force ∝ pivot acceleration, exactly as in the
                       non-inertial frame moving with the pivot.
        ``masses``   — optional, length-N array (default 0.25 each)
        ``l``        — optional, fixed link length.  When the chain has
                       a "secondary" connection (joint > 0 to some
                       spring), the link length is auto-computed from
                       geometry to stretch from pivot to that spring's
                       anchor; ``l`` overrides that if provided.
        ``pivot_mass`` — optional, only used if the chain has a free
                       pivot.  Without it the mass matrix is singular
                       (a point-mass chain has no inertia at the pivot
                       itself, so the linearized system loses rank).
                       Default 0.25, matching default link mass.
        ``free_pivot`` — optional bool overriding inference from joint 0.
                       False allows fixed/driven nodes in a spring mesh.
                       An explicit ``pivot`` sets a free pivot's initial
                       position, otherwise the first joint-0 anchor is used.
        ``alpha0``   — optional scalar or N angles; with this supplied,
                       auto-stretching to a spring anchor is disabled and
                       ``l`` defaults to 0.5. Use for nonzero-rest springs.
        ``omega0``   — optional scalar or N initial angular velocities.
        ``pivot_velocity0`` — optional (vx, vy), for free pivots only.

    springs : list of dicts.  Each has:
        ``anchor``  — (x, y) used for legacy automatic initial geometry.
                      Not needed when connected chains specify geometry.
        ``kappa``   — finite, non-negative stiffness
        ``rest_length`` — non-negative pairwise rest length, default 0.
                      A spring with more than two joints couples every pair.

    connections : iterable of dicts.  Each:
        ``chain``   — index into ``chains``
        ``joint``   — joint index in [0, N].  0 = pivot, N = tip.
        ``spring``  — index into ``springs``

    repulsion : optional dict ``{"range": r, "stiffness": k}``.  Adds a
        soft contact between every point mass (a chain with N = 0) and
        every finite-rest spring between two other point masses, so nodes
        cannot pass through edges and meshes do not fold over themselves.
        The force grows as k (r - d)² / r inside distance r and the
        potential is conservative.

    Returns
    -------
    dict with keys
        t, angles (list of (N, T) per chain), pivots (list of (2, T) per
        chain — constant for fixed-pivot chains), angular_velocities,
        pivot_velocities, chains, springs, connections, solver_stats,
        and ``repulsion`` (None, or its settings and pair arrays).
    """
    if not chains:
        raise ValueError("Need at least one chain.")
    if not springs:
        raise ValueError("Need at least one spring.")

    connections = [dict(c) for c in connections]
    K = len(chains)
    for i, spring in enumerate(springs):
        for key, value in (("kappa", spring["kappa"]),
                           ("rest_length", spring.get("rest_length", 0.0))):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"spring {i}: {key} must be finite and non-negative")
    connection_keys = [(c["chain"], c["joint"], c["spring"]) for c in connections]
    if len(set(connection_keys)) != len(connection_keys):
        raise ValueError("Duplicate chain/joint/spring connection")

    # Per-chain incoming connections, and free-pivot flag.
    chain_conns: list[list[dict]] = [[] for _ in range(K)]
    for c in connections:
        ci = c["chain"]
        if not (0 <= ci < K):
            raise ValueError(f"connection has chain={ci}, out of range")
        chain_conns[ci].append(c)
    free_pivot = [
        ch.get("free_pivot", any(c["joint"] == 0 for c in cc))
        for ch, cc in zip(chains, chain_conns)
    ]

    # Build chain_data: geometry, mass matrices, initial conditions.
    chain_data = []
    for i, ch in enumerate(chains):
        N = int(ch["N"])
        if N < 0 or N != ch["N"]:
            raise ValueError(f"chain {i}: N must be a non-negative integer")
        masses = ch.get("masses", None)
        if masses is None:
            masses = np.full(N, 0.25)
        masses = np.asarray(masses, dtype=float)
        if masses.shape != (N,):
            raise ValueError(f"chain {i}: masses must have shape ({N},)")
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError(f"chain {i}: masses must be finite and positive")

        my_conns = chain_conns[i]
        for c in my_conns:
            if not (0 <= c["joint"] <= N):
                raise ValueError(f"chain {i}: joint={c['joint']} out of [0, {N}]")
            if not (0 <= c["spring"] < len(springs)):
                raise ValueError(f"chain {i}: spring={c['spring']} out of range")

        # Determine pivot kind: free (connection at joint=0),
        # driven (pivot_drive given), or fixed (pivot given).
        has_drive = "pivot_drive" in ch
        if free_pivot[i] and has_drive:
            raise ValueError(
                    f"chain {i}: a free pivot cannot also have pivot_drive; "
                    "set free_pivot=False for a prescribed moving support"
            )

        driver = (None, None, None)
        if free_pivot[i]:
            if "pivot" in ch:
                pivot_init = np.asarray(ch["pivot"], dtype=float)
            else:
                pivot_conn = next((c for c in my_conns if c["joint"] == 0), None)
                if pivot_conn is None:
                    raise ValueError(f"chain {i}: a free pivot needs an initial position")
                pivot_init = np.asarray(springs[pivot_conn["spring"]]["anchor"], dtype=float)
        elif has_drive:
            driver = _make_driver(ch["pivot_drive"])
            pivot_init = driver[0](0.0)
        else:
            if "pivot" not in ch:
                raise ValueError(
                    f"chain {i}: must specify 'pivot', 'pivot_drive', or "
                    "have a connection at joint 0"
                )
            pivot_init = np.asarray(ch["pivot"], dtype=float)
        if pivot_init.shape != (2,) or not np.isfinite(pivot_init).all():
            raise ValueError(f"chain {i}: pivot must be a finite pair")

        # Initial link length & angles.  If the chain has a secondary
        # connection (joint > 0) we stretch toward that spring's anchor.
        secondary = [c for c in my_conns if c["joint"] > 0]
        if "alpha0" in ch:
            l = ch.get("l", 0.5)
            alpha_init = _initial_vector(ch["alpha0"], N, f"chain {i}: alpha0")
        elif secondary:
            sc = secondary[0]
            target = np.asarray(springs[sc["spring"]]["anchor"], dtype=float)
            l_geom, alpha_geom = _reach_config(pivot_init, target, sc["joint"])
            l = ch.get("l", l_geom)
            alpha_init = np.zeros(N)
            alpha_init[: sc["joint"]] = alpha_geom
            # Links beyond stay at angle 0 (hanging straight down).
        else:
            l = ch.get("l", 0.5)
            alpha_init = np.zeros(N)

        if not np.isfinite(l) or l <= 0:
            raise ValueError(f"chain {i}: l must be finite and positive")
        omega_init = _initial_vector(ch.get("omega0", 0.0), N, f"chain {i}: omega0")
        pivot_velocity_init = _initial_vector(ch.get("pivot_velocity0", (0, 0)), 2,
                                             f"chain {i}: pivot_velocity0")

        M_hat, M_tilde = _chain_matrices(N, masses)
        # Pivot mass: small inertia attached at the pivot itself, which
        # makes the mass matrix non-singular for free-pivot chains.
        # For fixed-pivot chains it has no effect.
        pivot_mass = float(ch.get("pivot_mass", 0.25 if free_pivot[i] else 0.0))
        if free_pivot[i] and (not np.isfinite(pivot_mass) or pivot_mass <= 0):
            raise ValueError(f"chain {i}: free pivot_mass must be finite and positive")
        chain_data.append({
            "N": N, "l": float(l), "masses": masses,
            "M_hat": M_hat, "M_tilde": M_tilde,
            "M_total": float(masses.sum()),
            "pivot_mass": pivot_mass,
            "pivot_init": pivot_init, "alpha_init": alpha_init,
            "omega_init": omega_init, "pivot_velocity_init": pivot_velocity_init,
            "free_pivot": free_pivot[i],
            "driven": has_drive,
            "driver": driver,        # (pos_fn, vel_fn, acc_fn) or (None,)*3
            "connections": my_conns,
            "joint_indices": sorted({c["joint"] for c in my_conns}),
        })

    # State layout — per chain, q-block has size N (fixed pivot) or N + 2.
    block_sizes = [cd["N"] + (2 if cd["free_pivot"] else 0) for cd in chain_data]
    offsets = [0]
    for s in block_sizes:
        offsets.append(offsets[-1] + s)
    total_dof = offsets[-1]   # # of generalized coords (and same for velocities)
    if total_dof == 0:
        raise ValueError("Need at least one dynamic degree of freedom")

    # Group connections by spring.
    springs_conns = [[] for _ in springs]
    for c in connections:
        springs_conns[c["spring"]].append(c)

    # ----- Vectorised spring layout ---------------------------------------- #
    # Each distinct (chain, joint) attachment is one row of a point array.
    # Every spring is expanded into the pairwise edges of its potential, so
    # all spring forces come from one array operation per RHS call.  For a
    # zero-rest hub the pair forces sum to the original centroid force
    # -κ (n r_i - Σ r).
    attach_keys = sorted({(c["chain"], c["joint"]) for c in connections})
    attach_index = {key: n for n, key in enumerate(attach_keys)}
    n_attach = len(attach_keys)
    edge_a, edge_b, edge_k, edge_rest = [], [], [], []
    for s_idx, sc in enumerate(springs_conns):
        idx = [attach_index[(c["chain"], c["joint"])] for c in sc]
        for p in range(len(idx)):
            for q in range(p + 1, len(idx)):
                edge_a.append(idx[p])
                edge_b.append(idx[q])
                edge_k.append(float(springs[s_idx]["kappa"]))
                edge_rest.append(float(springs[s_idx].get("rest_length", 0.0)))
    edge_a = np.asarray(edge_a, dtype=int)
    edge_b = np.asarray(edge_b, dtype=int)
    edge_k = np.asarray(edge_k, dtype=float)
    edge_rest = np.asarray(edge_rest, dtype=float)
    finite = np.flatnonzero(edge_rest > 0)
    all_finite = finite.size == edge_a.size
    finite_a, finite_b = edge_a[finite], edge_b[finite]
    finite_rest = edge_rest[finite]
    finite_eps2 = (1e-9 * finite_rest) ** 2

    # Where each attachment's position comes from: a constant (fixed
    # pivot), the state vector (free pivot), a driver, or a chain's links.
    attach_const = np.zeros((n_attach, 2))
    free_rows, free_state = [], []
    driven_rows = []
    link_rows = [[] for _ in range(K)]      # per chain: (joint > 0, row)
    chain_rows = [[] for _ in range(K)]     # per chain: every row
    for n, (ci, j) in enumerate(attach_keys):
        cd = chain_data[ci]
        chain_rows[ci].append(n)
        if j > 0:
            link_rows[ci].append((j, n))
        elif cd["free_pivot"]:
            free_rows.append(n)
            free_state.append(offsets[ci])
        elif cd["driven"]:
            driven_rows.append((n, cd["driver"][0]))
        else:
            attach_const[n] = cd["pivot_init"]
    free_rows = np.asarray(free_rows, dtype=int)
    free_state = np.asarray(free_state, dtype=int)

    # Free point masses (N = 0) are integrated together; chains with links
    # keep their per-chain mass-matrix solve.
    link_chains = [i for i, cd in enumerate(chain_data) if cd["N"] > 0]
    node_chains = [i for i, cd in enumerate(chain_data)
                   if cd["N"] == 0 and cd["free_pivot"]]
    node_x = np.asarray([offsets[i] for i in node_chains], dtype=int)
    node_rows = np.asarray([attach_index.get((i, 0), n_attach) for i in node_chains],
                           dtype=int)   # n_attach → an always-zero force row
    node_mass = np.asarray([chain_data[i]["pivot_mass"] for i in node_chains])

    rep = None
    if repulsion:
        reach = float(repulsion["range"])
        rep_k = float(repulsion["stiffness"])
        if not (np.isfinite(reach) and reach > 0 and np.isfinite(rep_k) and rep_k >= 0):
            raise ValueError("repulsion range must be positive and stiffness non-negative")
        nodes = sorted(n for n, (ci, j) in enumerate(attach_keys) if chain_data[ci]["N"] == 0)
        node_set = set(nodes)
        segments = sorted({(min(a, b), max(a, b))
                           for a, b, r in zip(edge_a, edge_b, edge_rest)
                           if r > 0 and a in node_set and b in node_set})
        rep_nodes = np.asarray(nodes, dtype=int)
        seg_a = np.asarray([a for a, _ in segments], dtype=int)
        seg_b = np.asarray([b for _, b in segments], dtype=int)
        # Every (node, segment) pair with the node not an endpoint.  Reported
        # in the result; the RHS only evaluates the nearby ones (see below).
        all_p = np.repeat(rep_nodes, seg_a.size)
        all_a, all_b = np.tile(seg_a, rep_nodes.size), np.tile(seg_b, rep_nodes.size)
        keep = (all_p != all_a) & (all_p != all_b)
        rep = (all_p[keep], all_a[keep], all_b[keep], reach, rep_k)
        # Verlet neighbour list: pairs closer than reach + skin at the last
        # rebuild.  A node and a segment each move at most half the skin
        # before the next rebuild, so their distance shrinks by at most the
        # skin and every pair within reach is in the list: the forces are
        # exactly those of the full pair set.
        skin = reach
        nbr = {"ref": None, "pairs": None}

        def _neighbour_pairs(P):
            if rep[0].size == 0:
                return rep[:3]
            X = P[rep_nodes]
            ref = nbr["ref"]
            if ref is not None and np.max(np.einsum("ij,ij->i", X - ref, X - ref)) < (0.5 * skin) ** 2:
                return nbr["pairs"]
            A, B = P[seg_a], P[seg_b]
            half = 0.5 * np.sqrt(np.max(np.einsum("ij,ij->i", B - A, B - A)))
            hits = cKDTree(0.5 * (A + B)).query_ball_point(X, reach + skin + half)
            counts = np.fromiter((len(h) for h in hits), dtype=int, count=len(hits))
            cand_s = np.fromiter((j for h in hits for j in h), dtype=int, count=int(counts.sum()))
            cand_p = np.repeat(rep_nodes, counts)
            pa, pb = seg_a[cand_s], seg_b[cand_s]
            ok = (cand_p != pa) & (cand_p != pb)
            cand_p, pa, pb = cand_p[ok], pa[ok], pb[ok]
            ab = P[pb] - P[pa]
            t = np.clip(np.einsum("ij,ij->i", P[cand_p] - P[pa], ab)
                        / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0.0, 1.0)
            gap = P[cand_p] - (P[pa] + t[:, None] * ab)
            near = np.einsum("ij,ij->i", gap, gap) < (reach + skin) ** 2
            nbr["ref"] = X.copy()
            nbr["pairs"] = (cand_p[near], pa[near], pb[near])
            return nbr["pairs"]

    # ----- ODE RHS --------------------------------------------------------- #
    def deriv(t, state):
        out = np.empty_like(state)
        q_all = state[:total_dof]
        qd_all = state[total_dof:]

        # Attachment positions.
        P = attach_const.copy()
        if free_rows.size:
            P[free_rows, 0] = q_all[free_state]
            P[free_rows, 1] = q_all[free_state + 1]
        for n, pos_fn in driven_rows:
            P[n] = pos_fn(t)

        # Per-chain views for chains with links.  For driven chains, the
        # pivot position and velocity come from the driver evaluated at t.
        cs = {}
        for i in link_chains:
            cd = chain_data[i]
            q = state[offsets[i]:offsets[i + 1]]
            qd = state[total_dof + offsets[i]:total_dof + offsets[i + 1]]
            if cd["free_pivot"]:
                cur = {"pivot": q[:2], "alpha": q[2:],
                       "pivot_vel": qd[:2], "omega": qd[2:]}
            elif cd["driven"]:
                pos_fn, vel_fn, acc_fn = cd["driver"]
                cur = {"pivot": pos_fn(t), "alpha": q,
                       "pivot_vel": vel_fn(t), "omega": qd, "pivot_acc": acc_fn(t)}
            else:
                cur = {"pivot": cd["pivot_init"], "alpha": q,
                       "pivot_vel": np.zeros(2), "omega": qd}
            cur["sin"] = np.sin(cur["alpha"])
            cur["cos"] = np.cos(cur["alpha"])
            if link_rows[i]:
                l, pv = cd["l"], cur["pivot"]
                xs = pv[0] + l * np.cumsum(cur["sin"])
                ys = pv[1] - l * np.cumsum(cur["cos"])
                for j, n in link_rows[i]:
                    P[n, 0] = xs[j - 1]
                    P[n, 1] = ys[j - 1]
            cs[i] = cur

        # Spring forces on every attachment, plus an always-zero last row.
        F = np.zeros((n_attach + 1, 2))
        if edge_a.size:
            delta = P[edge_a] - P[edge_b]
            scale = -edge_k
            if finite.size:
                d_f = delta if all_finite else delta[finite]
                dist = np.sqrt(np.einsum("ij,ij->i", d_f, d_f) + finite_eps2)
                if all_finite:
                    scale = -edge_k * (1.0 - finite_rest / dist)
                else:
                    scale = scale.copy()
                    scale[finite] *= 1.0 - finite_rest / dist
            f = scale[:, None] * delta
            for axis in (0, 1):
                F[:n_attach, axis] += (np.bincount(edge_a, f[:, axis], n_attach)
                                       - np.bincount(edge_b, f[:, axis], n_attach))
        if rep is not None:
            F[:n_attach] += _repulsion(P, *_neighbour_pairs(P), reach, rep_k)[0]

        # Free point masses: m a = F - d v - m g ŷ.
        if node_chains:
            vx, vy = qd_all[node_x], qd_all[node_x + 1]
            Fn = F[node_rows]
            out[node_x] = vx
            out[node_x + 1] = vy
            out[total_dof + node_x] = (Fn[:, 0] - d * vx) / node_mass
            out[total_dof + node_x + 1] = (Fn[:, 1] - d * vy) / node_mass - g

        # Per-chain dynamics for chains with links.
        for i in link_chains:
            cd = chain_data[i]
            cur = cs[i]
            N = cd["N"]; l = cd["l"]
            M_hat, M_tilde = cd["M_hat"], cd["M_tilde"]
            alpha = cur["alpha"]; omega = cur["omega"]
            sin_a, cos_a = cur["sin"], cur["cos"]

            diff = alpha[:, None] - alpha[None, :]
            cos_d = np.cos(diff); sin_d = np.sin(diff)

            # Standard angle dynamics: M_aa α̈ + ... = b_alpha
            M_aa = (l * l) * M_tilde * cos_d
            b_alpha = (
                -(l * l) * (M_tilde * sin_d) @ (omega ** 2)
                - g * l * M_hat * sin_a
                - d * omega
            )

            # Spring force F at joint j acts on α_0..α_{j-1}, since
            # ∂r_j/∂α_k = l (cos α_k, sin α_k) for k < j.  A joint may belong
            # to several springs; F already holds their sum.
            for j, n in link_rows[i]:
                Fj = F[n]
                b_alpha[:j] += l * (Fj[0] * cos_a[:j] + Fj[1] * sin_a[:j])

            # Driven pivot: fictitious inertial force.  A pivot
            # accelerating with a_p in the lab frame is equivalent to a
            # uniform pseudo-gravity -a_p acting on every mass.  This
            # adds  -l · M_hat[k] · (a_px·cos α_k + a_py·sin α_k)  to b.
            if cd["driven"]:
                a_p = cur["pivot_acc"]
                b_alpha -= l * M_hat * (a_p[0] * cos_a + a_p[1] * sin_a)

            if cd["free_pivot"]:
                M_eff = cd["M_total"] + cd["pivot_mass"]   # inertia at pivot
                pivot_vel = cur["pivot_vel"]

                # Augmented (N+2) x (N+2) mass matrix.
                # | M_pp   M_pα |   | ẍ_p ÿ_p |
                # | M_pαᵀ  M_aa |   |    α̈    |
                # Pivot mass m_p adds m_p · I to M_pp; this resolves the
                # rank deficiency that point-mass chains otherwise cause.
                M_pa = np.empty((2, N))
                M_pa[0] = M_hat * l * cos_a
                M_pa[1] = M_hat * l * sin_a
                M_full = np.empty((N + 2, N + 2))
                M_full[:2, :2] = M_eff * np.eye(2)
                M_full[:2, 2:] = M_pa
                M_full[2:, :2] = M_pa.T
                M_full[2:, 2:] = M_aa

                # Pivot RHS: kinetic-energy cross-terms + gravity + damping.
                # Translating the pivot translates EVERY attached joint, so
                # tip/interior spring forces act on it as well.
                F_chain = F[chain_rows[i]].sum(axis=0)
                b_full = np.empty(N + 2)
                b_full[0] = (float(np.sum(M_hat * l * sin_a * omega ** 2))
                             - d * pivot_vel[0] + F_chain[0])
                b_full[1] = (-float(np.sum(M_hat * l * cos_a * omega ** 2))
                             - M_eff * g - d * pivot_vel[1] + F_chain[1])
                b_full[2:] = b_alpha

                accel = np.linalg.solve(M_full, b_full)
                out[offsets[i]:offsets[i + 1]] = np.concatenate([pivot_vel, omega])
                out[total_dof + offsets[i]:total_dof + offsets[i + 1]] = accel
            else:
                accel = np.linalg.solve(M_aa, b_alpha)
                out[offsets[i]:offsets[i + 1]] = omega
                out[total_dof + offsets[i]:total_dof + offsets[i + 1]] = accel

        return out

    # Build the initial state.
    state0 = np.zeros(2 * total_dof)
    for i, cd in enumerate(chain_data):
        if cd["free_pivot"]:
            state0[offsets[i]:offsets[i] + 2] = cd["pivot_init"]
            state0[offsets[i] + 2:offsets[i + 1]] = cd["alpha_init"]
            state0[total_dof + offsets[i]:total_dof + offsets[i] + 2] = cd["pivot_velocity_init"]
            state0[total_dof + offsets[i] + 2:total_dof + offsets[i + 1]] = cd["omega_init"]
        else:
            state0[offsets[i]:offsets[i + 1]] = cd["alpha_init"]
            state0[total_dof + offsets[i]:total_dof + offsets[i + 1]] = cd["omega_init"]

    t_eval = np.linspace(0.0, t_max, n_frames)
    # Small per-chain solves are slower when BLAS starts many worker threads.
    # DOP853 avoids LSODA's repeated dense finite-difference Jacobians while
    # retaining adaptive error control at the requested tolerances.
    with threadpool_limits(limits=1, user_api="blas"):
        sol = solve_ivp(
            deriv, [0.0, t_max], state0,
            t_eval=t_eval, method=method, rtol=rtol, atol=atol,
        )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    if not np.isfinite(sol.y).all():
        # LSODA in particular sometimes silently produces NaN/Inf for
        # very stiff or multi-scale systems while still reporting
        # success=True. Treat that as a failure so the caller can retry.
        raise RuntimeError("ODE integration produced non-finite values "
                           "(likely instability / multi-scale stiffness)")

    # Unpack into per-chain (N, T) angle arrays and (2, T) pivot arrays.
    angles_list = []
    pivots_list = []
    angular_velocities = []
    pivot_velocities = []
    T = sol.y.shape[1]
    for i, cd in enumerate(chain_data):
        if cd["free_pivot"]:
            pivots = sol.y[offsets[i]:offsets[i] + 2, :]
            ang = sol.y[offsets[i] + 2:offsets[i + 1], :]
            angular_velocities.append(sol.y[total_dof + offsets[i] + 2:total_dof + offsets[i + 1]])
            pivot_velocities.append(sol.y[total_dof + offsets[i]:total_dof + offsets[i] + 2])
        elif cd["driven"]:
            pos_fn = cd["driver"][0]
            pivots = np.stack([pos_fn(tt) for tt in sol.t], axis=1)
            ang = sol.y[offsets[i]:offsets[i + 1], :]
            angular_velocities.append(sol.y[total_dof + offsets[i]:total_dof + offsets[i + 1]])
            pivot_velocities.append(np.stack([cd["driver"][1](tt) for tt in sol.t], axis=1))
        else:
            pivots = np.tile(cd["pivot_init"][:, None], (1, T))
            ang = sol.y[offsets[i]:offsets[i + 1], :]
            angular_velocities.append(sol.y[total_dof + offsets[i]:total_dof + offsets[i + 1]])
            pivot_velocities.append(np.zeros_like(pivots))
        angles_list.append(ang)
        pivots_list.append(pivots)

    return {
        "t": sol.t,
        "angles": angles_list,
        "pivots": pivots_list,
        "angular_velocities": angular_velocities,
        "pivot_velocities": pivot_velocities,
        "chains": chain_data,
        "springs": springs,
        "connections": connections,
        "solver_stats": {
            "method": method, "nfev": sol.nfev, "njev": sol.njev,
            "nlu": sol.nlu,
        },
        "repulsion": None if rep is None else {
            "range": rep[3], "stiffness": rep[4], "attach_keys": attach_keys,
            "pairs": rep[:3],
        },
    }


# --------------------------------------------------------------------------- #
# Animation                                                                   #
# --------------------------------------------------------------------------- #

def default_title(result) -> str:
    """Name a network by its size, for scenes without a title of their own."""
    chains, connections = result["chains"], result["connections"]
    has_links = any(cd["N"] > 0 for cd in chains)
    n_springs = sum(sum(c["spring"] == s for c in connections) >= 2
                    for s in range(len(result["springs"])))
    return (f"{'Chain pendulum' if has_links else 'Elastic spring'} network\n"
            f"{len(chains)} {'chains' if has_links else 'nodes'}, {n_springs} "
            f"spring{'s' if n_springs != 1 else ''}")


def animate_network(result, save_path: str | None = None,
                    fps: int = 24, margin: float = 0.05,
                    dpi: int = 200, figsize: float = 10.0,
                    trails: bool = True, energy_color: bool = True,
                    trail_len: int = 60,
                    legend: bool = True, show_date: bool = True,
                    created: str | None = None, title: str | None = None,
                    spring_width_by_stiffness: bool = False,
                    mass_size: float = 140.0,
                    highlight: dict | None = None):
    """Animate the result of ``simulate_network``.

    ``legend`` draws a key explaining the on-screen elements (only the
    ones actually present in the scene).  ``show_date`` stamps the
    creation date in the corner (``created`` overrides it, ISO format).

    Optional visual features:

    ``energy_color`` : colour each link by its kinetic energy — links
        brighten where they move fast, so you can watch energy flow
        through the network.  Set ``False`` to fall back to flat
        per-chain colours.
    ``trails`` : draw fading "phosphor" trails behind each chain's tip,
        of length ``trail_len`` frames.  Set ``False`` to disable.
    ``spring_width_by_stiffness`` : make stiffer finite-rest springs
        thicker, while colour continues to indicate strain.
    ``mass_size`` : marker area of masses and chain tips (smaller for
        scenes with many nodes).
    ``highlight`` : optional ``{"chains": [...], "color": c, "label": s}``;
        the tips of those chains are drawn in colour ``c`` and the legend
        gets an entry ``s`` (e.g. a regular grid inside a random mesh).
    """
    chain_data = result["chains"]
    angles_list = result["angles"]
    pivots_list = result["pivots"]
    springs = result["springs"]
    connections = result["connections"]
    K = len(chain_data)
    has_links = any(cd["N"] > 0 for cd in chain_data)
    energy_color = energy_color and has_links

    # Pre-compute (x, y) of every link for every chain.
    positions = []  # list of (x, y) arrays of shape (N+1, T)
    for cd, ang, piv in zip(chain_data, angles_list, pivots_list):
        positions.append(_link_positions(ang, cd["l"], piv))

    # === FEATURE: energy colour — precompute per-segment kinetic energy ==== #
    # (Delete this block and set energy_color's branches below to disable.)
    # Point speeds come from a finite difference of the link positions in
    # time; per-segment energy ~ mean of its two endpoints' speed².  We
    # normalise by the 95th percentile so a single spike doesn't wash the
    # whole scene out.
    seg_energy = None
    chain_palette = None
    if energy_color:
        t_arr = np.asarray(result["t"], dtype=float)
        dt = np.gradient(t_arr) if t_arr.size > 1 else np.array([1.0])
        raw = []
        for (x, y) in positions:
            vx = np.gradient(x, axis=1) / dt
            vy = np.gradient(y, axis=1) / dt
            sp2 = vx ** 2 + vy ** 2                # (N+1, T)
            raw.append(0.5 * (sp2[:-1] + sp2[1:]))  # (N, T)
        scale = np.percentile(np.concatenate([e.ravel() for e in raw]), 95.0)
        scale = scale if scale > 1e-12 else 1.0
        seg_energy = [np.clip(e / scale, 0.0, 1.0) for e in raw]
        chain_palette = []
        for i in range(K):
            base = np.array(mcolors.to_rgb(CHAIN_COLORS[i % len(CHAIN_COLORS)]))
            lo = 0.30 * base                       # dark = slow
            hi = base + (1.0 - base) * 0.85        # bright = fast
            chain_palette.append((lo, hi))
    # ====================================================================== #

    # Adaptive square plot box.
    all_x = np.concatenate([px[0].ravel() for px in positions])
    all_y = np.concatenate([px[1].ravel() for px in positions])
    cx = 0.5 * (all_x.max() + all_x.min())
    cy = 0.5 * (all_y.max() + all_y.min())
    half = max(np.abs(all_x - cx).max(), np.abs(all_y - cy).max()) * (1 + margin)

    fig, ax = plt.subplots(figsize=(figsize, figsize), dpi=dpi)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", which="major", labelsize=18)

    spring_chain = [[c for c in connections if c["spring"] == s]
                    for s in range(len(springs))]

    title = title or default_title(result)
    ax.set_title(title, fontsize=22)

    # Static markers: only truly-fixed pivots (free and driven pivots move).
    fixed_pivots = np.array(
        [cd["pivot_init"] for cd in chain_data
         if not cd["free_pivot"] and not cd["driven"]]
    )
    if fixed_pivots.size:
        ax.scatter(fixed_pivots[:, 0], fixed_pivots[:, 1],
                   s=160, color="black", marker="^", zorder=4)

    # Animated artists — chain bodies.
    # === FEATURE: energy colour — LineCollection instead of flat line ===== #
    chain_lines = []   # used only when energy_color is False
    chain_lcs = []     # used only when energy_color is True
    for i in range(K):
        color = CHAIN_COLORS[i % len(CHAIN_COLORS)]
        if energy_color:
            lc = LineCollection([], linewidths=2.5, zorder=2)
            ax.add_collection(lc)
            chain_lcs.append(lc)
        else:
            (line,) = ax.plot([], [], "-", color=color, lw=2.5)
            chain_lines.append(line)
    # === FEATURE: phosphor trails on chain tips =========================== #
    trail_lcs = []     # used only when trails is True
    if trails:
        for _ in range(K):
            tlc = LineCollection([], linewidths=1.6, zorder=1)
            ax.add_collection(tlc)
            trail_lcs.append(tlc)
    # ====================================================================== #

    # Zero-rest hubs retain their original centroid display. Finite-rest
    # springs are actual pairwise edges, coloured by extension/compression.
    spring_segments = []
    spring_pairs = []
    elastic_colour = mcolors.LinearSegmentedColormap.from_list(
        "spring_strain", ["#2878b5", "#87909a", "#dc5a39"])
    elastic_k = [springs[i]["kappa"] for i, sc in enumerate(spring_chain)
                 if len(sc) >= 2 and springs[i].get("rest_length", 0) > 0]
    k_min, k_max = (min(elastic_k), max(elastic_k)) if elastic_k else (0, 0)
    variable_width = spring_width_by_stiffness and k_max > k_min
    for s_idx, sc in enumerate(spring_chain):
        per = []
        pairs = []
        if len(sc) >= 2:
            finite_rest = springs[s_idx].get("rest_length", 0) > 0
            width = (0.8 + 2.2 * (springs[s_idx]["kappa"] - k_min) / (k_max - k_min)
                     if finite_rest and variable_width else 1.8)
            pairs = [(i, j) for i in range(len(sc)) for j in range(i + 1, len(sc))]
            for _ in (pairs if finite_rest else sc):
                (seg,) = ax.plot([], [], "-" if finite_rest else "--", color="gray",
                                 lw=width, alpha=0.9 if finite_rest else 0.65)
                per.append(seg)
        spring_segments.append(per)
        spring_pairs.append(pairs)

    tips = ax.scatter([], [], s=mass_size, color="crimson", zorder=5)
    highlighted = set(highlight["chains"]) if highlight else set()
    tip_colors = ["crimson" if i not in highlighted else highlight["color"]
                  for i, cd in enumerate(chain_data) if cd["N"] > 0 or cd["free_pivot"]]
    if highlighted:
        tips.set_facecolor(tip_colors)
        tips.set_edgecolor(tip_colors)
    attach_dots = ax.scatter([], [], s=110, color="orange",
                             edgecolors="black", lw=1.0, zorder=6)
    free_pivot_dots = ax.scatter([], [], s=160, color="black",
                                 marker="o", zorder=4)
    # Driven pivots get a distinct shape so the viewer can tell them
    # apart from free pivots: square instead of circle.
    driven_pivot_dots = ax.scatter([], [], s=180, color="black",
                                   marker="s", zorder=4)
    centroids = ax.scatter([], [], s=80, color="dimgray",
                           marker="x", lw=2.0, zorder=3)

    # === FEATURE: heavy bobs (multi-bob pendulums) ======================== #
    # Mark masses noticeably heavier than a plain link with a dot the same
    # size as a chain tip, so a long chain with a few inserted masses reads
    # as a double/triple pendulum.  No effect on uniform-mass scenes.
    HEAVY_MASS = 1.0
    bob_nodes = []   # (chain_idx, row) for interior heavy masses
    for i, cd in enumerate(chain_data):
        m = np.asarray(cd["masses"], dtype=float)
        N = cd["N"]
        for j in range(N - 1):          # interior nodes sit at row j+1
            if m[j] > HEAVY_MASS:
                bob_nodes.append((i, j + 1))
    any_bobs = bool(bob_nodes)
    bobs = ax.scatter([], [], s=140, color="crimson", zorder=6)
    # One fading trail per interior bob (only when trails are enabled).
    bob_trail_lcs = []
    if trails:
        for _ in bob_nodes:
            btlc = LineCollection([], linewidths=1.6, zorder=1)
            ax.add_collection(btlc)
            bob_trail_lcs.append(btlc)
    # ===================================================================== #

    def update(frame):
        for i, (x, y) in enumerate(positions):
            # === FEATURE: energy colour / flat line (see energy_color) ==== #
            if energy_color:
                pts = np.stack([x[:, frame], y[:, frame]], axis=1)   # (N+1,2)
                segs = np.stack([pts[:-1], pts[1:]], axis=1)          # (N,2,2)
                en = seg_energy[i][:, frame]
                lo, hi = chain_palette[i]
                cols = lo[None, :] + (hi - lo)[None, :] * en[:, None]  # (N,3)
                chain_lcs[i].set_segments(segs)
                chain_lcs[i].set_color(cols)
            else:
                chain_lines[i].set_data(x[:, frame], y[:, frame])
            # === FEATURE: phosphor trail on this chain's tip ============== #
            if trails:
                lo_f = max(0, frame - trail_len)
                tx = x[-1, lo_f:frame + 1]
                ty = y[-1, lo_f:frame + 1]
                if tx.size >= 2:
                    tpts = np.stack([tx, ty], axis=1)
                    tsegs = np.stack([tpts[:-1], tpts[1:]], axis=1)
                    n_seg = tsegs.shape[0]
                    base = np.array(
                        mcolors.to_rgb(CHAIN_COLORS[i % len(CHAIN_COLORS)])
                    )
                    alphas = np.linspace(0.0, 0.7, n_seg)   # old→new fade-in
                    tcols = np.concatenate(
                        [np.tile(base, (n_seg, 1)), alphas[:, None]], axis=1
                    )
                    trail_lcs[i].set_segments(tsegs)
                    trail_lcs[i].set_color(tcols)
                else:
                    trail_lcs[i].set_segments([])

        # Spring segments + centroids.
        centroid_pts = []
        for s_idx, sc in enumerate(spring_chain):
            if len(sc) < 2:
                continue
            joint_pts = []
            for c in sc:
                ci, j = c["chain"], c["joint"]
                x, y = positions[ci]
                joint_pts.append(np.array([x[j, frame], y[j, frame]]))
            joint_pts = np.array(joint_pts)
            rest_length = springs[s_idx].get("rest_length", 0.0)
            if rest_length > 0:
                for seg, (a, b) in zip(spring_segments[s_idx], spring_pairs[s_idx]):
                    start, end = joint_pts[a], joint_pts[b]
                    curve = _spring_curve(start, end, width=0.04 * rest_length)
                    strain = np.linalg.norm(end - start) / rest_length - 1.0
                    seg.set_data(curve[:, 0], curve[:, 1])
                    seg.set_color(elastic_colour(float(np.clip(0.5 + strain, 0, 1))))
            else:
                centroid = joint_pts.mean(axis=0)
                centroid_pts.append(centroid)
                for seg, jp in zip(spring_segments[s_idx], joint_pts):
                    seg.set_data([jp[0], centroid[0]], [jp[1], centroid[1]])

        # Tips, attachment markers, moving-pivot markers.
        tip_pts = []
        attach_pts = []
        free_piv_pts = []
        driven_piv_pts = []
        for i, (x, y) in enumerate(positions):
            cd = chain_data[i]
            if cd["N"] > 0 or cd["free_pivot"]:
                tip_pts.append([x[-1, frame], y[-1, frame]])
            if cd["free_pivot"] and cd["N"] > 0:
                free_piv_pts.append([x[0, frame], y[0, frame]])
            elif cd["driven"]:
                driven_piv_pts.append([x[0, frame], y[0, frame]])
            for c in cd["connections"]:
                j = c["joint"]
                if j == 0 or j == cd["N"]:
                    continue   # already shown via tip / pivot marker
                attach_pts.append([x[j, frame], y[j, frame]])

        tips.set_offsets(np.array(tip_pts) if tip_pts else np.empty((0, 2)))
        attach_dots.set_offsets(np.array(attach_pts) if attach_pts
                                else np.empty((0, 2)))
        free_pivot_dots.set_offsets(np.array(free_piv_pts) if free_piv_pts
                                    else np.empty((0, 2)))
        driven_pivot_dots.set_offsets(np.array(driven_piv_pts) if driven_piv_pts
                                      else np.empty((0, 2)))
        centroids.set_offsets(np.array(centroid_pts) if centroid_pts
                              else np.empty((0, 2)))

        # Heavy-bob markers (interior heavy masses) + their trails.
        bob_pts = []
        for bi, (ci, row) in enumerate(bob_nodes):
            x, y = positions[ci]
            bob_pts.append([x[row, frame], y[row, frame]])
            if trails:
                lo_f = max(0, frame - trail_len)
                bx = x[row, lo_f:frame + 1]
                by = y[row, lo_f:frame + 1]
                if bx.size >= 2:
                    bpts = np.stack([bx, by], axis=1)
                    bsegs = np.stack([bpts[:-1], bpts[1:]], axis=1)
                    n_seg = bsegs.shape[0]
                    base = np.array(
                        mcolors.to_rgb(CHAIN_COLORS[ci % len(CHAIN_COLORS)])
                    )
                    alphas = np.linspace(0.0, 0.7, n_seg)
                    bcols = np.concatenate(
                        [np.tile(base, (n_seg, 1)), alphas[:, None]], axis=1
                    )
                    bob_trail_lcs[bi].set_segments(bsegs)
                    bob_trail_lcs[bi].set_color(bcols)
                else:
                    bob_trail_lcs[bi].set_segments([])
        bobs.set_offsets(np.array(bob_pts) if bob_pts else np.empty((0, 2)))

        artists = list(chain_lcs if energy_color else chain_lines)
        if trails:
            artists += trail_lcs + bob_trail_lcs
        artists += [tips, bobs, attach_dots, free_pivot_dots,
                    driven_pivot_dots, centroids]
        for per in spring_segments:
            artists.extend(per)
        return artists

    # === FEATURE: legend + creation date (legend/show_date to disable) ==== #
    # Static overlays (drawn once, not animated).  The legend lists only
    # the element types actually present in this scene.
    if legend:
        any_fixed = any((not cd["free_pivot"]) and (not cd["driven"])
                        for cd in chain_data)
        any_driven = any(cd["driven"] for cd in chain_data)
        any_free = any(cd["free_pivot"] and cd["N"] > 0 for cd in chain_data)
        any_attach = any(0 < c["joint"] < chain_data[c["chain"]]["N"]
                         for c in connections)
        handles = ([
            Line2D([0], [0], color="royalblue", lw=2.5,
                   label=("chain (brighter = faster)" if energy_color
                          else "chain")),
        ] if has_links else [])
        has_zero_rest = any(len(sc) >= 2 and springs[i].get("rest_length", 0) == 0
                            for i, sc in enumerate(spring_chain))
        has_finite_rest = any(len(sc) >= 2 and springs[i].get("rest_length", 0) > 0
                              for i, sc in enumerate(spring_chain))
        if has_zero_rest:
            handles.append(Line2D([0], [0], color="gray", lw=1.8, ls="--",
                                  label="spring"))
        if has_finite_rest:
            handles.extend([
                Line2D([0], [0], color="#dc5a39", lw=1.8, label="stretched spring"),
                Line2D([0], [0], color="#2878b5", lw=1.8, label="compressed spring"),
            ])
        if variable_width:
            handles.extend([
                Line2D([0], [0], color="gray", lw=0.8, label="softer spring"),
                Line2D([0], [0], color="gray", lw=3.0, label="stiffer spring"),
            ])
        has_point_masses = any(cd["N"] == 0 and cd["free_pivot"] for cd in chain_data)
        mass_label = ("mass / chain tip" if has_links and has_point_masses
                      else "chain tip" if has_links else "mass")
        handles.append(Line2D([0], [0], color="crimson", marker="o",
                              ls="none", ms=9, label=mass_label))
        if highlighted:
            handles.append(Line2D([0], [0], color=highlight["color"], marker="o",
                                  ls="none", ms=9, label=highlight["label"]))
        if any_bobs:
            handles.append(Line2D([0], [0], color="crimson", marker="o",
                                  ls="none", ms=9, label="heavy bob"))
        if any_attach:
            handles.append(Line2D([0], [0], color="orange", marker="o",
                                  mec="black", ls="none", ms=9,
                                  label="spring joint"))
        if any_fixed:
            handles.append(Line2D([0], [0], color="black", marker="^",
                                  ls="none", ms=10, label="fixed pivot"))
        if any_driven:
            handles.append(Line2D([0], [0], color="black", marker="s",
                                  ls="none", ms=10, label="driven pivot"))
        if any_free:
            handles.append(Line2D([0], [0], color="black", marker="o",
                                  ls="none", ms=10, label="free pivot"))
        if has_zero_rest:
            handles.append(Line2D([0], [0], color="dimgray", marker="x",
                                  ls="none", ms=8, mew=2,
                                  label="spring centre"))
        if trails:
            handles.append(Line2D([0], [0], color="royalblue", lw=1.6,
                                  alpha=0.5, label="tip trail"))
        # Place the legend OUTSIDE the plot (to the right) so it never
        # covers the motion, and reserve a right margin for it.
        leg = ax.legend(handles=handles, loc="upper left",
                        bbox_to_anchor=(1.03, 1.0), fontsize=12,
                        framealpha=0.9, borderpad=0.7, labelspacing=0.4,
                        handletextpad=0.5)
        leg.set_zorder(10)
        fig.subplots_adjust(right=0.72)
    if show_date:
        created_str = created or date.today().isoformat()
        ax.text(0.99, 0.01, f"created {created_str}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=12, color="gray")
    # ===================================================================== #

    n_frames = positions[0][0].shape[1]
    anim = FuncAnimation(fig, update, frames=n_frames,
                         interval=1000 / fps, blit=True)
    actual_path = save_path
    if save_path:
        import logging
        log = logging.getLogger(__name__)
        ext = str(save_path).lower().rsplit(".", 1)[-1]
        if ext == "mp4":
            ffmpeg = _find_ffmpeg()
            if ffmpeg is None:
                # Matplotlib delegates to ffmpeg via subprocess and the
                # FileNotFoundError only surfaces at save time, hence
                # this pre-flight check + fallback to gif.
                import warnings
                actual_path = save_path[:-4] + ".gif"
                msg = (
                    "ffmpeg not found — falling back to GIF "
                    f"({actual_path}). Install ffmpeg (`brew install "
                    "ffmpeg` on macOS, `apt install ffmpeg` on Linux) "
                    "for smaller, higher-quality MP4 output."
                )
                warnings.warn(msg, stacklevel=2)
                log.warning(msg)
                writer = PillowWriter(fps=fps)
            else:
                # Tell matplotlib explicitly where ffmpeg lives, since
                # GUI-launched / conda Pythons may have a stripped PATH.
                import matplotlib as mpl
                mpl.rcParams["animation.ffmpeg_path"] = ffmpeg
                log.info("Encoding MP4 with ffmpeg at %s", ffmpeg)
                writer = FFMpegWriter(fps=fps, bitrate=2400)
        else:
            log.info("Encoding %s with PillowWriter", ext.upper())
            writer = PillowWriter(fps=fps)
        anim.save(actual_path, writer=writer, dpi=dpi)
    return fig, anim, actual_path


# --------------------------------------------------------------------------- #
# Demo                                                                        #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # 2 springs joined by a chain whose tips are pulled to two anchors:
    # this is the new "ribbon between two clouds" topology.
    res = simulate_network(
        chains=[
            {"N": 25, "pivot": (-20, 0)},
            {"N": 25, "pivot": (-20, 10)},
            # bridge chain — pivot to spring 0, tip to spring 1
            {"N": 30},
            {"N": 25, "pivot": (+20, 0)},
            {"N": 25, "pivot": (+20, 10)},
        ],
        springs=[
            {"anchor": (-7, 5), "kappa": 1.0e3},
            {"anchor": (+7, 5), "kappa": 1.0e3},
        ],
        connections=[
            {"chain": 0, "joint": 25, "spring": 0},
            {"chain": 1, "joint": 25, "spring": 0},
            {"chain": 2, "joint": 0,  "spring": 0},
            {"chain": 2, "joint": 30, "spring": 1},
            {"chain": 3, "joint": 25, "spring": 1},
            {"chain": 4, "joint": 25, "spring": 1},
        ],
        d=1.0, t_max=8.0, n_frames=180,
    )
    animate_network(res, save_path="bridge_network.gif")
    print("saved bridge_network.gif")
