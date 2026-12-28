#!/usr/bin/env python3
"""
generate_pendulum_simulation.py
================================
Generate a chain-pendulum-network animation with random initial
conditions and (optionally) post it to a Telegram channel.

Inspired by https://github.com/robolamp/3_body_problem_bot

Random configurations span 1-3 springs with 2-5 chains attached to each,
occasionally a 7-10-chain hub. When there are ≥ 2 springs, with some
probability we also generate "bridge" chains connecting two springs
together — both ends of the bridge are tied to springs, so its pivot is
itself a free, dynamical point in space.

About one ordinary run in seven uses these classic networks; the rest are elastic
rings, suspended meshes, or trampolines on pendulums (a spring membrane held
by chains around a circle). Random elastic nets (scattered masses,
often around a hole) come up too. The older rings of spring-coupled pendulums
(--scene pendulum_ring) are available but not drawn at random.

Some days are special (see occasions.py): on birthdays of scientists,
philosophers and artists, on festivals, themed days and Sundays, and from 24 December
to 7 January a painted scene is posted first and the random one follows it.
Without Telegram credentials, the script just writes an MP4 to disk.
--no-post always keeps the result local, even with credentials set.

The first attempt that runs to completion is accepted, no quality
filtering — with very low damping the system rarely produces a boring
result, and visual judgment is subjective.

Per-attempt timeout: extremely stiff springs (κ ≳ 10⁶) make the ODE
arbitrarily hard, with oscillation periods below μs scale.  We wrap
each attempt in a signal.alarm-based timeout (Unix only) and just
move on if a sim takes too long.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np

from elastic_scenes import ELASTIC_SCENES
from occasions import PEOPLE, SIGNATURE, THEMES, Occasion, greeting, occasions_for
from painted_scenes import BIRTHDAY_SCENES, HOLIDAY_SCENES, PAINTED_SCENES, SIGNATURE_SCENES
from painted_scenes import render as render_painted
from paper_look import render_paper
from pendulum_system import (
    simulate_network,
    animate_network,
)


# --------------------------------------------------------------------------- #
# Feature toggles                                                             #
# --------------------------------------------------------------------------- #
# Each new visual/sampling feature is gated here.  Flip any of these to
# False (or use the matching --no-* CLI flag) to remove that feature and
# fall back to the original behaviour.  Deleting a feature entirely is a
# matter of removing its gated block; nothing else depends on it.
ENABLE_STAR_TOPOLOGY = True      # occasional 7–10 chain hubs on one spring
ENABLE_CONTRAST_GEOMETRY = True  # mix long-thin and short-stubby chains
ENABLE_TRAILS = True             # phosphor motion trails on chain tips
ENABLE_ENERGY_COLOR = False       # colour links by kinetic energy
ENABLE_DRIVEN_RESONANCE = True   # sometimes tune a driven pivot to the
                                 # chain's own frequency (resonant build-up)
ENABLE_ADAPTIVE_DAMPING = True   # raise damping a bit for fast pivot drives
                                 # (tames chaos + integrator cost)
ENABLE_LEGEND = True             # draw a legend explaining plot elements
ENABLE_CREATION_DATE = True      # stamp the creation date on the animation
ENABLE_MULTIBOB_PENDULUMS = True  # occasional long chains with a few heavy
                                  # masses inserted along them -> double /
                                  # triple / multi-bob pendulums


# Shares of the scene families on ordinary days. pendulum_ring is available with
# --scene only. Changing a share or the order changes which family a seed draws:
# the shares date from December 2026, so repeating an older post needs the scene
# from its caption as well as the seed.
GRID_NODE_COLOR = "#7b3fa0"   # regular grid inside the suspended mesh

SCENE_WEIGHTS = {"pendulum": 0.15, "ring": 0.7 / 3, "mesh": 0.7 / 3, "pendulum_ring": 0.0,
                 "net": 0.15, "trampoline": 0.7 / 3}
SCENE_NAMES = {
    "pendulum": "Chain pendulum network",
    "ring": "Elastic ring",
    "mesh": "Suspended elastic mesh",
    "pendulum_ring": "Pendulum ring",
    "net": "Elastic net",
    "trampoline": "Trampoline on pendulums",
}


def select_scene(rng: np.random.Generator, requested: str = "random") -> str:
    if requested == "random":
        return str(rng.choice(list(SCENE_WEIGHTS), p=list(SCENE_WEIGHTS.values())))
    if requested not in SCENE_WEIGHTS and requested not in PAINTED_SCENES:
        raise ValueError(f"Unknown scene: {requested}")
    return requested


def select_for_occasion(rng: np.random.Generator, occasion: Occasion) -> str:
    if occasion.scene:
        return occasion.scene
    family = BIRTHDAY_SCENES if occasion.kind == "birthday" else HOLIDAY_SCENES
    names = list(family)
    if occasion.person and PEOPLE[occasion.person].died:
        names.remove("stars")                # no pentagrams on a day of remembrance
    if occasion.person in THEMES and rng.random() < 0.5:
        names = list(THEMES[occasion.person])
    return str(rng.choice(names))


def sample_scene(rng: np.random.Generator, scene: str, **classic_options) -> dict:
    if scene == "pendulum":
        return sample_parameters(rng, **classic_options)
    if scene in PAINTED_SCENES:
        return PAINTED_SCENES[scene](rng).params()
    return ELASTIC_SCENES[scene](rng)


def scene_title(scene: str, params: dict) -> str | None:
    if scene == "pendulum":
        return None
    count = len(params["chains"])
    detail = {"ring": f"{count} masses | {params['chains'][0].get('shape', 'circle')}, horizontal plane",
              "mesh": f"{count} nodes | {_mesh_supports(params)}",
              "pendulum_ring": f"{count} chains | elastic connections",
              "net": f"{count} masses | 2 moving supports, 1 fixed",
              "trampoline": _trampoline_detail(params)}[scene]
    return f"{SCENE_NAMES[scene]}\n{detail}"


def _trampoline_detail(params: dict) -> str:
    chains = sum(c["N"] > 0 for c in params["chains"])
    moving = sum("pivot_drive" in c for c in params["chains"])
    return (f"{chains} chains, {len(params['chains']) - chains} masses | "
            f"{moving} moving supports")


def _mesh_supports(params: dict) -> str:
    moving = sum("pivot_drive" in c for c in params["chains"])
    fixed = sum(c.get("free_pivot") is False and "pivot_drive" not in c
                for c in params["chains"])
    if not fixed:
        return f"{moving} moving support{'s' if moving != 1 else ''}"
    return f"{moving} moving, {fixed} fixed support{'s' if moving + fixed != 1 else ''}"


def build_caption(scene: str, params: dict, seed: int) -> str:
    chains, springs = params["chains"], params["springs"]
    n_bridges = sum("pivot" not in c and "pivot_drive" not in c for c in chains)
    n_driven = sum("pivot_drive" in c for c in chains)
    extras = []
    if n_bridges:
        extras.append(f"{n_bridges} bridge{'s' if n_bridges != 1 else ''}")
    if n_driven:
        extras.append(f"{n_driven} driven")
    extras_str = f" ({', '.join(extras)})" if extras else ""
    unit = ("masses" if scene in ("ring", "net") else "nodes" if scene == "mesh"
            else "chains")
    if scene == "trampoline":
        n_chains = sum(c["N"] > 0 for c in chains)
        unit = f"chains + {len(chains) - n_chains} masses"
        chains_shown = n_chains
    else:
        chains_shown = len(chains)
    if len(chains) == 1:
        unit = "mass" if unit == "masses" else unit[:-1]
    kappas = [s["kappa"] for s in springs]
    if scene == "pendulum":
        stiffness = f"[{', '.join(f'{k:.0f}' for k in kappas)}]"
    else:
        low, high = f"{min(kappas):.1f}", f"{max(kappas):.1f}"
        stiffness = low if low == high else f"{low}..{high}"
    plane = "Horizontal plane (g=0)\n" if scene in ("ring", "net", "trampoline") else ""
    return (f"{SCENE_NAMES[scene]}\n"
            f"{chains_shown} {unit}{extras_str}, "
            f"{len(springs)} spring{'s' if len(springs) != 1 else ''}\n"
            f"{plane}d={params['d']:.4g}, κ={stiffness}\n"
            f"scene={scene}, seed={seed}")


def build_painted_caption(scene: str, params: dict, seed: int,
                          occasion: Occasion | None, person: str | None) -> str:
    chains = params["chains"]
    who = f", person={person}" if person else ""
    return (f"{greeting(occasion, person)}"
            f"{len(chains)} masses, {len(params['springs'])} springs, "
            f"{sum(c['N'] > 0 for c in chains)} double pendulums\n"
            f"scene={scene}{who}, seed={seed}")


def _node_style(params: dict) -> dict:
    """Smaller dots for crowded scenes; marked grid nodes in their own colour."""
    style = {}
    if len(params["chains"]) > 50:
        style["mass_size"] = 55.0
    elif len(params["chains"]) > 35:
        style["mass_size"] = 80.0
    grid = [i for i, c in enumerate(params["chains"]) if c.get("grid")]
    if grid:
        style["highlight"] = {"chains": grid, "color": GRID_NODE_COLOR, "label": "grid node"}
    return style


def _natural_freq(L: float, g: float = 9.8) -> float:
    """Fundamental frequency (Hz) of a uniform chain of total length ``L``
    hanging from a fixed top pivot.

    For a continuous uniform hanging chain the lowest mode is
        omega_1 = (j0 / 2) * sqrt(g / L),   j0 = 2.4048  (first zero of J0),
    so f1 = omega_1 / (2*pi).  Good enough to place a resonant drive near
    the chain's natural swing rate.
    """
    L = max(float(L), 1e-6)
    return (2.4048 / 2.0) * np.sqrt(g / L) / (2.0 * np.pi)


def _sample_drive(rng: np.random.Generator, pivot, L: float,
                  resonance: bool = True, force: bool = False) -> dict:
    """Sample a sinusoidal pivot-drive spec.

    Amplitudes and frequencies are larger than the original (which capped
    amp at 2.5 and freq at 0.4 Hz).  When ``resonance`` is on, a fraction
    of drives (always, if ``force``) are tuned to the chain's own
    fundamental frequency so it visibly builds up amplitude.  ``force``
    also guarantees a genuinely moving pivot (used for the "at least one
    moving pivot per scene" guarantee).
    """
    f_nat = _natural_freq(L)
    if resonance and (force or rng.random() < 0.40):
        # Resonant drive: match the chain's frequency, moderate amplitude
        # (energy accumulates on its own, so a huge push can go unstable).
        f = float(f_nat * rng.uniform(0.9, 5.1))
        freq_x = freq_y = f
        amp_main = float(rng.uniform(0.5, 3.2))
        if rng.random() < 0.5:
            amp_x, amp_y = amp_main, float(rng.uniform(0.0, 1.0))
        else:
            amp_x, amp_y = float(rng.uniform(0.0, 1.0)), amp_main
    else:
        # General drive: bigger and faster than before.
        amp_x = float(rng.uniform(0, 4.5)) if rng.random() < 0.75 else 0.0
        amp_y = float(rng.uniform(0, 4.5)) if rng.random() < 0.55 else 0.0
        if force and amp_x < 1.0 and amp_y < 1.0:
            amp_x = float(rng.uniform(1.5, 4.5))
        freq_x = float(rng.uniform(0.15, 0.55))
        freq_y = float(rng.uniform(0.15, 0.55))
    return {
        "centre": (float(pivot[0]), float(pivot[1])),
        "amp": (amp_x, amp_y),
        "freq": (freq_x, freq_y),
        "phase": (float(rng.uniform(0, 2 * np.pi)),
                  float(rng.uniform(0, 2 * np.pi))),
    }


# --------------------------------------------------------------------------- #
# Random parameter sampling                                                   #
# --------------------------------------------------------------------------- #

def sample_parameters(rng: np.random.Generator,
                      star_topology: bool | None = None,
                      contrast_geometry: bool | None = None,
                      driven_resonance: bool | None = None,
                      adaptive_damping: bool | None = None,
                      multibob_pendulums: bool | None = None) -> dict:
    """Sample a random-but-reasonable network configuration.

    Returns a dict with ``chains``, ``springs``, ``connections`` ready
    to pass straight into ``simulate_network``, plus ``d`` for damping.

    ``star_topology`` / ``contrast_geometry`` / ``driven_resonance``
    default to the module-level ``ENABLE_*`` toggles; pass ``False`` to
    disable any of them.

    At least one pivot in every scene is always driven (moving).
    """
    if star_topology is None:
        star_topology = ENABLE_STAR_TOPOLOGY
    if contrast_geometry is None:
        contrast_geometry = ENABLE_CONTRAST_GEOMETRY
    if driven_resonance is None:
        driven_resonance = ENABLE_DRIVEN_RESONANCE
    if adaptive_damping is None:
        adaptive_damping = ENABLE_ADAPTIVE_DAMPING
    if multibob_pendulums is None:
        multibob_pendulums = ENABLE_MULTIBOB_PENDULUMS
    n_springs = int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15]))

    # Spring anchor positions.
    if n_springs == 1:
        spring_centres = np.array([[0.0, 0.0]])
    else:
        radius = rng.uniform(6.0, 10.0)
        angles = (np.linspace(0, 2 * np.pi, n_springs, endpoint=False)
                  + rng.uniform(0, 2 * np.pi))
        spring_centres = np.stack([
            radius * np.cos(angles),
            radius * np.sin(angles),
        ], axis=1)

    springs = []
    # Sample a single "base" log-stiffness per scene, then give each
    # spring a small offset around it. This avoids extreme spreads in
    # one scene which make the ODE multi-scale stiff.  Range 1–400 →
    # very soft to moderately stiff; weak springs let chains move more
    # independently and produce a more chaotic look.
    log10_kappa_base = rng.uniform(0.0, 2.6)
    for s_idx, centre in enumerate(spring_centres):
        anchor = (
            float(centre[0] + rng.normal(0, 1.0)),
            float(centre[1] + rng.normal(0, 1.0)),
        )
        kappa = float(10 ** (log10_kappa_base + rng.uniform(-0.3, 0.3)))
        springs.append({"anchor": anchor, "kappa": kappa})

    chains: list[dict] = []
    connections: list[dict] = []
    pendant_records: list[tuple] = []   # (chain_idx, pivot, L_eff) per pendant

    # ----- Pendant chains hanging off each spring ------------------------- #
    for s_idx, spr in enumerate(springs):
        anchor = spr["anchor"]
        # Bias toward more chains per spring — bigger Y/X/star junctions
        # produce richer collective dynamics than simple pairs.
        # === FEATURE: star/hub topology (star_topology=False to disable) === #
        # Occasionally make this spring a dense hub of 7–10 chains, whose
        # collective dynamics are much richer than simple pairs.
        if star_topology and rng.random() < 0.22:
            n_chains = int(rng.integers(7, 11))   # 7..10
        else:
            n_chains = int(rng.choice([2, 3, 4, 5], p=[0.25, 0.35, 0.25, 0.15]))
        # =================================================================== #
        base_angle = rng.uniform(0, 2 * np.pi)
        for c in range(n_chains):
            theta = (base_angle + 2 * np.pi * c / n_chains
                     + rng.normal(0, 0.25))
            masses = None   # None -> uniform link masses (the default)
            # === FEATURE: multi-bob pendulums (multibob_pendulums=False off) = #
            # A long chain with a few HEAVY masses inserted along it behaves
            # like a double / triple pendulum: each heavy "bob" is a
            # pendulum mass and the light links between them act as the
            # connecting arms.  Bobs are spaced evenly, the last one at the
            # tip.  (The renderer marks these masses as large dots.)
            if multibob_pendulums and rng.random() < 0.25:
                # Longer than a normal chain (more links + bigger reach) so
                # that even as a double/triple pendulum it spans real space
                # instead of collapsing into a couple of short rigid sticks.
                N = int(rng.integers(36, 61))
                dist = rng.uniform(20.0, 32.0)
                k = int(rng.choice([2, 3, 4], p=[0.50, 0.35, 0.15]))  # #bobs
                masses = np.full(N, 0.25)
                for j in range(1, k + 1):
                    idx = min(int(round(N * j / k)) - 1, N - 1)
                    masses[idx] = float(rng.uniform(3.0, 10.0))
            # === FEATURE: contrast geometry (contrast_geometry=False off) == #
            # Some chains are long & thin, others short & stubby.  Link
            # length follows from distance / #links, so this also produces
            # strongly asymmetric link lengths within a single scene.
            elif contrast_geometry and rng.random() < 0.40:
                if rng.random() < 0.5:
                    N = int(rng.integers(6, 14))      # short & stubby
                    dist = rng.uniform(6.0, 11.0)
                else:
                    N = int(rng.integers(44, 59))     # long & thin
                    dist = rng.uniform(16.0, 24.0)
            else:
                N = int(rng.integers(20, 41))
                dist = rng.uniform(12.0, 20.0)
            # =============================================================== #
            pivot = (
                anchor[0] + dist * np.cos(theta),
                anchor[1] + dist * np.sin(theta),
            )
            ci = len(chains)

            # 35% attach somewhere in the chain's lower half rather than
            # at the tip → trailing tail hangs free below the spring,
            # adding energy and asymmetry to the motion.  Decide it first
            # so we can size a resonant drive to the chain's real length.
            # (Short pendulums, N<3, always attach at the tip: a mid-joint
            # would be degenerate and hide the double/triple shape.)
            r_joint = rng.random()
            if N >= 3 and r_joint < 0.35:
                joint = int(rng.integers(N // 2, N))
            else:
                joint = N
            # Effective length of the (full, N-link) hanging chain.  The
            # first ``joint`` links span pivot→anchor (distance ``dist``),
            # so each link is dist/joint long.
            l_link = dist / max(joint, 1)
            L_eff = N * l_link

            # 35% chance the pivot is *driven* — sinusoidally oscillating.
            # Amplitude/frequency come from _sample_drive (bigger & faster
            # than before, sometimes tuned to resonance).
            chain_dict: dict = {"N": N}
            if masses is not None:
                chain_dict["masses"] = masses
            if rng.random() < 0.35:
                chain_dict["pivot_drive"] = _sample_drive(
                    rng, pivot, L_eff, resonance=driven_resonance
                )
            else:
                chain_dict["pivot"] = pivot
            chains.append(chain_dict)
            pendant_records.append((ci, pivot, L_eff))

            connections.append({"chain": ci, "joint": joint, "spring": s_idx})

    # Guarantee: at least one pivot in every scene is driven (moving).
    # If sampling produced none, promote a random pendant chain to driven
    # with a genuinely moving (force=True) drive.
    if pendant_records and not any("pivot_drive" in ch for ch in chains):
        ci, piv, L_eff = pendant_records[int(rng.integers(len(pendant_records)))]
        chains[ci].pop("pivot", None)
        chains[ci]["pivot_drive"] = _sample_drive(
            rng, piv, L_eff, resonance=driven_resonance, force=True
        )

    # ----- Bridge chains between pairs of springs ------------------------- #
    # Pick 0..2 inter-spring bridges (only meaningful when n_springs ≥ 2).
    if n_springs >= 2:
        # All ordered pairs of distinct springs.
        pairs = [(i, j) for i in range(n_springs) for j in range(n_springs) if i < j]
        rng.shuffle(pairs)
        # 60% chance per pair of having a bridge, capped at 2 bridges total.
        n_bridges = 0
        for (i, j) in pairs:
            if n_bridges >= 2:
                break
            if rng.random() < 0.60:
                N = int(rng.integers(25, 41))
                ci = len(chains)
                chains.append({"N": N})
                connections.append({"chain": ci, "joint": 0, "spring": i})
                connections.append({"chain": ci, "joint": N, "spring": j})
                n_bridges += 1

    # Damping is normally tiny (0.001): motion lasts the full simulation
    # window and chains keep transferring energy back and forth instead of
    # settling down.  Below ~1e-4 the system is effectively conservative
    # and visually identical, so 1e-3 is the sweet spot — still measurable
    # but never noticeably dissipative.
    d = 0.001

    # === FEATURE: adaptive damping (adaptive_damping=False to disable) === #
    # Fast pivot drives pump a lot of energy in, which looks over-chaotic
    # and makes the ODE expensive (the integrator is forced into tiny
    # steps).  Bump damping up gently in proportion to the *fastest* drive
    # actually in play.  Only frequencies above a knee are penalised, so
    # low-frequency resonant drives keep their clean build-up undamped.
    if adaptive_damping:
        driven_freqs = []
        for ch in chains:
            drv = ch.get("pivot_drive")
            if drv is None:
                continue
            fs = [f for a, f in zip(drv["amp"], drv["freq"]) if a > 1e-6]
            if fs:
                driven_freqs.append(max(fs))
        if driven_freqs:
            f_max = max(driven_freqs)
            f_knee = 0.30                       # keep light default below this
            d += 0.12 * max(0.0, f_max - f_knee)  # ~+0.03 at the fastest (0.55)
    d = float(d)
    # ==================================================================== #

    return {
        "chains": chains,
        "springs": springs,
        "connections": connections,
        "d": d,
    }


# --------------------------------------------------------------------------- #
# Per-attempt timeout (Unix only)                                             #
# --------------------------------------------------------------------------- #

class _SimTimeout(Exception):
    """Raised when a simulation attempt exceeds its time budget."""


def _alarm_handler(signum, frame):
    raise _SimTimeout()


class attempt_timeout:
    """Context manager: SIGALRM-based timeout for an integration attempt.

    Falls back to a no-op on platforms without SIGALRM (Windows).
    """
    def __init__(self, seconds: int):
        self.seconds = seconds
        self.installed = False

    def __enter__(self):
        if hasattr(signal, "SIGALRM") and self.seconds > 0:
            self._prev = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(self.seconds)
            self.installed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.installed:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self._prev)
        return False


# --------------------------------------------------------------------------- #
# Telegram                                                                    #
# --------------------------------------------------------------------------- #

def post_to_telegram(token: str, channel: str, media_path: str,
                     caption: str = "", max_attempts: int = 3) -> None:
    """Send the animation file (gif or mp4) to a Telegram channel.

    Allow slow uploads and retry incomplete writes/connections and rate limits.
    Read timeouts are ambiguous (Telegram may already have posted the video),
    so they are not retried automatically.

    ``send_animation`` accepts both gif and mp4; Telegram converts gifs
    to mp4 internally anyway, so passing mp4 directly avoids double
    encoding and makes uploads dramatically smaller and faster.
    """
    import asyncio
    from datetime import timedelta
    import httpx
    from telegram import Bot, InputFile
    from telegram.error import NetworkError, RetryAfter
    from telegram.request import HTTPXRequest

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    log = logging.getLogger("pendulum-bot")

    async def _send():
        for attempt in range(1, max_attempts + 1):
            request = HTTPXRequest(
                connection_pool_size=1, connect_timeout=30.0,
                read_timeout=180.0, write_timeout=300.0, pool_timeout=10.0,
            )
            try:
                async with Bot(token=token, request=request) as bot:
                    # Reopen on each try: a failed upload can consume the file.
                    with open(media_path, "rb") as fh:
                        await bot.send_animation(
                            chat_id=channel,
                            animation=InputFile(fh, filename=os.path.basename(media_path)),
                            caption=caption,
                            read_timeout=180.0, write_timeout=300.0,
                            connect_timeout=30.0,
                        )
                return
            except RetryAfter as exc:
                delay = exc.retry_after
                if isinstance(delay, timedelta):
                    delay = delay.total_seconds()
                delay = float(delay) + 1.0
                # Do not let an hours-long rate limit exhaust the CI job.
                if delay > 300 or attempt == max_attempts:
                    raise
            except NetworkError as exc:
                if attempt == max_attempts or not isinstance(
                    exc.__cause__, (httpx.ConnectError, httpx.ConnectTimeout,
                                    httpx.WriteError, httpx.WriteTimeout,
                                    httpx.PoolTimeout),
                ):
                    raise
                delay = 5.0 * 2 ** (attempt - 1)
            log.warning("Telegram upload attempt %d/%d failed; retrying in %.0fs",
                        attempt, max_attempts, delay)
            await asyncio.sleep(delay)

    asyncio.run(_send())


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-T", "--token", default=os.environ.get("TG_TOKEN"),
                   help="Telegram bot token (or TG_TOKEN environment variable)")
    p.add_argument("-N", "--channel", default=os.environ.get("TG_CHANNEL"),
                   help="Telegram channel name (e.g. @my_channel)")
    p.add_argument("--seed", type=int, default=None, help="RNG seed")
    p.add_argument("--scene", choices=("random", *SCENE_WEIGHTS, *PAINTED_SCENES), default="random",
                   help="Scene family (default: 50%% classic, the rest split equally "
                        "between ring, mesh, net and trampoline; pendulum_ring only on request; "
                        "painted scenes on the days listed in occasions.py)")
    p.add_argument("--person", choices=tuple(PEOPLE), default=None,
                   help="Whose portrait to paint in a birthday scene")
    p.add_argument("--date", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                   help="Pretend it is this day when looking for birthdays and holidays "
                        "(default: today, UTC)")
    p.add_argument("--no-occasions", action="store_true",
                   help="Ignore birthdays and holidays")
    p.add_argument("--no-post", action="store_true",
                   help="Render locally without posting, even when Telegram credentials are set")

    p.add_argument("--max-attempts", type=int, default=20,
                   help="How many simulations to try (size-filtered configs do not count)")
    p.add_argument("--max-links", type=int, default=0,
                   help="Skip sampled scenes whose total link count exceeds "
                        "this (keeps per-attempt sim time bounded). 0 = no cap")
    p.add_argument("--attempt-timeout", type=int, default=240,
                   help="Per-attempt simulation timeout in seconds (Unix only)")

    p.add_argument("--t-max", type=float, default=25.0,
                   help="Simulation horizon, seconds")
    p.add_argument("--n-frames", type=int, default=360,
                   help="Number of animation frames (at 24 fps, 360 frames = 15 s)")
    p.add_argument("--fps", type=int, default=24, help="Animation FPS")
    p.add_argument("--look", choices=("paper", "classic"), default="paper",
                   help="Ordinary scenes as a drawing on white paper or as the classic "
                        "plot with axes and legend (default: %(default)s)")
    p.add_argument("--dpi", type=int, default=200,
                   help="Classic look: output DPI (figsize × dpi → pixels per side)")
    p.add_argument("--figsize", type=float, default=10.0,
                   help="Classic look: figure size in inches (square)")

    p.add_argument("--rtol", type=float, default=1.0e-7)
    p.add_argument("--atol", type=float, default=1.0e-9)
    p.add_argument("--method", choices=("DOP853", "LSODA", "Radau", "BDF", "RK45"),
                   default="DOP853", help="ODE solver (tolerances are unchanged)")

    p.add_argument("-o", "--output", default=None,
                   help="Output animation path (default: pendulum_<timestamp>.mp4)")
    p.add_argument("-V", "--verbose", action="store_true")

    # --- feature switches (defaults follow the ENABLE_* toggles) --------- #
    p.add_argument("--no-star", action="store_true",
                   help="Disable occasional 7–10 chain hub topologies")
    p.add_argument("--no-contrast", action="store_true",
                   help="Disable long-thin vs short-stubby geometry mixing")
    p.add_argument("--no-resonance", action="store_true",
                   help="Disable tuning driven pivots to chain resonance")
    p.add_argument("--no-adaptive-damping", action="store_true",
                   help="Disable raising damping for fast pivot drives")
    p.add_argument("--no-multibob", action="store_true",
                   help="Disable multi-bob (double/triple/…) heavy-mass chains")
    p.add_argument("--no-trails", action="store_true",
                   help="Disable the trails left by moving masses")
    p.add_argument("--energy-color", action=argparse.BooleanOptionalAction,
                   default=ENABLE_ENERGY_COLOR,
                   help="Classic look: colour links by kinetic energy (default: %(default)s)")
    p.add_argument("--no-legend", action="store_true",
                   help="Classic look: disable the element legend")
    p.add_argument("--no-date", action="store_true",
                   help="Disable the creation-date stamp on the animation")
    args = p.parse_args(argv)
    for name in ("max_attempts", "t_max", "fps", "dpi", "figsize", "rtol", "atol"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.n_frames < 2:
        p.error("--n-frames must be at least 2")
    if args.max_links < 0 or args.attempt_timeout < 0:
        p.error("--max-links and --attempt-timeout must be non-negative")
    portraits = (*BIRTHDAY_SCENES, *SIGNATURE_SCENES, "pi_day", "hammock")
    if args.person and args.scene not in ("random", *portraits):
        p.error("--person needs a birthday scene: " + ", ".join(portraits))
    if not args.no_post and bool(args.token) != bool(args.channel):
        p.error("--token and --channel (or TG_TOKEN and TG_CHANNEL) must be set together")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for noisy in ("matplotlib", "PIL", "asyncio", "httpx", "httpcore", "telegram"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    day = args.date or datetime.now(timezone.utc).date()
    occasions = [] if args.no_occasions else occasions_for(day)
    if args.person:                          # an explicit portrait, maybe on somebody else's day
        occasions = [o for o in occasions if o.person == args.person]
    elif args.scene != "random":             # one scene, one post: its owner's if they are there
        occasions.sort(key=lambda o: args.scene != o.scene)
        occasions = occasions[:1]
    base, ext = os.path.splitext(args.output or f"pendulum_{int(time.time())}.mp4")
    posts: list[Optional[Occasion]] = list(occasions)
    if not posts or (args.scene == "random" and not args.person):
        posts.append(None)                   # every day has an ordinary post, special days too
    code = 0
    # Scenes that the day has already settled, so that a drawn one differs from them.
    used = {o.scene for o in occasions if o.scene}
    for i, occasion in enumerate(posts):
        # A failed post must not take the day's other ones with it.
        try:
            failed = make_post(args, occasion, f"{base}.{i + 1}{ext}" if i else base + ext, used)
        except Exception:
            logging.getLogger("pendulum-bot").exception("Post %d of %d failed", i + 1, len(posts))
            failed = 1
        code = max(code, failed)
    return code


def render_ordinary(args, scene: str, params: dict, result: dict, out_path: str):
    """Draw an ordinary day on paper, or as a plot if asked to or if paper fails."""
    title = scene_title(scene, params)
    trails = ENABLE_TRAILS and not args.no_trails
    show_date = ENABLE_CREATION_DATE and not args.no_date
    if args.look == "paper" and out_path.lower().endswith(".mp4"):
        grid = [i for i, c in enumerate(params["chains"]) if c.get("grid")]
        try:
            return None, render_paper(result, out_path, fps=args.fps, title=title,
                                      show_date=show_date, grid=grid, trails=trails)
        except Exception:
            logging.getLogger("pendulum-bot").exception(
                "Paper look failed, falling back to the classic plot")
    fig, _anim, actual_path = animate_network(
        result, save_path=out_path,
        fps=args.fps, dpi=args.dpi, figsize=args.figsize,
        trails=trails and scene not in ("ring", "mesh", "net", "trampoline"),
        energy_color=args.energy_color,
        legend=ENABLE_LEGEND and not args.no_legend,
        show_date=show_date,
        title=title,
        **_node_style(params),
    )
    return fig, actual_path


def make_post(args, occasion: Optional[Occasion], out_path: str, used: set) -> int:
    """Simulate, render and publish one animation; `used` holds the day's earlier scenes."""
    log = logging.getLogger("pendulum-bot")
    rng = np.random.default_rng(args.seed)
    if args.seed is None:
        seed_used = int(rng.integers(0, 2 ** 31 - 1))
        rng = np.random.default_rng(seed_used)
    else:
        seed_used = args.seed
    log.info("RNG seed: %d", seed_used)
    # Separate the family draw so --scene TYPE --seed N reproduces the
    # same parameters as a random run, including historical classic seeds.
    scene_rng = np.random.default_rng(np.random.SeedSequence(seed_used).spawn(1)[0])
    if args.scene != "random":
        scene = select_scene(scene_rng, args.scene)
    elif occasion or args.person:
        wanted = occasion or Occasion("birthday", args.person)
        scene = select_for_occasion(scene_rng, wanted)
        while scene in used and not wanted.scene:
            scene = select_for_occasion(scene_rng, wanted)
    else:
        scene = select_scene(scene_rng)
    used.add(scene)
    person = None
    if scene in BIRTHDAY_SCENES or scene in SIGNATURE_SCENES:
        owner = next((key for key, name in SIGNATURE.items() if name == scene), "witten")
        person = args.person or (occasion.person if occasion else owner)
        if args.scene != "random":
            person = person or owner
    elif scene in ("pi_day", "hammock"):     # Einstein's birthday; whoever sleeps in the hammock
        person = args.person or (occasion and occasion.person)
    log.info("Scene: %s%s", scene, f" ({person})" if person else "")

    chosen: Optional[dict] = None
    chosen_params: Optional[dict] = None

    attempt = 0
    skipped = 0
    # Sampling is cheap, but an impossible --max-links must still terminate.
    for sample in range(1, 100 * args.max_attempts + 1):
        params = sample_scene(
            rng, scene,
            star_topology=ENABLE_STAR_TOPOLOGY and not args.no_star,
            contrast_geometry=ENABLE_CONTRAST_GEOMETRY and not args.no_contrast,
            driven_resonance=ENABLE_DRIVEN_RESONANCE and not args.no_resonance,
            adaptive_damping=(ENABLE_ADAPTIVE_DAMPING
                              and not args.no_adaptive_damping),
            multibob_pendulums=(ENABLE_MULTIBOB_PENDULUMS
                                and not args.no_multibob),
        )
        total_links = sum(c["N"] for c in params["chains"])
        if args.max_links > 0 and total_links > args.max_links:
            skipped += 1
            log.debug("sample %d: %d links > --max-links %d — skipping",
                      sample, total_links, args.max_links)
            continue
        attempt += 1
        n_springs = len(params["springs"])
        n_chains = len(params["chains"])
        n_bridges = sum(
            1 for c in params["chains"]
            if "pivot" not in c and "pivot_drive" not in c
        )
        n_driven = sum(1 for c in params["chains"] if "pivot_drive" in c)
        kappas = [s["kappa"] for s in params["springs"]]
        log.debug(
            "attempt %d: %d spring(s), %d chain(s) (%d bridge, %d driven), "
            "d=%g, κ=[%s]",
            attempt, n_springs, n_chains, n_bridges, n_driven, params["d"],
            ", ".join(f"{k:.2e}" for k in kappas),
        )
        try:
            t0 = time.monotonic()
            with attempt_timeout(args.attempt_timeout):
                result = simulate_network(
                    chains=params["chains"],
                    springs=params["springs"],
                    connections=params["connections"],
                    d=params["d"],
                    g=params.get("g", 9.8),
                    repulsion=params.get("repulsion"),
                    t_max=args.t_max,
                    n_frames=args.n_frames,
                    rtol=args.rtol,
                    atol=args.atol,
                    method=args.method,
                )
            sim_dt = time.monotonic() - t0
        except _SimTimeout:
            log.warning("attempt %d: TIMEOUT after %ds — skipping",
                        attempt, args.attempt_timeout)
            if attempt == args.max_attempts:
                break
            continue
        except Exception as exc:
            log.warning("attempt %d simulation failed: %s", attempt, exc)
            if attempt == args.max_attempts:
                break
            continue

        log.info(
            "attempt %d: %d spring(s), %d chain(s) (%d bridge, %d driven) "
            "[%.1fs] — accepted",
            attempt, n_springs, n_chains, n_bridges, n_driven, sim_dt,
        )
        chosen = result
        chosen_params = params
        log.info("Accepted sample %d, %d links, solver=%s, stats=%s",
                 sample, total_links, args.method, result.get("solver_stats", {}))
        break

    if chosen is None:
        log.error("No usable simulation: %d attempts failed, %d configs skipped "
                  "by --max-links %d.", attempt, skipped, args.max_links)
        return 1

    log.info("Rendering animation to %s", out_path)
    t0 = time.time()
    if scene in PAINTED_SCENES:
        birthday = bool(person and occasion and occasion.kind == "birthday" and occasion.person == person)
        fig = None
        actual_path = render_painted(
            scene, chosen_params["painted"], chosen, out_path, person=person,
            hat=birthday and PEOPLE[person].died is None, fps=args.fps)
    else:
        fig, actual_path = render_ordinary(args, scene, chosen_params, chosen, out_path)
    if actual_path != out_path:
        log.warning("Wrote %s instead of %s (ffmpeg unavailable?)",
                    actual_path, out_path)
        out_path = actual_path
    log.info("Render took %.1fs", time.time() - t0)
    if fig is not None:
        import matplotlib.pyplot as plt
        plt.close(fig)

    if scene in PAINTED_SCENES:
        caption = build_painted_caption(scene, chosen_params, seed_used, occasion, person)
    else:
        caption = build_caption(scene, chosen_params, seed_used)
    log.info("Post caption:\n%s", caption)
    if args.token and args.channel and not args.no_post:
        log.info("Posting to Telegram channel %s", args.channel)
        try:
            post_to_telegram(args.token, args.channel, out_path, caption)
            log.info("Posted successfully.")
        except Exception as exc:
            log.error("Telegram post failed: %s", exc)
            return 2
    else:
        log.info("Local-only run (--no-post or no credentials); skipping Telegram post.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
