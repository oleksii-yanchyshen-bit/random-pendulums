"""Experimental elastic scenes. Run locally; never posts to Telegram."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from elastic_scenes import mesh_scene, pendulum_ring_scene, ring_scene
from pendulum_system import _link_positions, animate_network, simulate_network


SCENES = {
    "ring": (ring_scene, "Elastic ring\n12 masses | motion in a horizontal plane"),
    "mesh": (mesh_scene, "Suspended elastic mesh\nrandom mesh, regular grid inside"),
    "pendulum_ring": (pendulum_ring_scene, "Pendulum ring\n10 chains | elastic connections"),
}


def mechanical_energy(result, g):
    """Mechanical energy for diagnostics, using actual solver velocities."""
    energy = np.zeros(len(result["t"]))
    positions = []
    for cd, angles, pivots, omega, pv in zip(
        result["chains"], result["angles"], result["pivots"],
        result["angular_velocities"], result["pivot_velocities"],
    ):
        x, y = _link_positions(angles, cd["l"], pivots)
        positions.append((x, y))
        vx = pv[0] + np.cumsum(cd["l"] * np.cos(angles) * omega, axis=0)
        vy = pv[1] + np.cumsum(cd["l"] * np.sin(angles) * omega, axis=0)
        energy += np.sum(cd["masses"][:, None] *
                         (0.5 * (vx * vx + vy * vy) + g * y[1:]), axis=0)
        if cd["free_pivot"]:
            energy += cd["pivot_mass"] * (0.5 * np.sum(pv * pv, axis=0) + g * pivots[1])
    for index, spring in enumerate(result["springs"]):
        nodes = [c for c in result["connections"] if c["spring"] == index]
        rest = spring.get("rest_length", 0.0)
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                xa, ya = positions[a["chain"]]
                xb, yb = positions[b["chain"]]
                distance = np.sqrt((xa[a["joint"]] - xb[b["joint"]]) ** 2
                                   + (ya[a["joint"]] - yb[b["joint"]]) ** 2
                                   + (1e-9 * rest) ** 2)
                energy += 0.5 * spring["kappa"] * (distance - rest) ** 2
    return energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=[*SCENES, "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/pendulum-elastic-previews"))
    parser.add_argument("--duration", type=float, default=16)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0 or args.fps <= 0 or args.dpi <= 0:
        parser.error("duration, fps and dpi must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = list(SCENES) if args.scene == "all" else [args.scene]
    for name in names:
        build, title = SCENES[name]
        params = build()
        started = time.monotonic()
        result = simulate_network(**params, t_max=args.duration,
                                  n_frames=max(2, round(args.duration * args.fps)),
                                  rtol=1e-8, atol=1e-10)
        stats = {"scene": name, "simulation_seconds": time.monotonic() - started,
                 "solver": result["solver_stats"], "nodes": len(params["chains"]),
                 "springs": len(params["springs"])}
        energy = mechanical_energy(result, params["g"])
        stats["energy_initial"] = float(energy[0])
        stats["energy_final"] = float(energy[-1])
        print(json.dumps(stats), flush=True)
        if not args.simulate_only:
            started = time.monotonic()
            fig, _, path = animate_network(
                result, save_path=str(args.output_dir / f"{name}.mp4"),
                fps=args.fps, dpi=args.dpi, figsize=10, title=title,
                energy_color=False, trails=name == "pendulum_ring", trail_len=18,
                legend=True, show_date=False,
            )
            import matplotlib.pyplot as plt
            plt.close(fig)
            stats["render_seconds"] = time.monotonic() - started
            stats["video"] = path
            print(json.dumps(stats), flush=True)
        (args.output_dir / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
