"""Local experiments with a spring mesh suspended from two chain pendulums."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from elastic_previews import mechanical_energy
from elastic_scenes import pendulum_mesh_scene
from pendulum_system import _link_positions, animate_network, simulate_network


VARIANTS = {
    "stiff": ("Stiff mesh | L=4/4 | k=60", {"stiffness": 60}),
    "soft": ("Soft mesh | L=4/4 | k=16", {"stiffness": 16}),
    "unequal": ("Unequal pendulums | L=3/5 | k=32", {
        "lengths": (3.0, 5.0), "links": (10, 16), "angles": (0.25, 0.25),
        "stiffness": 32,
    }),
    "driven": ("Moving left pivot | A=0.65 | f=0.28", {
        "rows": 3, "cols": 6, "lengths": (3.7, 3.7), "links": (12, 12),
        "angles": (0.1, 0.1), "stiffness": 34, "drive_amplitude": 0.65,
        "drive_frequency": 0.28,
    }),
    "random": ("Random springs | k=10..110", {
        "stiffness": 60, "stiffness_range": (10, 110),
    }),
}


def motion_stats(result):
    positions = np.array([np.stack(_link_positions(a, ch["l"], p))[:, -1]
                          for ch, a, p in zip(result["chains"], result["angles"], result["pivots"])])
    strain = []
    for index, spring in enumerate(result["springs"]):
        ends = [c for c in result["connections"] if c["spring"] == index]
        a, b = [positions[c["chain"]] for c in ends]
        strain.append(np.linalg.norm(a - b, axis=0) / spring["rest_length"] - 1)
    return {"mesh_centre_x_span": float(np.ptp(positions[:, 0].mean(axis=0))),
            "spring_strain_min": float(np.min(strain)),
            "spring_strain_max": float(np.max(strain))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/pendulum-mesh-previews"))
    parser.add_argument("--duration", type=float, default=16)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42,
                        help="Reproduce the random spring stiffnesses")
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0 or args.fps <= 0 or args.dpi <= 0:
        parser.error("duration, fps and dpi must be positive")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    for name in variants:
        detail, options = VARIANTS[name]
        params = pendulum_mesh_scene(**options, rng=np.random.default_rng(args.seed))
        started = time.monotonic()
        result = simulate_network(**params, t_max=args.duration,
                                  n_frames=max(2, round(args.duration * args.fps)),
                                  rtol=1e-8, atol=1e-10)
        if not all(np.isfinite(a).all() for key in ("angles", "pivots") for a in result[key]):
            raise RuntimeError(f"Non-finite trajectory in {name}")
        energy = mechanical_energy(result, params["g"])
        stats = {"variant": name, "options": options,
                 "seed": args.seed if "stiffness_range" in options else None,
                 "spring_stiffness": [s["kappa"] for s in params["springs"]],
                 "simulation_seconds": time.monotonic() - started,
                 "solver": result["solver_stats"],
                 "energy_initial": float(energy[0]), "energy_final": float(energy[-1]),
                 **motion_stats(result)}
        print(json.dumps(stats), flush=True)
        if not args.simulate_only:
            started = time.monotonic()
            fig, _, path = animate_network(
                result, save_path=str(args.output_dir / f"{name}.mp4"),
                fps=args.fps, dpi=args.dpi, figsize=10,
                title=f"Mesh on two pendulums\n{detail}",
                energy_color=False, trails=False, legend=True, show_date=False,
                spring_width_by_stiffness="stiffness_range" in options,
            )
            import matplotlib.pyplot as plt
            plt.close(fig)
            stats["render_seconds"] = time.monotonic() - started
            stats["video"] = path
            print(json.dumps(stats), flush=True)
        (args.output_dir / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
