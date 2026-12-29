"""What the scenes for the winter holidays share: a seed, and limbs."""

import numpy as np

from scenes.base import Scene
from scenes.techniques import _sway


def motion(rng):
    """The scenes compute their own oscillators in ``ground``; here is only the seed of them."""
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def dice_of(st):
    return np.random.default_rng(st.s.seed)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)
