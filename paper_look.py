"""The look of the ordinary days: a drawing on white paper.

Springs are drawn as zigzags in ink, turning red when stretched and blue when
compressed. Every mass leaves a pencil line that never fades, so the picture
grows while the network moves. Fixed supports are hatched, driven ones are
crossed circles. The title stands above the drawing, the date below it.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from scipy.interpolate import CubicSpline

from artists import Sheet, _byte, noise, zigzag
from painted_scenes import encode
from painting import W, col
from pendulum_system import _link_positions, default_title

INK, RED, BLUE = col("#2a2624"), col("#b8321e"), col("#1f4f86")
PENCILS = INK, col("#b8402e"), col("#2a5c98")
MASS, GRID, WHITE = col("#c8412a"), col("#4d6f8f"), np.ones(3)
HEAVY = 1.0  # masses above this are bobs, lighter ones are links of a chain
SIDE, TOP, BOTTOM = 62, 138, 66  # room for supports, title and date, in pixels
SUPPORT = 1.4  # size of the drawn supports
STEPS = 6  # pencil points per frame


def _paper():
    y, x = np.mgrid[0:W, 0:W] / W - 0.5
    d = np.clip(np.hypot(x, y + 0.06) * 1.45, 0, 1)[..., None] ** 1.6
    grain = 0.010 * noise(5, 0.8, 2.5)[..., None]
    return _byte(col("#fdfdfb") * (1 - d) + col("#f4f4f1") * d + grain)


class PaperLook:
    def __init__(self, result, title=None, created=None, grid=(), trails=True):
        chains = result["chains"]
        z = []
        for c, angles, pivots in zip(chains, result["angles"], result["pivots"]):
            x, y = _link_positions(angles, c["l"], pivots)
            z.append(x + 1j * y)
        every = np.concatenate([p.ravel() for p in z])
        low = every.real.min() + 1j * every.imag.min()
        size = every.real.max() + 1j * every.imag.max() - low
        width, height = W - 2 * SIDE, W - TOP - BOTTOM
        self.scale = min(width / max(size.real, 1e-9), height / max(size.imag, 1e-9))
        middle = W / 2 + 1j * (BOTTOM + height / 2)
        self.z = [(p - low - size / 2) * self.scale + middle for p in z]
        self.T = self.z[0].shape[1]

        self.bodies = [i for i, c in enumerate(chains) if c["N"] > 0]
        self.fixed = [i for i, c in enumerate(chains) if not c["free_pivot"] and not c["driven"]]
        self.driven = [i for i, c in enumerate(chains) if c["driven"]]
        self.nodes = [(i, -1) for i, c in enumerate(chains) if c["N"] > 0 or c["free_pivot"]]
        self.nodes += [
            (i, j + 1)
            for i, c in enumerate(chains)
            for j in range(c["N"] - 1)
            if c["masses"][j] > HEAVY
        ]
        self.grid = set(grid)
        self._springs(result)
        self.r = float(np.clip(17 - 0.09 * len(self.nodes), 8, 17)) if self.edges else 17.0

        self.sheet = Sheet(_paper())
        lines = (title or default_title(result)).split("\n")
        self.sheet.text(lines[0], W / 2 + 1j * (W - 52), 31, INK)
        for k, line in enumerate(lines[1:]):
            self.sheet.text(line, W / 2 + 1j * (W - 88 - 30 * k), 23, INK, 0.8)
        if created:
            self.sheet.text(f"created {created}", W - 112 + 18j, 16, INK, 0.5)
        self.trails = trails and self.T > 2
        if self.trails:
            path = np.array([self.at(n, slice(None)) for n in self.nodes])
            self.path = CubicSpline(np.arange(self.T), path, axis=1)

    def _springs(self, result):
        self.edges, self.hubs = [], []
        for s, spring in enumerate(result["springs"]):
            ends = [(c["chain"], c["joint"]) for c in result["connections"] if c["spring"] == s]
            rest = spring.get("rest_length", 0) * self.scale
            if len(ends) < 2:
                continue
            if rest > 0:
                self.edges += [(a, b, rest) for i, a in enumerate(ends) for b in ends[i + 1 :]]
            else:
                self.hubs.append(ends)
        if self.edges:
            length = [
                abs(self.at(b, slice(None)) - self.at(a, slice(None))) / rest
                for a, b, rest in self.edges
            ]
            strain = np.array(length) - 1
            usual = max(np.percentile(abs(strain), 93), 0.03)
            self.strain = np.clip(strain / usual, -1, 1)

    def at(self, node, f):
        """Canvas position of (chain, joint) at frame ``f``."""
        return self.z[node[0]][node[1], f]

    def _pencil(self, f):
        """Extend every trail from the previous frame to this one."""
        a = 0.42 if len(self.nodes) > 30 else 0.7
        for k, line in enumerate(self.path(np.linspace(f - 1, f, STEPS + 1)).copy()):
            self.sheet.line(line, 1.5, PENCILS[k % 3], a, "butt")

    def frames(self):
        """The pictures in order; the trails accumulate from one to the next."""
        for f in range(self.T):
            if f and self.trails:
                self._pencil(f)
            yield self._draw(f)

    def _draw(self, f):
        p = Sheet(self.sheet.image)
        for k, (a, b, rest) in enumerate(self.edges):
            u = self.strain[k, f]
            colour = INK + ((RED if u > 0 else BLUE) - INK) * abs(u) ** 0.8
            coils = int(np.clip(rest / 13, 4, 9))
            amp = float(np.clip(0.10 * rest, 4.5, 13))
            p.line(zigzag(self.at(a, f), self.at(b, f), coils, amp), 2.2, colour)
        for ends in self.hubs:
            q = [self.at(n, f) for n in ends]
            for z in q:
                p.line(zigzag(z, np.mean(q), 14, 10), 2.2, INK)
        for i in self.bodies:
            p.line(self.z[i][:, f], 3.6, INK)
        for i in self.fixed:
            self._hatched(p, self.at((i, 0), f))
        for i in self.driven:
            q, r = self.at((i, 0), f), 14 * SUPPORT
            p.ring(q, r, 3, INK)
            p.line([q - r, q + r], 2, INK)
            p.line([q - 1j * r, q + 1j * r], 2, INK)
        for n in self.nodes:
            q = self.at(n, f)
            p.dot(q, self.r, WHITE)
            p.dot(q + 1.5 - 1.5j, 0.95 * self.r, GRID if n[0] in self.grid else MASS, 0.88)
            p.ring(q, self.r, 2, INK)
        return p.image

    @staticmethod
    def _hatched(p, q):
        g = SUPPORT
        p.line([q + g * (-20 + 13j), q + g * (20 + 13j)], 3.6, INK)
        for m in range(-16, 17, 8):
            p.line([q + g * (m + 13j), q + g * (m + 8 + 23j)], 2, INK)
        p.fill([q, q + g * (-10 + 13j), q + g * (10 + 13j)], WHITE, 1, INK, 2.6)


def render_paper(result, path, fps=24, title=None, show_date=True, grid=(), trails=True):
    """Draw the result of ``simulate_network`` on paper, as a video at ``path``."""
    created = date.today().isoformat() if show_date else None
    look = PaperLook(result, title, created, grid, trails)
    return encode(look.frames(), path, fps, crf=23)
