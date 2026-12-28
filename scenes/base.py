"""What all painted scenes are made of: the builder of a network, the stage and small helpers."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .formulas import FORMULAS
from artists import outline as _outline
from painting import (
    BRN,
    CC,
    GRN,
    INK,
    RED,
    SMALL,
    THINGS,
    TUR,
    W,
    WHT,
    YEL,
    bauble,
    cake,
    col,
    curve,
    face,
    formula,
    poly,
    spring,
)
from pendulum_system import _link_positions
from portraits import LOOKS, party_hat, portrait


FLESH = col("#e9a56b")


def _unit(a):
    return np.array([np.cos(a), np.sin(a)])


class Scene:
    """Point masses, springs between them and double pendulums hanging from them."""

    def __init__(self, g=9.8, d=0.02, half=5.4, cy=0.0):
        self.pts, self.size, self.mass, self.edges, self.kap, self.look = [], [], [], [], [], []
        self.pend, self.drive, self.vel, self.tip = {}, {}, {}, []
        self.g, self.d, self.rep = g, d, None
        self.slack = {}  # look -> natural length / initial length
        self.half, self.cy = half, cy  # the picture shows y in cy ± half

    def node(self, p, size=0.1, mass=None):
        self.pts.append(np.array(p, float))
        self.size.append(size)
        self.mass.append(2.6 * size**2 if mass is None else mass)
        return len(self.pts) - 1

    def edge(self, a, b, kappa, look="coil"):
        self.edges.append((a, b))
        self.kap.append(kappa)
        self.look.append(look)

    def pendulum(self, n, l, alpha, sizes, omega=0.0):
        self.pend[n] = dict(l=l, alpha=alpha, sizes=sizes, omega=omega)

    def bob(self, n, rng, l=0.55, w=2.5):
        self.pendulum(
            n, l * rng.uniform(0.85, 1.15), rng.uniform(-1.4, 1.4), (0.15, 0.24), rng.uniform(-w, w)
        )

    def rest(self):
        return np.array([np.hypot(*(self.pts[a] - self.pts[b])) for a, b in self.edges])

    def params(self):
        """Arguments for simulate_network, plus this object under "painted"."""
        chains, conns = [], []
        for n, p in enumerate(self.pts):
            c = {"N": 0}
            if n in self.drive:
                amp, freq, phase = (np.array(v, float) for v in self.drive[n])
                c["free_pivot"] = False
                c["pivot_drive"] = {
                    "centre": tuple(p - amp * np.sin(phase)),
                    "amp": tuple(amp),
                    "freq": tuple(freq),
                    "phase": tuple(phase),
                }
            else:
                c.update(pivot=tuple(p), pivot_mass=float(self.mass[n]), free_pivot=True)
                if n in self.vel:
                    c["pivot_velocity0"] = tuple(map(float, self.vel[n]))
            if n in self.pend:
                q = self.pend[n]
                c.update(
                    N=len(q["sizes"]),
                    l=float(q["l"]),
                    alpha0=float(q["alpha"]),
                    omega0=float(q["omega"]),
                    masses=np.array([3.3 * z**2 for z in q["sizes"]]),
                )
            chains.append(c)
        springs = [
            {"kappa": float(k), "rest_length": float(l * self.slack.get(look, 1.0))}
            for k, l, look in zip(self.kap, self.rest(), self.look)
        ]
        for i, pair in enumerate(self.edges):
            conns += [{"chain": n, "joint": 0, "spring": i} for n in pair]
        for a, b, k, l in self.tip:  # springs between two pendulum tips
            springs.append({"kappa": float(k), "rest_length": float(l)})
            conns += [{"chain": n, "joint": 2, "spring": len(springs) - 1} for n in (a, b)]
        return dict(
            chains=chains,
            springs=springs,
            connections=conns,
            g=self.g,
            d=self.d,
            repulsion=self.rep,
            painted=self,
        )


def _oval(n, a, b, egg=0.0):
    t = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.column_stack([a * np.cos(t) * (1 - egg * np.sin(t)), b * np.sin(t)])


def _skin(s, hub, P, k, amp, rng):
    """An elastic outline P (relative to its hub) with tension, bending and spokes."""
    n, mode, phase = len(P), int(rng.integers(2, 4)), rng.uniform(0, 6.28)
    L = [s.node(s.pts[hub] + q, 0.1, 0.11) for q in P]
    for i, q in enumerate(P):
        s.edge(L[i], L[(i + 1) % n], 240 * k, "loop")
        s.edge(L[i], L[(i + 2) % n], 120 * k, "hide")
        s.edge(L[i], L[(i + 3) % n], 90 * k, "hide")
        if i < n // 2:  # chords keep the figure recognisable
            s.edge(L[i], L[n - i if i else n // 2], 60 * k, "hide")
        s.edge(hub, L[i], 48 * k, "hide")
        a = np.arctan2(q[1], q[0])
        s.vel[L[i]] = amp * np.cos(mode * a + phase) * _unit(a)
    return L


def _family(rng, main, side, places, g=4.0, half=5.5, bobs=(0.42, 0.58), y=0.3):
    """A driven elastic body with smaller ones hanging beside it."""
    s, k = Scene(g=g, d=0.015, half=half), rng.uniform(0.85, 1.25)
    c = s.node((0, y), 0.4, 2.0)
    s.drive[c] = ((0.45, 0.35), (rng.uniform(0.4, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.hubs, s.skins = [c], [_skin(s, c, main, k, 2.4, rng)]
    for j, (x, h) in enumerate(places):
        hub = s.node((x, h), 0.3, 0.6)
        s.vel[hub] = rng.uniform(-1.2, 1.2, 2)
        L = _skin(s, hub, side, 0.8 * k, 1.8, rng)
        a = s.node((1.08 * x, half - 0.4), 0.15)
        s.drive[a] = ((0.3, 0.2), (0.55 + 0.1 * j, rng.uniform(0.8, 1.0)), (j, 0))
        s.edge(a, max(L, key=lambda q: s.pts[q][1]), 40, "string")
        near = lambda q: np.hypot(*(s.pts[q] - s.pts[hub]))
        s.edge(min(s.skins[0], key=near), min(L, key=lambda q: abs(s.pts[q][0])), 26, "string")
        s.bob(min(L, key=lambda q: s.pts[q][1]), rng, 0.5)
        s.hubs.append(hub)
        s.skins.append(L)
    for u in bobs:
        s.bob(s.skins[0][int(u * len(main))], rng, 0.55)
    return s


class Stage:
    """Simulated motion in canvas pixels plus the brush helpers all scenes share."""

    def __init__(self, scene, result, person=None, hat=False):
        self.s, self.person, self.hat = scene, person, hat
        self.px = W / (2 * scene.half)
        pos = [
            _link_positions(a, c["l"], p) if c["N"] else (p[:1], p[1:2])
            for c, a, p in zip(result["chains"], result["angles"], result["pivots"])
        ]
        joints = [np.asarray(x) + 1j * np.asarray(y) for x, y in pos]
        self.node = np.array([z[0] for z in joints])
        self.T = self.node.shape[1]
        self.pend = list(scene.pend)
        self.J = {n: joints[n] for n in self.pend}
        self.tips = np.array([joints[n][-1] for n in self.pend])
        self.fine = [
            CubicSpline(np.arange(self.T), z)(np.arange(4 * self.T - 3) / 4) for z in self.tips
        ]
        self.rest = scene.rest() * self.px
        rb = np.random.default_rng(8)
        self.sx, self.sy, self.sp = (
            rb.uniform(0, W, 70),
            rb.uniform(0, W, 70),
            rb.uniform(0.4, 1.2, 70),
        )

    def Z(self, z):
        return (z - 1j * self.s.cy) * self.px + (1 + 1j) * W / 2

    def unit(self, n, f, j=-1):
        d = self.J[n][j, f] - self.J[n][j - 1, f]
        return d / (abs(d) + 1e-9)

    def look(self, z, f):
        """Eyes follow the nearest pendulum tip."""
        d = self.tips[np.abs(self.tips[:, f] - z).argmin(), f] - z
        return d / (abs(d) + 0.3)

    def strain(self, k, f):
        a, b = self.s.edges[k]
        return abs(self.node[a, f] - self.node[b, f]) * self.px / self.rest[k] - 1

    def springs(self, p, f, look, w, coils, amp, colour):
        for k, (a, b) in enumerate(self.s.edges):
            if self.s.look[k] == look:
                c = colour[k % len(colour)] if isinstance(colour, list) else colour
                spring(
                    p,
                    self.Z(self.node[a, f]),
                    self.Z(self.node[b, f]),
                    self.rest[k],
                    w,
                    coils,
                    amp,
                    c,
                )

    def smears(self, p, f, w=11, n=84):
        for i, path in enumerate(self.fine):
            z = self.Z(path[max(0, 4 * f - n) : 4 * f + 1])
            for q in range(0, len(z) - 12, 12):
                p.stroke(z[q : q + 15 : 2], 3 + w * q / n, CC[i % 8], dry=0.65, a=0.3 + 0.5 * q / n)

    def rods(self, p, n, f, w=5.5, colour=INK):
        z = self.Z(self.J[n][:, f])
        for a, b in zip(z, z[1:]):
            p.line(a, b, w, colour, n=5, dry=0)

    def things(self, p, f, r, first=0, kit=None):
        """Assorted objects on the pendulums; a cake comes first when hats are on."""
        kit = kit or THINGS + SMALL
        for i, n in enumerate(self.pend):
            self.rods(p, n, f)
            bauble(p, self.Z(self.J[n][1, f]), 10, CC[(i + 2) % 8], WHT)
        for i, n in enumerate(self.pend):
            draw = cake if i == 0 and self.hat else kit[(i + first) % len(kit)]
            draw(p, self.Z(self.J[n][2, f]), self.unit(n, f), CC[(3 * i) % 8], r * self.px)

    def commas(self, p, t, colour, n=70):
        for x, y, s in zip(self.sx[:n], self.sy[:n], self.sp):
            p.stroke(
                x + 1j * y + 9 * s * np.exp(1j * (np.linspace(2.7, 5.6, 7) + s)),
                4.2,
                colour,
                dry=0.1,
            )

    def snow(self, p, t, wind):
        for x, y, v in zip(self.sx[:60], self.sy, self.sp):
            c, r = (x - wind * v * t) % W + 1j * ((y - 75 * v * t) % W), 4 + 5 * v
            for a in (0, 1.05, 2.1):
                p.line(c - r * np.exp(1j * (a + v)), c + r * np.exp(1j * (a + v)), 3.4, WHT, n=3)

    def formulas(self, p, t, slots, colours, w=4.2):
        if self.person is None:
            return
        for k, (i, x, y, size) in enumerate(slots):
            text = FORMULAS[self.person][i]
            z = W * x + 1j * (W * y + 7 * np.sin(1.6 * t + k))
            formula(p, text, z, size, colours[k % len(colours)], 0.05 * np.sin(1.1 * t + 2 * k), w)

    def hero(self, p, c, r, rot, t, look, body=False, speed=4.1):
        if self.person is None:  # nobody's day: one of the usual mugs takes the place
            if body:
                shirt = [
                    (-0.7, -0.8),
                    (0.7, -0.8),
                    (1.25, -1.35),
                    (1.3, -2.1),
                    (-1.3, -2.1),
                    (-1.25, -1.35),
                ]
                poly(p, [c + r * (x + 1j * y) for x, y in shirt], 26, TUR, 8)
            face(p, c, r, rot, 0.2 + 0.12 * np.sin(speed * t), 3, look, t)
            return
        portrait(p, c, r, rot, 0.13 + 0.10 * np.sin(speed * t), look, t, self.person, body)
        if self.hat:
            top = LOOKS.get(self.person, {}).get("top", 1.42)
            party_hat(p, c, r, rot, t, top - 0.12)


def _loop_gap(st, L, f):
    """Mouth opening from the mean stretch of a loop."""
    ring = [k for k, (a, b) in enumerate(st.s.edges) if st.s.look[k] == "loop" and a in L]
    return 0.16 + 0.9 * np.mean([st.strain(k, f) for k in ring])


def _net_curve(st, nodes, f, n=40):
    return curve(st.Z(st.node[nodes, f]), n)


def _body(st, p, L, f, c, w=26, rim=YEL):
    """A filled elastic outline with its springs showing along the edge."""
    z = _outline(st, L, f)
    poly(p, z[:-1], w, c, 0)
    p.stroke(z, 17, INK, dry=0)
    p.stroke(z, 9, np.clip(rim, 0, 1), dry=0.05)
    return z


def _starlet(p, q, u, c, r):
    a = np.angle(u) + np.pi * np.arange(10) / 5
    z = q + r * np.where(np.arange(10) % 2, 0.45, 1.05) * np.exp(1j * a)
    poly(p, z, r * 0.3, YEL, 4)


def _flower(p, z, r, c, turn=0.0, heart=YEL):
    for a in turn + 2 * np.pi * np.arange(6) / 6:
        p.stroke([z + 0.3 * r * np.exp(1j * a), z + r * np.exp(1j * a)], r * 0.62, c, dry=0.15)
    p.blob(z, r * 0.38, heart, w=r * 0.3)


def _apple(p, z, r, c, t, look=None, i=0):
    a = np.linspace(0, 2 * np.pi, 26)[:-1]
    poly(p, z + r * (1 - 0.16 * np.exp(-8 * (a - np.pi / 2) ** 2)) * np.exp(1j * a), r * 0.36, c, 5)
    p.stroke([z + 0.8j * r, z + 0.1 * r + 1.35j * r], r * 0.16, BRN, dry=0.05)
    poly(
        p,
        [z + 1.05j * r, z + r * (0.45 + 1.4j), z + r * (0.8 + 1.15j), z + r * (0.4 + 1.0j)],
        r * 0.2,
        GRN,
        3,
    )
    if look is not None:
        face(
            p,
            z - 0.05j * r,
            0.66 * r,
            0.2 * np.sin(2 * t + i),
            0.2 + 0.13 * np.sin(4 * t + 2 * i),
            i,
            look,
            t,
        )


def _apple_bob(p, q, u, c, r):
    _apple(p, q, 0.8 * r, RED if c[0] > 0.6 else GRN * 1.1, 0.0)


def _flowerlet(p, q, u, c, r):
    p.line(q, q - 1.5 * r * u, r * 0.2, GRN, n=4)
    _flower(p, q, 0.85 * r, RED, np.angle(u), INK)
