"""Lissajous let a ray of light fall on two tuning forks at right angles and wrote curves with it that all Paris came to see. Here the ray falls on
the ice, and fifty skaters must keep to the curve; where it crosses itself they run into one another. Everyone hangs on a
spring to the point that belongs to them; scarves are double pendulums. After the coloured fashion plates of the Second Empire.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

ICE, ICE2, SNOW, INK = col("#cfe0e2"), col("#a9c6cd"), col("#f6f3ea"), col("#2a2630")
SKIN, GOLD, TREE = col("#f0c9a8"), col("#e0a93c"), col("#6d7f86")
COATS = [
    col(c)
    for c in (
        "#a8324a",
        "#2f6b6a",
        "#6a4a8a",
        "#c9743a",
        "#34507e",
        "#7a8a3c",
        "#8a3a62",
        "#4a4a52",
    )
]
N = 50
FIGURES = ((1, 1, 0.0), (1, 2, 3.4), (3, 2, 6.8), (3, 4, 10.4))
HIM = 540 + 560j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _curve(u, k, turn):
    a, b, _ = FIGURES[k]
    return HIM - 10j + 455 * np.sin(a * u + turn) + 350j * np.sin(b * u)


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    lag = 2 * np.pi * np.arange(N) / N
    shift = dice.uniform(0.6, 0.9)

    def goal(u, t):
        k = sum(t >= x[2] for x in FIGURES) - 1
        turn = shift + 0.20 * t
        z = _curve(u, k, turn)
        w = np.clip((t - FIGURES[k][2]) / 0.9, 0, 1)
        return z if k == 0 or w >= 1 else (1 - w) * _curve(u, k - 1, turn) + w * z

    z = goal(lag, 0.0)
    v = np.zeros(N, complex)
    lean, spin = np.zeros(N), np.zeros(N)
    st.z, st.v, st.lean, st.hurt = (np.zeros((T, N), d) for d in (complex, complex, float, float))
    hurt = np.zeros(N)
    st.goal = np.zeros((T, 240), complex)
    sub, h = 8, 1 / 192
    for f in range(T):
        t = f / 24
        st.z[f], st.v[f], st.lean[f], st.hurt[f] = z, v, lean, hurt
        st.goal[f] = goal(np.linspace(0, 2 * np.pi, 240), t)
        for i in range(sub):
            s = t + i * h
            g = goal(lag + 0.75 * s, s)
            g2 = goal(lag + 0.75 * (s + 0.01), s + 0.01)
            ok = 1 - 0.96 * (hurt > 0.35)
            F = ok * (34 * (g - z) + 9 * ((g2 - g) * 100 - v)) - (0.5 + 1.6 * (hurt > 0.35)) * v
            d = z[:, None] - z[None]
            d = d.real + 1.35j * d.imag
            r = abs(d) + 1e3 * np.eye(N)
            hit = np.maximum(34 - r, 0)
            F += (420 * hit * d / r).sum(1)
            F += 60 * (np.maximum(60 - z.real, 0) - np.maximum(z.real - 1020, 0))
            F += 60j * (np.maximum(45 - z.imag, 0) - np.maximum(z.imag - 905, 0))
            e = z - HIM  # and nobody runs him down
            F += 260 * np.maximum(96 - abs(e), 0) * e / np.maximum(abs(e), 1)
            hard = (hit * abs(v[:, None] - v[None])).max(1)
            new = (hard > 3600) & (hurt < 0.05)
            spin = np.where(new, dice.choice([-1, 1], N) * dice.uniform(6, 11, N), spin)
            hurt = np.where(new, 1.0, np.maximum(hurt - 1.3 * h, 0))
            v = v + h * F
            z = z + h * v
            level = np.round(lean / (2 * np.pi)) * 2 * np.pi
            spin = spin + h * np.where(hurt > 0.35, -1.0 * spin, -60 * (lean - level) - 9 * spin)
            lean = lean + h * spin
    size = 0.62 + 0.40 * (1080 - st.z.imag) / 1080
    st.size = size
    neck = st.z + size * 74 * 1j * np.exp(1j * st.lean)
    st.scarf = dangle(neck, dice.uniform(-1, 1, (2, N)), (24, 22), 0.0, g=7.0, drag=0.10, px=60)
    st.coat = dice.permutation(N) % len(COATS)
    st.lady = np.arange(N) % 2
    root = np.array([HIM - 26 + 190j, HIM + 26 + 190j])
    kick = 11 * np.sin(5.1 * np.arange(T)[:, None] / 24 + np.array([0, 2]))
    st.hair = dangle(
        np.repeat(root[None], T, 0),
        dice.uniform(-1, 1, (2, 2)),
        (30, 26),
        0.0,
        g=8.0,
        drag=0.05,
        px=60,
        extra=kick,
    )
    im = np.ones((W, W, 3)) * ICE
    im += (noise(3, 90, 24)[..., None] * 0.045).clip(-0.09, 0.09)
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    sh.fill([0 + 960j, 1080 + 960j, 1080 + 1080j, 0 + 1080j], SNOW)
    sh.fill(
        np.r_[
            curve([0 + 975j, 260 + 942j, 560 + 962j, 830 + 938j, 1080 + 968j], 60),
            [1080 + 1080j, 1080j],
        ],
        SNOW,
    )
    for k in range(22):  # bare trees of the Bois de Boulogne
        q = 20 + 50 * k + dice.uniform(-14, 14) + 962j
        s = dice.uniform(0.6, 1.1)
        sh.tape(curve([q, q + 3 + 50j * s, q - 2 + 118j * s], 8), np.linspace(8, 2, 8) * s, TREE)
        for i in range(6):
            b = q + 1j * s * (42 + 12 * i)
            d = (1 if i % 2 else -1) * (30 - 3 * i) * s
            sh.line(curve([b, b + 0.6 * d + 12j, b + d + 34j * s], 6), 2.4, TREE)
    for i in range(170):
        q = dice.uniform(0, W) + 1j * dice.uniform(0, 930)
        d = dice.uniform(12, 60) * np.exp(1j * dice.uniform(0, 3.14))
        sh.line(curve([q - d, q + 0.2j * d, q + d], 8), 1.6, SNOW, 0.7)
    return sh.image


def _skater(sh, st, f, t, k):
    q, s, lean = st.z[f, k], st.size[f, k], st.lean[f, k]
    u = np.exp(1j * lean)
    P = lambda *v: np.array([q + s * (x + 1j * y) * u for x, y in v])
    c, hurt = COATS[st.coat[k]], st.hurt[f, k]
    way = 1 if st.v[f, k].real >= 0 else -1
    step = np.sin(5.2 * t + 1.7 * k)
    sh.fill(oval(q - 3j, 25 * s, 7 * s), ICE2, 0.8)
    if st.lady[k]:  # a crinoline is a bell, and it swings
        w = 7 * np.sin(6 * t + k) + 12 * hurt * np.sin(17 * t)
        for m in (-1, 1):
            sh.line(P((6 * m, 12), (8 * m + 6 * step * m, 0)), 6 * s, INK), sh.line(
                P((8 * m + 6 * step * m - 9, -2), (8 * m + 6 * step * m + 10, -2)), 2.6, INK
            )
        sh.fill(
            loop(
                P(
                    (-6, 50),
                    (-30 + w, 20),
                    (-37 + w, 8),
                    (w, 3),
                    (37 + w, 8),
                    (30 + w, 20),
                    (6, 50),
                ),
                40,
            ),
            c,
            1,
            INK,
            2.2,
        )
        sh.line(curve(P((-34 + w, 14), (w, 9), (34 + w, 14)), 12), 3.5 * s, SNOW, 0.9)
        sh.fill(P((-11, 72), (11, 72), (7, 47), (-7, 47)), c * 0.8, 1, INK, 2)
    else:
        for m in (-1, 1):
            z = curve(P((4 * m, 40), (9 * m + 5 * way, 20), (6 * m + 13 * step * m, 1)), 8)
            sh.line(z, 8 * s, INK), sh.line([z[-1] - 10 * s * u, z[-1] + 11 * s * u], 2.6, INK)
        sh.fill(P((-12, 72), (12, 72), (17, 28), (3, 34), (-3, 34), (-17, 28)), c, 1, INK, 2.2)
    a = 0.4 + 0.5 * step if hurt < 0.35 else 6 * np.sin(20 * t + k)
    for m in (-1, 1):
        sh.line(
            curve(P((10 * m, 68), (24 * m, 60 + 8 * a * m), (35 * m, 58 + 18 * a * m)), 8),
            7 * s,
            c * 0.8,
        ), sh.dot(P((36 * m, 58 + 18 * a * m))[0], 4.5 * s, SNOW)
    h = P((0, 86))[0]
    sh.dot(h, 12 * s, SKIN, 1, 1.1, 0, INK, 2)
    e = 1.8 * s
    if hurt > 0.35:
        for m in (-1, 1):
            z = h + s * u * (5 * m + 1j)
            sh.line([z - 2.6 * s * (1 + 1j), z + 2.6 * s * (1 + 1j)], 1.8, INK), sh.line(
                [z - 2.6 * s * (1 - 1j), z + 2.6 * s * (1 - 1j)], 1.8, INK
            )
        sh.dot(h - 6j * s * u, 3 * s, INK)
    else:
        for m in (-1, 1):
            sh.dot(h + s * u * (4.5 * m + 3 * way + 1j), e, INK)
        sh.line(
            curve(
                [
                    h + s * u * (-4 + 2 * way - 5j),
                    h + s * u * (2 * way - 7j),
                    h + s * u * (4 + 2 * way - 5j),
                ],
                5,
            ),
            1.6,
            INK,
        )
    lift = 40 * s * hurt * u * 1j
    if st.lady[k]:
        sh.fill(
            loop(
                [
                    h + s * u * p
                    for p in (-13 + 1j, -10 + 14j, 0 + 18j, 10 + 14j, 13 + 1j, 8 + 8j, -8 + 8j)
                ],
                20,
            ),
            COATS[(st.coat[k] + 3) % 8],
            1,
            INK,
            2,
        )
    else:
        sh.fill(
            [h + lift + s * u * p for p in (-10 + 9j, 10 + 9j, 11 + 32j, -11 + 32j)], INK
        ), sh.line([h + lift + s * u * (-17 + 9j), h + lift + s * u * (17 + 9j)], 4 * s, INK)
    z = curve(st.scarf[:, f, k], 8)
    sh.line(z, 9 * s, INK), sh.line(z, 5.5 * s, COATS[(st.coat[k] + 5) % 8])


def _him(sh, st, f, t):
    """A black frock coat, wild wavy hair, a moustache with an imperial; in either hand a fork with a mirror."""
    q = HIM
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(oval(q - 104j, 92, 18), ICE2, 0.9)
    for s in (-1, 1):
        sh.line(P((14 * s, -40), (18 * s, -100)), 24, INK), sh.line(
            P((6 * s, -106), (40 * s, -106)), 7, INK
        )
    sh.fill(
        loop(
            P(
                (-52, 88),
                (-60, 30),
                (-46, -10),
                (-72, -78),
                (0, -66),
                (72, -78),
                (46, -10),
                (60, 30),
                (52, 88),
                (0, 100),
            ),
            60,
        ),
        INK,
        1,
        SNOW,
        3,
    )
    sh.fill(P((-17, 96), (17, 96), (0, 26)), SNOW), sh.fill(
        P((-16, 92), (0, 84), (16, 92), (16, 78), (0, 84), (-16, 78)), COATS[0]
    )
    for i in range(3):
        sh.dot(q + 7 + 1j * (14 - 20 * i), 3, GOLD)
    k = sum(t >= x[2] for x in FIGURES) - 1
    a, b, _ = FIGURES[k]
    for s, w in ((-1, a), (1, b)):  # one swings across, the other up and down
        h = q + 128 * s + 74j
        z = curve(P((48 * s, 76), (100 * s, 28), (128 * s, 66)), 14)
        sh.line(z, 31, SNOW), sh.line(z, 26, INK), sh.dot(h, 13, SKIN, 1, 1, 0, INK, 2.5)
        o = 7 * np.sin(9 * w * t)
        for m in (-1, 1):
            z = curve([h + 26j, h + 13 * m + 36j, h + (14 + o) * m + 92j], 14)
            sh.line(z, 9, INK), sh.line(z, 5.5, GOLD)
        sh.line([h, h + 28j], 9, INK), sh.line([h, h + 28j], 5.5, GOLD)
        mirror = h + (14 + o) + 92j
        sh.dot(mirror, 10, SNOW, 1, 1, 0, INK, 3)
    sh.fill(
        loop(P((-38, 158), (-34, 112), (0, 92), (34, 112), (38, 158), (26, 192), (-26, 192)), 50),
        SKIN,
        1,
        INK,
        3.5,
    )
    g = np.random.default_rng(6)
    for i in range(22):
        v = np.pi * (-0.06 + 1.12 * i / 21)
        c = q + 156j + 40 * np.cos(v) + 1j * (38 * np.sin(v) + 6)
        d = np.exp(1j * (v + 0.5 * np.sin(2.5 * t + i)))
        sh.tape(
            curve([c, c + 14 * d + 6j * d, c + 27 * d - 5j * d], 8),
            np.linspace(18, 3, 8),
            INK if g.random() < 0.8 else COATS[7],
        )
    look = 8 * np.sin(1.1 * t)
    for s in (-1, 1):
        e = q + 15 * s + 154j
        sh.fill(oval(e, 8.5, 5.5), SNOW, 1, INK, 2.2), sh.dot(e + 0.5 * look, 3.6, INK), sh.tape(
            curve([e - 11 + 10j, e + 14j, e + 11 + 10j], 8),
            6 * np.sin(np.linspace(0.6, 2.6, 8)),
            INK,
        )
    sh.line(curve(P((-3, 152), (-8, 136), (3, 134)), 8), 3, INK)
    for s in (-1, 1):
        sh.tape(
            curve(P((0, 128), (17 * s, 127), (30 * s, 119), (37 * s, 126)), 12),
            np.linspace(11, 2, 12),
            INK,
        )
    sh.fill(loop(P((-8, 113), (8, 113), (0, 86)), 14), INK), sh.line(
        P((-7, 118), (7, 118)), 3, COATS[0]
    )


def paint(sh, st, f, t):
    for k in range(N):  # what the blades have cut
        z = st.z[max(0, f - 60) : f + 1, k]
        if len(z) > 1:
            sh.line(z, 2.2, SNOW, 0.95)
    z = st.goal[f]
    sh.line(z, 15, GOLD, 0.20), sh.line(z, 5, GOLD, 0.8)
    n = int(130 * t) % 240
    spot = z[n]
    mirrors = HIM + np.array([-114, 142]) + 166j
    lamp = 1000 + 1010j
    order = np.argsort(-st.z[f].imag)
    for k in order[st.z[f, order].imag > HIM.imag - 100]:
        _skater(sh, st, f, t, int(k))
    _him(sh, st, f, t)
    for k in order[st.z[f, order].imag <= HIM.imag - 100]:
        _skater(sh, st, f, t, int(k))
    ray = [lamp, mirrors[1], mirrors[0], spot]
    sh.line(ray, 12, GOLD, 0.22), sh.line(ray, 3.5, SNOW), sh.dot(spot, 16, GOLD, 0.5), sh.dot(
        spot, 8, SNOW
    )
    sh.line([lamp + 70j, lamp - 60j], 9, INK), sh.fill(
        [lamp - 24 - 22j, lamp + 24 - 22j, lamp + 32 + 24j, lamp - 32 + 24j], GOLD, 1, INK, 5
    ), sh.fill([lamp - 36 + 24j, lamp + 36 + 24j, lamp + 50j], INK)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 16)).astype(np.float32)[..., None]
    return lambda im: _byte(
        np.clip(im.astype(np.float32) / 255 * n * np.array([1.0, 0.985, 0.95], np.float32), 0, 1)
    )
