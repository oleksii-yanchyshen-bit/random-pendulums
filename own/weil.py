"""Gravity and grace: a balance hangs in the light. Iron pulls one end down, and that is
what lifts a feather and a loaf at the other. Scratched out of black, along the rays."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

SUN = 540 + 1010j


def motion(rng):
    s, k = Scene(g=6.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.pivot = s.node((0, 3.05), 0.3)
    s.drive[s.pivot] = _sway(rng, 0.05, 0.05, 0.2, 0.4)
    s.ends = []
    for m in (-1, 1):
        q = s.node((3.35 * m, 3.05), 0.2, 0.6)
        s.edge(s.pivot, q, 1500, "hide")
        s.vel[q] = (0, -3.0 * m)  # it tips at once
        top, low = s.node((3.35 * m, 7.5), 0.1), s.node((3.35 * m, -1.5), 0.1)
        for p in (top, low):
            s.drive[p] = ((0, 0), (1, 1), (0, 0))
            s.edge(p, q, 5.0, "hide")
        s.ends.append(q)
    tail = s.node((0, 1.5), 0.2, 0.4)  # one rigid beam: down here is up there
    for q in (s.pivot, *s.ends):
        s.edge(tail, q, 1800, "hide")
    s.edge(*s.ends, 900, "hide")
    s.pans = []
    for m, q in zip((-1, 1), s.ends):
        p = s.node((3.35 * m, 0.55), 0.3, 1.6 if m < 0 else 0.4)
        s.edge(q, p, 24 * k, "coil")
        s.vel[p] = (rng.uniform(0.8, 1.6) * rng.choice((-1, 1)), -2.0 * m)
        s.bob(p, rng, 0.6, 2)
        s.pans.append(p)
    s.hero = s.node((0, -1.7), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(0.8, 1.4), 0)
    s.gears = []
    for x, y in ((-4.5, -4.3), (4.5, -4.3)):  # the factory
        q = s.node((x, y), 0.3, 0.8)
        _home(s, q, 14)
        s.vel[q] = rng.normal(0, 1.5, 2)
        s.gears.append(q)
        s.edge(q, s.hero, 6, "coil")
    return s


def ground(st):
    z = _COLS + 1j * (W - _ROWS)
    d = np.abs(z - SUN) / W
    a = np.angle(z - SUN)
    beam = np.exp(-(((a + np.pi / 2) / 0.62) ** 4))
    v = 0.10 + 0.62 * beam * np.exp(-1.15 * d) + 0.55 * np.exp(-((d / 0.13) ** 2))
    sh = Sheet(_byte(np.repeat(v[..., None], 3, -1)))
    for m in (-1, 1):  # chimneys and a saw-tooth roof
        for x, h in ((505, 330), (420, 250)):
            q = 540 + m * x
            sh.fill(
                [q - 26, q + 26, q + 20 + 1j * h, q - 20 + 1j * h],
                np.zeros(3) + 0.03,
                1,
                SNOW * 0.4,
                3,
            )
        for j in range(4):
            q = 540 + m * (190 + 90 * j)
            sh.fill(
                [q - 45, q + 45, q + 45 + 95j, q - 45 + 160j], np.zeros(3) + 0.04, 1, SNOW * 0.35, 3
            )
    return sh.image


def _gear(sh, c, r, turn, n=11):
    a = np.arange(4 * n) * 2 * np.pi / (4 * n) + turn
    z = c + r * np.where((np.arange(4 * n) // 2) % 2, 1.0, 0.80) * np.exp(1j * a)
    sh.fill(z, SNOW * 0.16, 1, SNOW * 0.75, 4)
    sh.dot(c, 0.5 * r, SNOW * 0.05, 1, 1, 0, SNOW * 0.6, 4)
    for b in np.arange(5) * 2 * np.pi / 5 + turn:
        sh.line([c, c + 0.52 * r * np.exp(1j * b)], 9, SNOW * 0.5)
    sh.dot(c, 13, SNOW * 0.8)


def _bright(c):
    """Skin and lips are light, all else keeps its tone."""
    g = 0.95 if c[0] > 0.6 and c[0] - c[2] > 0.3 else np.clip(np.dot(c, (0.52, 0.38, 0.10)), 0, 1)
    return np.zeros(3) + 0.02 + 1.02 * g**0.85


def _feather(sh, q, up, r, t):
    X = lambda x, y: q + r * up * np.exp(0.25j * np.sin(2 * t)) * (y - 1j * x)
    sh.fill(
        loop(
            [
                X(x, y)
                for x, y in (
                    (0, 1.3),
                    (0.38, 0.7),
                    (0.42, -0.3),
                    (0.05, -1.0),
                    (-0.36, -0.3),
                    (-0.34, 0.7),
                )
            ],
            50,
        ),
        SNOW,
    )
    sh.line(curve([X(0, 1.3), X(0.04, 0), X(-0.02, -1.6)], 14), 4, K)
    for y in np.linspace(-0.6, 0.9, 7):
        for m in (-1, 1):
            sh.line([X(0.03, y - 0.1), X(0.34 * m, y + 0.2)], 2, K, 0.8)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    c, (a, b) = z[s.pivot], z[s.ends]
    for i, q in enumerate(s.gears):
        _gear(sh, z[q], 118, (0.5 if i else -0.5) * t)
    for p, q, u in springs(st, f, "coil"):
        sh.line(helix(p, q, 9, 15), 9, K)
        sh.line(helix(p, q, 9, 15), 5, SNOW * 0.88)
    sh.line([c, c + 400j], 9, SNOW * 0.8)
    for e in (a, b):  # the beam
        d = (e - c) / abs(e - c)
        sh.fill([c + 17j * d, e + 6j * d, e - 6j * d, c - 17j * d], SNOW * 0.92, 1, K, 3)
        sh.dot(e, 14, SNOW, 1, 1, 0, K, 3)
    sh.dot(c, 27, SNOW, 1, 1, 0, K, 5)
    lean = (a - b) / abs(a - b)
    sh.line([c, c - 90j * lean], 7, SNOW)  # the tongue of the balance
    links = list(bobs(st, f))
    p, q = z[s.pans]
    X = lambda x, y: p + 62 * (x + 1j * y)  # a hundredweight of iron
    sh.fill(
        [X(-0.9, -0.95), X(0.9, -0.95), X(0.68, 0.55), X(-0.68, 0.55)],
        SNOW * 0.10,
        1,
        SNOW * 0.85,
        5,
    )
    sh.ring(X(0, 0.75), 16, 8, SNOW * 0.7)
    sh.text("100", X(0, -0.45), 40, SNOW * 0.9, 1, 0, "DejaVu Serif")
    sh.glow(oval(q, 90, 80), SNOW, 34, 0.55)  # bread
    loaf = loop(
        [
            q + 66 * v
            for v in (
                -1.05 - 0.45j,
                -1.0 + 0.2j,
                -0.4 + 0.6j,
                0.4 + 0.6j,
                1.0 + 0.2j,
                1.05 - 0.45j,
                0.0 - 0.58j,
            )
        ],
        50,
    )
    sh.fill(loaf, SNOW * 0.90, 1, K, 5)
    for x in (-0.45, 0, 0.45):
        sh.line(
            curve(
                [
                    q + 66 * (x - 0.14 + 0.05j),
                    q + 66 * (x + 0.02 + 0.28j),
                    q + 66 * (x + 0.16 + 0.42j),
                ],
                8,
            ),
            7,
            K,
        )
    for (joints, up, i), heavy in zip(links, (True, False)):
        sh.line(joints, 5, SNOW * 0.85)
        sh.dot(joints[1], 9, SNOW)
        e = joints[-1]
        if heavy:  # a chain-hoist hook
            sh.dot(e, 34, SNOW * 0.08, 1, 1, 0, SNOW * 0.8, 5)
            sh.text("kg", e - 11j, 30, SNOW * 0.9, 1, 0, "DejaVu Serif")
        else:
            _feather(sh, e, up, 46, t)
    h = z[s.hero]
    sh.glow(oval(h + 20j, 200, 220), SNOW, 60, 0.35)
    _sit(
        sh, st, h, 146, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), True, _bright, 1.2
    )
    r = np.random.default_rng(3)  # dust: it rises in the light
    for x, y, v in zip(r.uniform(-260, 260, 46), r.uniform(0, 1, 46), r.uniform(0.5, 1.4, 46)):
        h = (y + 0.07 * v * t) % 1
        sh.dot(540 + x * (1.35 - h) + 12 * np.sin(v * t + x) + 1j * W * h, 2 + 2 * v, SNOW, 0.9)


def finish():
    z = _COLS + 1j * (W - _ROWS) - SUN
    r, a = np.abs(z) + 1, np.angle(z)
    lines = np.zeros((W, W), np.float32)
    octave = np.log2(r / 60)
    n = np.clip(np.floor(octave), 0, 6)
    wob = 0.5 * noise(4, 40)
    for step in (0, 1):  # the rays fork as they spread
        q = 60 * 2 ** np.clip(n + step, 0, 7)
        w = octave - n
        w = np.clip(1 - w if step == 0 else w, 0, 1)
        lines += w * (0.5 + 0.5 * np.sin(a * np.round(q * 2 * np.pi / 7.0 / 2) * 2 + wob))
    gold, cream = col("#f6cf6a"), col("#f3ecdc")
    near = np.clip(1.15 - r / 820, 0, 1)[..., None]
    light, black = cream + (gold - cream) * near, col("#0d0b0c")

    def go(im):
        v = (im.astype(np.float32) / 255) @ np.array([0.3, 0.55, 0.15], np.float32)
        cut = np.clip((v * 1.22 - lines) * 4.0 + 0.35, 0, 1) * np.clip((v - 0.07) * 12, 0, 1)
        cut = np.maximum(cut, np.clip((v - 0.86) * 8, 0, 1))[..., None]
        return _byte(black + (light - black) * cut)

    return go
