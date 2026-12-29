"""Metzinger's cubist "Woman with a Horse" hung in Niels Bohr's house: one thing seen from two sides at
once, which was his own idea about nature. Here the canvas hangs on springs, every leap of an electron
shakes its planes, and a plane shows either Bohr from the front or Bohr from the side. His pipe, too, is
either with him or with the horse."""

import numpy as np
from PIL import Image, ImageDraw

from artists import Sheet, bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

INK = col("#1d1713")
CREAM, SAND, OCHRE, RUST = (col(c) for c in ("#f0e2c0", "#dcb878", "#c08a3e", "#9c4a2a"))
SAGE, OLIVE, STEEL, SLATE = (col(c) for c in ("#a9b08c", "#6a7048", "#8fa6ae", "#40586a"))
UMBER = col("#4a3322")
# the four visible lines of hydrogen
LIGHT = [col(c) for c in ("#e5322d", "#1fa9b8", "#4358d6", "#8b3fc0")]
LEAPS = (1.5, 3.3, 4.9, 6.3, 7.5, 8.5, 9.4, 10.2, 10.9, 11.6)
CELLS = 7
HEAD, R = 405 + 610j, 218


def motion(rng):
    s, k = Scene(g=5.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    n = CELLS + 1
    s.net = []
    for i in range(n):
        for j in range(n):
            rim = i in (0, n - 1) or j in (0, n - 1)
            x, y = (-5.9 + 11.8 * i / CELLS), (-5.9 + 11.8 * j / CELLS)
            q = s.node(
                (
                    x + 0.42 * rng.uniform(-1, 1) * (not rim),
                    y + 0.42 * rng.uniform(-1, 1) * (not rim),
                ),
                0.1,
                0.2,
            )
            s.net.append(q)
            if rim:
                s.drive[q] = _sway(rng, 0.05, 0.05, 0.5, 1.0)
            else:
                _home(s, q, 2.2 * k)
                s.vel[q] = tuple(rng.uniform(-1.0, 1.0, 2))
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                s.edge(s.net[i * n + j], s.net[(i + 1) * n + j], 5 * k, "net")
            if j + 1 < n:
                s.edge(s.net[i * n + j], s.net[i * n + j + 1], 5 * k, "net")
    for x, a in ((-3.9, 0.85), (0.1, 0.55), (3.6, 0.7)):
        top = s.node((x, 5.0), 0.1)
        s.drive[top] = _sway(rng, 0.25, 0.05, 0.6, 1.0)
        s.pendulum(top, a, rng.uniform(1.4, 2.4) * rng.choice((-1, 1)), (0.12, 0.3), 1.0)
    s.seed = int(rng.integers(1 << 30))
    return s


def _wall(seed, inks):
    """Large leaning planes with one soft side."""
    r = np.random.default_rng(seed)
    im = Sheet(_byte(np.ones((W, W, 3)) * inks[0]))
    for i in range(34):
        q, a = r.uniform(0, W) + 1j * r.uniform(0, W), r.uniform(0, np.pi)
        e, long, wide = np.exp(1j * a), r.uniform(160, 460), r.uniform(60, 190)
        c = inks[i % len(inks)]
        for j in range(12):
            z = [
                q + e * (u + 1j * wide * v)
                for u, v in (
                    (-long, j / 12),
                    (long, j / 12),
                    (long * 0.8, (j + 1.1) / 12),
                    (-long * 0.9, (j + 1.1) / 12),
                )
            ]
            im.fill(z, c * (1.08 - 0.03 * j), 0.75 * (1 - j / 13))
        im.line([q - e * long, q + e * long], 4, INK, 0.55)
    return im.image


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.walls = [
        _wall(3, (SAND, OCHRE, CREAM, SAGE, RUST)),
        _wall(8, (STEEL, SLATE, SAGE, CREAM, OLIVE)),
    ]
    n = CELLS + 1
    st.cells = []
    for i in range(CELLS):
        for j in range(CELLS):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            u = r.random()
            st.cells += (
                [[a, b, c, d]]
                if u < 0.45
                else ([[a, b, c], [a, c, d]] if u < 0.72 else [[a, b, d], [b, c, d]])
            )
    m = len(st.cells)
    st.shift = r.uniform(20, 46, m) * np.exp(2j * np.pi * r.random(m))
    st.twist, st.zoom = r.uniform(-0.22, 0.22, m), r.uniform(-0.10, 0.16, m)
    st.lit = np.exp(2j * np.pi * r.random(m))
    st.tint = r.integers(0, 5, m)
    st.start = r.uniform(0, 0.28, m)
    # which side every plane shows after every leap
    st.side = np.zeros((len(LEAPS) + 1, m), int)
    for k in range(1, len(LEAPS) + 1):
        flip = r.random(m) < (0.35 if k < 8 else 0.5)
        st.side[k] = np.where(flip, 1 - st.side[k - 1], st.side[k - 1])
    st.side[4] = 1  # once he is seen wholly from the side
    # and in the end he from the front and the horse from the other side
    net = st.Z(st.node[st.s.net, 0])
    st.side[-1] = [net[c].mean().real > 625 for c in st.cells]
    y, x = np.mgrid[0:W, 0:W]
    st.z = (x + 1j * (W - 1 - y)).astype(np.complex64)
    return st.walls[0]


def _smoke(sh, q, t, ink):
    a = np.linspace(0, 1, 40)
    for j in (-1, 1):
        z = q + (120 + 330j) * a + (14 + 66 * a) * np.sin(9 * a - 3.1 * t + 0.7 * j)
        sh.tape(z, 5 + 17 * np.sin(np.pi * a), ink, 0.8)


def _pipe(sh, q, m, size, t):
    """The bowl hangs at the side ``m``; returns its mouth."""
    P = lambda x, y: q + size * (m * x + 1j * y)
    stem = curve([P(0, 0), P(0.55, -0.12), P(0.95, -0.42)], 14)
    sh.line(stem, 0.24 * size, INK)
    sh.line(stem, 0.10 * size, OCHRE)
    sh.fill([P(0.78, -0.62), P(1.30, -0.62), P(1.42, 0.16), P(0.80, 0.16)], RUST, 1, INK, 6)
    sh.fill([P(1.1, -0.62), P(1.30, -0.62), P(1.42, 0.16), P(1.12, 0.16)], UMBER)
    sh.fill(
        oval(P(1.11, 0.16), 0.31 * size, 0.09 * size), (LIGHT[0], OCHRE)[int(5 * t) % 2], 1, INK, 5
    )
    return P(1.11, 0.25)


def _bohr(sh, view, t, blink):
    """A long heavy face: a high forehead, thick brows, a broad nose, lips that turn down, jowls."""
    P = lambda x, y: HEAD + R * (x + 1j * y)
    poly = lambda v, c, a=1.0, w=0: sh.fill([P(x, y) for x, y in v], c, a, INK if w else None, w)
    line = lambda v, w, c=INK: sh.line(curve([P(x, y) for x, y in v], 20), w, c)
    skin, warm, shade, deep = (col(c) for c in ("#efc795", "#e0a068", "#b9744a", "#84502f"))
    if view:
        skin, warm, shade, deep = (
            0.62 * c + 0.38 * d
            for c, d in ((skin, CREAM), (warm, STEEL), (shade, SLATE), (deep, SLATE))
        )
    # coat, shirt and tie
    poly(
        ((-1.9, -2.9), (-1.75, -1.75), (-0.6, -1.12), (0.55, -1.12), (1.5, -1.6), (1.75, -2.9)),
        SLATE * (0.75, 1.0)[view],
        1,
        8,
    )
    poly(((-1.75, -1.75), (-0.6, -1.12), (-0.35, -2.9), (-1.3, -2.9)), INK * 0.6 + SLATE * 0.4)
    poly(((0.9, -1.3), (1.5, -1.6), (1.75, -2.9), (1.0, -2.9)), STEEL * 0.7)
    poly(((-0.45, -1.0), (0.45, -1.0), (0.05, -2.35)), CREAM, 1, 6)
    poly(((-0.13, -1.28), (0.13, -1.28), (0.2, -2.2), (0.0, -2.5), (-0.2, -2.2)), RUST, 1, 5)
    poly(((-0.6, -1.12), (-0.40, -1.0), (0.02, -2.5), (-0.45, -2.1)), SLATE * 0.6, 1, 6)
    poly(((0.6, -1.12), (0.40, -1.0), (0.04, -2.5), (0.5, -2.1)), SLATE * 0.9, 1, 6)
    if not view:
        for m in (-1, 1):
            sh.fill(
                loop(
                    [
                        P(m * x, y)
                        for x, y in (
                            (0.66, 0.22),
                            (0.86, 0.26),
                            (0.92, 0.0),
                            (0.82, -0.32),
                            (0.66, -0.36),
                        )
                    ],
                    40,
                ),
                warm,
                1,
                INK,
                7,
            )
            line([(m * 0.80, 0.14), (m * 0.82, -0.05), (m * 0.74, -0.20)], 7, shade)
        hair = [
            (-0.76, 0.05),
            (-0.84, 0.6),
            (-0.66, 1.08),
            (-0.15, 1.34),
            (0.36, 1.30),
            (0.76, 0.98),
            (0.84, 0.5),
            (0.76, 0.05),
        ]
        sh.fill(loop([P(*v) for v in hair], 70), INK, 1, INK, 7)
        face = [
            (-0.68, 0.1),
            (-0.66, 0.58),
            (-0.46, 0.96),
            (0.0, 1.06),
            (0.46, 0.96),
            (0.66, 0.58),
            (0.68, 0.1),
            (0.76, -0.50),
            (0.72, -0.92),
            (0.42, -1.20),
            (0, -1.25),
            (-0.42, -1.20),
            (-0.72, -0.92),
            (-0.76, -0.50),
        ]
        sh.fill(loop([P(*v) for v in face], 90), skin, 1, INK, 8)
        # planes of light and shadow
        poly(((0.0, 1.03), (0.45, 0.92), (0.64, 0.55), (0.30, 0.42), (0.05, 0.48)), warm)
        poly(((0.64, 0.55), (0.67, 0.0), (0.68, -0.5), (0.44, -0.25), (0.40, 0.42)), shade)
        poly(((-0.42, 0.92), (0.0, 1.03), (0.05, 0.62), (-0.40, 0.52)), CREAM, 0.9)
        poly(((0.68, -0.5), (0.60, -0.88), (0.34, -1.13), (0.36, -0.62), (0.44, -0.25)), deep, 0.8)
        poly(((-0.68, -0.45), (-0.60, -0.88), (-0.34, -1.13), (-0.38, -0.60)), warm)
        poly(
            ((-0.62, 0.02), (-0.30, -0.10), (-0.40, -0.48), (-0.66, -0.36)),
            LIGHT[0] * 0.35 + skin * 0.65,
            0.8,
        )
        for k in range(17):  # hair combed back
            u = -0.72 + 0.09 * k
            z = curve(
                [
                    P(0.88 * u, 0.98 - 0.72 * u * u),
                    P(u, 1.17 - 0.5 * u * u),
                    P(1.02 * u + 0.05, 1.30 - 0.55 * u * u),
                ],
                12,
            )
            sh.tape(z, 13 * np.sin(np.linspace(0.3, 2.8, 12)), (UMBER, STEEL * 0.6, INK)[k % 3])
        for y in (0.74, 0.60):
            line([(-0.32, y - 0.02), (0, y + 0.03), (0.32, y - 0.02)], 5, shade)
        eyes, face_on = ((-0.33, 0.14), (0.33, 0.14)), True
        nose = [
            (-0.09, 0.28),
            (0.09, 0.28),
            (0.13, -0.08),
            (0.27, -0.30),
            (0.17, -0.42),
            (0, -0.46),
            (-0.17, -0.42),
            (-0.27, -0.30),
            (-0.13, -0.08),
        ]
        poly(nose, skin * 1.04)
        poly(
            ((0.09, 0.28), (0.13, -0.08), (0.27, -0.30), (0.17, -0.42), (0.0, -0.46), (0.04, -0.2)),
            shade,
        )
        line([(-0.10, 0.22), (-0.13, -0.08), (-0.27, -0.28), (-0.20, -0.42)], 7)
        line([(0.20, -0.42), (0.28, -0.32), (0.22, -0.22)], 7)
        sh.line([P(-0.12, -0.41), P(0.0, -0.46), P(0.12, -0.41)], 8, INK)
        lips, mouth = [
            (-0.36, -0.74),
            (-0.12, -0.60),
            (0, -0.63),
            (0.12, -0.60),
            (0.36, -0.74),
            (0.14, -0.86),
            (-0.14, -0.86),
        ], [(-0.40, -0.78), (-0.16, -0.70), (0, -0.72), (0.16, -0.70), (0.40, -0.78)]
        for m in (-1, 1):
            line([(m * 0.30, -0.30), (m * 0.46, -0.52), (m * 0.50, -0.80)], 6, deep)
    else:
        hair = [
            (-0.30, -0.35),
            (-0.78, 0.0),
            (-0.90, 0.62),
            (-0.60, 1.14),
            (-0.05, 1.32),
            (0.42, 1.14),
            (0.52, 0.90),
            (0.0, 0.70),
            (-0.12, 0.2),
        ]
        sh.fill(loop([P(*v) for v in hair], 70), INK, 1, INK, 7)
        side = [
            (0.42, 1.02),
            (0.60, 0.84),
            (0.68, 0.52),
            (0.75, 0.30),
            (0.67, 0.18),
            (0.80, -0.06),
            (1.05, -0.26),
            (0.98, -0.40),
            (0.74, -0.42),
            (0.76, -0.54),
            (0.88, -0.63),
            (0.76, -0.71),
            (0.84, -0.82),
            (0.72, -0.92),
            (0.76, -1.08),
            (0.60, -1.22),
            (0.22, -1.24),
            (-0.30, -0.95),
            (-0.42, -0.40),
            (-0.24, 0.12),
            (-0.18, 0.62),
            (0.08, 0.92),
        ]
        poly(side, skin, 1, 8)
        poly(((0.08, 0.92), (0.42, 1.02), (0.60, 0.84), (0.66, 0.55), (0.20, 0.52)), CREAM, 0.9)
        poly(((-0.24, 0.12), (0.18, 0.05), (0.12, -0.55), (-0.30, -0.93), (-0.42, -0.40)), shade)
        poly(((0.12, -0.55), (0.50, -0.62), (0.58, -1.20), (0.22, -1.22), (-0.28, -0.93)), warm)
        poly(((0.68, 0.16), (0.80, -0.06), (1.03, -0.26), (0.72, -0.30), (0.55, -0.12)), warm)
        sh.fill(
            loop(
                [
                    P(*v)
                    for v in (
                        (-0.20, 0.18),
                        (0.02, 0.24),
                        (0.06, -0.05),
                        (-0.04, -0.34),
                        (-0.20, -0.30),
                    )
                ],
                40,
            ),
            warm,
            1,
            INK,
            7,
        )
        line([(-0.10, 0.12), (-0.02, 0.0), (-0.10, -0.18)], 7, deep)
        for k in range(15):
            u = k / 14
            z = curve(
                [
                    P(0.42 - 0.62 * u, 0.98 - 0.40 * u),
                    P(0.10 - 0.72 * u, 1.20 - 0.70 * u),
                    P(-0.25 - 0.40 * u, 1.18 - 1.15 * u),
                ],
                14,
            )
            sh.tape(z, 13 * np.sin(np.linspace(0.3, 2.8, 14)), (UMBER, STEEL * 0.6, INK)[k % 3])
        eyes, face_on = ((0.46, 0.13),), False
        lips, mouth = [
            (0.42, -0.68),
            (0.74, -0.55),
            (0.88, -0.63),
            (0.76, -0.71),
            (0.84, -0.82),
            (0.66, -0.88),
        ], [(0.36, -0.78), (0.56, -0.70), (0.78, -0.71)]
        line([(0.80, -0.40), (0.70, -0.32), (0.76, -0.24)], 6)
        line([(0.60, -0.28), (0.44, -0.50), (0.36, -0.86)], 6, deep)
    poly(lips, 0.45 * col("#b5533f") + 0.55 * warm, 1, 4)
    line(mouth, 9)
    for x, y in eyes:
        m = np.sign(x)
        poly(
            (
                (x - 0.24, y + 0.10),
                (x + 0.24, y + 0.10),
                (x + 0.20, y - 0.18),
                (x - 0.18, y - 0.18),
            ),
            deep,
            0.55,
        )
        u = np.linspace(-1, 1, 16)
        h = 0.085 * (0.1 if blink else 1.0)
        lid = np.concatenate(
            [
                P(x, y) + R * (0.19 * u + 1j * h * (1 - u * u)),
                P(x, y) - R * (0.19 * u + 0.8j * h * (1 - u * u)),
            ]
        )
        sh.fill(lid, CREAM * 1.04, 1, INK, 6)
        z = P(x, y) + R * (0.19 * u + 1j * h * (1 - u * u))
        sh.fill(np.concatenate([z, z[::-1] - 0.38j * R * h * (1 - u * u)]), warm, 1, INK, 4)
        if not blink:
            p = P(x + (0.06 + 0.05 * np.sin(1.7 * t)), y - 0.012)
            sh.dot(p, 0.066 * R, SLATE, 1, 1, 0, INK, 4)
            sh.dot(p, 0.036 * R, INK)
            sh.dot(p + 4 + 5j, 4, CREAM)
        line([(x - 0.17, y - 0.13), (x, y - 0.18), (x + 0.17, y - 0.12)], 5, deep)
        out = m if face_on else -1
        z = curve(
            [
                P(x - 0.23 * out, y + 0.235),
                P(x + 0.02 * out, y + 0.30),
                P(x + 0.29 * out, y + 0.12),
            ],
            20,
        )
        sh.tape(z, np.linspace(38, 24, 20), INK)
        for j in range(6):
            sh.line([z[3 * j + 1] - 9j, z[3 * j + 1] + 9 * out + 13j], 5, UMBER)


def _horse(sh, view, t, chew):
    H = lambda x, y: 850 + 560j + 6j * np.sin(2.3 * t) + 200 * (x + 1j * y)
    coat, dark, pale = (RUST, UMBER, OCHRE) if not view else (SLATE, INK * 0.6 + SLATE * 0.4, STEEL)
    poly = lambda v, c, w=0: sh.fill([H(x, y) for x, y in v], c, 1, INK if w else None, w)
    poly(
        (
            (1.5, -3.0),
            (1.5, 0.9),
            (0.75, 1.10),
            (0.20, 0.55),
            (0.35, -0.55),
            (-0.25, -1.4),
            (-0.4, -3.0),
        ),
        coat,
        8,
    )
    poly(((1.5, -3.0), (1.5, 0.3), (0.75, -0.2), (0.45, -1.5), (0.5, -3.0)), dark)
    for k in range(10):  # mane
        a, b = H(0.72 + 0.03 * k, 1.12 - 0.26 * k), H(
            1.35 + 0.05 * k, 0.95 - 0.27 * k + 0.10 * np.sin(5 * t + k)
        )
        sh.tape(
            curve([a, 0.5 * (a + b) + 24j, b], 14),
            40 * np.sin(np.linspace(0.5, 3.0, 14)),
            (INK, dark, CREAM * 0.8)[k % 3],
        )
    for x in (0.22, 0.52):
        w = 0.05 * np.sin(7 * t + 9 * x)
        poly(((x, 0.98), (x + 0.04 + w, 1.52), (x + 0.28, 1.02)), coat, 7)
        poly(((x + 0.09, 1.02), (x + 0.06 + w, 1.38), (x + 0.19, 1.03)), pale)
    d = 0.16 * chew
    poly(
        ((0.45, -0.25), (0.05, -0.55 - d), (-0.62, -0.92 - d), (-0.70, -0.72 - d), (-0.2, -0.3)),
        dark,
        7,
    )
    poly(
        (
            (0.80, 1.02),
            (0.18, 1.06),
            (-0.10, 0.62),
            (-0.72, -0.42),
            (-0.74, -0.68),
            (-0.50, -0.78),
            (0.05, -0.42),
            (0.55, -0.18),
            (0.85, 0.35),
        ),
        coat,
        8,
    )
    poly(((0.18, 1.02), (-0.08, 0.60), (-0.66, -0.36), (-0.44, -0.36), (0.22, 0.55)), CREAM)
    poly(((0.80, 0.98), (0.40, 0.55), (0.50, -0.14), (0.83, 0.36)), dark)
    poly(((-0.72, -0.42), (-0.74, -0.68), (-0.50, -0.76), (-0.30, -0.56), (-0.44, -0.36)), pale)
    sh.fill(oval(H(-0.58, -0.52), 9, 14, 0.5), INK)
    q = H(0.14, 0.42)
    sh.fill(oval(q, 34, 25, 0.5), CREAM, 1, INK, 7)
    sh.dot(q - 9 - 3j + 5 * np.sin(1.9 * t), 13, INK)
    sh.dot(q - 6 + 3j, 4, CREAM)
    sh.line(curve([q - 40 + 14j, q - 8 + 42j, q + 40 + 28j], 14), 10, INK)
    return H(-0.62, -0.80)


def _things(sh, st, f):
    for joints, up, i in bobs(st, f):
        sh.line(joints, 9, INK)
        q = joints[-1]
        X = lambda x, y: q + 46 * up * (y - 1j * x)
        if i == 0:  # the horse has lost it; it works even if one does not believe in it
            a = np.linspace(-0.5, np.pi + 0.5, 26)
            z = np.array([X(1.05 * np.cos(b), -1.1 * np.sin(b)) for b in a])
            sh.line(z, 32, INK)
            sh.line(z, 19, STEEL)
            for j in range(3, 25, 4):
                sh.dot(z[j], 3.5, INK)
        elif i == 1:  # no cubist can do without a guitar
            body = loop(
                [
                    X(x, y)
                    for x, y in (
                        (0, 0.6),
                        (0.62, 0.35),
                        (0.42, -0.3),
                        (0.85, -1.0),
                        (0, -1.5),
                        (-0.85, -1.0),
                        (-0.42, -0.3),
                        (-0.62, 0.35),
                    )
                ],
                50,
            )
            sh.fill(body, OCHRE, 1, INK, 7)
            sh.fill([X(0, 0.6), X(0.6, 0.3), X(0.42, -0.3), X(0.8, -1.0), X(0, -1.45)], UMBER)
            sh.dot(X(0, -0.35), 13, INK)
            for d in (-0.08, 0.08):
                sh.line([X(d, 2.0), X(d, -1.0)], 4, CREAM)
        else:  # and a cube
            for v, c, dots in (
                (((-0.9, 0.4), (0, 0.8), (0.9, 0.4), (0, 0.0)), CREAM, ((0, 0.4),)),
                (
                    ((-0.9, 0.4), (0, 0.0), (0, -1.05), (-0.9, -0.6)),
                    SAND,
                    ((-0.65, 0.05), (-0.25, -0.65)),
                ),
                (
                    ((0.9, 0.4), (0, 0.0), (0, -1.05), (0.9, -0.6)),
                    RUST,
                    ((0.25, -0.2), (0.45, -0.32), (0.65, -0.45)),
                ),
            ):
                sh.fill([X(x, y) for x, y in v], c, 1, INK, 6)
                for x, y in dots:
                    sh.dot(X(x, y), 6, INK)


def _view(st, view, f, t):
    sh = Sheet(st.walls[view])
    _things(sh, st, f)
    chew = 0.5 + 0.5 * np.sin(9 * t)
    bit = _horse(sh, view, t, chew * (1.0 if view else 0.4))
    _bohr(sh, view, t, t % 3.4 > 3.25)
    if view:  # the horse has the pipe
        q = _pipe(sh, bit + 6j * chew, -1, 74, t)
    elif t < LEAPS[-1] + 0.2:
        q = _pipe(sh, HEAD + R * (0.24 - 0.75j), 1, 100, t)
    else:  # and now he has not
        return sh.image
    _smoke(sh, q, t, CREAM)
    return sh.image


def _orbit(n, a, k):
    """A point of the orbit ``n`` of the electron ``k``."""
    r = 205 + 72 * n
    return HEAD + 30j + np.exp(0.35j * (k - 1)) * (1.03 * r * np.cos(a) + 0.80j * r * np.sin(a))


def paint(sh, st, f, t):
    s = st.s
    k = sum(t >= a for a in LEAPS)
    last = LEAPS[k - 1] if k else -9.0
    u = t - last
    shake = sum(np.exp(-3.2 * (t - a)) * np.cos(15 * (t - a)) for a in LEAPS if t >= a)
    loose = 0.08 + 0.85 * min(1.0, k / 5) + 1.0 * shake
    if t > 12.4:
        loose *= 0.12 + 0.88 * np.exp(-3 * (t - 12.4))
    net = st.Z(st.node[s.net, f])
    pictures = np.stack([_view(st, v, f, t) for v in (0, 1)]).astype(np.float32)
    label = Image.new("I", (W, W), 0)
    pen = ImageDraw.Draw(label)
    m = len(st.cells)
    middle, turn, face, light = (
        np.zeros(m, complex),
        np.ones(m, complex),
        np.zeros(m, int),
        np.zeros(m),
    )
    for i, cell in enumerate(st.cells):
        z = net[cell]
        pen.polygon([(float(p.real), float(W - p.imag)) for p in z], fill=i)
        middle[i] = z.mean()
        v = np.clip((u - st.start[i]) / 0.26, 0, 1) if k else 1.0
        old, new = st.side[max(k - 1, 0), i], st.side[k, i]
        face[i] = new if v > 0.5 else old
        flat = max(0.12, abs(np.cos(np.pi * v))) if old != new else 1.0  # it turns over like a card
        turn[i] = np.exp(1j * st.twist[i] * loose) / (1 + st.zoom[i] * loose) / flat
        light[i] = 0.35 * (1 - flat)
    label = np.asarray(label)
    d = st.z - middle[label].astype(np.complex64)
    q = middle[label] + d * turn[label] + (st.shift * loose)[label]
    x, y = np.clip(q.real, 0, W - 1.01), np.clip(W - 1 - q.imag, 0, W - 1.01)
    i, j = y.astype(np.int32), x.astype(np.int32)
    a, b = (y - i)[..., None].astype(np.float32), (x - j)[..., None].astype(np.float32)
    v = face[label]
    im = (pictures[v, i, j] * (1 - b) + pictures[v, i, j + 1] * b) * (1 - a) + (
        pictures[v, i + 1, j] * (1 - b) + pictures[v, i + 1, j + 1] * b
    ) * a
    im /= 255
    # every plane has its own light, that dies away across it
    fall = np.clip((d * np.conj(st.lit)[label]).real / 95, -1, 1).astype(np.float32)
    im *= (1.02 + 0.17 * fall + light[label].astype(np.float32))[..., None]
    # the colour of the last leap runs through the planes
    if k:
        c = LIGHT[(k - 1) % 4].astype(np.float32)
        reach = np.exp(-(((np.abs(middle - HEAD) - 900 * u) / 170) ** 2)) * np.exp(-0.5 * u)
        stay = 0.42 * (st.tint == (k % 5)) * np.exp(-0.25 * u)
        w = np.clip(0.75 * reach + stay, 0, 0.8)[label][..., None].astype(np.float32)
        grey = im @ np.array([0.35, 0.5, 0.15], np.float32)
        im += w * (c * (0.35 + 0.95 * grey[..., None]) - im)
    sh.texture([0j, W + 0j, W + 1j * W, 1j * W], np.clip(im, 0, 1))
    for n, cell in enumerate(st.cells):
        z = net[cell]
        calm = np.exp(-((abs(middle[n] - HEAD) / 260) ** 4))  # no cracks across his face
        a = 0.85 - calm * (0.75 - 0.35 * min(1.0, abs(loose)))
        for p, q in zip(z, np.roll(z, -1)):
            sh.tape(np.linspace(p, q, 8), np.linspace(1.5, 6 if n % 3 else 3, 8), INK, a)
    # electrons with somewhere to go
    for e in range(3):
        mine = [(i, a) for i, a in enumerate(LEAPS) if i % 3 == e]
        level = 1.6 + 0.75 * e
        angle = 2.1 * e + (1.5 + 0.35 * e) * t * (-1) ** e
        low = 0.0
        for i, a in mine:
            if t >= a:
                v = t - a
                low += (1 - np.exp(-9 * v) * np.cos(20 * v)) * (1 - np.clip((v - 1.4) / 0.3, 0, 1))
                angle += (-1) ** e * 1.2 * (1 - np.exp(-3 * v))
        q = _orbit(level - (level - 0.55) * low, angle, e)
        ring = _orbit(level, np.linspace(0, 2 * np.pi, 90), e)
        sh.line(ring, 8, INK, 0.5)
        sh.line(ring, 3.5, (CREAM, OCHRE, STEEL)[e], 0.9)
        for i, a in mine:  # the light it let go
            v = t - a
            if 0 <= v < 1.3:
                p0 = _orbit(level, angle_at(e, a, mine), e)
                way = p0 - HEAD
                way /= abs(way)
                p = p0 + way * 700 * v
                x = np.linspace(0, 1, 70)
                z = (
                    p
                    + way * 210 * x
                    + 1j * way * 34 * np.sin(np.pi * x) * np.sin((26 + 7 * (i % 4)) * x - 24 * v)
                )
                sh.line(z, 17, INK)
                sh.line(z, 9, LIGHT[i % 4])
        near = min([t - a for _, a in mine if t >= a], default=9.0)
        size = 36 * (1 + 0.5 * np.exp(-6 * near))
        if near < 0.35:
            n = np.arange(20)
            sh.fill(
                q + (50 + 260 * near) * np.where(n % 2, 0.55, 1) * np.exp(1j * np.pi * n / 10),
                LIGHT[mine[0][0] % 4 if near > 9 else (k - 1) % 4],
                1 - 2.2 * near,
                INK,
                5,
            )
        way = q - _orbit(level - (level - 0.55) * low, angle - 0.05 * (-1) ** e, e)
        way /= abs(way) + 1e-6
        up = 1j * way * (-1) ** e
        for m in (-1, 1):
            stride = 0.75 * np.sin(17 * t + e) * m
            foot = q - up * size * 1.75 + way * size * stride
            sh.line(
                [
                    q - up * size * 0.8,
                    q - up * size * 1.3 + way * size * (0.5 * stride + 0.3),
                    foot,
                    foot + 9 * way,
                ],
                7,
                INK,
            )
            sh.line(
                [
                    q + m * 0.8 * size * way,
                    q + m * 1.6 * size * way + up * size * (0.5 + 0.5 * np.sin(17 * t + m)),
                ],
                6,
                INK,
            )
        sh.dot(q, size, (CREAM, SAND, STEEL)[e], 1, 1, 0, INK, 7)
        for m in (-0.36, 0.36):
            sh.dot(q + size * (m * way + 0.18 * up), 0.25 * size, INK)
        sh.fill(
            oval(
                q - 0.38 * size * up,
                0.22 * size,
                (0.08 + 0.3 * np.exp(-3 * near)) * size,
                np.angle(way),
            ),
            INK,
        )


def angle_at(e, a, mine):
    """Where on its orbit the electron ``e`` was when it leapt at ``a``."""
    return 2.1 * e + (-1) ** e * (
        (1.5 + 0.35 * e) * a + sum(1.2 * (1 - np.exp(-3 * (a - b))) for _, b in mine if b < a)
    )


def finish():
    """Short square dabs and the weave of the canvas."""
    r = np.random.default_rng(5)
    coarse = np.kron(r.normal(0, 1, (W // 9, W // 18)), np.ones((9, 18)))[:W, :W]
    dabs = np.zeros((W, W))
    dabs[: coarse.shape[0], : coarse.shape[1]] = coarse
    y, x = np.mgrid[0:W, 0:W]
    weave = 0.012 * (np.sin(x * 1.6) + np.sin(y * 1.6))
    grain = (1 + 0.026 * dabs + weave + 0.03 * noise(4, 0.8)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * grain)
