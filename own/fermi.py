"""All of Fermi in one machine. Neutrons are cooled in the goldfish pond of Via Panisperna and get into the
pile, where every nucleus is a double pendulum that throws two more when it is hit. He pulls out the rod,
counts the scraps of paper blown about, and pushes it in again: lunch. Overhead runs the chain of Fermi,
Pasta, Ulam and Tsingou; a neutrino walks through everything and nobody sees it. After Depero."""

import numpy as np

from artists import Sheet, loop, noise, oval, _byte
from oscillators import FPS, hang, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home

INK, CREAM, RED, ORANGE = col("#15131c"), col("#f6e8c8"), col("#d6281f"), col("#f07a1c")
YELLOW, TEAL, BLUE, GREY = col("#f7bd27"), col("#1c8f8a"), col("#1d3f8f"), col("#7d8391")
PINK, DARK = col("#f2a58e"), col("#7a1a2c")
COLS, ROWS, STEP = 8, 6, 74
CORNER = 48 + 392j  # the lowest left nucleus
CHAIN = 31
SPEED = 330.0


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((3.05, 0.35), 0.4, 1.8)
    _home(s, s.hero, 13)
    s.vel[s.hero] = (rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), 1.0)
    return s


def _rod(t):
    """How far the rod is out, from 0 to 1; it goes back in with a bang."""
    u = t % 7.5
    return float(np.interp(u, (0, 0.9, 3.0, 5.6, 5.85, 7.5), (0.05, 0.10, 1.0, 1.0, 0.0, 0.05)))


def _pile(st, r):
    """The chain reaction, neutron by neutron; what is hit remembers when."""
    n = COLS * ROWS
    st.core = np.array(
        [
            CORNER + STEP * (i + 0.5 * (j % 2)) + 1j * STEP * j
            for j in range(ROWS)
            for i in range(COLS)
        ]
    )
    pos, vel, age = [], [], []
    st.flash = np.full((st.T, n), 9.0)
    st.fly = []
    kick = np.zeros((st.T, n), complex)
    since = np.full(n, 9.0)
    st.count = np.zeros(st.T)
    h = 1 / FPS
    for f in range(st.T):
        t = f * h
        out = _rod(t)
        if f % 6 == 0 or not pos:  # from the pond, slow
            pos.append(255 + 300j + 40 * r.normal())
            vel.append(SPEED * np.exp(1j * r.uniform(0.9, 2.3)))
            age.append(0.0)
        p, v, a = np.array(pos), np.array(vel), np.array(age) + h
        p = p + v * h
        x0, x1, y0, y1 = 20, 668, 325, 815
        v = np.where((p.real < x0) | (p.real > x1), -v.real + 1j * v.imag, v)
        v = np.where((p.imag < y0) & (a > 0.2) | (p.imag > y1), v.real - 1j * v.imag, v)
        p = np.clip(p.real, x0, x1) + 1j * np.clip(p.imag, 280, y1)
        d = abs(p[:, None] - st.core[None])
        hit = (d < 21) & (since[None] > 0.75)
        gone = np.zeros(len(p), bool)
        fresh_p, fresh_v = [], []
        since += h
        for i in np.unique(np.nonzero(hit)[1]):
            who = np.nonzero(hit[:, i] & ~gone)[0]
            if not len(who):
                continue
            gone[who[0]] = True
            since[i] = 0.0
            kick[f : f + 3, i] += 330 * np.exp(1j * r.uniform(0, 6.28))
            for _ in range(3 if out > 0.5 else 1):
                fresh_p.append(st.core[i])
                fresh_v.append(SPEED * np.exp(1j * r.uniform(0, 6.28)))
        # the rod eats them, and so does time
        eaten = r.random(len(p)) < h * (0.75 + 9.0 * (1 - out)) * (a > 0.3)
        keep = ~(gone | eaten)
        pos = list(p[keep]) + fresh_p
        vel = list(v[keep]) + fresh_v
        age = list(a[keep]) + [0.0] * len(fresh_p)
        if len(pos) > 130:
            pick = r.permutation(len(pos))[:130]
            pos, vel, age = ([q[k] for k in pick] for q in (pos, vel, age))
        st.flash[f] = since
        st.fly.append((np.array(pos), np.array(vel)))
        st.count[f] = len(pos)
    ang = swarm(st.T, r.uniform(-0.6, 0.6, (2, n)), 0.0, (0.5, 0.5), 9.0, 0.22, 0.9, kick)
    st.one, st.two = hang(st.core, ang, 25, 24)


def _fput(st):
    """Fermi, Pasta, Ulam, Tsingou: a chain with crooked springs, begun in its lowest mode."""
    n = CHAIN
    x = np.sin(np.pi * np.arange(1, n + 1) / (n + 1)) * 2.4
    v = np.zeros(n)
    st.chain = np.zeros((st.T, n + 2))
    h = 0.05
    for f in range(st.T):
        st.chain[f, 1:-1] = x
        for _ in range(40):
            q = np.concatenate([[0], x, [0]])
            d = np.diff(q)
            force = d + 0.9 * d**2 + 0.6 * d**3
            v = v + h * np.diff(force)
            x = x + h * v


def ground(st):
    r = np.random.default_rng(st.s.seed)
    _pile(st, r)
    _fput(st)
    st.scrap = r.uniform(0, 1, (5, 34))
    im = np.ones((W, W, 3)) * CREAM
    sh = Sheet(_byte(im))
    # wedges of colour behind everything
    sh.fill([1080j, 1080 + 1080j, 1080 + 640j, 640 + 880j, 0 + 850j], BLUE)
    sh.fill([1080 + 1080j, 1080 + 300j, 760 + 300j, 690 + 860j], YELLOW)
    for k in range(9):
        a = 850 + 590j
        e = np.exp(1j * (0.35 + 0.33 * k))
        sh.fill([a, a + 640 * e, a + 640 * e * np.exp(0.16j)], ORANGE)
    sh.fill([0, 1080, 1080 + 310j, 310j], TEAL)
    sh.fill([700, 1080, 1080 + 310j, 700 + 310j], DARK)
    for k in range(6):
        sh.fill([700 + 64 * k, 732 + 64 * k, 732 + 64 * k + 310j, 700 + 64 * k + 310j], RED)
    # the pile of graphite bricks
    sh.fill([14 + 322j, 676 + 322j, 676 + 822j, 14 + 822j], INK)
    for j in range(14):
        for i in range(-1, 8):
            x = 18 + 94 * i + 47 * (j % 2)
            a, b = max(x, 18), min(x + 90, 672)
            y = 326 + 35.4 * j
            if b - a > 6:
                g = r.uniform(0.17, 0.27)
                sh.fill(
                    [a + 1j * y, b + 1j * y, b + 1j * (y + 32), a + 1j * (y + 32)],
                    np.array([g, g, g * 1.25]),
                )
                sh.fill(
                    [a + 1j * (y + 25), b + 1j * (y + 25), b + 1j * (y + 32), a + 1j * (y + 32)],
                    np.array([g, g, g * 1.25]) + 0.10,
                )
    st.grain = (0.03 * noise(5, 0.8)).astype(np.float32)[..., None]
    return sh.image


def _two(sh, z, c, w=7, cut=0.5, dark=0.62):
    """A Depero shape: flat colour, one half of it in shade, with a heavy outline."""
    z = np.asarray(z, complex)
    sh.fill(z, c)
    m = z.real.min() + cut * np.ptp(z.real)
    right = np.maximum(z.real, m) + 1j * z.imag
    sh.fill(right, np.asarray(c) * dark)
    sh.fill(z, c, 0.0, INK, w)
    sh.line([*z, z[0]], w, INK)


def _fish(sh, q, m, c, t, k):
    P = lambda x, y: q + 40 * (m * x + 1j * y)
    wag = 0.35 * np.sin(9 * t + k)
    _two(sh, [P(-0.9, 0), P(-1.7, 0.6 + wag), P(-1.45, 0), P(-1.7, -0.6 + wag)], c, 5)
    _two(
        sh,
        loop(
            [P(1.1, 0), P(0.4, 0.55), P(-0.5, 0.45), P(-1.0, 0), P(-0.5, -0.45), P(0.4, -0.55)], 40
        ),
        c,
        5,
    )
    sh.fill([P(-0.1, 0.5), P(0.25, 0.95), P(-0.55, 0.42)], c, 1, INK, 4)
    sh.dot(P(0.62, 0.12), 8, CREAM, 1, 1, 0, INK, 3)
    sh.dot(P(0.68, 0.12), 3.5, INK)
    sh.line([P(0.85, -0.2), P(1.05, -0.12)], 3, INK)


def _fermi(sh, c, t, look, glee, lean):
    """The man himself, of cones and planes like a wooden puppet."""
    r = 128
    e = r * np.exp(1j * lean)
    P = lambda x, y: c + e * (x + 1j * y)
    N = lambda pts: [P(*q) for q in pts]
    # suit
    _two(
        sh,
        N(
            [
                (-1.75, -2.6),
                (-1.45, -1.62),
                (-0.55, -1.12),
                (0.55, -1.12),
                (1.45, -1.62),
                (1.75, -2.6),
            ]
        ),
        BLUE,
        9,
        0.52,
    )
    sh.fill(N([(-0.5, -1.12), (0.5, -1.12), (0.0, -2.35)]), CREAM, 1, INK, 6)
    _two(sh, N([(-0.13, -1.28), (0.13, -1.28), (0.2, -2.0), (0.0, -2.3), (-0.2, -2.0)]), RED, 5)
    for m in (-1, 1):
        sh.fill(
            N(
                [
                    (0.5 * m, -1.08),
                    (0.92 * m, -1.42),
                    (0.62 * m, -1.62),
                    (0.72 * m, -1.75),
                    (0.0, -2.42),
                ]
            ),
            BLUE * (1.35 if m < 0 else 0.75),
            1,
            INK,
            6,
        )
    _two(
        sh,
        N([(-0.33, -0.7), (0.33, -0.7), (0.36, -1.2), (0.0, -1.42), (-0.36, -1.2)]),
        PINK,
        6,
        0.45,
        0.7,
    )
    # ears that stand out
    for m in (-1, 1):
        _two(
            sh,
            N(
                [
                    (0.80 * m, 0.22),
                    (1.10 * m, 0.34),
                    (1.16 * m, 0.02),
                    (1.02 * m, -0.34),
                    (0.80 * m, -0.30),
                ]
            ),
            PINK,
            7,
            0.5,
            0.75,
        )
        sh.line(N([(0.92 * m, 0.16), (1.03 * m, 0.06), (0.95 * m, -0.2)]), 4, INK)
    # a long face, high forehead
    face = N(
        [
            (-0.84, 0.55),
            (-0.62, 1.12),
            (0.0, 1.28),
            (0.62, 1.12),
            (0.84, 0.55),
            (0.80, -0.30),
            (0.60, -0.80),
            (0.24, -1.08),
            (-0.24, -1.08),
            (-0.60, -0.80),
            (-0.80, -0.30),
        ]
    )
    sh.fill(face, PINK)
    sh.fill(
        N(
            [
                (0.02, 1.27),
                (0.62, 1.12),
                (0.84, 0.55),
                (0.80, -0.30),
                (0.60, -0.80),
                (0.24, -1.08),
                (0.02, -1.08),
                (0.12, -0.35),
                (0.02, 0.2),
            ]
        ),
        ORANGE * 0.95,
    )
    sh.fill(N([(0.52, -0.25), (0.80, -0.30), (0.60, -0.80), (0.34, -0.62)]), RED * 0.92)
    sh.fill(N([(-0.80, -0.30), (-0.52, -0.25), (-0.34, -0.62), (-0.60, -0.80)]), ORANGE)
    sh.line([*face, face[0]], 9, INK)
    # dark hair going back at the temples
    _two(
        sh,
        N(
            [
                (-0.92, 0.10),
                (-0.96, 0.75),
                (-0.70, 1.22),
                (-0.10, 1.46),
                (0.45, 1.40),
                (0.86, 1.05),
                (0.96, 0.55),
                (0.92, 0.10),
                (0.78, 0.42),
                (0.70, 0.78),
                (0.42, 0.92),
                (0.18, 0.84),
                (-0.02, 1.02),
                (-0.30, 0.90),
                (-0.62, 0.86),
                (-0.76, 0.45),
            ]
        ),
        INK * 1.6,
        7,
        0.55,
        0.5,
    )
    for k in range(3):
        sh.line(N([(-0.55 + 0.28 * k, 1.06), (-0.32 + 0.30 * k, 1.28)]), 4, GREY)
    # eyes
    for m in (-1, 1):
        o = P(0.37 * m, 0.10)
        sh.fill(
            [
                o + e * v
                for v in (-0.23, -0.10 + 0.13j, 0.10 + 0.13j, 0.23, 0.08 - 0.10j, -0.08 - 0.10j)
            ],
            CREAM,
            1,
            INK,
            5,
        )
        i = o + e * (0.09 * look.real + 0.05j * look.imag)
        sh.dot(i, 11, BLUE, 1, 1, 0, INK, 5)
        sh.dot(i, 4, INK)
        lift = 0.10 * glee
        sh.fill(
            [
                o + e * v
                for v in (
                    -0.28 + (0.20 + lift) * 1j,
                    0.02 + (0.33 + lift) * 1j,
                    0.28 + (0.22 + lift) * 1j,
                    0.02 + (0.24 + lift) * 1j,
                )
            ],
            INK,
        )
    # a straight nose with one side in shade
    sh.fill(
        N([(-0.07, 0.22), (0.07, 0.22), (0.20, -0.36), (0.05, -0.45), (-0.18, -0.36)]),
        PINK,
        1,
        INK,
        5,
    )
    sh.fill(N([(0.05, 0.20), (0.07, 0.22), (0.20, -0.36), (0.05, -0.45)]), RED * 0.85)
    # the smile
    g = 0.10 + 0.13 * glee
    sh.fill(
        N([(-0.36, -0.60), (0.0, -0.66), (0.36, -0.58), (0.22, -0.68 - g), (-0.18, -0.70 - g)]), INK
    )
    sh.fill(
        N([(-0.29, -0.625), (0.0, -0.68), (0.29, -0.61), (0.24, -0.68 - 0.02), (-0.22, -0.72)]),
        CREAM,
    )
    for m in (-1, 1):
        sh.line(N([(0.30 * m, -0.30), (0.46 * m, -0.52), (0.42 * m, -0.72)]), 5, INK)


def paint(sh, st, f, t):
    out = _rod(t)
    many = min(1.0, st.count[f] / 110)
    shake = 5 * many * (np.sin(43 * t) + 1j * np.sin(37 * t))
    # nuclei: each hangs in its brick
    for k, q in enumerate(st.core):
        since = st.flash[f, k]
        q = q + shake
        a, b = st.one[f, k] + shake, st.two[f, k] + shake
        if since < 0.42:
            u = since / 0.42
            z = np.exp(1j * (np.pi * np.arange(16) / 8 + 0.3 * k)) * np.where(
                np.arange(16) % 2, 0.45, 1.0
            )
            sh.fill(q + (20 + 46 * np.sqrt(u)) * z, YELLOW if u < 0.55 else ORANGE, 1 - 0.7 * u)
            sh.fill(q + (12 + 22 * np.sqrt(u)) * z * np.exp(0.2j), CREAM, 1 - u)
        sh.dot(q, 5, CREAM)
        sh.line([q, a, b], 6, CREAM)
        sh.dot(a, 8, GREY, 1, 1, 0, INK, 3)
        hot = np.exp(-1.6 * since)
        c = TEAL + (RED - TEAL) * hot
        sh.dot(b, 14, c, 1, 1, 0, INK, 4)
        sh.fill(b + 14 * np.exp(1j * np.linspace(-np.pi / 2, np.pi / 2, 14)), c * 0.62)
        sh.ring(b, 14, 4, INK)
    p, v = st.fly[f]
    for q, w in zip(p, v):
        d = w / abs(w)
        sh.line([q - 26 * d, q], 5, YELLOW)
        sh.dot(q, 7.5, CREAM, 1, 1, 0, INK, 3.5)
    # the rod, on a rope over a wheel to his hand
    c = st.Z(st.node[st.s.hero, f])
    low = 350 + 470 * out
    x = 372
    _two(
        sh,
        [
            x - 17 + 1j * low,
            x + 17 + 1j * low,
            x + 17 + 1j * (low + 420),
            x - 17 + 1j * (low + 420),
        ],
        YELLOW,
        6,
    )
    for k in range(6):
        y = low + 25 + 66 * k
        sh.fill(
            [
                x - 15 + 1j * y,
                x + 15 + 1j * (y + 18),
                x + 15 + 1j * (y + 40),
                x - 15 + 1j * (y + 22),
            ],
            INK,
        )
    # the chain of four authors: longitudinal, so its waves are drawn upright too
    y = st.chain[f]
    q = 24 + (W - 48) * np.arange(CHAIN + 2) / (CHAIN + 1) + 5.5 * y + 1j * (968 + 30 * y)
    d = np.diff(y)
    big = abs(d).max() + 0.05
    for a, b, s in zip(q, q[1:], d):
        n = 6
        z = (
            a
            + (b - a) * np.linspace(0, 1, n)
            + 1j * 9 * np.where(np.arange(n) % 2, 1, -1) * (np.arange(n) % (n - 1) > 0)
        )
        sh.line(z, 8, INK)
        sh.line(z, 3.5, YELLOW if s > 0 else CREAM)
    for k, a in enumerate(q):
        s = abs(d[min(k, len(d) - 1)]) / big
        sh.dot(a, 11.5, ORANGE + (RED - ORANGE) * s if k % (CHAIN + 1) else INK, 1, 1, 0, INK, 4.5)
    # the pond, where neutrons learn to be slow
    pool = loop(
        [0 + 40j, 60 + 235j, 200 + 268j, 420 + 262j, 600 + 215j, 668 + 60j, 640 - 60j, 0 - 60j], 80
    )
    sh.fill(pool, BLUE, 1, INK, 9)
    for k in range(6):
        z = np.linspace(20, 640, 60)
        y_ = 215 - 38 * k + 9 * np.sin(z / 38 + 2.5 * t + k) + 6 * many * np.sin(z / 9 - 20 * t)
        sh.line(
            z[4 + 2 * (k % 3) : 56 - 3 * (k % 2)] + 1j * y_[4 + 2 * (k % 3) : 56 - 3 * (k % 2)],
            6,
            TEAL * 1.25,
        )
    for k in range(4):
        u = (0.07 * (1 + 0.25 * k) * t + 0.27 * k) % 1
        m = 1 if k % 2 else -1
        x_ = 95 + 410 * (u if m > 0 else 1 - u)
        jump = max(0, np.sin(2.1 * t + 1.9 * k)) ** 6
        _fish(
            sh, x_ + 1j * (80 + 42 * (k % 3) + 170 * jump), m, (ORANGE, RED, YELLOW, PINK)[k], t, k
        )
    for k in range(7):  # fast ones come in, zigzag, and go out slow
        u = (0.22 * t + k / 7) % 1
        zz = np.array(
            [
                690 + 170j,
                560 + 60j,
                500 + 170j,
                420 + 70j,
                360 + 160j,
                300 + 90j,
                262 + 175j,
                255 + 300j,
            ]
        )
        i = min(int(u * 7), 6)
        a = zz[i] + (zz[i + 1] - zz[i]) * (7 * u - i)
        sh.dot(a, 8, RED + (CREAM - RED) * u, 1, 1, 0, INK, 4)
    # him; both hands are busy
    glee = many
    near = p[abs(p - c).argmin()] - c if len(p) else -1
    look = near / abs(near)
    hand = c - 205 + 1j * (40 - 150 * out)
    rope = [x + 1j * (low + 420), x + 1j * 905, 560 + 905j, hand]
    sh.line(rope[1:], 7, INK)
    sh.line([x + 1j * min(low + 420, 905), x + 905j], 7, INK)
    for w in (x, 560):
        _two(sh, oval(w + 905j, 25, 25), RED, 5)
        sh.line(
            [w + 905j - 18 * np.exp(1j * 5 * out), w + 905j + 18 * np.exp(1j * 5 * out)], 5, CREAM
        )
    _fermi(sh, c, t, look, glee, 0.05 * np.sin(1.9 * t) + 0.05 * many * np.sin(31 * t))
    for a, b, h_ in (
        (-1.35 - 1.75j, hand, hand),
        (1.45 - 1.75j, c + 165 - 95j + 25j * np.sin(3 * t), None),
    ):
        sh.line([c + 128 * a, b], 54, INK)
        sh.line([c + 128 * a, b], 40, BLUE)
        _two(sh, loop([b + 27 * v for v in (-1, 1j, 1, -1j)], 24), PINK, 6)
    # scraps of paper: he lets them go, the blast carries them
    s = st.scrap
    for k in range(34):
        u = (s[0, k] + 0.22 * t) % 1
        blow = 520 * many * u
        q = (
            c
            + 165
            - 80j
            + (s[1, k] - 0.5) * 210 * u
            + (s[2, k] - 0.62) * blow * 1.5
            + 1j * (120 * np.sin(3.1 * u) * many - 620 * u * (0.45 + 0.55 * s[3, k]))
        )
        q += 22 * np.sin(6 * u + 7 * s[4, k] + 2 * t)
        e = 15 * np.exp(1j * (7 * u + 9 * s[4, k] + t))
        sh.fill(
            [q + e * w for w in (-1 - 0.6j, 1 - 0.75j, 1.1 + 0.6j, -0.8 + 0.7j)], CREAM, 1, INK, 3
        )
    # and something small goes straight through it all
    u = (t / 7.5) % 1
    q = -60 + 1210 * u + 1j * (610 + 26 * abs(np.sin(8 * t)))
    for m in (-1, 1):
        sh.line([q - 22j, q + 17 * m * np.sin(8 * t) - 62j], 9, CREAM, 0.75)
    sh.fill(
        loop([q - 27 - 28j, q - 30 + 12j, q + 34j, q + 30 + 12j, q + 27 - 28j], 40),
        CREAM,
        0.75,
        INK,
        3,
    )
    sh.fill([q - 25 + 14j, q + 25 + 14j, q + 19 - 4j, q - 19 - 4j], INK, 0.8)
    for m in (-1, 1):
        sh.dot(q + 10 * m + 5j, 4.5, CREAM)
    sh.im[..., :3] = _byte(sh.im[..., :3].astype(np.float32) / 255 * (1 + st.grain))
