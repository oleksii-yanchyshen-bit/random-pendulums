"""Kac, born in Kremenets, asked: "Can one hear the shape of a drum?" It took until 1992 to find two different drums with the very same notes. Here
they are, both real, stretched and beaten: Hutsuls jump on them, every jump runs through the skin as a wave and throws
the others up; and he, his eyes shut, cannot tell one from the other. Tassels are double pendulums.
Drawn like the painted tiles of Kosiv, in green, yellow and brown."""

import numpy as np

from artists import Sheet, curve, loop, noise, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CREAM, BROWN, GREEN, YELLOW = col("#f3e7c6"), col("#5b2d17"), col("#4f8a4a"), col("#e2a52c")
LEAF, RUST = col("#8db35c"), col("#b5602c")
# the two drums of Gordon, Webb and Wolpert
SHAPES = (
    np.array([0, 1j, 2 + 3j, 2 + 2j, 3 + 2j, 2 + 1j, 1 + 1j, 1]),
    np.array([1, 1j, 2j, 2 + 2j, 2 + 3j, 3 + 2j, 2 + 1j, 1 + 1j]),
)
SIDE = 10
M = 12
PLACE = (26 + 700j, 436 + 392j)
SIZE = 1.36


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _inside(z, shape):
    p, q = shape, np.roll(shape, -1)
    a = (p.imag[:, None] > z.imag) != (q.imag[:, None] > z.imag)
    x = (q.real - p.real)[:, None] * (z.imag - p.imag[:, None]) / (
        (q.imag - p.imag)[:, None] + 1e-9
    ) + p.real[:, None]
    return (a & (z.real < x)).sum(0) % 2 == 1


def _flat(d, z, high=0.0):
    """From the plane of a drum to the picture."""
    return PLACE[d] + SIZE * (z.real * 124 + z.imag * (22 + 60j)) + 1j * high


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    n = 3 * SIDE + 1
    y, x = np.mgrid[0:n, 0:n] / SIDE
    st.mask = [_inside((x + 1j * y).ravel() + 1e-4 * (1 + 0.7j), s).reshape(n, n) for s in SHAPES]
    rim = []
    for s in SHAPES:  # nothing moves on the rim itself
        z = (x + 1j * y).ravel()
        p, q = s, np.roll(s, -1)
        d = q - p
        u = np.clip(
            ((z[None] - p[:, None]) * np.conj(d)[:, None]).real / abs(d[:, None]) ** 2, 0, 1
        )
        rim.append((abs(z[None] - p[:, None] - u * d[:, None]).min(0) < 1e-3).reshape(n, n))
    live = [m & ~r for m, r in zip(st.mask, rim)]
    st.live = live
    st.u = np.zeros((T, 2, n, n), np.float32)
    # the dancers stand where there is room
    st.at = []
    for d in range(2):
        z = np.zeros(0, complex)
        good = (x + 1j * y)[live[d]]
        big = np.pad(live[d], 3)
        while len(z) < M:
            q = good[dice.integers(0, len(good))]
            inner = sum(
                big[int(round(q.imag * SIDE)) + a + 3, int(round(q.real * SIDE)) + b + 3]
                for a, b in ((2, 0), (-2, 0), (0, 2), (0, -2))
            )
            if inner == 4 and (not len(z) or abs(z - q).min() > 0.36 - 0.0004 * len(z)):
                z = np.append(z, q)
            elif dice.random() < 0.004:
                z = z[:-1]
        st.at.append(z)
    st.high = np.zeros((T, 2, M))
    st.air = np.zeros((T, 2, M))
    beats = np.arange(0.9, 15, 0.93)
    h, sub = 1 / 24 / 12, 12
    c2 = 5.2 * SIDE**2
    for d in range(2):
        u, v = np.zeros((n, n)), np.zeros((n, n))
        b, w = np.zeros(M), np.zeros(M)
        i, j = np.rint(st.at[d].imag * SIDE).astype(int), np.rint(st.at[d].real * SIDE).astype(int)
        spot = np.exp(-((x - 1.45) ** 2 + (y - 1.6) ** 2) / 0.05)
        for f in range(T):
            t = f / 24
            st.u[f, d], st.high[f, d], st.air[f, d] = u, b, b > u[i, j] + 4
            for s in range(sub):
                for q in beats:
                    if 0 <= t + s * h - q < h:
                        v = v - 1250 * spot * live[d]
                p = np.pad(u, 1)
                lap = p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * u
                pv = np.pad(v, 1)
                soft = pv[2:, 1:-1] + pv[:-2, 1:-1] + pv[1:-1, 2:] + pv[1:-1, :-2] - 4 * v
                v = (v + h * (c2 * lap - 0.7 * v + 7 * soft)) * live[d]
                u = u + h * v
                w = w - 700 * h
                b = b + h * w
                low = b < u[i, j]
                rel = w - v[i, j]
                bang = low & (rel < 0)
                np.add.at(v, (i[bang], j[bang]), 1.1 * rel[bang])
                w = np.where(bang, v[i, j] - 0.55 * rel, w)
                b = np.where(low, u[i, j], b)
    st.beats = beats
    st.x, st.y = x, y
    t = np.arange(T)[:, None] / 24
    st.tie, st.tuft = [], []
    kick = 12 * np.exp(-5 * np.min(np.where(t - beats[None] >= 0, t - beats[None], 9), 1))[:, None]
    for d in range(2):
        s = np.append(SHAPES[d], SHAPES[d][0])
        e = np.concatenate(
            [
                np.linspace(s[k], s[k + 1], max(int(4 * abs(s[k + 1] - s[k])), 2), endpoint=False)
                for k in range(8)
            ]
        )
        q = _flat(d, e) - 64j
        st.tuft.append(
            dangle(
                np.repeat(q[None], T, 0),
                dice.uniform(-0.5, 0.5, (2, len(q))),
                (17, 17),
                0.0,
                g=9.0,
                drag=0.04,
                px=45,
                extra=kick * np.sin(23 * t + np.arange(len(q))),
            )
        )
        a = _flat(d, st.at[d])[None] + 1j * st.high[:, d] + 62j
        st.tie.append(
            dangle(
                np.concatenate([a - 9, a + 9], 1),
                dice.uniform(-1, 1, (2, 2 * M)),
                (19, 18),
                0.0,
                g=8.0,
                drag=0.05,
                px=55,
            )
        )
    # a glazed tile
    sh = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    for k in range(18):
        for q, r in ((60 * k + 30 + 1050j, 1), (60 * k + 30 + 14j, -1)):
            sh.fill(
                loop(
                    [q - 28, q - 18j * r - 14, q - 34j * r, q - 18j * r + 14, q + 28, q + 12j * r],
                    24,
                ),
                GREEN if k % 2 else YELLOW,
            ), sh.line(
                curve([q - 28, q - 18j * r - 14, q - 34j * r, q - 18j * r + 14, q + 28], 16),
                4,
                BROWN,
            )
    for q, s in ((150 + 520j, 1.0), (905 + 850j, 1.0)):
        for i in range(12):
            d = np.exp(1j * np.pi * i / 6)
            sh.fill(
                loop(
                    [
                        q + 26 * s * d,
                        q + s * 52 * d + 13j * s * d,
                        q + s * 82 * d,
                        q + s * 52 * d - 13j * s * d,
                    ],
                    20,
                ),
                YELLOW if i % 2 else GREEN,
                1,
                BROWN,
                3.5,
            )
        sh.dot(q, 30 * s, RUST, 1, 1, 0, BROWN, 4), sh.dot(q, 13 * s, CREAM)
    for q, s in ((150 + 520j, 1), (905 + 850j, -1)):
        for up in (-1, 1):
            z = curve(
                [
                    q + 84j * up,
                    q + (60 * s + 118j * up),
                    q + (10 * s + 150j * up),
                    q + (64 * s + 186j * up),
                ],
                24,
            )
            sh.line(z, 5, BROWN)
            for i in range(3, 23, 5):
                d = np.exp(1j * (0.4 if i % 2 else 2.6))
                sh.fill(
                    loop([z[i], z[i] + 16 * d + 8j * d, z[i] + 36 * d, z[i] + 16 * d - 8j * d], 18),
                    LEAF if i % 3 else GREEN,
                    1,
                    BROWN,
                    3,
                )
    return sh.image


def _drum(sh, st, f, t, d):
    s = _flat(d, SHAPES[d])
    z = np.append(s, s[0])
    for k in np.argsort(-0.5 * (s + np.roll(s, -1)).imag):
        a, b = s[k], s[(k + 1) % 8]
        sh.fill([a, b, b - 62j, a - 62j], RUST if k % 2 else YELLOW, 1, BROWN, 4)
        n = max(int(abs(b - a) / 34), 1)
        for i in range(n):
            p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            sh.line([p - 62j, 0.5 * (p + q), q - 62j], 3, BROWN)
    sh.fill(s, CREAM, 1, BROWN, 6)
    u = st.u[f, d]
    keep = st.mask[d] | (st.live[d] ^ st.mask[d])
    q = _flat(d, st.x + 1j * st.y, 0.0) + 1j * u
    for i in range(0, u.shape[0], 1):  # the skin, line by line, coloured by its height
        on = np.where(keep[i])[0]
        if len(on) < 2:
            continue
        for part in np.split(on, np.where(np.diff(on) > 1)[0] + 1):
            if len(part) > 1:
                m = u[i, part].mean()
                sh.line(q[i, part], 3.4, GREEN if m > 1.5 else (RUST if m < -1.5 else LEAF))
    for j in range(0, u.shape[1], 2):
        on = np.where(keep[:, j])[0]
        if len(on) > 1:
            for part in np.split(on, np.where(np.diff(on) > 1)[0] + 1):
                if len(part) > 1:
                    sh.line(q[part, j], 2, BROWN, 0.55)
    sh.line(z, 9, BROWN), sh.line(z, 4, YELLOW)
    a = st.tuft[d][:, f]
    for k in range(a.shape[1]):
        c = curve(a[:, k], 6)
        sh.line(c, 3, BROWN), sh.dot(c[-1], 5, RUST if k % 2 else GREEN, 1, 1, 0, BROWN, 2)


def _dancer(sh, st, f, t, d, k):
    q = _flat(d, st.at[d][k]) + 1j * st.high[f, d, k]
    up = st.air[f, d, k]
    lady = k % 2
    kick = 13 * np.sin(9 * t + k) if up else 3
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    for m in (-1, 1):
        a = P(
            (5 * m, 28),
            (9 * m + (kick if m > 0 else -kick), 14),
            (7 * m + 1.3 * kick * (m > 0), 4 if up else 0),
        )
        sh.line(curve(a, 6), 9, BROWN), sh.line(curve(a, 6), 4.5, CREAM), sh.line(
            [a[-1] - 3, a[-1] + 8 * m], 6, BROWN
        )
    if lady:
        w = 5 * np.sin(8 * t + k)
        sh.fill(P((-9, 48), (9, 48), (21 + w, 15), (-21 + w, 15)), GREEN, 1, BROWN, 3)
        for i in (-1, 0, 1):
            sh.line(P((3 * i, 46), (11 * i + w, 17)), 3, YELLOW)
    sh.fill(
        P((-12, 66), (12, 66), (11, 34), (-11, 34)), YELLOW if lady else RUST, 1, BROWN, 3
    ), sh.line(P((-11, 41), (11, 41)), 5, GREEN)
    lift = 22 if up else 4
    for m in (-1, 1):
        a = curve(P((11 * m, 62), (24 * m, 58 + 0.5 * lift), (31 * m, 58 + 1.4 * lift)), 6)
        sh.line(a, 9, BROWN), sh.line(a, 5, CREAM)
    h = P((0, 78))[0]
    sh.dot(h, 11, CREAM, 1, 1, 0, BROWN, 3)
    for m in (-1, 1):
        sh.dot(h + 4 * m + 1j, 1.8, BROWN)
    sh.line(curve([h - 4 - 4j, h - 7j, h + 4 - 4j], 6), 2.2, RUST)
    if lady:
        sh.fill(
            loop([h - 11, h - 9 + 11j, h + 13j, h + 9 + 11j, h + 11, h + 6j], 18),
            RUST,
            1,
            BROWN,
            2.5,
        )
    else:  # a hat with a feather
        sh.line([h - 17 + 8j, h + 17 + 8j], 6, BROWN), sh.fill(
            [h - 9 + 8j, h + 9 + 8j, h + 7 + 19j, h - 7 + 19j], GREEN, 1, BROWN, 3
        ), sh.line([h + 7 + 12j, h + 17 + 29j], 3.5, RUST)
    for m in (0, 1):
        z = curve(st.tie[d][:, f, k + m * M], 6)
        sh.line(z, 4, RUST if m else YELLOW)


def _kac(sh, st, f, t):
    """A bald round head with white hair at the sides, a wide laughing mouth, large ears; suit, tie, two pens in the pocket."""
    a = np.sin(2 * np.pi * t / 6.4)
    q = 540 + 42 * a + 196j + 3j * np.sin(3 * t)
    turn = 16 * a
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    B = 540 + 160j
    body = [
        B + x + 1j * y
        for x, y in ((-260, -170), (-214, -70), (-90, -30), (90, -30), (214, -70), (260, -170))
    ]
    sh.fill(loop(body, 50), GREEN, 1, BROWN, 7)
    for s in (-1, 1):
        sh.fill(
            [B + 18 * s - 30j, B + 84 * s - 26j, B + 96 * s - 90j, B + 10 * s - 170j],
            LEAF,
            1,
            BROWN,
            5,
        )
        for i in range(4):
            sh.dot(B + s * (128 + 24 * i) - (74 + 14 * i) * 1j, 7, YELLOW, 1, 1, 0, BROWN, 3)
    sh.fill([B - 50 - 26j, B + 50 - 26j, B - 150j], CREAM, 1, BROWN, 4), sh.fill(
        [B - 13 - 44j, B + 13 - 44j, B + 20 - 170j, B - 20 - 170j], RUST, 1, BROWN, 4
    )
    for i in range(4):
        sh.line([B - 15 - 1j * (74 + 24 * i), B + 15 - 1j * (62 + 24 * i)], 4, YELLOW)
    for i in (0, 1):
        sh.line([B + 116 + 13 * i - 104j, B + 116 + 13 * i - 132j], 6, BROWN)
    for s in (-1, 1):
        near = 1 + 0.25 * (s * a > 0.3)
        sh.fill(
            loop(
                [
                    q + 92 * s + 22j,
                    q + s * (92 + 32 * near) + 34j * near,
                    q + s * (92 + 28 * near) - 28j * near,
                    q + 88 * s - 36j,
                ],
                26,
            ),
            CREAM,
            1,
            BROWN,
            6,
        ), sh.line(
            curve([q + s * 104 + 16j, q + s * (92 + 20 * near), q + s * 104 - 16j], 8), 4, RUST
        )
        sh.fill(
            loop(
                [
                    q + 84 * s + 70j,
                    q + 106 * s + 62j,
                    q + 110 * s + 22j,
                    q + 90 * s + 10j,
                    q + 80 * s + 40j,
                ],
                24,
            ),
            CREAM * 1.03,
            1,
            BROWN,
            5,
        )
    sh.fill(
        loop(
            P(
                (-92, 36),
                (-94, -20),
                (-72, -78),
                (-30, -104),
                (30, -104),
                (72, -78),
                (94, -20),
                (92, 36),
                (58, 96),
                (0, 116),
                (-58, 96),
            ),
            80,
        ),
        CREAM,
        1,
        BROWN,
        7,
    )
    F = lambda *v: np.array([q + turn + x + 1j * y for x, y in v])
    for i, w in enumerate((44, 52)):
        sh.line(curve(F((-w, 62 + 15 * i), (0, 68 + 15 * i), (w, 62 + 15 * i)), 12), 4, RUST)
    for s in (-1, 1):
        e = q + turn + 37 * s + 18j
        sh.line(curve([e - 21 - 2j, e + 10j, e + 21 - 2j], 12), 7, BROWN)  # shut, to hear better
        for i in range(3):
            sh.line(
                [
                    e + s * (15 + 4 * i) + (5 - 6 * i) * 1j,
                    e + s * (29 + 4 * i) + (12 - 12 * i) * 1j,
                ],
                3.5,
                RUST,
            )
        up = 6 * abs(np.sin(np.pi * t / 0.93))
        sh.tape(
            curve([e - 25 + (24 + up) * 1j, e + (34 + up) * 1j, e + 25 + (24 + up) * 1j], 12),
            12 * np.sin(np.linspace(0.6, 2.6, 12)),
            BROWN,
        )
        sh.line(curve(F((26 * s, -10), (60 * s, -28), (56 * s, -66)), 12), 5, RUST), sh.dot(
            q + turn + 58 * s - 22j, 13, RUST, 0.35
        )
    sh.fill(
        loop(F((-13, 16), (-26, -16), (0, -30), (26, -16), (13, 16)), 26), YELLOW, 0.55
    ), sh.line(curve(F((-24, -12), (-18, -26), (0, -30), (18, -26), (24, -12)), 16), 6, BROWN)
    m = 10 + 9 * abs(np.sin(np.pi * t / 0.93))
    sh.fill(
        loop(F((-46, -44), (0, -50), (46, -44), (26, -56 - m), (-26, -56 - m)), 34), BROWN
    ), sh.fill(F((-36, -47), (0, -51), (36, -47), (30, -57), (-30, -57)), CREAM)


def paint(sh, st, f, t):
    beat = np.min(np.where(t - st.beats >= -0.12, abs(t - st.beats), 9))
    for d in range(2):
        _drum(sh, st, f, t, d)
        for k in np.argsort(-st.at[d].imag):
            _dancer(sh, st, f, t, d, int(k))
        s = -1 if d == 0 else 1  # a mallet for each of the drums
        tip = _flat(d, 1.45 + 1.6j) + 1j * (30 + 190 * min(beat / 0.4, 1))
        a = (30 + 560j) if d == 0 else (1050 + 260j)
        z = curve([a, 0.5 * (a + tip) + 60 * s + 60j, tip], 12)
        sh.line(z, 11, BROWN), sh.line(z, 5, YELLOW), sh.dot(
            tip, 21, RUST, 1, 1, 0, BROWN, 5
        ), sh.dot(tip, 8, CREAM)
    _kac(sh, st, f, t)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.035 * noise(9, 24)).astype(np.float32)[..., None]
    y, x = np.mgrid[0:W, 0:W] / W
    shine = (0.05 * np.exp(-((x + 0.6 * y - 0.45) ** 2) / 0.004)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n + shine, 0, 1))
