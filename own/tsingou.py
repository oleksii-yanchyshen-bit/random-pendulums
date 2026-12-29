"""In 1953 Mary Tsingou wrote the programme for the first computer experiment in physics: a chain of weights whose springs are not quite straight. It
was expected to forget how it began; instead it went through chaos and came back to the start. Her family was Greek and had
lived in Bulgaria, so here the chain dances a horo: four rows of sixteen hold hands, each row a chain of
that kind, truly computed, and near the end everyone is again where they were. After American fabrics of the fifties.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CREAM, INK, TEAL, CORAL = col("#f4ead0"), col("#26262e"), col("#3f9a98"), col("#e8694a")
MUSTARD, PINK, SAGE, SKIN = col("#e4b13a"), col("#eda9a0"), col("#9db28a"), col("#f3cfae")
N, ROWS = 16, 4
BIG = 1.5
BACK = 13.0  # when they are home again


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _chain(alpha, high):
    """The chains on MANIAC, all rows at once: energy starts in the longest wave. Returns the places of the dancers at
    many moments, the share of the first wave, and for each row the moment when it is back."""
    n = len(high)
    x = np.zeros((n, N + 2))
    x[:, 1:-1] = np.sin(np.pi * np.arange(1, N + 1) / (N + 1)) * high[:, None]
    v = np.zeros((n, N))
    k = np.arange(1, N + 1)
    mode = np.sqrt(2 / (N + 1)) * np.sin(np.pi * np.outer(k, k) / (N + 1))
    om = 2 * np.sin(np.pi * k / 2 / (N + 1))
    h, steps = 0.1, 30000
    out, speed = np.zeros((steps // 5, n, N)), np.zeros((steps // 5, n, N))
    for i in range(steps):
        d = x[:, 1:] - x[:, :-1]
        s = d + alpha * d * d
        v += h * (s[:, 1:] - s[:, :-1])
        x[:, 1:-1] += h * v
        if i % 5 == 0:
            out[i // 5], speed[i // 5] = x[:, 1:-1], v
    e = 0.5 * ((speed @ mode) ** 2 + (om * (out @ mode)) ** 2)
    first = e[..., 0] / e.sum(-1)
    top = []
    for r in range(n):
        m = int(np.argmax(first[:, r] < 0.4))
        best = first[m:, r].max()
        near = m + int(np.argmax(first[m:, r] > 0.93 * best))
        part = np.arange(near, min(near + 260, len(out)))
        top.append(part[np.argmax(out[part, r] @ out[0, r])])
    return out, first, top


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    st.x = np.linspace(56, 1024, N)
    st.level = np.array([842.0, 648.0, 454.0, 260.0])
    st.h = np.zeros((T, ROWS, N))
    st.first = np.zeros((T, ROWS))
    out, first, top = _chain(0.25, dice.uniform(5.0, 6.5, ROWS))
    for r in range(ROWS):
        # slow at first, then quicker, so that one sees the first swings and the return
        s = (
            np.interp(t, [0, 1.0, 3.0, BACK - 1.6, BACK, 16], [0, 0, 0.05, 0.965, 1.0, 1.0])
            * top[r]
        )
        # few enough steps to the second for the eye: every frame shows the wave at the same or the next phase
        i = np.clip(s.astype(int), 0, len(out) - 1)
        st.h[:, r] = 102 * out[i, r] / out[0, r].max()
        st.first[:, r] = first[i, r]
    # between moments they move smoothly
    w = np.array([0.12, 0.76, 0.12])
    p = np.pad(st.h, ((1, 1), (0, 0), (0, 0)), mode="edge")
    st.h = w[0] * p[:-2] + w[1] * p[1:-1] + w[2] * p[2:]
    st.q = st.x[None, None] + 1j * (st.level[None, :, None] + st.h)
    hook = st.q.reshape(T, -1) + 58j * BIG
    n = ROWS * N
    st.braid = dangle(
        np.concatenate([hook - 7 * BIG, hook + 7 * BIG], 1),
        dice.uniform(-0.6, 0.6, (2, 2 * n)),
        (25, 24),
        0.0,
        g=9.0,
        drag=0.05,
        px=50,
    )
    st.kind = dice.integers(0, 4, (ROWS, N))
    st.step = dice.uniform(0, 6, (ROWS, N))
    sh = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    for k in range(34):  # boomerangs, stars and atoms, as on every curtain
        q = 60 + 190 * (k % 6) + 95 * ((k // 6) % 2) + 1j * (130 + 170 * (k // 6))
        c = (TEAL, PINK, MUSTARD, SAGE)[k % 4]
        a = dice.uniform(0, 6)
        d = np.exp(1j * a)
        if k % 3 == 0:
            sh.fill(
                loop(
                    [
                        q + 62 * d,
                        q + 12 * d + 16j * d,
                        q + 62j * d,
                        q + 78j * d - 8 * d,
                        q - 22 * d + 0j,
                        q + 70 * d - 14j * d,
                    ],
                    40,
                ),
                c,
                0.42,
            )
        elif k % 3 == 1:
            for i in range(5):
                e = np.exp(1j * (a + i * np.pi / 5))
                sh.line([q - 44 * e, q + 44 * e], 2.5, INK, 0.22)
                sh.dot(q - 44 * e, 6, c, 0.5), sh.dot(q + 44 * e, 6, c, 0.5)
        else:
            for i in range(3):
                sh.line(oval(q, 54, 18, a + i * np.pi / 3, True), 2.5, INK, 0.22)
            sh.dot(q, 10, c, 0.6)
    return sh.image


def _dancer(sh, st, f, t, r, k):
    q = st.q[f, r, k]
    kind = st.kind[r, k]
    c = (CORAL, TEAL, MUSTARD, PINK)[kind]
    busy = abs(st.h[min(f + 1, st.T - 1), r, k] - st.h[max(f - 1, 0), r, k])
    s = np.sin(2 * np.pi * t * 1.25 + (0 if k % 2 else np.pi))
    kick = (3 + min(busy, 9)) * s
    P = lambda *v: np.array([q + BIG * (x + 1j * y) for x, y in v])
    for m in (-1, 1):
        z = curve(
            P((4 * m, 20), (6 * m + 0.7 * kick, 9), (5 * m + 1.5 * kick, 0 + max(m * s, 0) * 5)), 6
        )
        sh.line(z, 6, INK), sh.line([z[-1] - 3, z[-1] + 10], 6, INK)
    w = 0.5 * kick
    if k % 2:  # a skirt with an apron, and a kerchief
        sh.fill(P((-6, 40), (6, 40), (17 + w, 13), (-17 + w, 13)), c), sh.fill(
            P((-3, 39), (3, 39), (7 + w, 15), (-7 + w, 15)), CREAM
        )
        for i in range(2):
            sh.line(P((-6 + w, 19 + 6 * i), (6 + w, 19 + 6 * i)), 2, INK)
    else:
        sh.fill(P((-8, 40), (8, 40), (10, 17), (-10, 17)), INK), sh.line(
            P((-9, 29), (9, 29)), 4.5, CORAL
        )
    sh.fill(P((-9, 54), (9, 54), (7, 36), (-7, 36)), CREAM if k % 2 == 0 else INK, 1, INK, 2)
    h = P((0, 65))[0]
    if k % 2:
        for m in (0, 1):
            z = st.braid[:, f, r * N + k + m * ROWS * N]
            sh.line(curve(z, 6), 4, INK), sh.dot(z[2], 3, c)
    sh.dot(h, 9 * BIG, SKIN, 1, 1, 0, INK, 2)
    H = lambda *v: np.array([h + BIG * (x + 1j * y) for x, y in v])
    for z in H((-3, 1), (3, 1)):
        sh.dot(z, 2, INK)
    sh.line(curve(H((-3, -3), (0, -5), (3, -3)), 5), 2.2, CORAL)
    if k % 2:
        sh.fill(loop(H((-9.5, 0), (-8, 9), (0, 11), (8, 9), (9.5, 0), (0, 5)), 16), c)
    else:
        sh.fill(H((-9, 5), (9, 5), (7, 14), (-7, 14)), INK)


def _tsingou(sh, st, f, t):
    """Young, as at Los Alamos: short dark curls, a straight look, dark lips, a white collar; before her the printer of MANIAC."""
    q = 540 + 190j + 2j * np.sin(1.4 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    home = min(st.first[f].mean(), 1) > 0.8 and t > 8
    sh.dot(q + 14j, 176, MUSTARD), sh.line(oval(q + 14j, 176, 176, 0, True), 5, INK)
    sh.fill(
        loop(P((-196, -220), (-170, -122), (-70, -84), (70, -84), (170, -122), (196, -220)), 50),
        TEAL,
        1,
        INK,
        5,
    )
    for i in range(16):
        x, y = -150 + 20 * i, -136 - 26 * (i % 3)
        sh.line(P((x - 6, y), (x + 6, y)), 3, CREAM), sh.line(P((x, y - 6), (x, y + 6)), 3, CREAM)
    sh.fill(P((-26, -60), (26, -60), (34, -100), (0, -132), (-34, -100)), SKIN, 1, INK, 3)
    for s in (-1, 1):
        sh.fill(
            loop(
                P((4 * s, -132), (32 * s, -84), (78 * s, -88), (84 * s, -120), (40 * s, -142)), 26
            ),
            CREAM,
            1,
            INK,
            4,
        )
    g = np.random.default_rng(12)
    for i in range(26):  # curls behind
        a = np.pi * (-0.22 + 1.44 * i / 25)
        sh.dot(
            q + 14j + 82 * np.cos(a) + 78j * np.sin(a) + 2 * np.sin(3 * t + i),
            21 + 5 * g.random(),
            INK,
        )
    sh.fill(
        loop(
            P(
                (-64, 38),
                (-65, -8),
                (-48, -50),
                (-14, -74),
                (14, -74),
                (48, -50),
                (65, -8),
                (64, 38),
                (30, 62),
                (-30, 62),
            ),
            60,
        ),
        SKIN,
        1,
        INK,
        4,
    )
    sh.fill(
        loop(
            P(
                (-70, 34),
                (-62, 66),
                (-20, 92),
                (36, 90),
                (70, 58),
                (68, 30),
                (46, 52),
                (16, 50),
                (-14, 62),
                (-44, 46),
            ),
            50,
        ),
        INK,
    )
    for i in range(9):
        c = q + (-54 + 13.5 * i) + 1j * (66 + 9 * np.sin(1.3 * i))
        a = np.linspace(0, 4.4, 12) + i
        sh.line(c + 9 * np.exp(1j * a), 3, TEAL)
    row = int(t / 1.9) % ROWS
    look = (540 + 380 * np.sin(1.1 * t) + 1j * st.level[row]) - q
    look = look / abs(look)
    for s in (-1, 1):
        e = q + 27 * s + 10j
        wide = 4 if home else 0
        sh.fill(
            loop([e - 16, e - 4 + (9 + wide) * 1j, e + 6 + (9 + wide) * 1j, e + 16, e - 8j], 26),
            CREAM,
            1,
            INK,
            3,
        ), sh.dot(e + 5 * look.real + 3j * look.imag, 6, INK), sh.dot(
            e + 5 * look.real + 3j * look.imag + 2 + 2j, 1.8, CREAM
        )
        sh.line(
            curve([e - 16, e - 4 + (10 + wide) * 1j, e + 6 + (10 + wide) * 1j, e + 17 + 1j], 12),
            5,
            INK,
        )
        sh.tape(
            curve(
                [
                    e - 19 + (19 + 2 * wide) * 1j,
                    e + (26 + 2 * wide) * 1j,
                    e + 20 + (19 + 2 * wide) * 1j,
                ],
                10,
            ),
            7 * np.sin(np.linspace(0.6, 2.6, 10)),
            INK,
        )
        sh.dot(q + 40 * s - 20j, 11, CORAL, 0.35)
    sh.line(curve(P((-7, -16), (0, -20), (8, -16)), 8), 3.5, INK)
    if home:
        sh.fill(oval(q - 44j, 12, 10), CORAL, 1, INK, 3)
    else:
        sh.fill(
            loop(P((-20, -40), (-7, -35), (0, -37), (7, -35), (20, -40), (0, -50)), 26), CORAL
        ), sh.line(P((-18, -41), (18, -41)), 2.5, INK)
    # the energy of the first wave, on a strip of paper that comes out of the machine
    z = np.array([230 + 28j, 850 + 28j, 850 + 92j, 230 + 92j])
    sh.fill(z + np.array([-26 - 28j, 26 - 28j, 26 + 14j, -26 + 14j]), INK), sh.fill(
        z, CREAM, 1, INK, 4
    )
    n = np.arange(max(0, f - 330), f + 1, 2)
    if len(n) > 1:
        x = 842 - (f - n) * 1.82
        sh.line(x + 1j * (34 + 50 * st.first[n].mean(1)), 4, CORAL)
    for i in range(34):
        x = 842 - ((f * 1.82 + 18.2 * i) % 612)
        sh.dot(x + 22j, 2.6, CREAM), sh.dot(x + 98j, 2.6, CREAM)
    for m in (-1, 1):
        h = q + 216 * m - 84j + 5j * abs(np.sin(9 * t + m))
        c = curve([q + 158 * m - 138j, q + 214 * m - 158j, h], 10)
        sh.line(c, 40, INK), sh.line(c, 32, TEAL), sh.dot(h, 17, SKIN, 1, 1, 0, INK, 3.5)
        for i in range(3):
            sh.line([h - 9 + 9 * i, h - 12 + 11 * i - 21j], 8, INK), sh.line(
                [h - 9 + 9 * i, h - 12 + 11 * i - 21j], 4, SKIN
            )


def paint(sh, st, f, t):
    for r in range(ROWS):
        c = (CORAL, TEAL, MUSTARD, SAGE)[r]
        ends = np.array(
            [-20 + 1j * (st.level[r] + 44 * BIG), W + 20 + 1j * (st.level[r] + 44 * BIG)]
        )
        hand = np.r_[ends[0], st.q[f, r] + 44j * BIG, ends[1]]
        sh.line(
            np.r_[-20 + 1j * st.level[r], st.q[f, r], W + 20 + 1j * st.level[r]] - 5j, 5, c, 0.7
        )
        for k in range(N + 1):  # hands are the springs
            a, b = hand[k], hand[k + 1]
            z = curve([a, 0.5 * (a + b) - 1j * max(13 - 0.10 * abs(a - b), 1), b], 7)
            sh.line(z, 5.5, INK), sh.line(z, 2.5, SKIN)
        for k in range(N):
            _dancer(sh, st, f, t, r, k)
    _tsingou(sh, st, f, t)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    n = 1 + 0.025 * noise(8, 0.9) + 0.02 * np.sin(x * np.pi / 2) + 0.02 * np.sin(y * np.pi / 2)
    n = n.astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
