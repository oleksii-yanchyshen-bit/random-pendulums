"""When he had drunk his white wine Joyce would dance: his friends in Zurich and Paris remember legs flung in all directions, like a
spider. Here his arms and legs are double pendulums, long and quite loose, and the street catches it from him: one door after another
opens, and whoever lives there is dancing too, on limbs of the same kind. The doors are those of Georgian Dublin, as on
the poster that hangs in every pub."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, CREAM, STONE, SKIN = col("#17181d"), col("#f4ecd9"), col("#d8ccb4"), col("#eec9a6")
DOORS = [
    col(c)
    for c in (
        "#c8322b",
        "#1f7a55",
        "#e8b429",
        "#24508c",
        "#7b3b78",
        "#e2702c",
        "#2b8f9a",
        "#d1577a",
    )
]
WALL = [col(c) for c in ("#b56a4c", "#c99a6a", "#a8584a", "#d2b48a")]
COLS, ROWS = 6, 3
BEAT = 2 * np.pi * 1.55


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    n = COLS * ROWS
    st.foot = np.array(
        [90 + 180 * i + 1j * (742 - 330 * j) for j in range(ROWS) for i in range(COLS)]
    )
    st.paint = np.array([(3 * i + 5 * j) % 8 for j in range(ROWS) for i in range(COLS)])
    d = abs(st.foot - 540 - 300j)
    st.open = 2.2 + 8.6 * np.argsort(np.argsort(d + dice.uniform(0, 260, n))) / n
    st.look = dice.integers(0, 5, n)
    # his own four limbs
    go = np.clip((t - 0.7) / 1.2, 0, 1)
    st.hip = 540 + 46 * go * np.sin(BEAT * t / 4) + 1j * (470 + 30 * go * abs(np.sin(BEAT * t / 2)))
    st.lean = 0.16 * go * np.sin(BEAT * t / 4 + 0.6)
    up = 1j * np.exp(1j * st.lean)
    st.neck = st.hip + 196 * up
    hook = np.stack([st.hip - 20, st.hip + 20, st.neck - 48 - 8 * up, st.neck + 48 - 8 * up], 1)
    m = np.arange(4)
    push = 30 * go[:, None] * np.sin(BEAT * t[:, None] / 2 + np.pi * (m % 2) + 0.5 * m) + 13 * go[
        :, None
    ] * np.sin(1.31 * BEAT * t[:, None] / 2 + 2 * m)
    leg = dangle(
        hook[:, :2],
        np.array([[-0.08, 0.08], [-0.02, 0.02]]),
        (166, 178),
        0.0,
        g=9.0,
        drag=0.16,
        px=150,
        extra=push[:, :2],
    )
    arm = dangle(
        hook[:, 2:],
        np.array([[-0.25, 0.25], [-0.1, 0.1]]),
        (118, 112),
        0.0,
        g=7.0,
        drag=0.07,
        px=120,
        extra=push[:, 2:],
    )
    st.limb = np.concatenate([leg, arm], 2)
    st.tail = dangle(
        (st.hip[:, None] + np.array([-34, 34]) - 6j),
        np.zeros((2, 2)),
        (56, 52),
        0.0,
        g=9.0,
        drag=0.15,
        px=80,
    )
    # the neighbours
    s = dice.uniform(0.9, 1.1, n) * BEAT / 2
    p = dice.uniform(0, 6, n)
    bob = 9 * abs(np.sin(s * t[:, None] + p))
    st.mid = st.foot[None] + 64j + 1j * bob + 10 * np.sin(0.5 * s * t[:, None] + p)
    hook = np.concatenate([st.mid - 8, st.mid + 8, st.mid + 44j - 13, st.mid + 44j + 13], 1)
    k = np.repeat(np.arange(4), n)
    push = 17 * np.sin(np.tile(s, 4) * t[:, None] + np.tile(p, 4) + np.pi * (k % 2)) + 9 * np.sin(
        1.4 * np.tile(s, 4) * t[:, None] + k
    )
    long = np.where(k < 2, 31.0, 25.0)
    st.their = dangle(
        hook,
        dice.uniform(-0.8, 0.8, (2, 4 * n)),
        (long, long),
        0.0,
        g=8.0,
        drag=0.05,
        px=55,
        extra=push,
    ).reshape(3, T, 4, n)
    sh = Sheet(_byte(np.ones((W, W, 3)) * STONE))
    for i in range(COLS):  # houses, each of a brick of its own
        x = 180 * i
        sh.fill([x + 0j, x + 180, x + 180 + 1080j, x + 1080j], WALL[(3 * i) % 4])
        for r in range(64):
            y = 1080 - 17 * r
            sh.line([x + 1j * y, x + 180 + 1j * y], 2, CREAM, 0.28)
            for q in range(6):
                sh.line(
                    [x + 32 * q + 16 * (r % 2) + 1j * y, x + 32 * q + 16 * (r % 2) + 1j * (y - 17)],
                    2,
                    CREAM,
                    0.28,
                )
    for k in range(n):
        _frame(sh, st.foot[k])
    return sh.image


def _frame(sh, q):
    """Pillars, steps and a fanlight, no two of them quite the same on the poster."""
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    a = np.linspace(0, np.pi, 24)
    arch = q + 170j + 78 * np.cos(a) + 78j * np.sin(a)
    sh.fill(np.r_[P((78, 0)), arch, P((-78, 0))], CREAM, 1, INK, 4)
    sh.fill(np.r_[q + 176j + 60 * np.cos(a) + 60j * np.sin(a)], INK)
    for i in range(1, 8):
        d = np.exp(1j * np.pi * i / 8)
        sh.line([q + 176j + 16 * d, q + 176j + 58 * d], 3.5, CREAM)
    sh.line(q + 176j + 34 * np.cos(a) + 34j * np.sin(a), 3.5, CREAM), sh.fill(
        q + 176j + 16 * np.cos(a) + 16j * np.sin(a), CREAM
    )
    for s in (-1, 1):
        sh.fill(
            P((50 * s, 0), (72 * s, 0), (72 * s, 160), (50 * s, 160)), STONE, 1, INK, 3
        ), sh.fill(P((46 * s, 160), (76 * s, 160), (76 * s, 172), (46 * s, 172)), CREAM, 1, INK, 3)
        for x in (56, 61, 66):
            sh.line(P((x * s, 8), (x * s, 154)), 1.8, INK, 0.5)
    sh.fill(P((-46, 0), (46, 0), (46, 162), (-46, 162)), col("#2b2024"))
    sh.fill(P((-84, 0), (84, 0), (84, -13), (-84, -13)), STONE, 1, INK, 3), sh.fill(
        P((-90, -13), (90, -13), (90, -27), (-90, -27)), CREAM, 1, INK, 3
    )


def _limb(sh, z, w, c, n=16):
    """A trouser leg with nothing hard in it."""
    s = curve(z, n)
    sh.tape(s, np.linspace(w, 0.66 * w, n) + 7, INK), sh.tape(s, np.linspace(w, 0.66 * w, n), c)
    return s


def _neighbour(sh, st, f, t, k):
    q = st.mid[f, k]
    kind = st.look[k]
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    c = DOORS[(st.paint[k] + 3) % 8]
    z = st.their[:, f, :, k]
    for m in range(4):
        s = curve(z[:, m], 10)
        thick = 12 if m < 2 else 9
        sh.line(s, thick + 4, INK), sh.line(
            s, thick, (INK if kind % 2 == 0 else CREAM) if m < 2 else c
        )
        sh.dot(s[-1], 6.5, INK if m < 2 else SKIN, 1, 1, 0, INK, 2)
    if kind == 1:
        sh.fill(P((-12, 24), (12, 24), (27, -22), (-27, -22)), c, 1, INK, 3)
    sh.fill(loop(P((-15, -6), (-17, 40), (0, 50), (17, 40), (15, -6)), 24), c, 1, INK, 3)
    h = P((0, 66))[0]
    sh.dot(h, 15, SKIN, 1, 1, 0, INK, 3)
    for s in (-1, 1):
        sh.dot(h + 5 * s + 2j, 2.2, INK)
    sh.line(curve([h - 6 - 5j, h - 9j, h + 6 - 5j], 6), 2.6, INK)
    if kind == 0:  # a bowler
        sh.fill(loop([h - 14 + 9j, h - 11 + 24j, h + 11 + 24j, h + 14 + 9j], 16), INK), sh.line(
            [h - 20 + 9j, h + 20 + 9j], 5, INK
        )
    elif kind == 1:
        sh.fill(
            loop(
                [
                    h - 17 - 5j,
                    h - 15 + 13j,
                    h + 19j,
                    h + 15 + 13j,
                    h + 17 - 5j,
                    h + 11 + 7j,
                    h - 11 + 7j,
                ],
                26,
            ),
            DOORS[5],
            1,
            INK,
            2.5,
        ), sh.dot(h + 23j, 7, DOORS[5], 1, 1, 0, INK, 2.5)
    elif kind == 2:  # a priest
        sh.fill([h - 7 - 14j, h + 7 - 14j, h + 7 - 20j, h - 7 - 20j], CREAM), sh.line(
            [h - 23 + 11j, h + 23 + 11j], 5, INK
        ), sh.fill([h - 11 + 11j, h + 11 + 11j, h + 9 + 20j, h - 9 + 20j], INK)
    elif kind == 3:  # a sailor's beard
        sh.fill(
            loop([h - 15, h - 10 - 17j, h + 10 - 17j, h + 15, h + 7 - 7j, h - 7 - 7j], 22),
            DOORS[5],
            1,
            INK,
            2.5,
        )
    else:
        sh.fill([h - 16 + 8j, h + 24 + 8j, h + 12 + 17j, h - 13 + 19j], c, 1, INK, 2.5)


def _joyce(sh, st, f, t):
    """A small long head thrown back: thick round glasses with a patch behind the left one, a thin moustache, a tuft under the lip."""
    q, n = st.hip[f], st.neck[f]
    u = (n - q) / abs(n - q)
    r = u / 1j
    navy = col("#2c3344")
    for m in (0, 1):  # legs, spats and long shoes
        s = _limb(sh, st.limb[:, f, m], 46, navy, 22)
        d = s[-1] - s[-4]
        d = d / abs(d)
        side = (1 if m else -1) * 1j * d * (1 if d.imag < 0 else -1)
        e = s[-1]
        sh.fill(
            loop(
                [
                    e - 14 * side - 4 * d,
                    e + 14 * side - 6 * d,
                    e + 62 * side + 12 * d,
                    e + 58 * side + 25 * d,
                    e - 14 * side + 22 * d,
                ],
                30,
            ),
            INK,
            1,
            CREAM,
            3,
        ), sh.line([e - 13 * side, e + 14 * side], 12, CREAM)
    for m in (0, 1):  # the tails of the coat
        z = curve(st.tail[:, f, m], 12)
        sh.tape(z, np.linspace(56, 26, 12), INK), sh.tape(z, np.linspace(48, 18, 12), navy * 1.25)
    body = loop(
        [
            q - 44 * r - 10 * u,
            q - 40 * r + 80 * u,
            n - 62 * r + 2 * u,
            n - 24 * r + 20 * u,
            n + 24 * r + 20 * u,
            n + 62 * r + 2 * u,
            q + 40 * r + 80 * u,
            q + 44 * r - 10 * u,
        ],
        60,
    )
    sh.fill(body, navy * 1.25, 1, INK, 6)
    sh.fill(
        [n - 24 * r + 16 * u, n + 24 * r + 16 * u, q + 8 * r + 70 * u, q - 8 * r + 70 * u],
        CREAM,
        1,
        INK,
        4,
    )
    sh.fill(
        [
            n - 20 * r - 20 * u,
            n + 20 * r - 20 * u,
            q + 24 * r + 24 * u,
            q + 60 * u,
            q - 24 * r + 24 * u,
        ],
        DOORS[2],
        1,
        INK,
        4,
    )  # the famous waistcoat
    for i in range(4):
        sh.dot(n - (48 + 28 * i) * u, 4.5, INK)
    for m in (2, 3):
        s = _limb(sh, st.limb[:, f, m], 38, navy * 1.25)
        sh.line(s[-3:], 26, CREAM), sh.dot(s[-1], 14, SKIN, 1, 1, 0, INK, 4)
        for i in range(4):
            d = (s[-1] - s[-3]) / abs(s[-1] - s[-3]) * np.exp(1j * (0.42 * i - 0.63))
            sh.line([s[-1], s[-1] + 31 * d], 9, INK), sh.line([s[-1], s[-1] + 30 * d], 4.5, SKIN)
        if m == 3:  # his ashplant
            d = np.exp(1j * (np.angle(s[-1] - s[-3]) + 1.2))
            z = [s[-1] - 40 * d, s[-1] + 196 * d]
            sh.line(z, 13, INK), sh.line(z, 7, DOORS[5]), sh.dot(
                z[0], 12, DOORS[5], 1, 1, 0, INK, 4
            )
    for s in (-1, 1):
        sh.fill([n + 8 * u, n + s * 34 * r + 24 * u, n + s * 34 * r - 8 * u], INK, 1, CREAM, 2.5)
    c = n + 104 * u
    a = 0.12 * np.sin(BEAT * t / 4 + 1) * min(t, 1)
    v = u * np.exp(1j * a)
    H = lambda *p: np.array([c + 1.12 * (x * v / 1j + y * v) for x, y in p])
    sh.fill(H((-22, -50), (22, -50), (24, -92), (-24, -92)), SKIN, 1, INK, 4)
    for s in (-1, 1):
        sh.fill(
            loop(H((52 * s, 16), (68 * s, 20), (64 * s, -16), (52 * s, -22)), 20), SKIN, 1, INK, 4
        )
    sh.fill(
        loop(
            H(
                (-55, 40),
                (-56, -10),
                (-44, -50),
                (-18, -80),
                (18, -80),
                (44, -50),
                (56, -10),
                (55, 40),
                (30, 74),
                (-30, 74),
            ),
            70,
        ),
        SKIN,
        1,
        INK,
        5,
    )
    sh.fill(
        loop(H((56, 0), (44, -50), (18, -80), (30, -44), (40, 0), (42, 40), (55, 40)), 40),
        DOORS[5],
        0.3,
    )
    sh.fill(
        loop(
            H(
                (-58, 26),
                (-60, 60),
                (-30, 88),
                (20, 92),
                (56, 66),
                (58, 26),
                (46, 52),
                (10, 66),
                (-30, 62),
                (-48, 46),
            ),
            60,
        ),
        INK,
    )
    for i in range(4):
        sh.line(
            curve(H((-46 + 12 * i, 62), (-24 + 14 * i, 78 - 2 * i), (30 + 6 * i, 70 - 8 * i)), 10),
            2.4,
            STONE,
            0.7,
        )
    for s in (-1, 1):
        e = H((25 * s, 6))[0]
        if s > 0:  # the patch
            sh.dot(e, 27, INK), sh.line([e, H((54, 40))[0]], 4, INK), sh.line(
                [e, H((-10, 56))[0]], 4, INK
            )
        else:
            sh.dot(e, 25, CREAM), sh.dot(e + 3, 8, col("#3f6f9c"), 1, 1, 0, INK, 2.5), sh.dot(
                e + 3, 4, INK
            )
        sh.ring(e, 25, 5.5, INK), sh.ring(e, 25, 1.5, DOORS[2])
        sh.line([H((51 * s, 9))[0], H((62 * s, 12))[0]], 4, INK), sh.line(
            curve(H((9 * s, 36), (27 * s, 43), (46 * s, 34)), 8), 6, INK
        )
    sh.line(H((-3, 8), (3, 8)), 5, INK), sh.line(
        curve(H((-3, 2), (-9, -22), (2, -29), (12, -22)), 14), 4.5, INK
    )
    for s in (-1, 1):
        sh.tape(curve(H((1 * s, -36), (15 * s, -38), (31 * s, -45)), 8), np.linspace(8, 2, 8), INK)
    sing = 5 + 8 * abs(np.sin(BEAT * t / 4))
    sh.fill(loop(H((-15, -48), (0, -45), (15, -48), (0, -50 - sing)), 20), DOORS[0], 1, INK, 3)
    sh.fill(H((-7, -62 - 0.5 * sing), (7, -62 - 0.5 * sing), (0, -78 - 0.5 * sing)), INK)
    b = 26 * max(np.sin(BEAT * t / 2), 0) * min(t / 2, 1)  # and the hat, which cannot keep up
    G = lambda *p: np.array([c + 1.12 * (x * v / 1j + (y + b) * v) for x, y in p])
    sh.fill(
        loop(G((-84, 62), (-40, 74), (40, 74), (84, 62), (40, 60), (-40, 60)), 40),
        STONE * 0.8,
        1,
        INK,
        5,
    )
    sh.fill(
        loop(G((-50, 70), (-46, 116), (-12, 124), (0, 114), (14, 125), (46, 114), (50, 70)), 40),
        STONE * 0.8,
        1,
        INK,
        5,
    ), sh.line(curve(G((-49, 78), (0, 84), (49, 78)), 12), 12, INK)


def paint(sh, st, f, t):
    for k in range(len(st.foot)):
        q = st.foot[k]
        u = np.clip((t - st.open[k]) / 0.35, 0, 1)
        if u > 0:
            sh.fill(q + np.array([-46, 46, 46 + 162j, -46 + 162j]), DOORS[2], 0.9 * u), _neighbour(
                sh, st, f, t, k
            )
        w = 92 * (1 - 0.86 * u)  # the door, on its hinges at the left
        y = 13 * u
        c = DOORS[st.paint[k]]
        D = lambda x, z: q - 46 + x * w + 1j * (z * 162 - y * x * (1 - 2 * z) * 1.0)
        sh.fill([D(0, 0), D(1, 0), D(1, 1), D(0, 1)], c, 1, INK, 4)
        for x0, x1, z0, z1 in (
            (0.12, 0.44, 0.08, 0.36),
            (0.56, 0.88, 0.08, 0.36),
            (0.12, 0.44, 0.50, 0.92),
            (0.56, 0.88, 0.50, 0.92),
        ):
            sh.fill([D(x0, z0), D(x1, z0), D(x1, z1), D(x0, z1)], c * 0.72, 1, INK, 2)
        knock = 3 * np.sin(40 * t) * (st.open[k] - 0.8 < t < st.open[k])
        sh.dot(D(0.5, 0.66) + 1j * knock, 5.5, DOORS[2], 1, 1, 0, INK, 2), sh.dot(
            D(0.9, 0.43), 4, DOORS[2], 1, 1, 0, INK, 2
        )
    # the pavement he dances on
    sh.fill([0, W, W + 62j, 62j], STONE * 0.86, 1, INK, 5)
    for x in range(0, 1200, 120):
        sh.line([x + 62j, x - 40 + 0j], 3, INK, 0.5)
    sh.fill(oval(st.hip[f].real + 44j, 190 - 0.8 * (st.hip[f].imag - 470), 15), INK, 0.35)
    _joyce(sh, st, f, t)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 10)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
