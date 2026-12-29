"""In "Foucault's Pendulum" three editors join everything to everything for fun, until the Plan comes for them; its key document may be a
laundry list. Eco ties card after card with red thread. Each thread shortens, so the whole board, a network of
springs with a double pendulum on every card, closes in on him, till it bursts. Drawn like an Italian black comic of the sixties.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER, RED, GOLD = col("#14110f"), col("#f1e7cf"), col("#cf2a22"), col("#e5b53a")
GREY = col("#8d8474")
N, M = 44, 92
HEAD = 540 + 300j
BURST = 12.3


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
    home = np.zeros(0, complex)
    while len(home) < N:  # the cards are spread over the wall, not over him
        q = dice.uniform(60, 1020) + 1j * dice.uniform(250, 1035)
        if abs(q - HEAD) > 285 and (not len(home) or abs(home - q).min() > 92):
            home = np.append(home, q)
        elif dice.random() < 0.01:
            home = home[: max(len(home) - 6, 0)]
    a, b = np.zeros(0, int), np.zeros(0, int)
    while len(a) < M:
        i, j = dice.integers(0, N, 2)
        if i != j and abs(home[i] - home[j]) < 620:
            a, b = np.append(a, i), np.append(b, j)
    st.a, st.b = a, b
    st.born = np.sort(np.r_[0.3, 0.8, 0.5 + 9.8 * dice.random(M - 2) ** 0.75])
    st.cut = BURST + 0.25 * dice.random(M)
    z, v = home.copy(), dice.normal(0, 40, N) + 1j * dice.normal(0, 40, N)
    span = abs(home[a] - home[b])
    st.z = np.zeros((T, N), complex)
    sub, h = 16, 1 / 24 / 16
    for f in range(T):
        t = f / 24
        st.z[f] = z
        on = (st.born <= t) & (t < st.cut)
        rest = span * np.maximum(1 - 0.17 * np.maximum(t - st.born, 0), 0.22)
        keep = 26 if t < BURST else 70
        for _ in range(sub):
            d = z[b] - z[a]
            r = np.maximum(abs(d), 1)
            pull = on * 46 * np.maximum(r - rest, 0) * d / r
            F = keep * (home - z) - 0.9 * v
            np.add.at(F, a, pull)
            np.add.at(F, b, -pull)
            e = z - (HEAD - 10j)
            q = abs(e)
            F += 900 * np.maximum(215 - q, 0) * e / q
            v = v + h * F
            z = z + h * v
    st.home = home
    st.card = dangle(st.z, dice.uniform(-0.5, 0.5, (2, N)), (30, 34), 0.0, g=9.0, drag=0.06, px=70)
    st.kind = np.r_[np.arange(12), dice.integers(0, 12, N - 12)][dice.permutation(N)]
    im = np.ones((W, W, 3)) * PAPER
    y, x = np.mgrid[0:W, 0:W]
    u, w = (x + y) / 15.0, (x - y) / 15.0  # printed dots, larger towards the corners
    r = np.hypot(x - 540, y - 700) / 760
    im[np.hypot(u - np.rint(u), w - np.rint(w)) < 0.10 + 0.40 * np.clip(r - 0.25, 0, 1)] = GOLD
    sh = Sheet(_byte(im))
    for k in range(26):  # light through a blind, as in every such comic
        z0 = 1100 - 44 * k
        sh.fill(
            [
                0 + 1j * z0,
                260 - 5 * k + 1j * (z0 - 60),
                260 - 5 * k + 1j * (z0 - 74),
                0 + 1j * (z0 - 22),
            ],
            INK,
            0.9,
        )
    return sh.image


def _icon(sh, q, u, k):
    """What is joined to what; q the middle, u the direction upwards."""
    P = lambda *v: np.array([q + (x + 1j * y) * u for x, y in v])
    if k == 0:  # an eye in a triangle
        sh.fill(P((-20, -15), (20, -15), (0, 20)), GOLD, 1, INK, 3)
        sh.fill(P((-10, -4), (0, 3), (10, -4), (0, -10)), PAPER, 1, INK, 2), sh.dot(
            P((0, -4))[0], 3.4, INK
        )
    elif k == 1:  # a rose
        for i in range(5):
            sh.dot(
                P((9 * np.cos(1.257 * i), 5 + 9 * np.sin(1.257 * i)))[0], 8, RED, 1, 1, 0, INK, 2
            )
        sh.dot(P((0, 5))[0], 5, GOLD, 1, 1, 0, INK, 2), sh.line(P((0, -6), (2, -24)), 3, INK)
    elif k == 2:  # the cross of the Templars
        for i in range(4):
            d = 1j**i
            sh.fill(q + u * d * np.array([3, 20 + 11j, 20 - 11j]), RED)
        sh.dot(q, 5, RED)
    elif k == 3:  # a rabbit
        sh.fill(oval(q - 6j * u, 11, 13), PAPER, 1, INK, 3)
        for s in (-1, 1):
            sh.fill(
                loop(P((4 * s, 4), (12 * s, 24), (3 * s, 22), (0, 6)), 14), PAPER, 1, INK, 2.5
            ), sh.dot(P((4 * s, -4))[0], 2, INK)
    elif k == 4:  # a key
        sh.ring(P((0, 13))[0], 8, 4.5, INK), sh.line(P((0, 5), (0, -21)), 4.5, INK), sh.line(
            P((0, -20), (9, -20)), 4, INK
        ), sh.line(P((0, -12), (7, -12)), 4, INK)
    elif k == 5:  # a tower
        sh.fill(
            P(
                (-14, -22),
                (-6, -22),
                (0, -10),
                (6, -22),
                (14, -22),
                (3, 6),
                (1, 24),
                (-1, 24),
                (-3, 6),
            ),
            INK,
        ), sh.line(P((-8, -6), (8, -6)), 3, PAPER)
    elif k == 6:  # the pendulum
        sh.line(P((0, 24), (8, -8)), 2.5, INK), sh.dot(P((9, -13))[0], 9, GOLD, 1, 1, 0, INK, 3)
    elif k == 7:  # the laundry list
        for i in range(5):
            sh.line(P((-13, 16 - 8 * i), (4 + 6 * (i % 3), 16 - 8 * i)), 2.6, INK), sh.dot(
                P((-18, 16 - 8 * i))[0], 2, RED
            )
    elif k == 8:  # a fish
        sh.fill(loop(P((-18, 0), (0, 10), (12, 0), (0, -10)), 20), GREY, 1, INK, 3), sh.fill(
            P((10, 0), (21, 9), (21, -9)), GREY, 1, INK, 3
        ), sh.dot(P((-10, 2))[0], 2, INK)
    elif k == 9:  # a sandwich
        for i, c in enumerate((GOLD, RED, PAPER, GOLD)):
            sh.fill(
                P((-18, -14 + 8 * i), (18, -14 + 8 * i), (18, -7 + 8 * i), (-18, -7 + 8 * i)),
                c,
                1,
                INK,
                2.4,
            )
    elif k == 10:  # a hooded man
        sh.fill(P((-17, -22), (17, -22), (9, 4), (0, 24), (-9, 4)), INK)
        for s in (-1, 1):
            sh.dot(P((4 * s, 3))[0], 2.6, PAPER)
    else:  # the moon
        a = np.linspace(-1.3, 1.3, 14)
        sh.fill(
            np.r_[
                P(*[(6 - 20 * np.cos(v), 19 * np.sin(v)) for v in a]),
                P(*[(7 - 9 * np.cos(v), 19 * np.sin(v)) for v in a[::-1]]),
            ],
            GOLD,
            1,
            INK,
            2.6,
        )


def _card(sh, st, f, k):
    p, a, b = st.card[:, f, k]
    u = (p - a) / max(abs(p - a), 1e-6)
    q = p - 27 * u
    for g, c in ((5 - 6j, INK), (0, PAPER)):
        sh.fill(q + g + u * np.array([-26 - 31j, 26 - 31j, 26 + 33j, -26 + 33j]), c, 1, INK, 3.5)
    _icon(sh, q, u, int(st.kind[k]))
    sh.line([a, b], 2.5, INK), sh.dot(b, 6, RED, 1, 1, 0, INK, 2.5)


def _thread(sh, st, f, t, i):
    if not st.born[i] <= t < st.cut[i] + 1.2:
        return
    p, q = st.z[f, st.a[i]], st.z[f, st.b[i]]
    u = min((t - st.born[i]) / 0.25, 1)
    q = p + (q - p) * u
    n = 1j * (q - p) / max(abs(q - p), 1)
    x = np.linspace(0, 1, 16)
    if t < st.cut[i]:
        z = (
            p
            + (q - p) * x
            + n * 9 * np.exp(-2.5 * (t - st.born[i])) * np.sin(3 * np.pi * x) * np.sin(60 * t)
        )
        sh.line(z, 5.5, INK), sh.line(z, 3.2, RED)
    else:  # it has snapped, both ends curl back
        w = (t - st.cut[i]) / 1.2
        for e, d in ((p, q - p), (q, p - q)):
            y = x * 0.48 * (1 - w)
            z = e + d * y + n * 26 * w * np.sin(9 * x + 20 * w) * x - 160j * (x * w) ** 2
            sh.line(z, 5, INK), sh.line(z, 2.8, RED)


def _eco(sh, st, f, t):
    fear = np.clip((t - 6) / 5, 0, 1) * (t < BURST)
    free = np.clip((t - BURST) / 0.4, 0, 1)
    q = HEAD + 3j * np.sin(1.6 * t) + 5 * fear * np.sin(38 * t) * (t > 10)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    # a trench coat with its collar up
    sh.fill(
        loop(
            P((-330, -330), (-262, -178), (-120, -120), (120, -120), (262, -178), (330, -330)), 50
        ),
        PAPER,
        1,
        INK,
        8,
    )
    sh.fill(P((120, -122), (262, -178), (330, -330), (150, -330)), INK)
    for s in (-1, 1):
        sh.fill(
            P((26 * s, -190), (104 * s, -92), (170 * s, -142), (120 * s, -240), (54 * s, -310)),
            PAPER,
            1,
            INK,
            7,
        )
        for i in range(5):
            sh.line(P(((112 + 9 * i) * s, -118 - 9 * i), ((86 + 9 * i) * s, -196 - 9 * i)), 3, INK)
    sh.fill(P((-26, -170), (26, -170), (12, -330), (-12, -330)), INK)
    # ears, face, shadow on one side
    for s in (-1, 1):
        sh.fill(
            loop(P((108 * s, 26), (130 * s, 30), (128 * s, -22), (108 * s, -36)), 20),
            PAPER,
            1,
            INK,
            6,
        )
    sh.fill(
        loop(
            P(
                (-112, 60),
                (-114, -30),
                (-92, -104),
                (0, -146),
                (92, -104),
                (114, -30),
                (112, 60),
                (70, 104),
                (-70, 104),
            ),
            70,
        ),
        PAPER,
        1,
        INK,
        7,
    )
    # the beard, in one black mass with grey on the chin
    g = np.random.default_rng(4)
    a = np.linspace(np.pi * 1.0 - 0.18, np.pi * 2 + 0.18, 56)
    r = 1 + 0.06 * g.random(56) + 0.07 * (np.arange(56) % 2)
    outer = q - 18j + r * (122 * np.cos(a) + 1j * 146 * np.sin(a))
    inner = P((94, -2), (76, -46), (44, -40), (0, -34), (-44, -40), (-76, -46), (-94, -2))
    sh.fill(np.r_[outer, inner], INK)
    for i in range(44):
        x = g.uniform(-62, 62)
        y = -88 - 56 * g.random()
        sh.line(
            curve(P((x, y), (x * 1.06 + g.normal(0, 3), y - 13), (x * 1.1, y - 26)), 5),
            2.6,
            GREY if i % 3 else PAPER,
        )
    m = 6 + 20 * fear + 13 * free * abs(np.sin(8 * t))
    sh.fill(
        loop(P((-33, -66), (0, -61), (33, -66), (20, -72 - 0.7 * m), (-20, -72 - 0.7 * m)), 30),
        PAPER if m < 9 else INK,
        1,
        PAPER,
        3,
    )
    if m > 9:
        sh.fill(P((-22, -66), (22, -66), (17, -74), (-17, -74)), PAPER)
    sh.fill(
        loop(
            P(
                (-52, -56),
                (-26, -36),
                (0, -42),
                (26, -36),
                (52, -56),
                (22, -58),
                (0, -53),
                (-22, -58),
            ),
            40,
        ),
        INK,
    )
    sh.fill(
        loop(P((-14, 22), (-27, -16), (-20, -32), (0, -36), (22, -32), (29, -16), (14, 22)), 34),
        PAPER,
    ), sh.line(
        curve(P((-12, 24), (-28, -14), (-19, -31), (0, -34), (22, -31), (30, -15)), 24), 5, INK
    )
    near = st.z[f][np.argmin(abs(st.z[f] - q))] - q
    look = near / abs(near) * (0.4 + 0.6 * fear)
    for s in (-1, 1):
        e = q + 47 * s + 24j
        z = loop([e - 42 - 20j, e - 43 + 22j, e + 43 + 22j, e + 42 - 20j, e - 30j], 44)
        sh.fill(z, PAPER, 1, INK, 10)
        o = 9 + 9 * fear
        sh.fill(oval(e, 22, o), PAPER, 1, INK, 4), sh.dot(
            e + 9 * look.real + 5j * look.imag, 7.5 - 2 * fear, INK
        )
        sh.line([e - 34 + 14j, e - 20 + 25j], 4, GREY)
        sh.tape(
            curve(
                [
                    e - 34 + (39 + 13 * fear) * 1j,
                    e + 4 * s + (50 + 13 * fear) * 1j,
                    e + 34 + (39 + 13 * fear) * 1j,
                ],
                12,
            ),
            14 * np.sin(np.linspace(0.6, 2.7, 12)),
            INK,
        )
    sh.line(P((-8, 28), (8, 28)), 8, INK)
    # the tweed cap jumps when it all bursts
    c = q + 74j + 1j * 150 * free * np.maximum(0, np.sin(np.pi * min((t - BURST) / 1.1, 1)))
    cap = lambda *v: np.array([c + x + 1j * y for x, y in v])
    if free > 0:
        sh.fill(loop(P((-104, 60), (-86, 112), (0, 134), (86, 112), (104, 60), (0, 92)), 40), INK)
    sh.fill(
        loop(cap((-122, 0), (-140, 44), (-84, 92), (10, 102), (112, 80), (146, 34), (120, -2)), 60),
        GREY,
        1,
        INK,
        7,
    )
    for i in range(9):  # herringbone
        for j in range(4):
            x, y = -98 + 25 * i, 18 + 19 * j
            if (x / 128) ** 2 + ((y - 40) / 55) ** 2 < 0.85:
                sh.line(cap((x, y), (x + 9, y + 9), (x + 18, y)), 3, INK)
    sh.fill(
        loop(cap((-126, 6), (0, 28), (126, 4), (112, -22), (0, -4), (-112, -20)), 50), INK
    ), sh.dot(c + 102j, 8, INK)


def _hands(sh, st, f, t):
    """He holds the two ends that are to be joined next."""
    k = min(int(np.searchsorted(st.born, t)), M - 1)
    for s, i in ((-1, st.a[k]), (1, st.b[k])):
        up = 34 * abs(np.sin(2.3 * t + s))
        h = HEAD + 212 * s + 1j * (-112 + up)
        sh.tape(
            curve([HEAD + 300 * s - 330j, HEAD + 292 * s - 210j, h - 24j], 14),
            np.linspace(108, 74, 14),
            INK,
        )
        sh.tape(
            curve([HEAD + 300 * s - 330j, HEAD + 292 * s - 210j, h - 24j], 14),
            np.linspace(94, 60, 14),
            PAPER,
        )
        sh.line([h - 40 - 20j, h + 40 - 20j], 9, INK)
        if t < BURST:
            sh.line([h + 34j, st.z[f, i]], 5, INK), sh.line([h + 34j, st.z[f, i]], 2.8, RED)
        sh.fill(
            loop([h - 30 - 18j, h - 34 + 14j, h + 34j, h + 34 + 14j, h + 30 - 18j], 30),
            PAPER,
            1,
            INK,
            5,
        )
        for m in (-1, 0, 1):
            sh.line([h + 15 * m + 24j, h + 15 * m + 2j], 4, INK)


def paint(sh, st, f, t):
    for k in range(N):
        sh.line([st.home[k], st.z[f, k]], 1.8, INK, 0.5), sh.dot(st.home[k], 4, INK)
    for i in range(0, M, 2):
        _thread(sh, st, f, t, i)
    for k in range(N):
        _card(sh, st, f, k)
    for i in range(1, M, 2):
        _thread(sh, st, f, t, i)
    _eco(sh, st, f, t), _hands(sh, st, f, t)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.03 * noise(9, 20)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
