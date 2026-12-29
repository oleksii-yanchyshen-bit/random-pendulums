"""Popper at the fair. Theories are balloons, and his business is to try and burst them: the white swans, the flat
Earth, the laws of History, Plato's king. Only the one of Freud gives way wherever it is pricked and explains that
too, so it is thrown over the line, where science ends. Einstein's holds, so far. In Cambridge Wittgenstein once waved
a poker at him; here he brings it along. Even the end of the film gets refuted. A cartoon of 1930, all rubber.
"""

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

from artists import bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

BLACK, WHITE = np.ones(3) * 0.05, np.ones(3) * 0.97
G = lambda v: np.ones(3) * v
FONT = FontProperties(family="DejaVu Sans", weight="bold")
LINE = 1.0  # the tempo: everybody bobs to the same tune
# words, what sits in it, when it blows up, when it is burst
FAIR = (
    (("ALL SWANS", "ARE WHITE"), "swan", -9.0, 3.6),
    (("THE EARTH", "IS FLAT"), "earth", -9.0, 5.3),
    (("HISTORY", "HAS LAWS"), "crystal", -9.0, 6.7),
    (("THE STATE", "IS ME"), "king", 0.5, 7.7),
    (("LIGHT", "BENDS"), "star", 1.2, 99.0),
    (("FIRE IS", "PHLOGISTON"), "fire", 5.0, 9.6),
    (("THE STARS", "KNOW ALL"), "crystal", 6.2, 10.3),
    (("ALL CROWS", "ARE BLACK"), "swan", 7.4, 11.0),
    (("ALL SWANS", "ARE BLACK"), "swan", 13.7, 99.0),
    (("EARTH IS", "ROUNDISH"), "earth", 13.85, 99.0),
    (("HISTORY", "HAS HABITS"), "crystal", 14.0, 99.0),
    (("I MAY BE", "WRONG"), "star", 14.15, 99.0),
)
FREUD = (8.0, 9.4)  # pricked and pricked again
SHUT = 12.0  # that's all, folks; but is it?


def motion(rng):
    s = Scene(g=-3.0, d=0.006, half=5.4)  # here things fall upwards
    s.ball = []
    spots = (
        (-3.7, 2.2),
        (-1.3, 3.1),
        (1.4, 2.4),
        (3.9, 3.1),
        (4.1, 0.2),
        (-3.9, -0.3),
        (-1.2, 0.7),
        (1.6, -0.2),
    )
    for x, y in spots:
        q = s.node((x, y), 0.3, 0.5)
        _home(s, q, 3.0)
        s.vel[q] = tuple(rng.normal(0, 2.6, 2))
        s.ball.append(q)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 4), (1, 6)):
        s.edge(s.ball[a], s.ball[b], 4.5, "string")
    s.freud = s.node((2.7, -2.4), 0.3, 0.5)
    _home(s, s.freud, 2.4)
    s.vel[s.freud] = (rng.uniform(-2, 2), 2.0)
    s.hero = s.node((-0.9, -1.55), 0.4, 1.4)
    _home(s, s.hero, 10)
    s.vel[s.hero] = (rng.uniform(1.4, 2.4) * rng.choice((-1, 1)), 2.0)
    for x in (-4.6, 4.6):  # lamps that hang upwards would be silly, so these two are bunting
        top = s.node((x, 5.3), 0.1)
        s.drive[top] = _sway(rng, 0.15, 0.1, 0.6, 1.0)
        s.pendulum(
            top,
            0.55,
            np.pi + rng.uniform(0.6, 1.5) * rng.choice((-1, 1)),
            (0.12, 0.2),
            rng.uniform(-4, 4),
        )
    return s


def ground(st):
    x, y = _COLS / W, 1 - _ROWS / W
    wash = (
        0.70
        + 0.10 * noise(4, 70) * 0.5
        + 0.16 * np.exp(-(((x - 0.45) / 0.4) ** 2) - ((y - 0.45) / 0.4) ** 2)
    )
    im = np.repeat(wash[..., None], 3, 2)
    from artists import Sheet

    sh = Sheet(_byte(im))
    for k in range(4):  # the fair behind, in weak washes
        q = 150 + 270 * k + 250j
        z = [q - 120, q - 104 + 110j, q + 210j + 40j * (k % 2), q + 104 + 110j, q + 120]
        sh.fill(z, G(0.60 - 0.04 * (k % 2)))
        for m in (-1, 1):
            sh.fill(
                [
                    q + 52 * m,
                    q + 46 * m + 118j,
                    q + 210j + 40j * (k % 2),
                    q + 10 * m + 118j,
                    q + 14 * m,
                ],
                G(0.72),
            )
        sh.line([q + 210j + 40j * (k % 2), q + 262j + 40j * (k % 2)], 5, G(0.45))
    c = 905 + 560j
    st.wheel = c
    sh.fill([0, W, W + 250j, 0.75 * W + 262j, 0.3 * W + 244j, 262j], G(0.50))
    sh.line([0 + 262j, 0.3 * W + 244j, 0.75 * W + 262j, W + 250j], 7, G(0.25))
    # the line of demarcation
    for k in range(9):
        a = 742 + 6 * (k % 2) + 1j * (6 + 28 * k)
        sh.line([a, a + 16j], 13, WHITE)
    st.grain = [noise(k, 0.9).astype(np.float32) for k in (21, 22, 23)]
    st.vign = np.clip(1.12 - 0.62 * ((x - 0.5) ** 2 + (y - 0.5) ** 2) * 1.6, 0, 1).astype(
        np.float32
    )
    return sh.image


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _words(sh, words, q, size, c, rot=0.0, edge=None, w=0.0, wide=0.84):
    p = TextPath((0, 0), words, size=size, prop=FONT)
    v = p.vertices[:, 0] * wide + 1j * p.vertices[:, 1]
    v = q + (v - v.real.max() / 2) * np.exp(1j * rot)
    path = Path(np.column_stack([v.real, v.imag]), p.codes)
    if edge is not None:
        sh._draw(path, edge, edge, w, 1)
    sh._draw(path, c, None, 0, 1)


def _pie(sh, q, r, look, shut=False):
    """Eyes of 1930: a slice is missing."""
    if shut:
        sh.line(q + r * np.exp(1j * np.linspace(0.3, 2.84, 10)), 0.34 * r, BLACK)
        return
    sh.dot(q, 0.82 * r, WHITE, 1, 1.35, 0, BLACK, 0.26 * r)
    d = q + 0.26 * r * look
    a = np.angle(look) + 2.6
    z = [d, *(d + 0.60 * r * np.exp(1j * np.linspace(a + 0.4, a + 2 * np.pi - 0.4, 22)) * 1.0)]
    sh.fill([v.real + 1j * (q.imag + (v.imag - q.imag) * 1.25) for v in z], BLACK)


def _glove(sh, q, e, r, kind="open"):
    X = lambda x, y: q + r * e * complex(x, y)
    tips = (
        ((0.9, 0.75), (1.25, 0.2), (1.1, -0.4))
        if kind == "open"
        else ((0.55, 0.6), (0.7, 0.1), (0.6, -0.4))
    )
    for x, y in tips:
        sh.line([X(0, 0), X(x, y)], 0.92 * r, BLACK)
    sh.line([X(-0.1, 0.2), X(-0.05, 1.05)], 0.86 * r, BLACK)
    sh.dot(X(0, 0), 0.92 * r, BLACK)
    for x, y in tips:
        sh.line([X(0, 0), X(x, y)], 0.56 * r, WHITE)
    sh.line([X(-0.1, 0.2), X(-0.05, 1.05)], 0.5 * r, WHITE)
    sh.dot(X(0, 0), 0.72 * r, WHITE)
    for y in (-0.25, 0.05, 0.35):
        sh.line([X(-0.45, y), X(-0.05, y)], 0.14 * r, BLACK)


def _hose(sh, a, b, sag, w, t, c=BLACK):
    """No bones anywhere."""
    d = b - a
    n = 1j * d / (abs(d) + 1e-6)
    z = curve([a, a + 0.33 * d + n * sag, a + 0.66 * d + n * sag * 0.9, b], 26)
    k = np.linspace(0, 1, 26)
    z = z + n * 7 * np.sin(2 * np.pi * k + 9 * t) * np.sin(np.pi * k)
    sh.line(z, w, c)
    return z


def _shoe(sh, q, m, r):
    X = lambda x, y: q + r * complex(m * x, y)
    sh.fill(loop([X(-0.7, 0), X(-0.6, 0.75), X(0.2, 0.7), X(1.5, 0.5), X(1.7, 0)], 40), BLACK)
    sh.line([X(0.7, 0.62), X(1.2, 0.5)], 0.13 * r, WHITE)


def _popper(sh, st, c, t, look, mouth, target, jab, fright, armed=True):
    """Enormous ears, an eager nose, white hair brushed back, eyebrows; the rest is rubber."""
    beat = 14 * abs(np.sin(2 * np.pi * LINE * t))
    base = c.real + 118j
    hip = c - 215j + 1j * beat
    for m in (-1, 1):
        foot = base + 62 * m - 60j + (34j * max(0, m * np.sin(2 * np.pi * LINE * t)))
        _hose(sh, hip + 34 * m, foot + 20j, -26 * m, 25, t)
        _shoe(sh, foot, m, 36)
    c = c + 1j * beat
    sq = 1 + 0.05 * np.sin(4 * np.pi * LINE * t)
    e = np.exp(1j * 0.10 * np.sin(2 * np.pi * LINE * t))
    X = lambda x, y: c + e * 100 * complex(x * sq, y / sq)
    P = lambda *v: [X(*p) for p in v]
    # coat
    sh.fill(
        loop(
            P(
                (-0.62, -1.05),
                (0.62, -1.05),
                (0.84, -1.9),
                (0.62, -2.35),
                (-0.62, -2.35),
                (-0.84, -1.9),
            ),
            50,
        ),
        BLACK,
    )
    sh.fill(P((-0.30, -1.0), (0.30, -1.0), (0.0, -1.9)), WHITE)
    for m in (-1, 1):  # bow tie
        sh.fill(P((0, -1.22), (0.34 * m, -1.05), (0.34 * m, -1.42)), G(0.35), 1, BLACK, 6)
        sh.dot(X(0, -1.95 - 0.16 * m), 6, WHITE)
        flap = 0.10 * np.sin(4 * np.pi * LINE * t + 0.6) + 0.3 * fright
        ear = loop(
            P(
                (0.80 * m, 0.24),
                (1.18 * m, 0.52 + flap),
                (1.46 * m, 0.22 + flap),
                (1.26 * m, -0.26),
                (0.80 * m, -0.34),
            ),
            40,
        )
        sh.fill(ear, WHITE, 1, BLACK, 10)
        sh.line(
            curve(P((0.92 * m, 0.14), (1.22 * m, 0.28 + flap), (1.18 * m, -0.08)), 12), 6, BLACK
        )
    head = loop(
        P(
            (-0.80, 0.40),
            (-0.56, 1.04),
            (0, 1.24),
            (0.56, 1.04),
            (0.80, 0.40),
            (0.74, -0.42),
            (0.36, -1.0),
            (0, -1.10),
            (-0.36, -1.0),
            (-0.74, -0.42),
        ),
        80,
    )
    sh.fill(head, WHITE, 1, BLACK, 10)
    for m in (-1, 1):
        wave = 0.05 * np.sin(9 * t + m)
        tuft = loop(
            P(
                (0.76 * m, 0.20),
                (1.0 * m, 0.52),
                (1.04 * m, 0.96 + wave),
                (0.72 * m, 1.30),
                (0.30 * m, 1.42 + wave),
                (0.10 * m, 1.22),
                (0.44 * m, 1.02),
                (0.64 * m, 0.70),
            ),
            50,
        )
        sh.fill(tuft, G(0.80), 1, BLACK, 9)
        sh.line(curve(P((0.84 * m, 0.60), (0.80 * m, 0.96), (0.46 * m, 1.20)), 14), 5, BLACK)
        q = X(0.30 * m, 0.26 + 0.05 * fright)
        _pie(sh, q, 27 * (1 + 0.35 * fright), look, t % 2.9 < 0.12)
        up = 0.24 * fright + 0.05 * np.sin(4 * np.pi * LINE * t)
        sh.tape(
            curve(P((0.08 * m, 0.66 + up), (0.32 * m, 0.84 + up), (0.62 * m, 0.62 + up)), 14),
            25 * np.sin(np.linspace(0.6, 2.7, 14)),
            BLACK,
        )
    for y in (0.98, 1.08):
        sh.line(curve(P((-0.22, y), (0, y + 0.03), (0.22, y)), 8), 4, G(0.4))
    grin = np.concatenate(
        [
            curve(P((-0.46, -0.42), (0, -0.62), (0.46, -0.42)), 16),
            curve(P((0.46, -0.42), (0.1, -0.72 - 0.34 * mouth), (-0.46, -0.42)), 16),
        ]
    )
    sh.fill(grin, BLACK, 1, BLACK, 6)
    if mouth > 0.25:
        sh.fill(oval(X(0.02, -0.68 - 0.2 * mouth), 15, 12 * mouth), G(0.55))
    nose = loop(P((-0.12, 0.10), (0.14, 0.08), (0.30, -0.22), (0.10, -0.36), (-0.16, -0.26)), 40)
    sh.fill(nose, G(0.86), 1, BLACK, 9)
    # arms: one is on the hip, the other one has got the poker
    a, b = X(-0.70, -1.35), X(-0.86, -2.0)
    _hose(sh, a, b, -70, 25, t)
    _glove(sh, b, np.exp(1j * (2.2 + 0.2 * np.sin(6 * t))), 30, "fist")
    a = X(0.66, -1.35)
    d = target - a
    rest = a + 90 * np.exp(1j * (0.9 + 0.35 * np.sin(2 * np.pi * LINE * t)))
    hand = rest + (target - 168 * d / abs(d) - rest) * jab
    _hose(sh, a, hand, -58 * (1 - 0.8 * jab), 25, t)
    e = d / abs(d) * np.exp(0.5j * (1 - jab) * np.sin(2 * np.pi * LINE * t))
    if armed:
        _poker(sh, hand, e, t)
    _glove(sh, hand, e if armed else 1j, 32, "fist" if armed else "open")


def _poker(sh, q, e, t):
    X = lambda x, y: q + e * complex(x, y)
    sh.line([X(-60, 0), X(168, 0)], 17, BLACK)
    sh.line([X(-60, 0), X(118, 0)], 6, G(0.6))
    sh.line([X(120, 0), X(168, 0)], 8, WHITE)  # red hot, says the script
    sh.line(curve([X(140, 0), X(158, 26), X(136, 40)], 10), 12, BLACK)
    sh.ring(X(-74, 0), 15, 10, BLACK)
    for k in range(3):
        u = (1.4 * t + k / 3) % 1
        x = np.linspace(0, 1, 9)
        sh.line(
            X(150, 0) + 1j * (20 + 60 * u) + 34j * x + 7 * np.sin(7 * x + 9 * t + k),
            5,
            WHITE,
            1 - u,
        )


def _wittgenstein(sh, q, t, angry):
    """He came to ask whether there are any real problems, and leaves when he has found one."""
    beat = 12 * abs(np.sin(2 * np.pi * LINE * t + 0.7))
    c = q + 1j * beat
    X = lambda x, y: c + 88 * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    for m in (-1, 1):
        foot = q + 44 * m - 250j + 28j * max(0, m * np.sin(4 * np.pi * LINE * t))
        _hose(sh, X(0.3 * m, -2.1), foot + 14j, 20 * m, 21, t)
        _shoe(sh, foot, -1, 30)
    sh.fill(
        loop(
            P(
                (-0.55, -1.0),
                (0.55, -1.0),
                (0.72, -1.8),
                (0.55, -2.25),
                (-0.55, -2.25),
                (-0.72, -1.8),
            ),
            40,
        ),
        G(0.42),
        1,
        BLACK,
        9,
    )
    sh.fill(
        loop(
            P(
                (-0.70, 0.3),
                (-0.5, 0.95),
                (0.5, 0.95),
                (0.70, 0.3),
                (0.6, -0.5),
                (0.22, -1.05),
                (-0.22, -1.05),
                (-0.6, -0.5),
            ),
            60,
        ),
        WHITE,
        1,
        BLACK,
        9,
    )
    curls = [
        X(0.78 * np.cos(a), 0.62 + 0.62 * np.sin(a)) for a in np.linspace(-0.3, np.pi + 0.3, 11)
    ]
    for k, z in enumerate(curls):
        sh.dot(z + 5 * np.sin(8 * t + k), 23, BLACK)
        sh.line(z + 5 * np.sin(8 * t + k) + 11 * np.exp(1j * np.linspace(0, 4, 9)), 4, G(0.7))
    for m in (-1, 1):
        _pie(sh, X(0.28 * m, 0.18), 22, -1 + 0.1j)
        sh.line(P((0.08 * m, 0.42 - 0.10 * angry), (0.52 * m, 0.56 + 0.12 * angry)), 12, BLACK)
    sh.line(curve(P((-0.06, 0.1), (-0.24, -0.24), (0.02, -0.28)), 10), 8, BLACK)
    g = 0.10 + 0.22 * abs(np.sin(10 * t)) * angry
    sh.fill(oval(X(-0.02, -0.62), 21, 60 * g), BLACK)


def _inside(sh, q, kind, t, r):
    X = lambda x, y: q + r * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    if kind == "swan":
        z = loop(
            P(
                (-0.5, 0.05),
                (-0.1, 0.0),
                (0.12, 0.05),
                (0.14, 0.42),
                (0.34, 0.5),
                (0.4, 0.34),
                (0.28, 0.3),
                (0.34, 0.0),
                (0.2, -0.3),
                (-0.3, -0.3),
            ),
            50,
        )
        sh.fill(z, WHITE, 1, BLACK, 5)
    elif kind == "earth":
        sh.fill(oval(X(0, 0), 0.6 * r, 0.16 * r), G(0.8), 1, BLACK, 5)
        sh.line(P((-0.2, 0.05), (0.1, 0.12), (0.3, 0.02)), 5, BLACK)
        sh.fill(P((0.1, 0.1), (0.13, 0.42), (0.36, 0.24), (0.13, 0.2)), G(0.4))
    elif kind == "crystal":
        sh.dot(X(0, 0.08), 0.30 * r, WHITE, edge=BLACK, w=5)
        sh.fill(P((-0.3, -0.36), (0.3, -0.36), (0.2, -0.18), (-0.2, -0.18)), BLACK)
        sh.line(
            X(0, 0.08)
            + 0.17 * r * np.exp(1j * (np.linspace(0, 9, 24) + 3 * t)) * np.linspace(0.1, 1, 24),
            4,
            BLACK,
        )
    elif kind == "king":
        sh.fill(
            P(
                (-0.42, -0.3),
                (-0.48, 0.3),
                (-0.2, 0.04),
                (0, 0.42),
                (0.2, 0.04),
                (0.48, 0.3),
                (0.42, -0.3),
            ),
            WHITE,
            1,
            BLACK,
            6,
        )
        for x in (-0.2, 0.2):
            sh.dot(X(x, -0.12), 5, BLACK)
        sh.line(P((-0.15, -0.22), (0.15, -0.22)), 4, BLACK)
    elif kind == "fire":
        z = loop(
            P(
                (-0.3, -0.3),
                (-0.34, 0.1),
                (-0.1 + 0.05 * np.sin(9 * t), 0.5),
                (0.05, 0.16),
                (0.24, 0.34 + 0.05 * np.sin(11 * t)),
                (0.32, -0.1),
                (0.2, -0.34),
            ),
            40,
        )
        sh.fill(z, WHITE, 1, BLACK, 6)
    else:  # a ray that goes round the sun
        sh.dot(X(0, -0.1), 0.2 * r, WHITE, edge=BLACK, w=5)
        x = np.linspace(-0.62, 0.62, 20)
        sh.line([X(v, 0.30 - 0.22 * abs(v)) for v in x], 5, BLACK)


def _balloon(sh, q, r, grown, item, t, lean, worry, k):
    e = np.exp(1j * lean)
    breath = 1 + 0.035 * np.sin(4 * np.pi * LINE * t + k)
    R = r * grown * breath
    if R < 6:
        return
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    z = q + e * R * (np.cos(a) + 1.10j * np.sin(a))
    sh.fill([q - 1.08j * R * e, q + e * (-0.13 - 1.25j) * R, q + e * (0.13 - 1.25j) * R], BLACK)
    shade = (0.90, 0.62, 0.78, 0.70, 0.96, 0.66, 0.84, 0.74)[k % 8]
    sh.fill(z, G(shade), 1, BLACK, 10)
    sh.line(q + e * 0.80 * R * np.exp(1j * np.linspace(1.9, 2.7, 10)), 0.10 * R, WHITE)
    words, kind = item
    _inside(sh, q + 0.44j * R * e, kind, t, 0.62 * R)
    size = 0.255 * R
    for i, w in enumerate(words):
        _words(sh, w, q - 1j * R * e * (0.20 + 0.27 * i), size * min(1, 9.5 / len(w)), BLACK, lean)
    for m in (-1, 1):
        _pie(
            sh, q + e * R * (0.17 * m - 0.70j), 0.10 * R, np.exp(1j * (4 * t + k)) if worry else -1j
        )
    sh.line(
        q
        + e
        * (
            -0.90j * R
            + 0.10
            * R
            * np.exp(1j * (np.linspace(0.3, 2.8, 8) if worry else np.linspace(3.4, 6.0, 8)))
        ),
        5,
        BLACK,
    )


def _bang(sh, q, u, words, r, k):
    """What a refutation looks like."""
    if u > 0.75:
        return
    g = _ease(u / 0.12)
    a = np.pi * np.arange(26) / 13
    z = q + r * 1.5 * g * np.where(
        np.arange(26) % 2, 0.62, 1.0 + 0.12 * np.sin(5 * np.arange(26) + k)
    ) * np.exp(1j * (a + 0.2 * k))
    if u < 0.5:
        sh.fill(z, WHITE, 1, BLACK, 12)
        _words(sh, words, q - 20j, 66, BLACK, 0.12 * (-1) ** k)
    for j in range(9):  # rags of rubber
        d = np.exp(1j * (0.7 * j + k))
        c = q + d * r * (0.8 + 3.2 * u) - 500j * u * u
        e = 24 * np.exp(1j * (9 * u + j))
        sh.fill([c + e, c + 0.6j * e, c - e, c - 0.3j * e], G(0.3 + 0.06 * j), 1, BLACK, 5)


def _black_swan(sh, q, t):
    """She comes for the swans, and stays for the rest."""
    X = lambda x, y: q + 74 * complex(-x, y)
    P = lambda *v: [X(*p) for p in v]
    flap = np.sin(4 * np.pi * LINE * t)
    sh.fill(
        loop(
            P(
                (-1.3, 0.35),
                (-0.6, 0.2),
                (0.3, 0.3),
                (0.85, 0.05),
                (0.7, -0.5),
                (0, -0.7),
                (-0.8, -0.45),
            ),
            50,
        ),
        BLACK,
        1,
        WHITE,
        5,
    )
    neck = curve(P((0.45, -0.1), (0.95, 0.25), (1.0, 0.85), (0.72, 1.35), (0.92, 1.68)), 24)
    sh.line(neck, 36, WHITE)
    sh.line(neck, 27, BLACK)
    h = X(0.92, 1.66)
    sh.dot(h, 27, BLACK, edge=WHITE, w=4)
    sh.fill([h - 18 + 10j, h - 70 - 4j - 6j * flap, h - 16 - 13j], G(0.8), 1, BLACK, 6)
    _pie(sh, h + 7j, 14, -1)
    sh.fill(
        loop(
            P(
                (-0.7, 0.1),
                (-0.3, 0.7 + 0.9 * flap),
                (0.3, 0.9 + 1.1 * flap),
                (0.4, 0.0),
                (-0.1, -0.2),
            ),
            40,
        ),
        BLACK,
        1,
        WHITE,
        5,
    )


def paint(sh, st, f, t):
    s = st.s
    # the big wheel turns to the tune
    c = st.wheel
    for k in range(10):
        d = np.exp(1j * (0.35 * t + k * np.pi / 5))
        sh.line([c, c + 215 * d], 5, G(0.55))
        sh.dot(c + 215 * d - 18j, 22, G(0.62 if k % 2 else 0.5), edge=G(0.4), w=5)
    sh.ring(c, 215, 7, G(0.5))
    for m in (-1, 1):
        sh.line([c, c + 110 * m - 310j], 9, G(0.48))
    hero = st.Z(st.node[s.hero, f])
    balls = [st.Z(st.node[n, f]) for n in s.ball]
    freud = st.Z(st.node[s.freud, f])
    # who is to be pricked next
    target, jab, hit = hero + 260 + 330j, 0.0, None
    for k, (_, _, _, end) in enumerate(FAIR):
        v = _ease((t - end + 0.40) / 0.36) * (1 - _ease((t - end - 0.12) / 0.3))
        if v > jab:
            target, jab, hit = balls[k % 8], v, k
    for end in FREUD:
        v = _ease((t - end + 0.3) / 0.26) * (1 - _ease((t - end - 0.25) / 0.3))
        if v > jab:
            target, jab, hit = freud - 30 + 20j, v, "freud"
    v = _ease((t - 11.5 + 0.3) / 0.26) * (1 - _ease((t - 11.6) / 0.25))
    if v > jab:  # he does try it on Einstein as well, and hard
        target, jab, hit = balls[4] - 60, v, 4
    for joints, up, k in bobs(st, f):
        sh.line(joints, 9, BLACK)
        q = joints[-1]
        sh.fill([q + 40 * up * np.exp(1j * a) for a in (0, 2.4, -2.4)], G(0.9), 1, BLACK, 8)
    alive = [any(a < t < b for _, _, a, b in FAIR[i::8]) for i in range(8)]
    for (a, b), look in zip(s.edges, s.look):
        if look != "string":
            continue
        i, j = s.ball.index(a), s.ball.index(b)
        if alive[i] and alive[j]:
            sh.line(helix(balls[i], balls[j], 9, 13), 7, BLACK)
    for k, ((words, kind, start, end), q) in enumerate(zip(FAIR, (balls * 2)[: len(FAIR)])):
        r = (122, 118, 112, 108, 118, 112, 110, 108)[k % 8]
        q = q + 1j * 10 * np.sin(4 * np.pi * LINE * t + k)
        if t < start:
            continue
        if t < end:
            u = t - start
            grown = 1.0 if start < 0 else 1 - np.exp(-4 * u) * np.cos(9 * u)
            near = hit == k and jab > 0.2
            dent = 0.0
            if k == 4 and hit == 4:
                dent = jab
            tail = curve(
                [
                    q - 1.2j * r * grown,
                    q - 1.8j * r + 16 * np.sin(5 * t + k),
                    q - 2.3j * r - 14 * np.sin(5 * t + k),
                ],
                14,
            )
            sh.line(tail, 5, BLACK)
            _balloon(
                sh,
                q + 60 * dent,
                r * (1 - 0.16 * dent),
                grown,
                (words, kind),
                t,
                0.12 * np.sin(2.3 * t + k),
                near,
                k,
            )
        else:
            _bang(sh, q, t - end, ("POP!", "BANG!", "PFFT!")[k % 3], r, k)
    if t > 11.5:
        u = t - 11.5
        if u < 0.9:
            _words(sh, "BOING!", balls[4] - 190 + 140j, 62, WHITE, 0.15, BLACK, 16)
    # Freud's balloon: soft everywhere, and it always has an answer
    r = 104 * _ease(t / 0.7)
    push = 0.0
    for end in FREUD:
        push = max(push, _ease((t - end + 0.12) / 0.14) * (1 - _ease((t - end - 0.25) / 0.2)))
    out = _ease((t - 10.0) / 0.9)
    away = freud + 340 * out + 1j * 150 * np.sin(np.pi * out)
    a = np.linspace(0, 2 * np.pi, 70, endpoint=False)
    dent = (
        1
        - 0.62 * push * np.exp(-(((a - 2.9) / 0.42) ** 2))
        + 0.30 * push * np.exp(-((((a - 6.0 + np.pi) % (2 * np.pi) - np.pi) / 0.6) ** 2))
    )
    dent = dent + 0.05 * np.sin(3 * a + 7 * t)
    if r > 5:
        sh.fill(away + r * dent * np.exp(1j * a), G(0.80), 1, BLACK, 10)
        m = away - 4j
        for v in (-1, 1):
            _pie(sh, m + 30 * v + 18j, 18, -1)
            sh.ring(m + 30 * v + 18j, 25, 6, BLACK)
        beard = loop(
            [
                m - 74 + 6j,
                m - 46 - 18j,
                m - 20 - 16j,
                m + 20 - 16j,
                m + 46 - 18j,
                m + 74 + 6j,
                m + 54 - 62j,
                m - 96j,
                m - 54 - 62j,
            ],
            50,
        )
        sh.fill(beard, G(0.42), 1, BLACK, 7)
        for v in (-1, 1):
            sh.fill(
                loop([m - 20j, m + 26 * v - 14j, m + 48 * v - 32j, m + 20 * v - 34j], 24),
                WHITE,
                1,
                BLACK,
                5,
            )
        sh.fill(oval(m - 48j, 17, 4 + 8 * abs(np.sin(9 * t))), BLACK)
        sh.line([m + 22 - 46j, m + 70 - 56j], 13, BLACK)  # the cigar is just a cigar
        sh.dot(m + 72 - 56j, 7, WHITE)
        if t < FREUD[0] - 0.5 and t > 1.0:
            _words(sh, "DREAMS ARE WISHES", away - 1j * (r + 34), 30, WHITE, 0, BLACK, 9)
        for end, w in zip(FREUD, ("YOU ARE", "THAT TOO")):
            if end < t < end + 1.1:
                _words(sh, w, away + 10 + 1j * (r + 52), 46, WHITE, 0.04, BLACK, 13)
                _words(
                    sh,
                    "REPRESSED!" if w == "YOU ARE" else "IS A WISH!",
                    away + 10 + 1j * (r + 6),
                    46,
                    WHITE,
                    0.04,
                    BLACK,
                    13,
                )
    _words(sh, "SCIENCE", 600 + 26j, 46, WHITE, 0, BLACK, 12)
    _words(sh, "NOT", 870 + 26j, 46, WHITE, 0, BLACK, 12)
    # Wittgenstein comes with the poker, and goes without it
    came = _ease(t / 0.7)
    lost = _ease((t - 2.5) / 0.5)
    if t < 3.4:
        q = 1240 - 520 * came + 600 * _ease((t - 2.6) / 0.7) + 1j * 368
        if lost < 0.5:
            hand = q - 150 + 10j * np.sin(12 * t)
            _hose(sh, q - 40 - 110j, hand, -50, 21, t)
            e = -np.exp(1j * (-0.5 + 0.35 * np.sin(12 * t)))
            _poker(sh, hand, e, t)
            _glove(sh, hand, e, 28, "fist")
        else:
            _hose(sh, q - 40 - 110j, q - 130 + 40j, -50, 21, t)
            _glove(sh, q - 130 + 40j, -1j, 28)
        _wittgenstein(sh, q, t, 1 - 0.8 * lost)
        if 0.5 < t < 1.5:
            _words(sh, "ONE MORAL RULE!", 730 + 700j, 48, WHITE, 0.05, BLACK, 14)
    # the black swan crosses the picture
    if 3.0 < t < 5.4:
        u = (t - 3.0) / 2.2
        _black_swan(sh, 1160 - 1380 * u + 1j * (660 + 60 * np.sin(5 * u)), t)
    if t > 10.6:
        u = (t - 10.6) / 3.8
        _black_swan(sh, 1160 - 1300 * u + 1j * (560 + 80 * np.sin(6 * u)), t)
    fright = _ease((t - 0.5) / 0.3) * (1 - _ease((t - 1.6) / 0.3))
    look = target - hero if t > 2.8 else 300 + 60j
    talk = abs(np.sin(9 * t)) if (1.4 < t < 2.6 or jab > 0.4) else 0.25
    aim = target if lost > 0.5 else hero + 200 + 900j
    _popper(sh, st, hero, t, look / abs(look), talk, aim, jab, fright, lost > 0.5)
    if 1.55 < t < 2.75:
        _words(sh, "DO NOT THREATEN", hero + 40 + 250j, 46, WHITE, -0.04, BLACK, 14)
        _words(sh, "GUESTS WITH POKERS!", hero + 40 + 196j, 46, WHITE, -0.04, BLACK, 14)
    score = sum(t > e for *_, e in FAIR)
    sh.fill([30 + 990j, 330 + 990j, 330 + 1050j, 30 + 1050j], BLACK, 1, WHITE, 5)
    _words(sh, f"REFUTED {score}", 180 + 1004j, 42, WHITE)
    if t > 12.7:
        _words(sh, "NOT YET", balls[4] + 160j, 44, WHITE, 0.06, BLACK, 13)
    # the iris closes. It is pricked, too
    if t > SHUT:
        u = t - SHUT
        shut = _ease(u / 0.8)
        q = hero + 40j
        rad = 830 * (1 - shut) + 215
        if u > 1.55:
            k = _ease((u - 1.55) / 0.25)
            rad = 215 + 900 * k
        hole = np.exp(1j * np.linspace(0, 2 * np.pi, 80))
        if rad < 1080:
            jag = 1 + (0.16 * np.where(np.arange(80) % 2, 1, -1) if u > 1.55 else 0)
            z = q + rad * hole * jag
            big = 1700 * np.exp(1j * np.linspace(2 * np.pi, 0, 80))
            sh.fill(np.concatenate([z, q + big]), BLACK)
        if 0.6 < u < 1.7:
            _words(sh, "THE END", 540 + 905j, 110, WHITE, 0.0)
        elif u >= 1.7:
            _words(sh, "THE END", 540 + 668j, 96, WHITE, 0.03 * np.sin(8 * t), BLACK, 18)
            _words(
                sh,
                "IS A CONJECTURE",
                540 + 1j * (596 + 6 * np.sin(9 * t)),
                60,
                WHITE,
                0.0,
                BLACK,
                16,
            )
    # projector: grain, flicker, hairs, and a frame that will not stay put
    im = sh.im[..., :3].astype(np.float32) / 255
    g = np.roll(st.grain[f % 3], (61 * f % W, 97 * f % W), (0, 1))
    im = im * (st.vign * (0.965 + 0.035 * np.sin(2.9 * f)))[..., None] + 0.035 * g[..., None]
    r = np.random.default_rng(f)
    for x in r.integers(0, W, 2):
        im[:, x : x + 2] += 0.12
    sh.im[..., :3] = _byte(np.roll(im, int(r.integers(-2, 3)), 0) * np.array((1.0, 0.985, 0.94)))
    for _ in range(3):
        q = r.uniform(0, W) + 1j * r.uniform(0, W)
        sh.dot(q, r.uniform(2, 6), BLACK, 0.7)
