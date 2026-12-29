"""In the booth of the dialectic Hegel works the puppets, and the puppets are philosophers. Kant and Schopenhauer
beat each other until they are one, and that one already has Kierkegaard for an opponent. Then Marx
comes, who said that Hegel stands on his head, and turns the whole booth upside down. When everything
is over, the owl of Minerva flies. A hand-coloured penny print."""

import numpy as np
from PIL import Image

from artists import bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

INK, PAPER = col("#1d1716"), col("#f3e6c8")
RED, BLUE, OCHRE, GREEN, PINK = (
    col(c) for c in ("#d23a2a", "#2f63a8", "#e9ab2e", "#4b9155", "#ee9d92")
)
ROUNDS = (0.0, 3.5, 7.0)  # each a quarrel that ends in agreement
MERGE, DUSK = 2.7, 11.8
BRAWL, FLIP = 8.4, 11.0  # when they lose count of who is who, and when Marx takes hold of the booth
CRY = (("AN SICH!", "HUMBUG!"), ("BOTH!", "EITHER! OR!"), ("WE ARE ONE!", "HE STANDS ON HIS HEAD!"))
SHELF = 345
# coat, skin, and who it is: Kant, Schopenhauer, Kierkegaard, Marx
FACES = (
    (BLUE, PINK, 0),
    (col("#3d3a45"), col("#f6d9b8"), 1),
    (GREEN, col("#f3c9a2"), 2),
    (RED, col("#dba07a"), 3),
)
GREY = col("#b9b2a6")


def motion(rng):
    s, k = Scene(g=4.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.hands = []
    for x in (-1.75, 1.75):
        q = s.node((x, -0.2), 0.3, 0.7)
        _home(s, q, 3)
        foot = s.node((x, -2.6), 0.1)
        s.drive[foot] = ((0, 0), (1, 1), (0, 0))
        s.edge(foot, q, 14 * k, "hide")
        s.vel[q] = (rng.uniform(1.4, 2.0) * np.sign(-x), rng.uniform(0.5, 1.0))
        s.hands.append(q)
    s.hero = s.node((0.0, -3.55), 0.4, 1.6)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(1.0, 1.5) * rng.choice((-1, 1)), 0.7)
    for x, a in ((-2.6, 1), (2.6, -1)):  # tassels
        top = s.node((x, 3.85), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.04, 0.4, 0.6)
        s.pendulum(top, 0.42, a * rng.uniform(0.7, 1.1), (0.08, 0.16), 0)
    return s


def _ink(sh, z, c, w=8, off=6 - 5j):
    """The colour never quite meets the line."""
    z = np.asarray(z, complex)
    sh.fill(z + off, c)
    sh.line(np.append(z, z[0]), w, INK)


def ground(st):
    im = np.ones((W, W, 3)) * PAPER * (1 + 0.03 * noise(3, 0.8, 30))[..., None]
    return _byte(im)


def _sky(sh, dusk, t):
    z = np.array([172 + 335j, 908 + 335j, 908 + 905j, 172 + 905j])
    sh.fill(z, col("#a8d3e0") * (1 - dusk) + col("#253a6e") * dusk)
    sh.fill(
        [172 + 335j, 908 + 335j, 908 + (520 + 60 * dusk) * 1j, 172 + (520 + 60 * dusk) * 1j],
        col("#e8dca0") * (1 - dusk) + col("#ee7f3c") * dusk,
    )
    for k in range(9):
        y = 545 + 34 * k
        x = np.linspace(172, 908, 50)
        sh.line(x + 1j * (y + 6 * np.sin(x / 60 + k + 0.4 * t)), 3, INK, 0.30)
    sun = 720 + (770 - 330 * dusk) * 1j
    if dusk < 0.98:
        for k in range(16):
            d = np.exp(1j * (k * np.pi / 8 + 0.3 * t))
            sh.line([sun + 64 * d, sun + (86 + 10 * (k % 2)) * d], 7, INK)
        _ink(sh, oval(sun, 50, 50, 0, False, 40), OCHRE)
    hills = 172 + np.linspace(0, 736, 40)
    y = 455 + 34 * np.sin(np.linspace(0, 7, 40))
    _ink(
        sh, np.concatenate([hills + 1j * y, [908 + 335j, 172 + 335j]]), GREEN * (1 - 0.45 * dusk), 6
    )


def _hair(sh, P, r, kind, t, front):
    """By their hair ye shall know them; half of it goes behind the face."""
    lock = lambda x, y, w, c: _ink(sh, oval(P((x, y))[0], w * r, w * r, 0, False, 20), c, 5, 2 - 2j)
    if kind == 0:  # the powdered wig, its rolls, its pigtail and bow
        if not front:
            z = curve(P((-0.7, 0.1), (-1.25, -0.1), (-1.35 + 0.1 * np.sin(6 * t), -0.9)), 12)
            sh.tape(z, np.linspace(0.42, 0.16, 12) * r + 10, INK), sh.tape(
                z, np.linspace(0.42, 0.16, 12) * r, PAPER
            )
            for m in (-1, 1):
                _ink(
                    sh,
                    P((-1.12, -0.12), (-1.12 + 0.42 * m, 0.14), (-1.12 + 0.42 * m, -0.38)),
                    RED,
                    5,
                    2 - 2j,
                )
            return
        _ink(
            sh,
            loop(
                P(
                    (-1.0, 0.30),
                    (-0.85, 0.95),
                    (-0.1, 1.28),
                    (0.62, 1.0),
                    (0.80, 0.62),
                    (0.2, 0.78),
                    (-0.50, 0.62),
                    (-0.62, 0.1),
                ),
                40,
            ),
            PAPER,
            7,
        )
        for k in range(3):
            lock(-0.80, 0.42 - 0.33 * k, 0.21, PAPER)
    elif kind == 1:  # two clouds of white fury on either side of a bald crown
        if front:
            for m in (-1, 1):
                z = [
                    (0.62 * m, 0.55),
                    (1.0 * m, 1.25),
                    (1.02 * m, 0.80),
                    (1.62 * m, 1.10),
                    (1.25 * m, 0.55),
                    (1.80 * m, 0.42),
                    (1.25 * m, 0.15),
                    (1.55 * m, -0.28),
                    (0.98 * m, -0.18),
                    (0.95 * m, -0.62),
                    (0.72 * m, -0.30),
                    (0.78 * m, 0.2),
                ]
                z = [
                    (x * (0.92 if x > 0 else 1) + 0.05 * np.sin(9 * t + k), y)
                    for k, (x, y) in enumerate(z)
                ]
                _ink(sh, P(*z), PAPER, 6)
    elif kind == 2:  # a quiff that is taller than his forehead
        if front:
            w = 0.12 * np.sin(5 * t)
            _ink(
                sh,
                loop(
                    P(
                        (-0.92, 0.0),
                        (-1.0, 0.9),
                        (-0.55, 1.55),
                        (0.25 + w, 1.95),
                        (0.98 + w, 1.75),
                        (0.72, 1.30),
                        (0.80, 0.62),
                        (0.1, 0.80),
                        (-0.55, 0.55),
                        (-0.66, 0.05),
                    ),
                    50,
                ),
                OCHRE,
                7,
            )
            for k in range(3):
                sh.line(
                    curve(
                        P(
                            (-0.70 + 0.28 * k, 0.72),
                            (-0.45 + 0.28 * k, 1.25),
                            (0.15 + 0.22 * k + w, 1.60),
                        ),
                        10,
                    ),
                    5,
                    INK,
                )
    elif not front:  # a mane
        for k in range(11):
            v = -0.35 + 0.385 * k
            lock(1.10 * np.cos(v), 0.15 + 1.08 * np.sin(v), 0.40, GREY)
    else:  # and a beard as big as a book
        z = [
            (-0.92, -0.05),
            (-0.60, -0.28),
            (-0.1, -0.36),
            (0.45, -0.24),
            (0.86, -0.15),
            (1.0, -0.80),
            (0.55, -1.45),
            (0.0, -1.62),
            (-0.60, -1.40),
            (-1.05, -0.85),
        ]
        _ink(sh, loop(P(*z), 50), GREY, 7)
        for k in range(4):
            sh.line(
                curve(
                    P(
                        (-0.55 + 0.35 * k, -0.62),
                        (-0.42 + 0.28 * k, -1.0),
                        (-0.38 + 0.26 * k, -1.32),
                    ),
                    8,
                ),
                5,
                INK,
            )
        _ink(
            sh,
            loop(P((-0.1, -0.22), (0.4, -0.10), (0.95, -0.22), (0.45, -0.38)), 24),
            INK * 1.6,
            5,
            0,
        )
        for x, y in ((-0.55, 0.85), (-0.05, 1.02), (0.45, 0.88)):
            lock(x, y, 0.30, GREY)


def _head(sh, q, r, who, side, t, anger, hat=True):
    c, skin, kind = FACES[who]
    e = r * np.exp(1j * 0.10 * np.sin(5 * t + who))
    P = lambda *v: [q + e * complex(p[0] * side, p[1]) for p in v]
    _hair(sh, P, r, kind, t, False)
    face = P(
        (0, 0.95),
        (0.75, 0.7),
        (0.9, 0),
        (0.6, -0.75),
        (0, -0.95),
        (-0.6, -0.75),
        (-0.9, 0),
        (-0.75, 0.7),
    )
    _ink(sh, loop(face, 50), skin, 7)
    sh.dot(P((0.05, -0.25))[0], 0.2 * r, RED, 0.45)
    gape = 0.10 + 0.22 * abs(np.sin(9 * t + who)) * anger
    if kind == 3:
        _hair(sh, P, r, kind, t, True)
    mouth = P((0.05, -0.45), (0.45, -0.42), (0.62, -0.5), (0.4, -0.5 - gape), (0.1, -0.5 - gape))
    _ink(sh, loop(mouth, 24), RED * 0.6, 5, 0)
    long = (0.0, 0.10, 0.22, -0.05)[kind]
    _ink(
        sh,
        loop(P((0.55, 0.30), (1.45 + long, 0.02), (1.35 + long, -0.28), (0.6, -0.18)), 24),
        skin * 0.93,
        6,
        3 - 2j,
    )
    for x in (0.12, 0.56):
        sh.dot(P((x, 0.28))[0], 0.17 * r, PAPER, 1, 1, 0, INK, 4)
        sh.dot(P((x + 0.06, 0.26))[0], 0.075 * r, INK)
        sh.line(
            P((x - 0.2, 0.55 + 0.10 * anger), (x + 0.2, 0.55 - 0.16 * anger)),
            7 + 4 * (kind == 3),
            INK,
        )
    if kind != 3:
        _hair(sh, P, r, kind, t, True)


def _prop(sh, q, r, a, kind):
    """What is thrown: a critique, a hat, a boot, a tomato."""
    e = r * np.exp(1j * a)
    P = lambda *v: [q + e * complex(*p) for p in v]
    if kind == 0:
        _ink(sh, P((-1, -0.7), (1, -0.7), (1, 0.7), (-1, 0.7)), RED, 6, 3 - 2j)
        _ink(sh, P((-0.9, -0.95), (0.95, -0.95), (1, -0.7), (-1, -0.7)), PAPER, 5, 0)
        sh.line(P((-0.55, 0.25), (0.55, 0.25)), 6, OCHRE), sh.line(
            P((-0.4, -0.05), (0.4, -0.05)), 6, OCHRE
        )
    elif kind == 1:
        _ink(sh, P((-0.6, -0.3), (-0.55, 1.0), (0.55, 1.0), (0.6, -0.3)), INK * 1.8, 6, 3 - 2j)
        _ink(
            sh, P((-1.15, -0.45), (1.15, -0.45), (1.15, -0.2), (-1.15, -0.2)), INK * 1.8, 6, 3 - 2j
        )
        sh.line(P((-0.55, -0.02), (0.55, -0.02)), 8, RED)
    elif kind == 2:
        _ink(
            sh,
            P((-0.6, 1.0), (0.15, 1.0), (0.2, 0.0), (1.1, -0.25), (1.1, -0.7), (-0.6, -0.7)),
            col("#7a4a2c"),
            6,
            3 - 2j,
        )
    else:
        _ink(sh, oval(q, 0.75 * r, 0.7 * r, a, False, 24), RED, 6, 3 - 2j)
        for k in range(4):
            sh.line(
                [q + 0.5j * e, q + 0.5j * e + 0.45 * e * np.exp(1j * (0.3 + 0.8 * k))], 6, GREEN
            )


def _hegel(sh, c, r, turn, t, look, strain):
    """He is the biggest puppet of them all."""
    e = r * np.exp(1j * turn)
    P = lambda *v: [c + e * complex(*p) for p in v]
    skin = col("#f0cba6")
    coat = P(
        (-0.55, -0.75), (0.55, -0.75), (1.45, -1.15), (1.75, -2.4), (-1.75, -2.4), (-1.45, -1.15)
    )
    _ink(sh, loop(coat, 60), col("#7a4f33"), 9)
    _ink(sh, P((-0.42, -0.80), (0.42, -0.80), (0.30, -1.7), (-0.30, -1.7)), PAPER, 6, 0)
    for m in (-1, 1):  # a fur collar and a white tie
        _ink(
            sh,
            loop(
                P(
                    (0.35 * m, -0.72),
                    (0.85 * m, -0.95),
                    (0.70 * m, -1.7),
                    (0.35 * m, -1.75),
                    (0.30 * m, -1.2),
                ),
                30,
            ),
            OCHRE * 0.75,
            7,
        )
        _ink(sh, P((0, -1.02), (0.36 * m, -0.84), (0.34 * m, -1.22)), PAPER, 6, 0)
        for k in range(5):  # thin hair, combed down over the ears
            w = 0.05 * np.sin(3 * t + k)
            z = curve(
                P(
                    ((0.25 + 0.13 * k) * m, 1.02 - 0.08 * k),
                    ((0.86 + 0.07 * k) * m, 0.62 - 0.06 * k),
                    ((0.92 + 0.09 * k + w) * m, -0.42 - 0.07 * k),
                ),
                14,
            )
            sh.tape(z, np.linspace(27, 15, 14), INK), sh.tape(
                z, np.linspace(17, 6, 14), PAPER * 0.93
            )
    face = P(
        (0, 1.08),
        (0.62, 0.92),
        (0.82, 0.35),
        (0.78, -0.25),
        (0.58, -0.78),
        (0, -1.0),
        (-0.58, -0.78),
        (-0.78, -0.25),
        (-0.82, 0.35),
        (-0.62, 0.92),
    )
    _ink(sh, loop(face, 60), skin, 9)
    for k in range(4):
        z = curve(
            P(
                (-0.28 + 0.02 * k, 1.04 - 0.02 * k),
                (0.02 + 0.10 * k, 0.86 - 0.05 * k),
                (0.42 + 0.09 * k, 0.86 - 0.12 * k),
            ),
            10,
        )
        sh.tape(z, np.linspace(13, 5, 10), INK), sh.tape(z, np.linspace(6, 2, 10), PAPER)
    for m in (-1, 1):
        sh.dot(P((0.48 * m, -0.30))[0], 0.17 * r, RED, 0.45)
        o = P((0.33 * m, 0.22))[0]
        for k in range(2):  # he has read everything, by candlelight
            sh.line(
                curve(
                    P(
                        ((0.33 - 0.22) * m, 0.03 - 0.09 * k),
                        (0.33 * m, -0.07 - 0.10 * k),
                        ((0.33 + 0.24) * m, 0.04 - 0.09 * k),
                    ),
                    10,
                ),
                5,
                INK,
            )
        sh.dot(o, 0.215 * r, PAPER, 1, 1, 0, INK, 7)
        sh.dot(o + 0.09 * r * look, 0.09 * r, INK)
        lid = o + 0.235 * e * np.exp(1j * np.linspace(0.15, np.pi - 0.15, 14))
        if strain < 0.5:
            sh.fill(lid, skin * 0.92, 1, INK, 6)
        z = curve(
            P(
                (0.08 * m, 0.50 - 0.10 * strain),
                (0.34 * m, 0.62 + 0.05 * strain),
                (0.64 * m, 0.46 + 0.08 * strain),
            ),
            10,
        )
        sh.tape(z, np.linspace(26, 12, 10), INK), sh.tape(z, np.linspace(13, 4, 10), PAPER * 0.9)
        sh.line(curve(P((0.22 * m, -0.28), (0.48 * m, -0.46), (0.44 * m, -0.70)), 8), 6, INK)
    _ink(
        sh,
        loop(
            P(
                (-0.09, 0.30),
                (0.09, 0.30),
                (0.15, -0.05),
                (0.27, -0.28),
                (0, -0.40),
                (-0.27, -0.28),
                (-0.15, -0.05),
            ),
            34,
        ),
        skin * 0.93,
        7,
        3 - 2j,
    )
    _ink(
        sh,
        loop(
            P(
                (-0.30, -0.60 - 0.03 * np.sin(3 * t)),
                (0, -0.54),
                (0.30, -0.60),
                (0.24, -0.66 - 0.18 * strain),
                (0, -0.68 - 0.24 * strain),
                (-0.24, -0.66 - 0.18 * strain),
            ),
            30,
        ),
        RED * 0.6,
        6,
        0,
    )


def _puppet(sh, q, side, who, t, anger, blow, heads=1):
    """A glove with a club; ``heads`` stand one on another."""
    c, skin, _ = FACES[who]
    e = np.exp(1j * (0.07 * np.sin(3 * t + who) - 0.22 * blow * side))
    P = lambda *v: [q + 84 * e * complex(p[0] * side, p[1]) for p in v]
    wide = 0.62 + 0.07 * heads
    body = P(
        (-0.35, 0.55),
        (0.35, 0.55),
        (wide, -0.6),
        (wide + 0.1, -1.9),
        (-wide - 0.1, -1.9),
        (-wide, -0.6),
    )
    _ink(sh, loop(body, 50), c, 8)
    bands = [FACES[k][0] for k in range(heads)]
    for k in range(1, heads):  # it wears all that it has refuted
        y = -0.15 - 0.42 * k
        _ink(
            sh,
            P(
                (-wide * 0.98, y),
                (wide * 0.98, y),
                (wide * 1.02, y - 0.26),
                (-wide * 1.02, y - 0.26),
            ),
            bands[k],
            5,
            3 - 2j,
        )
    for k in range(3):
        sh.dot(P((0.0, 0.25 - 0.3 * k))[0], 8, OCHRE, 1, 1, 0, INK, 4)
    up = 1.15 - 1.5 * blow
    for m, reach in ((-1, 0.0), (1, up)):
        hand = (
            P((0.55 + 0.42 * (m > 0) + 0.25 * blow, 0.10 + 0.55 * reach))
            if m > 0
            else P((-0.85, -0.25 + 0.15 * np.sin(6 * t)))
        )
        sh.line(curve([P((0.3 * m, 0.3))[0], P((0.62 * m, -0.05))[0], hand[0]], 10), 46, INK)
        sh.line(curve([P((0.3 * m, 0.3))[0], P((0.62 * m, -0.05))[0], hand[0]], 10), 31, c)
        if m > 0:
            a = (np.pi / 2 - 1.75 * blow - 0.15) if side > 0 else (np.pi / 2 + 1.75 * blow + 0.15)
            d = np.exp(1j * a)
            club = hand[0] + d * np.array([-30 - 9j, 130 - 24j, 150 + 0j, 130 + 24j, -30 + 9j])
            _ink(sh, club, OCHRE * 0.85, 7, 3 - 2j)
        _ink(sh, oval(hand[0], 21, 21, 0, False, 20), skin, 6, 2 - 2j)
    r = 56 - 5 * (heads - 1)
    y = 1.0
    for k in range(heads):
        o = P((0.05 * np.sin(4 * t - k), y))[0]
        _head(sh, o, r, k if heads > 1 else who, side, t + 0.3 * k, anger)
        y += 1.62 * r / 84
    return P((0, y))[0]


def _bubble(sh, q, words, side, t, foot):
    size = 41 if len(words) < 14 else 31
    half = 38 + 0.354 * size * len(words)
    q = complex(np.clip(q.real, 180 + half, 900 - half), min(q.imag, 838)) + 3j * np.sin(11 * t)
    z = oval(q, half, 42, 0, True, 60)
    _ink(sh, z[:-1], PAPER, 7, 0)
    sh.fill([q - 16 - 38j, q + 16 - 38j, q + (foot - q) * 0.40], PAPER)
    sh.line([q - 16 - 39j, q + (foot - q) * 0.40, q + 16 - 39j], 7, INK)
    sh.text(words, q - 0.34j * size, size, INK, 1, 0, "DejaVu Serif")


def _owl(sh, q, s, t):
    w = np.sin(7 * t)
    P = lambda *v: [q + s * complex(*p) for p in v]
    for m in (-1, 1):
        z = P(
            (0.3 * m, 0.4),
            (1.2 * m, 0.75 + 0.7 * w),
            (2.3 * m, 0.35 + 1.1 * w),
            (1.8 * m, -0.1 + 0.8 * w),
            (1.3 * m, -0.2 + 0.5 * w),
            (0.8 * m, -0.35 + 0.25 * w),
            (0.35 * m, -0.4),
        )
        _ink(sh, z, OCHRE * 0.9, 7)
        for k in (0.8, 1.3, 1.8):
            sh.line(P((k * m, 0.45 + 0.4 * w * k), (k * m, 0.0 + 0.4 * w * k)), 5, INK)
    _ink(
        sh,
        loop(
            P(
                (0, 0.95),
                (0.62, 0.85),
                (0.6, 0),
                (0.35, -0.9),
                (0, -1.1),
                (-0.35, -0.9),
                (-0.6, 0),
                (-0.62, 0.85),
            ),
            40,
        ),
        col("#b9824a"),
        7,
    )
    for m in (-1, 1):
        _ink(sh, P((0.62 * m, 0.7), (0.68 * m, 1.25), (0.25 * m, 0.92)), col("#b9824a"), 6, 2 - 2j)
        sh.dot(P((0.28 * m, 0.5))[0], 0.26 * s, PAPER, 1, 1, 0, INK, 6)
        sh.dot(P((0.28 * m, 0.5))[0] + 3 * np.exp(1j * t), 0.12 * s, INK)
        for k in range(3):
            sh.line(
                curve(
                    P(
                        (0.14 * m + 0.02 * k, -0.2 - 0.2 * k),
                        (0.28 * m, -0.3 - 0.2 * k),
                        (0.4 * m, -0.18 - 0.2 * k),
                    ),
                    6,
                ),
                5,
                INK,
            )
    _ink(sh, P((-0.09, 0.42), (0.09, 0.42), (0, 0.16)), RED, 5, 0)


def paint(sh, st, f, t):
    s = st.s
    dusk = float(np.clip((t - DUSK) / 1.6, 0, 1))
    _sky(sh, dusk, t)
    k = max(i for i, v in enumerate(ROUNDS) if v <= t)
    since = t - ROUNDS[k]
    l, r = (st.Z(st.node[q, f]) - 38j for q in s.hands)
    if t > FLIP:
        l, r = l + 14 * np.exp(9j * t), r + 14 * np.exp(-8j * t)
    merged = since > MERGE and k < 2
    brawl = BRAWL < t < FLIP - 1.3
    heads = k + 1 + merged
    beat = lambda p: max(0.0, np.sin(7.5 * t + p)) ** 3 if 0.5 < since < MERGE or t > BRAWL else 0.0
    close = np.clip((since - 0.6) / 2.0, 0, 1) if not merged else 1
    a, b = beat(0), beat(np.pi)
    grow = 0.0 if not merged else float(np.exp(-4 * (since - MERGE)) * np.sin(18 * (since - MERGE)))
    base = l + 90 * close + (120 if merged else 0) * 0 + 1j * 40 * b * 0 - 26 * b
    if merged:
        base = (
            base
            + 70 * (1 - np.clip((since - MERGE - 0.2) / 0.6, 0, 1) if k < 2 else 1)
            + 60j * grow
        )
    if brawl:
        base, r = base + 60 * np.exp(13j * t), r + 60 * np.exp(-11j * t)
    top = _puppet(sh, base, 1, 0, t, 1.0 if not merged else 0.1, a, heads)
    if not merged:
        come = np.clip(since / 0.45, 0, 1)
        foe = r - 90 * close + 26 * a - 260j * (1 - come)
        cap = _puppet(sh, foe, -1, k + 1, t, 1.0, b)
        for p, q in ((a, foe + 84j), (b, base + 84j)):  # bangs
            if p > 0.75:
                z = (
                    q
                    + 34j
                    + np.where(np.arange(20) % 2, 34, 78) * np.exp(1j * np.arange(20) * np.pi / 10)
                )
                _ink(sh, z, OCHRE, 7)
        if 0.5 < since < 1.6:
            _bubble(sh, top + 45j, CRY[k][0], 1, t, top - 26j)
        elif 1.6 <= since < MERGE - 0.1 and k < 2 or k == 2 and FLIP - 1.25 < t < FLIP:
            _bubble(sh, cap + 60j, CRY[k][1], -1, t, cap - 20j)
    if brawl:  # a ball of dust, out of which something sticks now and then
        for m in range(13):
            d = np.exp(1j * (2 * np.pi * m / 13 + 5 * t))
            q = 540 + 530j + d * (128 + 34 * np.sin(17 * t + 2.4 * m))
            _ink(sh, oval(q, 62, 58, 0, False, 24), PAPER, 6)
        sh.fill(oval(540 + 530j, 135, 125), PAPER)
        for m in range(4):
            way = 2 * np.pi * m / 4 - 4.2 * t
            q = 540 + 535j + (150 + 45 * np.sin(8 * t + m)) * np.exp(1j * way)
            _head(sh, q, 44, m, 1 if np.cos(way) > 0 else -1, t + m, 1.0)
            fist = 540 + 530j + (205 + 30 * np.sin(14 * t + m)) * np.exp(1j * (way + 0.8))
            sh.line([540 + 530j + 0.5 * (fist - 540 - 530j), fist], 32, INK), sh.line(
                [540 + 530j + 0.5 * (fist - 540 - 530j), fist], 20, FACES[m][0]
            )
            _ink(sh, oval(fist, 24, 22, 0, False, 20), FACES[m][1], 6, 2 - 2j)
        for m in range(3):
            q = 540 + 530j + 230 * np.exp(1j * (2.1 * m + 7 * t))
            _ink(
                sh,
                q
                + np.where(np.arange(10) % 2, 13, 31)
                * np.exp(1j * (np.arange(10) * np.pi / 5 + 9 * t)),
                OCHRE,
                5,
                2 - 2j,
            )
    for j in range(22):  # the audience of the other schools throws things
        v = t - (1.3 + 0.62 * j * (1 - 0.012 * j))
        if 0 < v < 1.5:
            m = 1 if j % 2 else -1
            q = (
                540
                - m * 460
                + m * (430 + 60 * (j % 4)) * v
                + 1j * (420 + (520 + 45 * (j % 5)) * v - 560 * v * v)
            )
            _prop(sh, q, 27 + 3 * (j % 3), m * 7 * v + j, j % 4)
    puff = since - MERGE + 0.12 if k < 2 else 0
    if 0 < puff < 0.75:  # they are lifted into something higher
        for m in range(11):
            d = np.exp(1j * (m * 2 * np.pi / 11 + 0.4))
            _ink(
                sh,
                oval(
                    540 + 500j + d * (90 + 210 * puff),
                    66 * (1 - puff),
                    66 * (1 - puff),
                    0,
                    False,
                    24,
                ),
                PAPER,
                6,
            )
    if merged and k < 2 and since < 3.3:
        _bubble(sh, top + 45j, ("HM.", "AHA.")[k], 1, t, top - 30j)
    # the booth
    for x in (0, 908):
        sh.fill([x + 0j, x + 172 + 0j, x + 172 + 1080j, x + 1080j], PAPER)
        for i in range(5):
            if i % 2 == 0:
                sh.fill(
                    [
                        x + 34.4 * i + 5,
                        x + 34.4 * (i + 1) + 5,
                        x + 34.4 * (i + 1) + 5 + 1080j,
                        x + 34.4 * i + 5 + 1080j,
                    ],
                    RED,
                )
            sh.line([x + 34.4 * i, x + 34.4 * i + 1080j], 5, INK)
    sh.line([172 + 0j, 172 + 1080j], 9, INK), sh.line([908 + 0j, 908 + 1080j], 9, INK)
    z = np.array([-10 + 905j, 1090 + 905j, 1090 + 1090j, -10 + 1090j])
    _ink(sh, z, BLUE, 9)
    for i in range(9):  # scallops
        q = 60 + 120 * i + 905j
        _ink(
            sh,
            np.concatenate(
                [
                    q + 60 * np.exp(1j * np.linspace(np.pi, 2 * np.pi, 20)),
                    [q + 60 + 26j, q - 60 + 26j],
                ]
            ),
            OCHRE if i % 2 else RED,
            7,
        )
    _ink(
        sh,
        loop(
            [
                190 + 1000j,
                300 + 1052j,
                540 + 1062j,
                780 + 1052j,
                890 + 1000j,
                780 + 950j,
                540 + 940j,
                300 + 950j,
            ],
            80,
        ),
        PAPER,
        9,
    )
    sh.text("DIALEKTIK", 540 + 976j, 72, INK, 1, 0, "DejaVu Serif")
    for joints, up, _ in bobs(st, f):
        sh.line(joints, 7, INK)
        _ink(sh, oval(joints[-1], 18, 18, 0, False, 20), OCHRE, 6, 2 - 2j)
        for m in (-1, 0, 1):
            sh.line([joints[-1] - 16 * up, joints[-1] - 46 * up + 13 * m], 6, RED)
    # below the shelf one sees who is behind it
    sh.fill([177 + 0j, 903 + 0j, 903 + SHELF * 1j, 177 + SHELF * 1j], col("#3b2b3d"))
    for i in range(15):
        sh.line([177 + 52 * i + 0j, 177 + 52 * i + 1j * SHELF], 4, INK, 0.6)
    h = st.Z(st.node[s.hero, f])
    lift = 12 * a - 12 * b
    for q, m, c in (
        (base, -1, FACES[0][0]),
        (r - 90 * close if not merged else r - 60, 1, FACES[min(k + 1, 3)][0]),
    ):
        q = q.real + SHELF * 1j - 8j
        arm = curve([h + 150 * m - 165j, h + 225 * m - 20j, q], 20)
        sh.tape(arm, np.linspace(88, 62, 20), INK)
        sh.tape(arm, np.linspace(70, 45, 20), col("#6b4a34"))

    if t > ROUNDS[2]:  # two hands are not enough any more
        for m in (-1, 1):
            q = 540 + m * (90 + 60 * np.sin(5 * t + m)) + SHELF * 1j
            z = curve([h + 110 * m - 190j, h + (175 + 30 * np.sin(6 * t)) * m - 40j, q], 20)
            sh.tape(z, np.linspace(70, 50, 20), INK), sh.tape(
                z, np.linspace(54, 34, 20), col("#6b4a34")
            )
    look = 0.9 * np.exp(1j * (0.6 if a > b else 2.5)) if t < BRAWL else 0.9 * np.exp(1j * 5 * t)
    strain = float(np.clip((t - BRAWL + 0.3) * 2, 0, 1)) or 0.7 * (0.5 < since < MERGE)
    _hegel(sh, h + 8j, 112, _tilt(st, s.hero, f) + 0.0045 * lift, t, look, strain)
    _ink(
        sh,
        np.array(
            [
                150 + (SHELF - 18) * 1j,
                930 + (SHELF - 18) * 1j,
                930 + (SHELF + 22) * 1j,
                150 + (SHELF + 22) * 1j,
            ]
        ),
        OCHRE,
        9,
    )

    turned = float(np.clip((t - FLIP) / 1.1, 0, 1))
    if turned > 0:  # and now it is Hegel who stands on his head
        ease = turned * turned * (3 - 2 * turned)
        rock = (
            7 * np.exp(-2.6 * max(0.0, t - FLIP - 1.1)) * np.sin(9 * (t - FLIP - 1.1))
            if turned == 1
            else 0
        )
        im = Image.fromarray(sh.im[..., :3])
        small = 1 - 0.27 * np.sin(np.pi * ease)
        a = np.radians(180 * ease + rock)
        c, d = np.cos(a) / small, np.sin(a) / small
        m = (c, d, 540 - 540 * (c + d), -d, c, 540 - 540 * (c - d))
        back = tuple(int(v * 255) for v in col("#3b2b3d"))
        sh.im[..., :3] = np.asarray(
            im.transform((W, W), Image.AFFINE, m, Image.BILINEAR, fillcolor=back)
        )
        for j in range(26):  # whatever was not nailed down
            v = t - FLIP - 0.35 - 0.055 * j
            if v > 0:
                q = 60 + (j * 397 % 960) + 40 * v * np.sin(j) + 1j * (1130 - 420 * v * v - 90 * v)
                if q.imag > -80:
                    if j % 5 == 0:
                        _head(sh, q, 46, j // 5 % 4, 1, t + j, 1.0)
                    else:
                        _prop(sh, q, 34, 4 * v + j, j % 4)
    if t > DUSK + 0.6:  # only now
        u = (t - DUSK - 0.6) / 2.8
        _owl(sh, 1130 - 700 * min(u, 1.2) + (520 + 130 * np.sin(2.6 * u + 0.4)) * 1j, 92, t)


def finish():
    fibre = noise(6, 0.7)
    worn = np.clip(noise(8, 1.2, 9) - 1.5, 0, 1).astype(np.float32)[..., None] * 0.5
    k = (1 + 0.035 * fibre).astype(np.float32)[..., None]

    def done(im):
        v = im.astype(np.float32) / 255 * k
        return _byte(v + (PAPER.astype(np.float32) - v) * worn)

    return done
