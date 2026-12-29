"""Everything is number, except beans: those he would not touch, nor cross a field of them, and now they are
out of their pods and after him. The strings of 12, 9, 8 and 6 go wild. An Etruscan fresco."""

import numpy as np

from artists import Sheet, bobs, craquelure, loop, noise, oval, _byte
from bouncing import tumble
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

LIME, RED, INK = col("#ead9b4"), col("#a63c22"), col("#2a1a14")
OCHRE, SEA, LEAF, SKIN = col("#d99a35"), col("#3f7f86"), col("#6f8443"), col("#bd6240")
LONG = (4.3, 3.225, 2.867, 2.15)  # 12 : 9 : 8 : 6
PODS = (-4.4, -2.9, -1.45, 0.0)


def motion(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.strings = []
    for i, long in enumerate(LONG):
        y = 2.35 - 0.42 * i
        line = [s.node((0.75 + long * u, y), 0.08, 0.06) for u in np.linspace(0, 1, 9)]
        for q in (line[0], line[-1]):
            s.drive[q] = ((0, 0), (1, 1), (0, 0))
        for j, q in enumerate(line[1:-1], 1):
            s.vel[q] = (0, rng.uniform(5, 7) * np.sin(np.pi * j * (1 + i) / 8))
        for a, b in zip(line, line[1:]):
            s.edge(a, b, 90 * k, "string")
        s.strings.append(line)
    s.hero = s.node((0, 0.0), 0.4, 2.0)
    _home(s, s.hero, 9)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), 1.4)
    for x in PODS:
        top = s.node((x, 4.25), 0.1)
        s.drive[top] = _sway(rng, 0.25, 0.06, 0.6, 1.0)
        s.pendulum(
            top,
            rng.uniform(0.75, 1.0),
            rng.uniform(1.4, 2.6) * rng.choice((-1, 1)),
            (0.16, 0.3),
            1.5,
        )
    s.seed = int(rng.integers(1 << 30))
    return s


def _way(t):
    """He runs to one end of the wall, then to the other, and jumps when it gets too close."""
    x = 540 + 340 * np.sin(1.15 * t + 0.35 * np.sin(0.9 * t) - 1.2)
    return x + 1j * (455 + 130 * max(0.0, np.sin(2.7 * t)) ** 2)


def ground(st):
    sh = Sheet(_byte(LIME * (1 + 0.05 * noise(1, 1.2) + 0.05 * noise(2, 60))[..., None]))
    for y, h, c in (
        (1000, 80, RED),
        (988, 12, INK),
        (968, 12, OCHRE),
        (0, 150, RED),
        (150, 10, INK),
        (166, 14, SEA),
    ):
        sh.fill([1j * y, W + 1j * y, W + 1j * (y + h), 1j * (y + h)], c)
    for k in range(13):  # waves along the foot of the wall
        q = 84 * k + 30 + 40j
        a = np.linspace(0, 1.75 * np.pi, 30)
        sh.tape(
            q + 30 + 34j + (34 - 4.4 * a) * np.exp(1j * (np.pi - a)), np.linspace(13, 6, 30), LIME
        )
        sh.line([q - 34 + 8j, q + 50 + 8j], 13, LIME)
    for k in range(28):
        sh.dot(20 + 40 * k + 1040j, 13, (LIME, OCHRE)[k % 2])
    for x, tall in ((60, 620), (560, 470)):  # little trees, as in the tombs of Tarquinia
        stem = curve([x + 180j, x + 18 + 1j * (tall * 0.6), x - 6 + 1j * tall], 40)
        sh.line(stem, 7, INK)
        for i in range(6, 40, 4):
            for m in (-1, 1):
                q = stem[i] + 30 * np.exp(1j * (np.pi / 2 - 0.9 * m))
                sh.fill(oval(q, 27, 10, np.pi / 2 - 0.9 * m), LEAF)
    r = np.random.default_rng(st.s.seed)
    st.size = r.uniform(34, 56, 17)
    at = r.uniform(80, 1000, 17) + 1j * r.uniform(260, 900, 17)
    st.bean, st.turn = tumble(
        r, at, 0.86 * st.size, (0, W, 172, 965), st.T, lure=lambda t: (_way(t) - 60j, 88), pull=420
    )
    return sh.image


def _paint(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if v[0] - v[2] > 0.16 and 0.3 < g < 0.82:
        return SKIN if g > 0.42 else RED * 0.8
    return INK if g < 0.30 else (col("#a79a80") if g < 0.7 else col("#f4ead0"))


def _bean(sh, q, rot, k, r, to, t, legs=True):
    """A broad bean: the shape of a kidney, a black scar, spots, and a mind of its own."""
    e = np.exp(1j * rot) * r / 50
    P = lambda x, y: q + e * (x + 1j * y)
    c = (col("#86a24a"), OCHRE, col("#c4532c"), col("#efe0b8"), col("#7b3a2a"))[k % 5]
    for m in (-1, 1) if legs else ():
        a = 0.7 * np.sin(17 * t + k + 1.6 * m)
        foot = P(20 * m, -34) + 0.62 * r * np.exp(1j * (a - np.pi / 2))
        sh.line([P(20 * m, -26), foot, foot + 0.2 * r], 6, INK)
        hand = P(50 * m, 6) + 0.6 * r * np.exp(1j * (np.pi / 2 - m * (0.8 + a)))
        sh.line([P(44 * m, 4), hand], 6, INK)
    kidney = [(-58, -4), (-46, 34), (-8, 46), (34, 38), (58, 4), (44, -34), (18, -34), (0, -17)]
    sh.fill(loop([P(x, y) for x, y in [*kidney, (-20, -32), (-46, -32)]], 60), c, 1, INK, 6)
    sh.line(curve([P(-13, -19), P(0, -11), P(13, -19)], 8), 9 * r / 50, INK)  # where it grew
    for x, y in ((-34, 26), (30, 26), (2, 36), (44, -12), (-42, -14)):
        sh.dot(P(x, y), 3.4 * r / 50, INK, 0.6)
    d = to - q
    d = d / (abs(d) + 1)
    for m in (-1, 1):
        z = P(18 * m, 12)
        sh.dot(z, 0.23 * r, LIME, 1, 1, 0, INK, 3)
        sh.dot(z + 0.09 * r * d, 0.10 * r, INK)
    sh.line(curve([P(-10, -4), P(0, -7), P(10, -4)], 8), 3.5, INK)


def paint(sh, st, f, t):
    s = st.s
    near = 1.0
    c = _way(t) + 0.5 * (st.Z(st.node[s.hero, f]) - st.Z(st.node[s.hero, 0]))
    side = 1 if (_way(t + 0.02) - _way(t)).real < 0 else -1  # he looks back over his shoulder
    flip = lambda z: c.real + side * (z.real - c.real) + 1j * z.imag
    quake = 7 * np.sin(31 * t) + 6j * np.sin(27 * t)
    # the monochord with four strings
    sh.fill(
        quake
        + loop(
            [
                590 + 560j,
                575 + 730j,
                590 + 900j,
                830 + 890j,
                1060 + 905j,
                1070 + 730j,
                1060 + 560j,
                830 + 570j,
            ],
            80,
        ),
        OCHRE,
        1,
        INK,
        8,
    )
    for i, line in enumerate(s.strings):
        z = st.Z(st.node[line, f])
        y0 = st.Z(st.node[line[0], 0]).imag
        z = quake + z.real + 1j * (y0 + 52 * np.tanh((z.imag - y0) / 52))
        sh.fill([z[-1] - 9 - 24j, z[-1] + 9 - 24j, z[-1] + 26j], RED, 1, INK, 4)
        sh.dot(z[0], 9, INK)
        sh.line(curve(z, 80), 5, INK)
        sh.text(("XII", "IX", "VIII", "VI")[i], z[0] + 2 + 13j, 21, INK, 1, 0, "DejaVu Serif")
    for k in range(0, len(st.size), 2):  # half of them behind him
        _bean(sh, st.bean[f, k], st.turn[f, k], k, st.size[k], c, t)
    # he, in full flight
    run = 15 * t
    hip = c - 205j
    for m in (0, np.pi):
        a = 1.05 * np.sin(run + m)
        knee = hip + 78 * np.exp(1j * (-np.pi / 2 + a))
        foot = knee + 82 * np.exp(1j * (-np.pi / 2 + a - 0.5 - 0.45 * np.cos(run + m)))
        for w, ink in ((40, INK), (29, SKIN)):
            sh.line(flip(np.array([hip, knee, foot, foot + 30])), w, ink)
    hem = [c - 62 - 70j, c + 58 - 66j]
    robe = [
        hem[0],
        hem[1],
        c + 92 - 215j,
        c + 118 + 20 * np.sin(run) - 300j,
        c + 20 - 286j,
        c - 70 - 300j - 20 * np.sin(run),
        c - 104 - 200j,
    ]
    sh.fill(flip(loop(robe, 70)), col("#f4ead0"), 1, INK, 7)
    for k in range(5):
        sh.line(
            curve(
                [
                    c - 40 + 22 * k - 90j,
                    c - 60 + 32 * k - 180j,
                    c - 66 + 36 * k + 8 * np.sin(run + k) - 278j,
                ],
                14,
            ),
            4,
            RED,
        )
    cape = c - 66 - 92j
    sh.fill(
        flip(
            loop(
                [
                    c + 40 - 72j,
                    c - 60 - 72j,
                    cape - 90 - 1j * (40 - 30 * np.sin(run)),
                    cape - 150 - 1j * (90 + 30 * np.sin(run - 1)),
                    cape - 60 - 130j,
                    c - 20 - 130j,
                ],
                60,
            )
        ),
        RED,
        1,
        INK,
        6,
    )
    for m, reach in ((1, 175), (-1, 120)):  # not one step further
        sho = c + 50 * m - 92j
        wave = 60 * np.sin(13 * t + 2 * m)
        hand = sho + reach * m * (0.55 + 0.45 * near) + 1j * (72 + wave)
        elbow = 0.5 * (sho + hand) - 40j
        for w, ink in ((36, INK), (25, SKIN)):
            sh.line(curve([sho, elbow, hand], 14), w, ink)
        for j in range(4):
            sh.line(
                [hand, hand + 34 * np.exp(1j * (np.pi / 2 - m * 0.75 + 0.34 * m * j + 0.1))], 9, INK
            )
        sh.dot(hand, 19, SKIN, 1, 1, 0, INK, 4)
    _sit(
        sh,
        st,
        c,
        92,
        _tilt(st, s.hero, f) + 0.16 * side + 0.08 * np.sin(run),
        t,
        side - 0.35j,
        False,
        _paint,
        1.2,
    )
    for k in range(1, len(st.size), 2):
        _bean(sh, st.bean[f, k], st.turn[f, k], k, st.size[k], c, t)
    for joints, up, k in bobs(st, f):  # the pods, wide open; each keeps two that did not dare
        sh.line(joints, 7, LEAF * 0.7)
        sh.dot(joints[1], 9, LEAF, 1, 1, 0, INK, 3)
        q = joints[-1]
        X = lambda x, y: q + 40 * up * (y - 1j * x)
        for m, c2 in ((-1, LEAF * 0.75), (1, LEAF)):
            pod = [X(0, 1.9), X(0.75 * m, 1.1), X(0.95 * m, -0.6), X(0.25 * m, -2.1), X(0.1 * m, 0)]
            sh.fill(loop(pod, 40), c2, 1, INK, 5)
        for y in (0.75, -0.65):
            _bean(sh, X(0, y), np.angle(up), k + int(y > 0), 27, c, t, False)


def finish():
    crack = craquelure(7, 90, 1.3)[..., None]
    bare = np.clip(2.4 * (noise(5, 34, 9) - 1.75), 0, 1)[..., None]  # where the plaster has gone
    grain = (1 + 0.05 * noise(6, 1.0))[..., None]
    chalk = LIME * 0.93

    def treat(im):
        v = im.astype(np.float32) / 255
        v = v + 0.10 * (chalk - v)
        v = v + (chalk - v) * bare
        return _byte(v * grain * (1 - 0.33 * crack))

    return treat
