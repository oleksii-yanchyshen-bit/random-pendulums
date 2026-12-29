"""Strings may end, but only on a brane, said Polchinski; and later, with three others, that whoever falls into an old
black hole burns up at the edge. Both at once: the horizon is a brane, thirty-six open strings stand on it by
both ends and thrash like flames. An astronaut has read that he would notice nothing. All of it is
laid in wool, thread beside thread, as the Huichol of Mexico do it: a picture out of nothing but strings.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from artists import curve, loop, noise, oval, _byte
from oscillators import network, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

YARN = [
    col(c)
    for c in (
        "#15131f", "#f7efe0", "#e4262c", "#f58a1f", "#ffd23c", "#e83e94",
        "#1d9fd8", "#19378f", "#2ba84a", "#f0b088", "#8a4b25", "#7a35a8",
    )
]  # fmt: skip
BLACK, WHITE, RED, ORANGE, YELLOW, PINK, SKY, BLUE, GREEN, SKIN, BROWN, VIOLET = YARN
HOLE, R, N = 540 + 545j, 262, 72
L1, L2 = 92, 84
FALL = (2.2, 6.2, 10.2)  # when the astronaut tries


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
    dice, T = np.random.default_rng(st.s.seed), st.T
    a = dice.uniform(-2.2, 2.2, (2, N))
    # for them "down" is outwards, away from the horizon
    st.flame = swarm(T, a, dice.uniform(-4, 4, (2, N)), (L1 / 100, L2 / 100), 7.0, 0.015, 1.0)
    st.free = []
    for k, q in enumerate((112 + 150j, 960 + 130j, 120 + 950j, 950 + 965j)):  # closed strings
        m = 16
        w = np.exp(2j * np.pi * np.arange(m) / m)
        z = 62 * w * (1 + 0.35 * dice.normal(0, 1, m))
        near = [(i, (i + 1) % m) for i in range(m)] + [(i, (i + 2) % m) for i in range(m)]
        v = 260 * (dice.normal(0, 1, m) + 1j * dice.normal(0, 1, m))
        rest = abs(w[0] - w[1]) * 62, abs(w[0] - w[2]) * 62
        move = network(
            T, z, near, [420.0] * m + [30.0] * m, [rest[0]] * m + [rest[1]] * m, 1.0, v, 0.0, 0.05,
            force=lambda t, z, v: -9.0 * z, steps=24,
        )  # fmt: skip
        st.free.append(q + move)
    st.wool = (0.10 * noise(4, 1.0) + 0.05 * noise(5, 3)).astype(np.float32)
    return _byte(np.ones((W, W, 3)) * BLUE)


def _yarn(sh, z, w, c):
    sh.line(z, w + 13, BLACK)
    sh.line(z, w, c)


def _him(sh, q, k, t, rot):
    """Hat, red shirt, a wide smile and a square jaw."""
    e = k * np.exp(1j * rot)
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 80)
    sh.fill(
        c((-150, -210), (-140, -148), (-60, -112), (60, -112), (140, -148), (150, -210)),
        RED,
        1,
        BLACK,
        9,
    )
    for m in (-1, 1):
        sh.fill(P((8 * m, -128), (64 * m, -96), (84 * m, -132), (44 * m, -170)), RED, 1, BLACK, 8)
    sh.fill(P((-36, -110), (36, -110), (0, -160)), SKIN, 1, BLACK, 7)
    for m in (-1, 1):
        sh.fill(oval(P((92 * m, 8))[0], 17 * k, 28 * k), SKIN, 1, BLACK, 8)
    sh.fill(
        c(
            (-86, 60),
            (-88, 0),
            (-80, -56),
            (-46, -100),
            (0, -112),
            (46, -100),
            (80, -56),
            (88, 0),
            (86, 60),
        ),
        SKIN,
        1,
        BLACK,
        9,
    )
    for m in (-1, 1):  # short dark hair under the hat, cheeks
        sh.fill(P((70 * m, 66), (90 * m, 62), (90 * m, 14), (76 * m, 30)), BROWN)
        sh.fill(oval(P((54 * m, -26))[0], 19 * k, 15 * k), PINK)
        sh.line(curve(P((20 * m, 38), (42 * m, 46), (62 * m, 36)), 12), 10 * k, BROWN)
        z = P((40 * m, 14))[0]
        sh.fill(oval(z, 20 * k, 13 * k, rot), WHITE, 1, BLACK, 6)
        look = 5 * np.exp(1j * (1.9 * t))
        sh.dot(z + look, 9 * k, BLACK)
    sh.line(curve(P((-9, 8), (-20, -24), (0, -32), (20, -24)), 20), 8 * k, BLACK)
    wide = 1 + 0.10 * np.sin(3 * t)
    sh.fill(
        c((-50 * wide, -48), (0, -56), (50 * wide, -48), (28, -84), (-28, -84)), WHITE, 1, BLACK, 8
    )
    # the hat
    sh.fill(
        c((-172, 78), (-120, 50), (0, 44), (120, 50), (172, 78), (110, 86), (0, 82), (-110, 86)),
        BROWN,
        1,
        BLACK,
        9,
    )
    sh.fill(
        c(
            (-88, 74),
            (-84, 140),
            (-56, 176),
            (-14, 158),
            (0, 150),
            (14, 158),
            (56, 176),
            (84, 140),
            (88, 74),
        ),
        BROWN,
        1,
        BLACK,
        9,
    )
    sh.line(curve(P((-88, 84), (0, 74), (88, 84)), 16), 17 * k, YELLOW)


def _astronaut(sh, q, rot, burnt, t, k=0.9):
    e = k * np.exp(1j * rot)
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    limb = 26 * np.sin(9 * t)
    arms = [
        ((30, 22), (66, 40 + limb)),
        ((-30, 22), (-66, 40 - limb)),
        ((16, -30), (30, -78 + 0.4 * limb)),
        ((-16, -30), (-30, -78 - 0.4 * limb)),
    ]
    if burnt:
        sh.fill(oval(q, 92 * k, 108 * k, rot), BLACK)
        for a, b in arms:
            _yarn(sh, P(a, b), 11 * k, WHITE)
        sh.line(P((0, 34), (0, -34)), 12 * k, WHITE)
        for y in (18, 0, -18):
            sh.line(P((-24, y), (24, y)), 9 * k, WHITE)
        sh.dot(P((0, 58))[0], 30 * k, WHITE)
        for m in (-1, 1):
            sh.dot(P((12 * m, 60))[0], 9 * k, RED)
        sh.line(P((-12, 42), (12, 42)), 6 * k, BLACK)
        return
    for a, b in arms:
        _yarn(sh, P(a, b), 20 * k, WHITE)
    sh.fill(loop(P((-34, 34), (34, 34), (30, -36), (-30, -36)), 40), WHITE, 1, BLACK, 8)
    sh.fill(P((-16, 14), (16, 14), (16, -8), (-16, -8)), GREEN)
    sh.dot(P((0, 60))[0], 40 * k, WHITE, 1, 1, 0, BLACK, 8)
    sh.fill(oval(P((4, 60))[0], 27 * k, 22 * k, rot), SKY)
    for m in (-1, 1):
        sh.dot(P((4 + 10 * m, 62))[0], 5 * k, BLACK)


def paint(sh, st, f, t):
    for k in range(5):  # rings of sky
        sh.dot(HOLE, 760 - 78 * k, (VIOLET, BLUE)[k % 2])
    dice = np.random.default_rng(7)
    for k in range(26):
        q = dice.uniform(20, 1060) + 1j * dice.uniform(20, 1060)
        if abs(q - HOLE) > R + 215:
            for m in range(3):
                d = 15 * np.exp(1j * (m * np.pi / 3 + 0.4 * t * (-1) ** k))
                sh.line([q - d, q + d], 7, (YELLOW, WHITE, PINK)[k % 3])
    for k, z in enumerate(st.free):
        ring = curve(np.append(z[f], z[f, 0]), 90)
        _yarn(sh, ring, 17, (GREEN, YELLOW, SKY, PINK)[k])
    who = next((k for k, at in enumerate(FALL) if at <= t < at + 3.6), None)
    man = None
    if who is not None:
        u = t - FALL[who]
        way = np.exp(1j * (0.72, 2.45, 1.45)[who])
        far, edge = 640, R + 150
        if u < 1.5:
            man = HOLE + way * (far + (edge - far) * (u / 1.5) ** 1.7), 1.6 * u, False
        elif u < 1.95:
            man = (
                HOLE + way * (edge + 10 * np.sin(60 * u)),
                2.4 + 0.3 * np.sin(50 * u),
                int(u * 14) % 2 == 0,
            )
        else:
            man = HOLE + way * (edge + 420 * (u - 1.95) ** 1.1), 2.4 + 5 * (u - 1.95), True
    # open strings: both ends on the brane
    out = np.exp(1j * (2 * np.pi * np.arange(N) / N + 0.05 * np.sin(0.7 * t)))
    a = st.flame[f]
    base = HOLE + R * out
    one = base + L1 * out * np.exp(1j * a[0])
    two = one + L2 * out * np.exp(1j * a[1])
    shades = (RED, ORANGE, YELLOW, PINK)
    for part in (1, 0):
        for k in range(part, N // 2, 2):
            i, j = 2 * k, 2 * k + 1
            z = curve([base[i], one[i], two[i], (two[i] + two[j]) / 2, two[j], one[j], base[j]], 60)
            _yarn(sh, z, 15, shades[(k // 2) % 4])
    if man:
        if man[2] or t - FALL[who] > 1.5:
            for m in range(9):
                d = np.exp(1j * (m * 2 * np.pi / 9 + t))
                sh.line([man[0] + 105 * d, man[0] + 150 * d], 12, YELLOW)
        _astronaut(sh, man[0], man[1], man[2], t)
    sh.dot(HOLE, R + 16, BLACK)
    sh.dot(HOLE, R + 4, SKY)
    sh.dot(HOLE, R - 16, BLACK)
    for z in base:  # pegs that hold the ends
        sh.dot(z, 13, WHITE, 1, 1, 0, BLACK, 6)
    hit = 0.0
    if who is not None and t - FALL[who] > 1.5:
        hit = np.exp(-3 * (t - FALL[who] - 1.5))
    _him(
        sh,
        HOLE + 6 - 22j + 9j * np.sin(2.3 * t),
        1.17,
        t,
        0.06 * np.sin(1.7 * t) + 0.10 * hit * np.sin(26 * t),
    )
    # every colour is laid in thread along its own outline
    im = sh.im[..., :3].astype(np.float32) / 255
    best, who_ = np.full((W, W), 9.0, np.float32), np.zeros((W, W), np.uint8)
    for k, c in enumerate(YARN):
        d = ((im - c.astype(np.float32)) ** 2).sum(-1)
        less = d < best
        best[less], who_[less] = d[less], k
    rim = np.zeros((W, W), bool)
    rim[:, 1:] |= who_[:, 1:] != who_[:, :-1]
    rim[1:] |= who_[1:] != who_[:-1]
    d = distance_transform_edt(~rim).astype(np.float32)
    d = gaussian_filter(d, 1.0)
    thread = np.abs(np.sin(np.pi * d / 8.5)) ** 0.6
    out = np.array(YARN, np.float32)[who_] * (0.56 + 0.50 * thread + st.wool)[..., None]
    sh.im[..., :3] = _byte(out + 0.035)
