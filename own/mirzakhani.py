"""Cut any surface along closed curves and it falls into pairs of pants; that is what mathematicians call them, and
Mirzakhani learnt to count surfaces by it. On the line two dozen pairs hang out to dry, every leg a double
pendulum. Two of them jump down, sew themselves together, and off runs a surface with two holes.
Her daughter, who thought that her mother painted for a living, has drawn it all in wax crayon."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, WAX = col("#fdfaf0"), col("#2a2a36")
INKS = [
    col(c) for c in ("#ef4058", "#2a8fdc", "#35a853", "#f9b72b", "#8d55c9", "#f47a28", "#ec6fb0")
]
SKIN, HAIR, SHIRT = col("#f4bd93"), col("#4a2f22"), col("#2f6f9c")
ROWS = ((985, 9), (815, 8), (645, 7))  # height of a line, pairs on it
JUMP = (2.2, 4.4, 6.6, 8.8, 10.8)
PLACES = (215 + 425j, 560 + 455j, 890 + 430j, 390 + 300j, 735 + 318j)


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
    st.lines, st.pants = [], []
    for y, n in ROWS:  # the washing line is a net of springs, and it is windy
        m = 2 * n + 1
        z = np.linspace(-20, W + 20, m) + 1j * (y - 34 * np.sin(np.pi * np.linspace(0, 1, m)))
        phase = dice.uniform(0, 6)

        def wind(t, z, v, phase=phase):
            return (
                420 * np.sin(2.3 * t + phase + z.real / 170) * (1j + 0.4) * np.sin(0.9 * t + phase)
            )

        move = network(
            T, z, [(i, i + 1) for i in range(m - 1)], 260.0, None, 1.0,
            dice.normal(0, 60, m) + 1j * dice.normal(0, 130, m), 0.0, 0.25, (0, m - 1),
            force=lambda t, q, v: wind(t, q, v) - 16 * (q - z), steps=24,
        )  # fmt: skip
        st.lines.append(move)
        for k in range(n):
            st.pants.append((move[:, 2 * k + 1], len(st.pants)))
    hook = np.stack([p[0] for p in st.pants], 1)
    n = hook.shape[1]
    legs = np.concatenate([hook - 19 - 62j, hook + 19 - 62j], 1)
    gust = (
        16 * np.sin(2.1 * np.arange(T) / 24)[:, None] + 9 * np.sin(5.3 * np.arange(T) / 24)[:, None]
    )
    b = np.stack([dice.uniform(-1.9, 1.9, 2 * n), dice.uniform(-2.4, 2.4, 2 * n)])
    st.legs = dangle(
        legs, b, (54, 50), dice.uniform(-4, 4, b.shape), g=7.0, drag=0.03, px=60, extra=gust
    )
    pick = dice.permutation(n)[: 2 * len(JUMP)]
    st.pairs = [(int(a), int(b)) for a, b in pick.reshape(-1, 2)]
    # the surfaces run about on double pendulums
    t = np.arange(T) / 24
    st.walk = np.stack(
        [
            q
            + 62 * np.sin((0.9 + 0.13 * k) * t + 2 * k)
            + 1j * (30 * abs(np.sin((3.1 + 0.2 * k) * t + k)))
            for k, q in enumerate(PLACES)
        ],
        1,
    )
    top = np.concatenate([st.walk + x - 48j for x in (-92, -46, 0, 46, 92)], 1)
    b = np.stack([dice.uniform(-2.0, 2.0, top.shape[1]), dice.uniform(-2.6, 2.6, top.shape[1])])
    st.feet = dangle(top, b, (46, 44), dice.uniform(-6, 6, b.shape), g=7.0, drag=0.01, px=60)
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    x = np.linspace(-20, W + 20, 200)  # sky and grass, scribbled as one does
    for k in range(9):
        sh.line(x + 1j * (1062 - 9 * k + 9 * np.sin(x / 26 + k)), 11, INKS[1], 0.45)
    for k in range(240):
        u = dice.uniform(-10, W + 10)
        v = dice.uniform(0, 250)
        sh.line(
            [u + 1j * v, u + dice.uniform(-14, 14) + 1j * (v + dice.uniform(26, 58))],
            8,
            INKS[2],
            0.75,
        )
    q = 968 + 975j  # the sun has a face, naturally
    for a in np.arange(0, 2 * np.pi, np.pi / 8):
        sh.line(
            [q + 82 * np.exp(1j * a), q + (118 + 16 * (int(a * 8 / np.pi) % 2)) * np.exp(1j * a)],
            12,
            INKS[3],
        )
    sh.dot(q, 68, INKS[3])
    for m in (-1, 1):
        sh.dot(q + 22 * m + 14j, 8, WAX)
    sh.line(q - 2j + 34 * np.exp(1j * np.linspace(np.pi + 0.4, 2 * np.pi - 0.4, 12)), 8, WAX)
    return sh.image


def _pair(sh, q, legs, k, turn=1.0 + 0j, size=1.0, peg=True):
    """A pair of pants; ``legs`` are the joints of its two pendulums, taken from ``q``."""
    c = INKS[k % 7]
    P = lambda x, y: q + size * turn * (x + 1j * y)
    for z in legs:
        w = curve(q + size * turn * np.array([z[0], z[1], z[2]]), 16)
        sh.line(w, 41 * size, WAX, 1, "butt")
        sh.line(w, 28 * size, c, 1, "butt")
        d = (w[-1] - w[-2]) / abs(w[-1] - w[-2])
        sh.fill(
            oval(w[-1], 9 * size, 20 * size, np.angle(d)), PAPER, 1, WAX, 6
        )  # the cuffs are circles
    sh.fill(
        [P(-40, -4), P(40, -4), P(44, -66), P(4, -84), P(-4, -84), P(-44, -66)], c, 1, WAX, 7 * size
    )
    sh.fill(oval(P(0, -4), 41 * size, 11 * size, np.angle(turn)), PAPER, 1, WAX, 6)
    if k % 3 == 0:
        for m in (-1, 1):
            sh.dot(P(20 * m, -44), 7 * size, PAPER)
    elif k % 3 == 1:
        sh.line([P(-36, -34), P(36, -34)], 8 * size, PAPER)
    if peg:
        for m in (-1, 1):
            sh.line([P(30 * m, 14), P(30 * m, -16)], 10, INKS[3])


def _creature(sh, st, f, t, k, age):
    """Two pairs sewn together at the waist and at the cuffs: a surface with two holes."""
    q = st.walk[f, k]
    pop = 1 + 0.35 * np.exp(-3 * age) * np.cos(14 * age)
    a, b = st.pairs[k]
    ca, cb = INKS[a % 7], INKS[b % 7]
    if ca is cb:
        cb = INKS[(b + 3) % 7]
    n = len(PLACES)
    for i in range(5):
        z = st.feet[:, f, i * n + k]
        z = q + pop * (z - q)
        w = curve(z, 14)
        sh.line(w, 15, WAX)
        sh.line(w, 7, ca if i % 2 else cb)
        s = 1 if z[2].real > z[1].real else -1
        sh.line([z[2] - 4 * s, z[2] + 20 * s], 15, WAX)
    r, w = 56 * pop, 40 * pop
    rings = (q - 57 * pop, q + 57 * pop)
    for z in rings:
        sh.line(oval(z, r, r, 0, True), w + 15, WAX)
    for z in rings:
        up = z + r * np.exp(1j * np.linspace(0, np.pi, 40))
        sh.line(up, w, ca)
    for z in rings:
        low = z + r * np.exp(1j * np.linspace(np.pi, 2 * np.pi, 40))
        sh.line(low, w, cb)
    for x in (-113, 0, 113):  # three seams
        for m in range(5):
            u = q + pop * (x - 16 + 8 * m)
            sh.line([u - 7j, u + 7j], 5, WAX)
    # a closed geodesic, and something small that runs along it
    s = 2 * np.pi * np.linspace(0, 1, 90)
    path = q + pop * (113 * np.cos(s) + 1j * 54 * np.sin(2 * s) * 0.98)
    sh.line(path, 5, PAPER)
    i = int(60 * t + 20 * k) % 90
    sh.dot(path[i], 11, PAPER, 1, 1, 0, WAX, 5)
    e = q + pop * (82 + 62j)
    for m in (-1, 1):
        sh.dot(e + 19 * m, 20, PAPER, 1, 1, 0, WAX, 6)
        sh.dot(e + 19 * m + 6 * np.exp(1j * (3 * t + k)), 8, WAX)
    if age < 0.8:
        for v in np.arange(0, 2 * np.pi, np.pi / 6):
            d = np.exp(1j * v)
            sh.line([q + (150 + 90 * age) * d, q + (180 + 130 * age) * d], 10, INKS[3])


def _mother(sh, q, t, look):
    """Drawn by somebody of three: short brown hair brushed over, a long neck, a blue shirt."""
    P = lambda *v: [q + x + 1j * y for x, y in v]
    c = lambda *v: loop(P(*v), 60)
    sh.fill(
        c((-108, -190), (-96, -110), (-34, -78), (34, -78), (96, -110), (108, -190)),
        SHIRT,
        1,
        WAX,
        9,
    )
    sh.fill(P((-19, -50), (19, -50), (22, -98), (0, -130), (-22, -98)), SKIN, 1, WAX, 8)
    for m in (-1, 1):
        sh.fill(
            P((4 * m, -116), (40 * m, -74), (58 * m, -100), (26 * m, -138)), SHIRT * 1.18, 1, WAX, 8
        )
    for y in (-150, -176):
        sh.dot(P((0, y))[0], 5, PAPER)
    for m in (-1, 1):
        sh.dot(P((66 * m, 2))[0], 15, SKIN, 1, 1, 0, WAX, 7)
    sh.fill(
        c((-64, 40), (-65, 0), (-48, -48), (0, -76), (48, -48), (65, 0), (64, 40), (0, 66)),
        SKIN,
        1,
        WAX,
        9,
    )
    sh.fill(
        c((-74, 14), (-84, 54), (-66, 92), (-20, 106), (30, 104), (72, 84), (84, 46), (74, 14), (62, 44), (40, 58), (-4, 50), (-40, 62), (-60, 42)),
        HAIR, 1, WAX, 7,
    )  # fmt: skip
    for k in range(6):  # strokes of the crayon in the hair
        sh.line(
            curve(P((-50 + 14 * k, 62), (-34 + 17 * k, 88 - 2 * k), (-6 + 14 * k, 90 - 5 * k)), 10),
            5,
            col("#7a5238"),
        )
    for m in (-1, 1):
        z = P((27 * m, 10))[0]
        sh.fill(oval(z, 14, 11), PAPER, 1, WAX, 5)
        sh.dot(z + 5 * look, 7, WAX)
        sh.line(curve(P((12 * m, 30), (28 * m, 36), (44 * m, 28)), 8), 7, HAIR)
        for i in range(3):  # lashes
            sh.line(P(((36 + 5 * i) * m, 19 - 3 * i), ((40 + 9 * i) * m, 30 - 5 * i)), 4, WAX)
        sh.dot(P((44 * m, -18))[0], 12, INKS[0], 0.45)
    sh.line(curve(P((2, 8), (8, -12), (-4, -16)), 10), 6, WAX)
    sh.line(
        P((0, -30))[0] + 24 * np.exp(1j * np.linspace(np.pi + 0.5, 2 * np.pi - 0.5, 12)), 8, INKS[0]
    )


def _girl(sh, q, t):
    P = lambda *v: [q + x + 1j * y for x, y in v]
    for m in (-1, 1):
        a = 0.9 * np.sin(4.3 * t + m) * m
        z = P((46 * m, 24))[0]
        sh.line([z, z + 46 * np.exp(1j * (np.pi / 2 - m * (1.5 + 0.5 * a)))], 25, HAIR)
        sh.dot(z, 11, INKS[0])
    sh.fill(P((-24, -40), (24, -40), (62, -150), (-62, -150)), INKS[6], 1, WAX, 8)
    for x, y in ((-20, -96), (18, -86), (0, -126), (-36, -132), (36, -130)):
        sh.dot(P((x, y))[0], 7, INKS[3])
    sh.dot(q, 52, SKIN, 1, 1, 0, WAX, 8)
    sh.fill(
        [
            *(q + 53 * np.exp(1j * np.linspace(0.25, np.pi - 0.25, 20))),
            *P((-30, 18), (0, 28), (30, 18)),
        ],
        HAIR,
    )
    for m in (-1, 1):
        sh.dot(P((18 * m, -2))[0], 7, WAX)
        sh.dot(P((32 * m, -18))[0], 9, INKS[0], 0.5)
    sh.fill(loop(P((-17, -18), (17, -18), (0, -36)), 20), INKS[0], 1, WAX, 5)


def _arm(sh, a, b, c):
    z = curve([a, (a + b) / 2 - 26j, b], 16)
    sh.line(z, 29, WAX)
    sh.line(z, 17, c)
    sh.dot(b, 15, SKIN, 1, 1, 0, WAX, 6)


def paint(sh, st, f, t):
    for move in st.lines:
        sh.line(curve(move[f], 120), 8, WAX)
    n = len(st.pants)
    gone = {}
    for k, pair in enumerate(st.pairs):
        for i, who in enumerate(pair):
            gone[who] = (k, i)
    flying = []
    for hook, k in st.pants:
        q = hook[f]
        legs = [st.legs[:, f, k] - q, st.legs[:, f, n + k] - q]
        if k in gone and t > JUMP[gone[k][0]]:
            u = (t - JUMP[gone[k][0]]) / 1.5
            if u < 1:
                flying.append((u, hook[int(24 * JUMP[gone[k][0]])], legs, k, *gone[k]))
            continue
        _pair(sh, q, legs, k)
    for k in np.argsort([-p.imag for p in PLACES]):
        age = t - JUMP[k] - 1.5
        if age > 0:
            _creature(sh, st, f, t, k, age)
    for u, q, legs, k, pair, i in flying:
        v = u * u * (3 - 2 * u)
        goal = st.walk[f, pair] + (52j if i == 0 else -52j)
        z = q + (goal - q) * v + 1j * 130 * np.sin(np.pi * u)
        _pair(sh, z, legs, k, np.exp(1j * ((2 * np.pi if i == 0 else np.pi) * v)), 1.0, False)
    q = 172 + 196j
    girl = 372 + 142j + 8j * abs(np.sin(5 * t))
    look = np.exp(1j * (0.9 + 0.5 * np.sin(1.1 * t)))
    needle = 305 + 262j + 42 * np.exp(1j * 5.2 * t)
    _mother(sh, q, t, look)
    _arm(sh, q + 74 - 122j, needle, SHIRT)
    w = np.linspace(0, 1, 40)  # needle and thread
    sh.line(needle + 20j + 170 * w + 1j * 60 * np.sin(5 * w + 3 * t) * w, 5, INKS[0])
    sh.line([needle - 12 + 4j, needle + 28 + 34j], 7, WAX)
    _girl(sh, girl, t)
    _arm(sh, girl + 34 - 62j, girl + 92 + 10j + 26j * np.sin(8 * t), INKS[6])
    _arm(sh, girl - 34 - 62j, girl - 78 - 20j - 20j * np.sin(8 * t), INKS[6])


def finish():
    tooth = noise(11, 1.1) + 0.55 * noise(12, 2.4)
    y, x = np.mgrid[0:W, 0:W]
    strokes = 0.7 * np.sin((x + 0.55 * y) / 3.1 + 2.5 * noise(13, 26))
    bare = np.clip((tooth + strokes - 1.15) * 1.3, 0, 0.62).astype(np.float32)[..., None]
    paper = PAPER.astype(np.float32)

    def rub(im):
        v = im.astype(np.float32) / 255
        return _byte(v + (paper - v) * bare)

    return rub
