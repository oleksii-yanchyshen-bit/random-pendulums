"""Sets that contain sets that contain sets: a mobile. Then the thing is hung on its own lowest hook, for why should a set
not be a member of itself, and everything Frege had built comes down on Russell's head. He puts it up again
with a ceiling above it. Every bar is a pendulum on the end of another; painted tin and wire after
Alexander Calder, who bent portraits like this one out of a single wire."""

import numpy as np

from artists import curve, loop, noise, oval, _byte
from oscillators import network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

WALL, WIRE = col("#f4f0e6"), col("#17171a")
RED, BLUE, YELLOW = col("#e0251b"), col("#1746a8"), col("#f7c815")
SELF, LIFT = 5.2, 8.6  # when it is hung on itself, and when somebody picks it up
ROOF = 5.9j
HEAD = -2.15j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _plan(dice, depth):
    """A plate, or a bar with two things of any kind; with its weight, so that it can be balanced."""
    if depth == 0 or (depth < 3 and dice.random() < 0.10):
        size = dice.uniform(0.22, 0.32) + 0.06 * depth
        return size, 1.6 * size
    a, b = _plan(dice, depth - 1), _plan(dice, depth - 1)
    return (a, b), a[1] + b[1] + 0.3


def _build(dice):
    """A tree of bars. Returns points, springs, the bars and the plates."""
    z, edges, k, bars, plates, wires = [], [], [], [], [], []

    def add(q):
        z.append(q)
        return len(z) - 1

    def tie(a, b, stiff=2600.0):
        edges.append((a, b))
        k.append(stiff)

    def grow(top, plan, depth, wide):
        q, pair = z[top], plan[0]
        left = wide * pair[1][1] / (pair[0][1] + pair[1][1])  # Archimedes
        a, b = add(q - left - 0.10j), add(q + wide - left - 0.10j)
        for x, y in ((top, a), (top, b), (a, b)):
            tie(x, y)
        bars.append((a, top, b, depth))
        for end, thing in ((a, pair[0]), (b, pair[1])):
            drop = add(z[end] - 1j * dice.uniform(0.34, 0.60))
            tie(end, drop)
            wires.append((end, drop))
            if isinstance(thing[0], tuple):
                grow(drop, thing, depth - 1, wide * 0.55)
            else:
                low = add(z[drop] - 1.5j * thing[0])
                tie(drop, low)
                plates.append((drop, low, thing[0], len(plates)))

    root = add(4.9j + 0)
    grow(root, _plan(dice, 4), 4, 5.2)
    return np.array(z), edges, np.array(k), bars, plates, wires, root


def ground(st):
    dice, T = np.random.default_rng(st.s.seed), st.T
    z, edges, k, st.bars, st.plates, st.wires, root = _build(dice)
    st.root = root
    n = len(z)
    low = min((p[1] for p in st.plates), key=lambda i: z[i].imag)
    st.low = low
    mass = np.full(n, 0.10)
    for a, b, size, _ in st.plates:
        mass[b] = 1.6 * size
    v = dice.normal(0, 1.5, n) + 1j * dice.normal(0, 1.0, n)
    kick = dice.uniform(0, 6)

    def force(t, z, v):
        F = np.zeros(n, complex)
        if t < SELF or t > LIFT:  # the hook in the ceiling
            pull = min(1.0, (t - LIFT) / 2.6) if t > LIFT else 1.0
            goal = 4.9j if t < SELF else -2.0j + pull * 6.9j
            F[root] += 900 * (goal - z[root]) - 14 * v[root]
        elif t < SELF + 1.0:  # hung on itself
            F[root] += 160 * (z[low] - z[root])
            F[low] -= 160 * (z[low] - z[root])
        gust = 2.2 * np.sin(1.9 * t + kick + 1.1 * z.real) * np.sin(0.8 * t)
        F += mass * gust
        y = z.imag + 4.75
        F += 1j * np.where(y < 0, -420 * mass * y, 0) - np.where(y < 0, 5 * mass, 0) * v
        d = z - HEAD
        r = abs(d) / 1.72
        F += np.where(r < 1, 260 * mass * (1 - r) * d / np.maximum(abs(d), 0.1), 0)
        x = z.real
        F += np.where(abs(x) > 5.0, -90 * mass * (x - np.sign(x) * 5.0), 0)
        # plates push one another away
        P = z[hang]
        e = P[:, None] - P[None]
        a = abs(e) + np.eye(len(P))
        push = np.where(a < near, 26 * (near - a), 0) * e / a
        F[hang] += push.sum(1)
        return F

    hang = np.array([p[1] for p in st.plates])
    size = np.array([p[2] for p in st.plates])
    near = 1.0 * (size[:, None] + size[None]) * (1 - np.eye(len(size)))
    move = network(T, z, edges, k, None, mass, v, 8.0, 0.22, force=force, steps=60)
    st.move = 540 + 540j + 100 * move
    im = np.ones((W, W, 3)) * WALL * (1 + 0.012 * noise(4, 0.9) + 0.012 * noise(5, 60))[..., None]
    return _byte(im)


LINES = [  # one wire after another; x to the right, y up, the chin at -150
    [(-104, 40), (-112, 96), (-96, 150), (-110, 176), (-84, 214), (-40, 208), (-8, 236), (44, 222), (84, 226), (112, 186), (128, 150), (112, 118), (118, 60)],
    [(-96, 150), (-62, 178), (-20, 166), (26, 186), (70, 172), (104, 128)],
    [(-84, 214), (-66, 188), (-22, 196), (20, 206), (62, 196)],
    [(118, 60), (134, 72), (142, 44), (130, 8), (112, 14)],
    [(-104, 40), (-100, -20), (-84, -78), (-52, -128), (-14, -152), (28, -146), (68, -110), (98, -56), (112, 14)],
    [(-84, 74), (-60, 88), (-24, 72)],
    [(20, 74), (56, 92), (90, 74)],
    [(-22, 74), (-26, 40), (-38, 2), (-44, -20), (-24, -32), (2, -26), (6, -14)],
    [(-48, -74), (-24, -66), (-8, -72), (14, -66), (44, -76)],
    [(-30, -86), (-4, -92), (24, -86)],
    [(-50, -28), (-66, -52), (-62, -84)],
    [(26, -24), (54, -52), (54, -88)],
    [(-46, 112), (0, 118), (48, 112)],
    [(-36, 130), (0, 136), (42, 130)],
    [(-60, -128), (-66, -172), (-24, -196), (0, -176), (26, -196), (76, -170), (72, -112)],
    [(0, -176), (-16, -196), (-26, -262), (0, -292), (28, -262), (14, -196), (0, -176)],
    [(-66, -172), (-150, -206), (-190, -300)],
    [(76, -170), (156, -206), (194, -300)],
]  # fmt: skip


def _wire(sh, z, w=8):
    sh.line(z, w, WIRE)


def _him(sh, q, k, t, shock, look):
    """Bent out of wire, and wire trembles."""
    e = k * np.exp(1j * (0.05 * np.sin(1.3 * t) + 0.12 * shock * np.sin(17 * t)))

    def P(v):
        z = np.array([x + 1j * y for x, y in v])
        z = z + (1.2 + 9 * shock) * np.exp(1j * (z.real / 23 + 7 * t)) * np.sin(
            z.imag / 31 + 11 * t
        )
        up = np.maximum(z.imag - 100, 0)  # the hair stands up
        return q + e * (z + 1j * 0.6 * shock * up)

    for v in LINES:
        _wire(sh, curve(P(v), 12 * len(v)), 8)
    for x in (-54, 56):  # eyes: a coil each
        a = np.linspace(0, 5.2 * np.pi, 60)
        c = P([(x, 50)])[0]
        wide = 1 + 0.6 * shock
        sh.line(
            c
            + k
            * wide
            * (
                21 * np.cos(np.linspace(0, 2 * np.pi, 40))
                + 12j * np.sin(np.linspace(0, 2 * np.pi, 40))
            ),
            7,
            WIRE,
        )
        sh.line(c + 7 * k * look + 0.55 * k * a * 0.62 * np.exp(1j * a), 5, WIRE)
    # the pipe
    puff = P([(36, -80), (82, -100), (120, -112)])
    _wire(sh, puff, 11)
    b = P([(120, -112), (112, -84), (160, -84), (156, -116), (138, -128), (120, -112)])
    sh.fill(b, RED, 1, WIRE, 8)
    m = np.linspace(0, 1, 60)
    smoke = (
        (b[1] + b[2]) / 2 + (60 + 130j) * m + (6 + 22 * m) * np.sin(9 * m - 4 * t) * np.exp(0.2j)
    )
    sh.line(smoke, 5, WIRE)


def _plate(sh, a, b, size, k):
    """Painted tin, and most of it holds a smaller plate."""
    c = (RED, WIRE, YELLOW, BLUE, RED, WIRE, BLUE)[k % 7]
    d = b - a
    e = 100 * size * d / max(abs(d), 1)
    m = a + e * 1.0
    kind = k % 4
    P = lambda *v: [m + e * (x + 1j * y) for x, y in v]
    if kind == 0:
        z = oval(m, 100 * size, 82 * size, np.angle(e))
    elif kind == 1:
        z = loop(
            P((-1.0, 0), (-0.4, 0.62), (0.5, 0.72), (1.25, 0.05), (0.45, -0.42), (-0.4, -0.55)), 40
        )
    elif kind == 2:
        z = loop(
            P((-1.0, 0), (0.1, 0.42), (1.2, 0.95), (0.85, 0.0), (1.1, -0.85), (0.1, -0.42)), 50
        )
    else:
        z = loop(P((-1.0, 0.1), (0.2, 0.95), (0.95, 0.45), (0.95, -0.45), (0.2, -0.95)), 40)
    sh.fill(z, c, 1, WIRE, 4)
    if k % 3 != 1:
        inner = WALL if k % 2 else (YELLOW if c is not YELLOW else RED)
        sh.dot(m + 0.10 * e, 34 * size, inner)
        sh.dot(m + 0.10 * e, 13 * size, WIRE)


def paint(sh, st, f, t):
    z = st.move[f]
    fallen = SELF + 0.4 < t < LIFT + 0.6
    since = t - SELF - 0.9
    shock = float(np.clip(np.exp(-0.55 * since) * (since > 0), 0, 1)) * (t < LIFT + 2)
    shade = -26 + 0j - 30j  # one flat shadow on the wall
    grey = col("#dcd6c8")
    for a, m, b, _ in st.bars:
        sh.line(np.array([z[a], z[m], z[b]]) + shade, 7, grey)
    for a, b, size, k in st.plates:
        sh.dot((z[a] + 0.5 * (z[b] - z[a])) + shade, 84 * size, grey)
    q = 540 + 326j
    sh.line([1j * 60, W + 60j], 9, WIRE)
    look = np.exp(1j * (np.pi / 2 + 0.9 * np.sin(1.4 * t))) if not fallen else np.exp(1j * 9 * t)
    _him(sh, q, 0.98, t, shock, look)
    if t < SELF or t > LIFT:
        roof = z[st.root].real + 1j * 1090
        sh.line([roof, z[st.root]], 6, WIRE)
    elif t < SELF + 1.0:  # it hangs on itself
        bow = curve([z[st.root], z[st.root] + 260 + 60j, z[st.low] + 240 - 60j, z[st.low]], 40)
        sh.line(bow, 7, RED)
    for a, b in st.wires:
        sh.line([z[a], z[b]], 4, WIRE)
    for a, m, b, depth in st.bars:
        z0, z1, z2 = z[a], z[m], z[b]
        sh.line(curve([z0, z1 - 0.18 * (2 * z1 - z0 - z2) / 2, z2], 18), 6 + 1.4 * depth, WIRE)
        for v in (z0, z1, z2):
            sh.dot(v, 7 + depth, WIRE)
    for a, b, size, k in st.plates:
        _plate(sh, z[a], z[b], size, k)
