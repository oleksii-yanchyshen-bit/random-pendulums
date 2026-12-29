"""The Engine weaves algebra as the loom of Jacquard weaves flowers, she wrote. Here the loom is all
pendulums: the punched cards, the bobbins and the weights swing on double ones, and the silk is a net
of springs. There is a mistake in the program, so she comes out with a moustache, and the moustache
comes loose. The bug is unpicked and the loom runs again. Figured silk."""

import numpy as np
from PIL import Image

from scipy.ndimage import map_coordinates, zoom

from artists import K, Sheet, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from oscillators import dangle, membrane
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _sway
from thinkers import _sit

NIGHT, IVORY, GOLD = col("#1b2450"), col("#f3e9d3"), col("#d9a441")
ROSE, LEAF, WOOD, PLUM = col("#c8465f"), col("#4f8f63"), col("#7b4a2b"), col("#7d4a9c")
CELL = 6
X0, X1, Y0, Y1 = 216, 864, 204, 858  # the cloth
MID = 540 + 575j  # her face
NET = 9
TRUE_, LOOSE, OFF = 7.4, 4.9, 7.8


def motion(rng):
    s = Scene(g=9.0, d=0.0, half=5.4)
    for k, x in enumerate(np.linspace(-4.6, 4.6, 8)):  # the punched cards
        top = s.node((x, 5.0), 0.1)
        s.drive[top] = _sway(rng, 0.16, 0.10, 0.6, 1.1)
        s.pendulum(top, 0.75, rng.uniform(0.6, 2.2) * rng.choice((-1, 1)), (0.16, 0.24), 0)
    for a, b in zip(list(s.pend), list(s.pend)[1:]):
        s.edge(a, b, 1.0, "hide")  # the rope between them
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    p = r.uniform(0, 6, 6)

    def pull(t, x, y):
        """The batten beats and somebody tugs at the silk."""
        beat = max(0.0, np.sin(6.4 * t + p[0])) ** 6
        wild = 1.0 + 1.6 * np.exp(-(((t - 6.2) / 1.3) ** 2))
        a = np.sin(2.1 * t + p[1]) * np.sin(np.pi * (x + 0.3 * np.sin(t)))
        b = np.sin(3.3 * t + p[2]) * np.cos(2 * np.pi * y + p[3])
        return wild * (330 * a + 260 * b + 1j * (300 * beat * y - 200 * np.sin(2.7 * t + 5 * x)))

    st.silkmove = membrane(st.T, NET, pull, stiff=60.0, home=16.0, hard=0.01, drag=1.6)
    st.weights, n = [], 11
    # weights hang all round the cloth: hooks as (x, y) from 0 to 1, y up
    bottom = [(x, 0.0) for x in np.linspace(0, 1, n)]
    sides = [(m, y) for m in (0.0, 1.0) for y in (0.26, 0.5, 0.74, 0.98)]
    spots = np.array(bottom + sides)
    move = np.array(
        [
            map_coordinates(q, spots.T[::-1] * (NET - 1), order=1)
            for q in np.concatenate([st.silkmove.real, st.silkmove.imag])
        ]
    )
    move = move[: st.T] + 1j * move[st.T :]
    hook = X0 + (X1 - X0) * spots[:, 0] + 1j * (Y0 + (Y1 - Y0) * spots[:, 1])
    m = len(spots)
    l = np.where(np.arange(m) < n, 58.0, 76.0)
    st.weights = dangle(
        hook + move, r.uniform(-1.6, 1.6, (2, m)), (l, l), r.uniform(-4, 4, (2, m)), 9.0, 0.02, 1.3
    )
    lip = MID - 50j + _at(st, MID, slice(None))
    t = np.arange(st.T) / 24
    lip = np.stack([lip - 9, lip + 9], 1)
    fall = np.clip(t - OFF, 0, None)[:, None]
    lip = lip + 1j * (160 * fall - 900 * fall**2) + np.array([-1, 1]) * 260 * fall
    st.lash = dangle(lip, [[-1.75, 1.75], [-1.5, 1.5]], (52, 56), 0.0, 9.0, 0.02)
    n, m = Y1 - Y0, X1 - X0
    y, x = np.mgrid[0:n, 0:m]
    over = ((x // CELL + 3 * (y // CELL)) % 8 == 0).astype(float)  # satin
    thread = 0.80 + 0.24 * np.sin(np.pi * ((y % CELL) + 0.5) / CELL)
    cross = 0.94 + 0.08 * np.sin(np.pi * ((x % CELL) + 0.5) / CELL)
    silk = thread * cross * (1 - 0.20 * over) * (1 + 0.05 * noise(9, 2)[:n, :m])
    st.silk = silk.astype(np.float32)[..., None]
    im = col("#3b2a22") * (1 + 0.10 * np.sin(_COLS / 9.0 + 3 * noise(2, 40)))[..., None]
    sh = Sheet(_byte(im * (1 + 0.04 * noise(3, 1))[..., None]))
    for x in (16, 1024):  # the frame of the loom
        sh.fill([x, x + 40, x + 40 + 1j * W, x + 1j * W], WOOD, 1, K, 5)
        sh.line([x + 11 + 0j, x + 11 + 1j * W], 4, WOOD * 1.35)
    return sh.image


def _at(st, q, f):
    """How far the silk has moved at the point ``q``."""
    u = (q.real - X0) / (X1 - X0) * (NET - 1)
    v = (q.imag - Y0) / (Y1 - Y0) * (NET - 1)
    i, j = int(np.clip(v, 0, NET - 2)), int(np.clip(u, 0, NET - 2))
    a, b, d = np.clip(v - i, 0, 1), np.clip(u - j, 0, 1), st.silkmove[f]
    low = d[..., i, j] * (1 - b) + d[..., i, j + 1] * b
    return low * (1 - a) + (d[..., i + 1, j] * (1 - b) + d[..., i + 1, j + 1] * b) * a


def _front(t):
    """How far the cloth has got (0 to 1), which program runs, and which way."""
    if t < 4.4:
        return t / 4.4 * 0.80 + 0.20, True, 1
    if t < OFF + 0.5:
        return 1.0, True, 0
    if t < OFF + 1.9:
        return 1.0 - 0.75 * (t - OFF - 0.5) / 1.4, True, -1
    if t < 13.0:
        return 0.25 + 0.75 * (t - OFF - 1.9) / (13.0 - OFF - 1.9), False, 1
    return 1.0, False, 0


def _flower(sh, q, r, c, a):
    for k in range(6):
        sh.dot(q + 0.62 * r * np.exp(1j * (a + np.pi * k / 3)), 0.42 * r, c)
    sh.dot(q, 0.34 * r, GOLD)


def _pattern(st, t, wrong):
    """What the cards say."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT))
    c = MID + 5j
    sh.dot(c - 10j, 232, IVORY, 1, 1.18)
    sh.line(oval(c - 10j, 250, 290, 0, True), 9, GOLD)
    for k in range(26):  # a wreath
        a = 2 * np.pi * k / 26
        q = c - 10j + 250 * np.cos(a) + 290j * np.sin(a)
        if k % 2:
            _flower(sh, q, 36, ROSE if k % 4 == 1 else PLUM, 0.5 * np.sin(2 * t))
        else:
            sh.dot(q, 32, LEAF, 1, 0.45, a + 0.6)
    for x in (268, 812):
        for y in (258, 805):
            _flower(sh, x + 1j * y, 58, ROSE, 0)
    cross = 4.4 < t < OFF
    look = -1.0j + 0.5 * np.sin(5 * t) if cross else 0.7 * np.exp(1j * 1.1 * t)
    q = c - 5j
    _sit(sh, st, q, 128, 0.05 * np.sin(1.7 * t), t, look, True)
    if wrong and t < LOOSE:  # line 7 of the program
        for m in (-1, 1):
            p = (-42j, 32 * m - 34j, 80 * m - 8j, 56 * m - 50j, 26 * m - 56j)
            sh.fill(loop([q + 0.92 * v for v in p], 40), K)
    for k in range(12):  # a hem of flowers
        sh.dot(293 + 45 * k + 222j, 12, GOLD if k % 2 else ROSE)
    return sh.image


def _card(sh, z, up, n, bad):
    X = lambda x, y: z + up * (y - 1j * x)
    c = col("#f2a59a") if bad else col("#e7cf9b")
    sh.fill([X(-50, -34), X(50, -34), X(50, 34), X(-50, 34)], c, 1, K, 5)
    holes = np.random.default_rng(n + 7).random((3, 5)) < 0.55
    for j in range(3):
        for i in range(5):
            if holes[j, i]:
                sh.dot(X(-34 + 17 * i, 19 - 19 * j), 6, K)


def _weight(sh, z, k, t):
    h, one, two = z
    c = (ROSE, LEAF, GOLD, PLUM, IVORY)[k % 5]
    up = (one - two) / (abs(one - two) + 1e-6)
    X = lambda x, y: two + 25 * up * (y - 1j * x)
    sh.line(helix(h, one, 5, 8), 8, K)
    sh.line(helix(h, one, 5, 8), 4, c)
    sh.line([one, two], 8, K)
    sh.line([one, two], 4, c)
    sh.dot(one, 12, GOLD, 1, 1, 0, K, 4)
    for y in (-1.25, 1.25):
        z = [X(-0.9, y - 0.22), X(0.9, y - 0.22), X(0.9, y + 0.22), X(-0.9, y + 0.22)]
        sh.fill(z, WOOD * 1.3, 1, K, 4)
    sh.fill([X(-0.66, -1.05), X(0.66, -1.05), X(0.66, 1.05), X(-0.66, 1.05)], c, 1, K, 4)
    for j in range(5):
        sh.line([X(-0.62, -0.8 + 0.4 * j), X(0.62, -0.62 + 0.4 * j)], 3, c * 0.6)


def paint(sh, st, f, t):
    front, wrong, way = _front(t)
    edge = int(round((front * (Y1 - Y0)) / CELL)) * CELL + Y0
    # first the cloth lies flat ...
    flat = Sheet(0)
    flat.fill([X0, X1, X1 + 1j * Y1, X0 + 1j * Y1], NIGHT * 0.45)
    for k in range(54):  # the warp
        x = X0 + 6 + 12 * k
        y = np.linspace(edge, Y1, 12)
        shake = 5 * np.sin(np.pi * (y - edge) / max(20, Y1 - edge)) * np.sin(31 * t + 1.7 * k)
        flat.line(x + shake * (way != 0) + 1j * y, 3, IVORY if k % 2 else GOLD * 0.8)
    im = _pattern(st, t, wrong)[W - Y1 : W - Y0, X0:X1]
    size = (X1 - X0) // CELL, (Y1 - Y0) // CELL
    small = np.asarray(Image.fromarray(im).resize(size, Image.BOX)).astype(np.float32) / 255
    yarn = [NIGHT, IVORY, GOLD, ROSE, LEAF, PLUM, K, *map(col, ("#eab796", "#8a5a3c", "#c9a9c9"))]
    yarn = np.array(yarn, np.float32)
    pick = ((small[:, :, None] - yarn) ** 2).sum(-1).argmin(-1)
    big = np.repeat(np.repeat(yarn[pick], CELL, 0), CELL, 1) * st.silk
    row = Y1 - edge
    flat.im[W - Y1 + row : W - Y0, X0:X1, :3] = _byte(big[row:])
    for y in (Y0 + 5, Y1 - 5):  # the beams
        flat.line([X0 + 5 + 1j * y, X1 - 5 + 1j * y], 16, K)
        flat.line([X0 + 5 + 1j * y, X1 - 5 + 1j * y], 9, WOOD * 1.5)
    if way:
        u = (3.1 * t) % 2
        q = X0 + 60 + (X1 - X0 - 120) * (u if u < 1 else 2 - u) + 1j * min(edge + 22, Y1 - 24)
        p = (-62, -18 + 19j, 18 + 19j, 62, 18 - 19j, -18 - 19j)
        flat.fill(loop([q + v for v in p], 40), GOLD, 1, K, 5)
        flat.fill(oval(q, 25, 9), ROSE if way > 0 else IVORY)
    # ... and then it moves
    pad = 60
    box = np.s_[W - Y1 - pad : W - Y0 + pad, X0 - pad : X1 + pad]
    h, w = Y1 - Y0 + 2 * pad, X1 - X0 + 2 * pad
    at = np.linspace(-pad, Y1 - Y0 + pad, 24) / (Y1 - Y0) * (NET - 1)
    ax = np.linspace(-pad, X1 - X0 + pad, 24) / (X1 - X0) * (NET - 1)
    d = st.silkmove[f]
    grid = np.meshgrid(at, ax, indexing="ij")
    dx, dy = (map_coordinates(v, grid, order=3, mode="nearest") for v in (d.real, d.imag))
    dx, dy = (zoom(v[::-1], (h / 24, w / 24), order=1)[:h, :w] for v in (dx, dy))
    sx, sy = _COLS[box] - dx, _ROWS[box] + dy
    ix, iy = np.rint(sx).astype(int), np.rint(sy).astype(int)
    on = (ix >= X0) & (ix < X1) & (iy >= W - Y1) & (iy < W - Y0)
    got = flat.im[np.clip(iy, 0, W - 1), np.clip(ix, 0, W - 1), :3]
    part = sh.im[box][..., :3]
    sh.im[box[0], box[1], :3] = np.where(on[..., None], got, part)
    for k in range(st.weights.shape[2]):
        _weight(sh, st.weights[:, f, k], k, t)
    if LOOSE <= t < OFF + 1.6:  # the moustache has a life of its own
        for m in range(2):
            z = curve(list(st.lash[:, f, m]), 26)
            sh.tape(z, 40 * np.sin(np.pi * np.linspace(0.16, 0.97, 26)) ** 0.8 + 3, K)
            tip = z[-1] + 13 * np.exp(1j * (np.linspace(0, 4.4, 14) + 3 * t * (1 - 2 * m)))
            sh.line(tip, 7, K)
    beam = st.Z(st.node[list(st.s.pend), f])
    rope = curve(np.array([-20 + 1050j, *beam, W + 20 + 1050j]), 60)
    sh.line(rope, 26, K)
    sh.line(rope, 16, WOOD * 1.3)
    for x in (0.08, 0.36, 0.64, 0.92):  # the silk hangs on it
        q = X0 + x * (X1 - X0) + 1j * (Y1 + 4)
        q = q + _at(st, q, f)
        z = helix(rope[int(59 * (0.2 + 0.6 * x))] - 8j, q, 9, 15)
        sh.line(z, 11, K)
        sh.line(z, 5, GOLD)
    for joints, up, k in bobs(st, f):  # cards; one of them is wrong
        sh.line(joints, 7, K)
        sh.line(joints, 3, IVORY)
        first = joints[0] - joints[1]
        bad = k == 5 and (wrong and t < OFF + 0.6)
        _card(sh, joints[1], first / abs(first), 2 * k, False)
        _card(sh, joints[2], up, 2 * k + 1, bad)
        if bad and t > LOOSE + 0.5:
            sh.line(oval(joints[2], 78 + 6 * np.sin(12 * t), 62, 0, True), 9, ROSE)
