"""A fly on the ceiling and two numbers that say where it is. The tale is most likely made up,
the coordinates are not. Delft tiles, for he lived among them in Holland."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

GLAZE, PALE, MID, COBALT = col("#f3f5f1"), col("#a9c0dd"), col("#4a74b4"), col("#16357c")
TILE, X0, Y0 = 135.0, 135.0, 405.0  # the corner from which everything is counted


def motion(rng):
    s = Scene(g=8.0, d=0.002, half=5.4)
    top = s.node((0.6, 2.05), 0.1)
    s.drive[top] = ((0.35, 0.12), (0.23, 0.31), (0, 0))
    s.pendulum(
        top, 1.38, rng.choice((-1, 1)) * rng.uniform(2.0, 2.6), (0.12, 0.13), rng.uniform(-2, 2)
    )
    s.hero = s.node((0, -2.62), 0.4, 2.0)
    _home(s, s.hero, 18)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1), 0.2)
    s.posts = []
    for m in (-1, 1):  # the curtains of the bed
        q = s.node((4.55 * m, -2.7), 0.2, 0.5)
        _home(s, q, 7)
        s.vel[q] = (rng.uniform(1, 2), 0)
        s.edge(q, s.hero, 4, "coil")
        s.posts.append(q)
    return s


def _tulip(sh, q, r, turn, c):
    X = lambda x, y: q + r * np.exp(1j * turn) * (x + 1j * y)
    sh.line(curve([X(0, -1), X(0.06, -0.4), X(0, 0.1)], 10), 0.09 * r, c)
    sh.fill(
        loop(
            [
                X(0, 0.05),
                X(0.34, 0.3),
                X(0.36, 0.95),
                X(0.14, 0.62),
                X(0, 1.05),
                X(-0.14, 0.62),
                X(-0.36, 0.95),
                X(-0.34, 0.3),
            ],
            40,
        ),
        c,
    )
    for m in (-1, 1):
        sh.fill(loop([X(0, -0.8), X(0.4 * m, -0.4), X(0.5 * m, 0.05), X(0.14 * m, -0.35)], 24), c)


def ground(st):
    im = GLAZE * (1 + 0.012 * noise(2, 8, 50))[..., None]
    sh = Sheet(_byte(im))
    r = np.random.default_rng(6)
    for i in range(8):
        for j in range(8):
            q = complex((i + 0.5) * TILE, (j + 0.5) * TILE)
            tint = r.uniform(-0.03, 0.03)
            h = TILE / 2 - 2
            sh.fill(
                [q - h - 1j * h, q + h - 1j * h, q + h + 1j * h, q - h + 1j * h],
                np.clip(GLAZE + tint, 0, 1),
            )
            for k in range(4):  # an ox head in every corner
                w = np.exp(1j * (np.pi / 4 + k * np.pi / 2))
                p = q + (h * 1.414 - 6) * w
                for b in (-0.75, 0, 0.75):
                    sh.fill(oval(p - 17 * w * np.exp(1j * b), 14, 5, np.angle(w) + b), MID, 0.75)
            if j >= 3:
                kind = r.integers(0, 4)
                c = PALE
                if kind == 0:
                    _tulip(sh, q - 3j, 34, 0, c)
                elif kind == 1:  # a mill
                    sh.fill([q - 14 - 32j, q + 14 - 32j, q + 8 + 6j, q - 8 + 6j], c)
                    for b in np.arange(4) * np.pi / 2 + 0.5:
                        sh.line([q + 6j, q + 6j + 33 * np.exp(1j * b)], 6, c)
                elif kind == 2:  # a boat
                    sh.fill([q - 32 - 10j, q + 32 - 10j, q + 20 - 26j, q - 20 - 26j], c)
                    sh.fill([q - 2 - 6j, q - 2 + 32j, q - 26 - 6j], c)
                    sh.fill([q + 3 - 6j, q + 3 + 26j, q + 22 - 6j], c)
                else:
                    for b in np.arange(8) * np.pi / 4:
                        sh.fill(oval(q + 18 * np.exp(1j * b), 14, 6, b), c)
    for k in range(9):
        for z in ([k * TILE, k * TILE + W * 1j], [1j * k * TILE, W + 1j * k * TILE]):
            sh.line(z, 4, col("#b9b8ae"))
            sh.line(np.array(z) + 2 - 2j, 1.5, SNOW)
    o = X0 + 1j * Y0
    for end in (W - 40 + 1j * Y0, X0 + 1j * (W - 30)):  # the axes
        sh.line([o, end], 9, COBALT)
        d = (end - o) / abs(end - o)
        sh.fill([end + 26 * d, end + 15j * d, end - 15j * d], COBALT)
    for k in range(1, 7):
        sh.text(
            str(k), X0 + k * TILE - 1j * -10 + 0j + 1j * (Y0 - 46), 26, COBALT, 1, 0, "DejaVu Serif"
        )
        if k < 5:
            sh.text(str(k), X0 - 28 + 1j * (Y0 + k * TILE - 9), 26, COBALT, 1, 0, "DejaVu Serif")
    st.way = st.Z(st.fine[0])
    return sh.image


def paint(sh, st, f, t):
    s, way = st.s, st.way
    joints, up, _ = next(bobs(st, f))
    q = joints[-1]
    i, j = np.floor(q.real / TILE), np.floor(q.imag / TILE)
    if j >= 3:  # the tile that has a visitor
        p = TILE * complex(i, j)
        sh.fill([p, p + TILE, p + TILE * (1 + 1j), p + TILE * 1j], MID, 0.38)
    old = way[max(0, 4 * f - 230) : 4 * f + 1]
    for k in range(0, len(old), 7):
        sh.dot(old[k], 2 + 2.4 * k / 230, COBALT, 0.7)
    fx, fy = q.real + 1j * Y0, X0 + 1j * q.imag
    for a, b in ((fx, q), (fy, q)):  # two springs find it anywhere
        n = max(4, int(abs(a - b) / 24))
        sh.line(helix(a, b, n, 10), 5, COBALT)
        sh.line(helix(a, b, n, 10), 2, PALE)
    x, y = (q.real - X0) / TILE, (q.imag - Y0) / TILE
    for p, name, v, d in ((fx, "x", x, 0 + 0j), (fy, "y", y, 0 + 0j)):
        sh.dot(p, 17, GLAZE, 1, 1, 0, COBALT, 6)
    sh.line(joints, 3, MID)
    sh.dot(joints[0], 9, COBALT)
    sh.dot(joints[1], 6, COBALT)
    v = way[min(4 * f + 4, len(way) - 1)] - way[max(0, 4 * f - 4)]
    e = v / (abs(v) + 1e-6)
    for m in (-1, 1):  # the fly
        w = np.angle(e) + m * (2.35 + 0.5 * np.sin(38 * t))
        sh.fill(oval(q + 25 * np.exp(1j * w), 29, 12, w), GLAZE, 0.85, COBALT, 3)
        for b in (0.9, 1.5, 2.1):
            sh.line([q, q + 27 * e * np.exp(1j * m * b)], 3, COBALT)
        sh.dot(q + 21 * e + 8j * m * e, 8, COBALT)
    sh.fill(oval(q, 24, 15, np.angle(e)), COBALT)
    c = st.Z(st.node[s.hero, f])

    def tone(v):
        g = np.clip(np.dot(v, (0.35, 0.5, 0.15)) * 1.08, 0, 1)
        return np.array(
            [
                np.interp(g, (0, 0.3, 0.62, 0.9), (COBALT[k] * 0.8, COBALT[k], PALE[k], GLAZE[k]))
                for k in range(3)
            ]
        )

    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 9, 14), 6, COBALT)
    pillow = loop(
        [c + v for v in (-235 - 95j, -225 + 70j, -60 + 92j, 60 + 92j, 225 + 70j, 235 - 95j)], 60
    )
    sh.fill(pillow, GLAZE, 1, COBALT, 6)
    for m in (-1, 1):
        for k in range(4):
            sh.line(
                curve(
                    [
                        c + m * (222 - 8 * k) + 1j * (50 - 32 * k),
                        c + m * (185 - 8 * k) + 1j * (42 - 32 * k),
                        c + m * (160 - 4 * k) + 1j * (30 - 30 * k),
                    ],
                    8,
                ),
                3,
                MID,
            )
    d = q - c
    _sit(sh, st, c, 110, _tilt(st, s.hero, f) + 0.10 * d.real / abs(d), t, d / abs(d), True, tone)
    x = np.linspace(-20, W + 20, 40)  # the blanket
    top = 62 + 12 * np.sin(x / 70 + 0.9 * t) + 26 * np.exp(-(((x - 540) / 260) ** 2))
    sh.fill(np.append(x + 1j * top, [W + 20, -20]), MID, 1, COBALT, 7)
    sh.line(x + 1j * (top - 20), 5, GLAZE)
    for k in range(9):
        p = 60 + 120 * k
        _tulip(sh, p + 1j * (np.interp(p, x, top) - 48), 22, 0.1 * np.sin(t + k), GLAZE)
    for m, p in zip((-1, 1), s.posts):
        z = st.Z(st.node[p, f])
        g = 540 + m * 540
        sh.fill(
            loop(
                [
                    g + m * 20 + 390j,
                    g - m * 90 + 385j,
                    z - m * 30 + 40j,
                    z - m * 5 - 40j,
                    g - m * 100 + 40j,
                    g + m * 20 + 20j,
                ],
                60,
            ),
            MID,
            1,
            COBALT,
            6,
        )
        for k in range(3):
            sh.line(
                curve(
                    [
                        g - m * (15 + 28 * k) + 375j,
                        z + m * (30 - 18 * k),
                        g - m * (20 + 26 * k) + 50j,
                    ],
                    16,
                ),
                4,
                PALE,
            )
        sh.line([z - m * 36, z + m * 60], 13, GLAZE)
    box = [330 + 992j, 750 + 992j, 750 + 1062j, 330 + 1062j]
    sh.fill(box, GLAZE, 1, COBALT, 6)
    sh.text(
        f"x = {(q.real - X0) / TILE:.2f}   y = {(q.imag - Y0) / TILE:.2f}",
        540 + 1014j,
        36,
        COBALT,
        1,
        0,
        "DejaVu Serif",
    )


def finish():
    soft = noise(9, 26)[..., None]
    x, y = (_COLS % TILE) / TILE - 0.5, (_ROWS % TILE) / TILE - 0.5
    shine = (0.05 * np.exp(-(((x + y + 0.45) / 0.10) ** 2)) + 0.010 * soft[..., 0])[..., None]
    return lambda im: _byte(im / 255.0 + shine)
