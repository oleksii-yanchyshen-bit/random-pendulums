"""Why does a thing have mass? A famous man crosses a street full of people: they cling to him, and he can hardly move.
A boy on a bicycle, whom nobody knows, rides through at full speed; he is the photon. On the day of his Nobel
prize Higgs had indeed gone out for lunch alone and heard of it from a neighbour in the street. An Edinburgh
painted as L. S. Lowry painted Salford: white air, soot, and matchstick men, whose limbs are pendulums.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

AIR, FLOOR = col("#e9e6db"), col("#f1eee4")
SOOT, BRICK, OCHRE, BLUE, GREEN = (
    col(c) for c in ("#2a2a2d", "#9c4a3a", "#b98d54", "#4a627c", "#5d6f58")
)
COATS = (SOOT, SOOT, BRICK, BLUE, SOOT, GREEN, OCHRE, col("#54505a"))
SKIN, GREY = col("#e8bda0"), col("#8d8b86")
CROWD = 170
RIDES = (1.2, 5.0, 8.4, 11.8)


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _tall(y):
    """Nearer is larger."""
    return 0.62 + 0.62 * (560 - y) / 520


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    z = dice.uniform(-60, 1140, CROWD) + 1j * dice.uniform(60, 560, CROWD)
    walk = dice.choice((-1, 1), CROWD) * dice.uniform(38, 80, CROWD)
    v = walk + 0j
    him, speed = -90 + 210j, 150.0
    place = np.zeros(CROWD, complex)
    fan = np.zeros(CROWD, bool)
    st.z, st.him, st.fan = (
        np.zeros((T, CROWD), complex),
        np.zeros(T, complex),
        np.zeros((T, CROWD), bool),
    )
    sub, h = 6, 1 / 24 / 6
    for f in range(T):
        st.z[f], st.him[f], st.fan[f] = z, him, fan
        for _ in range(sub):
            d = z - him
            near = (abs(d.real + 1.6j * d.imag) < 235) & ~fan & (him.real > 40)
            fan |= near
            mass = 1 + 0.085 * fan.sum()
            speed += h * 2.2 * (175 / mass - speed)
            him += h * speed
            e = np.where(abs(d) > 1, d / np.maximum(abs(d), 1), 1)
            place = him + 86 * e.real + 40j * e.imag
            F = np.where(fan, 34 * (place - z) - 5 * v, 2.0 * (walk - v))
            g = z[:, None] - z[None]
            a = abs(g.real + 1.7j * g.imag) + 1e3 * np.eye(CROWD)
            F += (np.where(a < 40, 34 * (40 - a), 0) * g / a).sum(1)
            v = v + h * F
            z = z + h * v
            z = z.real + 1j * np.clip(z.imag, 40, 575)
            z = np.where(fan, z, (z.real + 70) % 1220 - 70 + 1j * z.imag)
            v = np.where((z.imag <= 40) | (z.imag >= 575), v.real, v)
    t = np.arange(T) / 24
    st.phase = dice.uniform(0, 6, CROWD)
    st.bob = np.where(
        st.fan,
        13 * abs(np.sin(9 * t[:, None] + st.phase)),
        3 * abs(np.sin(6 * t[:, None] + st.phase)),
    )
    size = _tall(st.z.imag)
    body = st.z + 1j * (54 * size + st.bob)
    jump = (
        abs(np.diff(st.z.real, axis=0, prepend=st.z.real[:1])) > 400
    )  # round the edge of the picture
    smooth = body - np.cumsum(np.where(jump, np.diff(body, axis=0, prepend=body[:1]), 0), 0)
    root = np.concatenate(
        [smooth + x * size + 1j * y * size for x, y in ((-8, 34), (8, 34), (-5, 0), (5, 0))], 1
    )
    b = np.stack([dice.uniform(-1.6, 1.6, 4 * CROWD), dice.uniform(-2.0, 2.0, 4 * CROWD)])
    kick = np.tile(np.where(st.fan, 15, 7), 4) * np.sin(
        7.5 * t[:, None] + np.concatenate([st.phase, st.phase + np.pi] * 2)
    )
    j = dangle(root, b, (27, 27), dice.uniform(-4, 4, b.shape), g=7.0, drag=0.10, px=60, extra=kick)
    st.limbs = (j - root[None]) + np.concatenate(
        [body + x * size + 1j * y * size for x, y in ((-8, 34), (8, 34), (-5, 0), (5, 0))], 1
    )[None]
    st.size, st.body = size, body
    # his own arms and legs, and the scarf
    own = st.him + 0j
    tug = np.repeat(np.array([[26, -26, 20, -20.0]]), T, 0) * np.sin(5.2 * t[:, None])
    root = np.stack(
        [own + x + 1j * y for x, y in ((-46, 268), (46, 268), (-20, 142), (20, 142))], 1
    )
    b = np.array([[0.3, -0.3, 0.3, -0.3], [0.5, -0.2, 0.1, -0.4]])
    st.mine = dangle(root, b, (70, 66), 0 * b, g=9.0, drag=0.5, px=100, extra=tug)
    st.hats = dice.permutation(CROWD)[:26]
    return _street(dice)


def _street(dice):
    sh = Sheet(_byte(np.ones((W, W, 3)) * AIR))
    pale = lambda c, k: c + (AIR - c) * k
    # the castle on its rock, far off in the smoke
    rock = pale(SOOT, 0.72)
    sh.fill(
        [560j, 690j, 40 + 760j, 110 + 800j, 330 + 806j, 400 + 740j, 470 + 660j, 520 + 560j], rock
    )
    for x, y, w in ((110, 868, 70), (176, 846, 90), (262, 900, 44), (300, 852, 54)):
        sh.fill([x + 790j, x + w + 790j, x + w + 1j * y, x + 1j * y], pale(SOOT, 0.66))
        for k in range(int(w // 14)):
            sh.fill(
                [
                    x + 14 * k + 1j * y,
                    x + 14 * k + 8 + 1j * y,
                    x + 14 * k + 8 + 1j * (y + 9),
                    x + 14 * k + 1j * (y + 9),
                ],
                pale(SOOT, 0.66),
            )
    for x, y in ((640, 985), (735, 940), (985, 1000), (900, 915)):  # chimneys and their smoke
        sh.fill([x - 15 + 600j, x + 15 + 600j, x + 9 + 1j * y, x - 9 + 1j * y], pale(BRICK, 0.35))
        for k in range(16):
            sh.dot(
                x + 1j * y + 11 + 9 * k + 1j * (8 + 5 * k + dice.uniform(-6, 6)),
                11 + 3.2 * k,
                SOOT,
                0.10,
            )
    x = 468  # a kirk
    sh.fill([x + 560j, x + 74 + 560j, x + 74 + 830j, x + 830j], pale(SOOT, 0.30))
    sh.fill([x - 6 + 828j, x + 80 + 828j, x + 37 + 1010j], pale(SOOT, 0.22))
    sh.dot(x + 37 + 780j, 17, AIR)
    x = -20.0
    while x < W:  # tenements
        w, y = dice.uniform(86, 150), dice.uniform(690, 800)
        if 380 < x + w and x < 560:
            y = dice.uniform(640, 680)
        c = pale((BRICK, OCHRE, SOOT, BRICK, BLUE)[int(dice.integers(5))], dice.uniform(0.18, 0.42))
        sh.fill([x + 556j, x + w + 556j, x + w + 1j * y, x + 1j * y], c, 1, SOOT, 3)
        sh.fill(
            [
                x - 4 + 1j * y,
                x + w + 4 + 1j * y,
                x + w - 12 + 1j * (y + 34),
                x + 12 + 1j * (y + 34),
            ],
            pale(SOOT, 0.25),
        )
        for m in (0.2, 0.75):
            sh.fill(
                [
                    x + m * w + 1j * (y + 24),
                    x + m * w + 22 + 1j * (y + 24),
                    x + m * w + 22 + 1j * (y + 58),
                    x + m * w + 1j * (y + 58),
                ],
                pale(BRICK, 0.2),
            )
        n = int(w // 30)
        for i in range(n):
            u = x + (i + 0.5) * w / n
            for j in range(int((y - 606) // 40)):
                v = 622 + 40 * j
                sh.fill(
                    [u - 7 + 1j * v, u + 7 + 1j * v, u + 7 + 1j * (v + 22), u - 7 + 1j * (v + 22)],
                    (AIR, SOOT, SOOT)[int(dice.integers(3))],
                )
        sh.fill(
            [x + 0.42 * w + 556j, x + 0.58 * w + 556j, x + 0.58 * w + 600j, x + 0.42 * w + 600j],
            SOOT,
        )
        x += w
    sh.fill([0, W, W + 572j, 572j], FLOOR)
    sh.line([572j, W + 572j], 5, GREY)
    for x in range(20, W, 74):  # railings
        sh.line([x + 572j, x + 600j], 4, SOOT)
    im = sh.image.astype(np.float32) / 255
    im = im * (1 + 0.030 * noise(4, 2.0) + 0.030 * noise(5, 18) + 0.020 * noise(6, 0.8))[..., None]
    return _byte(im)


def _person(sh, st, f, t, k):
    s, q = st.size[f, k], st.body[f, k]
    P = lambda *v: [q + s * (x + 1j * y) for x, y in v]
    c = COATS[k % 8]
    j = st.limbs[:, f]
    lady = k % 3 == 0
    for i in (2, 3):
        z = q + s * (j[:, i * CROWD + k] - q) / max(s, 0.8)
        sh.line(z, 6.5 * s, SOOT)
        way = 1 if st.z[min(f + 1, st.T - 1), k].real >= st.z[f, k].real else -1
        sh.line([z[2], z[2] + 11 * s * way], 7 * s, SOOT)
    for i in (0, 1):
        z = q + s * (j[:, i * CROWD + k] - q) / max(s, 0.8)
        sh.line(z, 6 * s, c)
        sh.dot(z[2], 3.6 * s, SKIN)
    if lady:
        sh.fill(P((-9, 38), (9, 38), (17, -14), (-17, -14)), c)
    else:
        sh.fill(P((-11, 38), (11, 38), (11, -8), (-11, -8)), c)
    h = P((0, 49))[0]
    sh.dot(h, 11 * s, SKIN)
    if st.fan[f, k]:
        sh.dot(h - 3j * s, 3 * s, SOOT)  # its mouth is open
    if lady:
        sh.fill(
            P((-13, 50), (-10, 62), (0, 65), (10, 62), (13, 50), (0, 56)),
            (BRICK, BLUE, OCHRE)[k % 9 // 3],
        )
    elif k not in st.hats or not st.fan[f, k]:
        sh.line(P((-15, 56), (15, 56)), 5 * s, SOOT)
        sh.fill(P((-9, 56), (9, 56), (8, 66), (-8, 66)), SOOT)


def _him(sh, st, f, t):
    """Bald above, white at the sides, brows like brushes, glasses, a long heavy face and the mouth turned down."""
    q = st.him[f]
    sway = 0.03 * np.sin(5.2 * t)
    j = st.mine[:, f]
    for i in (2, 3):
        sh.line(j[:, i], 27, SOOT)
        sh.fill(oval(j[2, i] + 15 - 6j, 30, 12), SOOT)
    for i in (0, 1):
        sh.line(j[:, i], 27, col("#3d4149"))
        sh.dot(j[2, i], 14, SKIN)
    sh.line([j[2, 1], j[2, 1] - 26j], 5, SOOT)  # shopping in a string bag
    sh.fill(
        loop([j[2, 1] - 26j, j[2, 1] - 26 - 60j, j[2, 1] - 78j, j[2, 1] + 26 - 60j], 30),
        OCHRE,
        1,
        SOOT,
        4,
    )
    e = np.exp(1j * sway)
    P = lambda *v: [q + 1j * 392 + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 70)
    sh.fill(
        c(
            (-54, -96),
            (-24, -78),
            (24, -78),
            (54, -96),
            (50, -190),
            (62, -276),
            (-62, -276),
            (-50, -190),
        ),
        col("#3d4149"),
        1,
        SOOT,
        6,
    )
    sh.fill(P((-20, -80), (20, -80), (0, -138)), AIR, 1, SOOT, 4)
    sh.fill(P((-6, -86), (6, -86), (9, -128), (0, -140), (-9, -128)), BLUE)
    line = lambda *v, w=4, ink=SOOT: sh.line(curve(P(*v), 8 * len(v)), w, ink)
    for m in (-1, 1):
        sh.fill(c((62 * m, 12), (82 * m, 20), (80 * m, -26), (62 * m, -34)), SKIN, 1, SOOT, 5)
        tuft = 4 * np.sin(4 * t + m)
        sh.fill(
            c(
                (56 * m, 46),
                (80 * m, 48 + tuft),
                (94 * m, 26),
                (84 * m + tuft, 6),
                (92 * m, -14),
                (66 * m, -6),
                (62 * m, 20),
            ),
            FLOOR,
            1,
            GREY,
            4,
        )
    sh.fill(
        c(
            (-66, 22),
            (-58, 66),
            (0, 90),
            (58, 66),
            (66, 22),
            (66, -28),
            (54, -66),
            (0, -88),
            (-54, -66),
            (-66, -28),
        ),
        SKIN,
        1,
        SOOT,
        6,
    )
    sh.fill(oval(P((-20, 70))[0], 20, 8, 0.3), FLOOR, 0.6)
    for m in (-1, 1):
        sh.dot(P((42 * m, -26))[0], 15, BRICK, 0.28)
        line((8 * m, 27), (30 * m, 38), (55 * m, 25), w=15, ink=GREY)
        line((8 * m, 28), (30 * m, 39), (55 * m, 26), w=10, ink=FLOOR)
        z = P((29 * m, 6))[0]
        sh.dot(z + 4 * np.exp(1j * (1.9 * t)), 6.5, SOOT)
        sh.line(oval(z, 23, 18, 0, True), 5, SOOT)
        line((18 * m, -30), (34 * m, -46), (36 * m, -64), w=4)
    line((-6, 8), (0, 11), (6, 8), w=5)
    line((8, 4), (15, -22), (2, -30), (-10, -26), w=5)
    line((-24, -58), (0, -50), (24, -58), w=6)
    line((-14, -72), (0, -75), (14, -72), w=3)
    for y in (52, 62):
        line((-28, y), (0, y + 3), (28, y), w=3, ink=OCHRE)


def _boy(sh, q, t, s, way):
    a = 13 * t
    P = lambda *v: [q + s * (way * x + 1j * y) for x, y in v]
    for x in (-36, 36):
        z = P((x, 24))[0]
        sh.line(oval(z, 24 * s, 24 * s, 0, True), 5 * s, SOOT)
        for k in range(3):
            d = 22 * s * np.exp(1j * (k * np.pi / 3 - way * a))
            sh.line([z - d, z + d], 2, GREY)
    sh.line(P((-36, 24), (-12, 58), (26, 56), (0, 24), (-36, 24)), 6 * s, col("#f2b705"))
    sh.line(P((0, 24), (-14, 64)), 6 * s, col("#f2b705"))
    sh.line(P((36, 24), (24, 68), (34, 74)), 6 * s, col("#f2b705"))
    for m in (0, np.pi):
        foot = 11 * np.cos(a + m) + 1j * (24 + 11 * np.sin(a + m))
        sh.line(P((-14, 72), (12, 0.55 * foot.imag + 38), (foot.real, foot.imag)), 8 * s, SOOT)
    sh.line(P((-14, 72), (6, 108)), 17 * s, col("#f2b705"))
    sh.line(P((6, 102), (20, 82), (34, 76)), 7 * s, col("#f2b705"))
    sh.dot(P((14, 124))[0], 14 * s, SKIN)
    sh.fill(P((-1, 128), (4, 140), (20, 140), (36, 130)), BRICK)
    for y in (30, 66, 104):
        sh.line(P((-70, y), (-150, y)), 4 * s, SOOT, 0.35)


def paint(sh, st, f, t):
    q = st.him[f]
    todo = [(st.z[f, k].imag, 0, k) for k in range(CROWD)] + [(q.imag - 0.5, 1, 0)]
    for k, at in enumerate(RIDES):
        x = (t - at) * 620 - 160
        way = 1 if k % 2 == 0 else -1
        y = (120, 330, 90, 260)[k]
        if -160 < x < 1240:
            todo.append((y, 2, (x if way > 0 else W - x) + 1j * y))
            boy = way, y
    for y, kind, k in sorted(todo, key=lambda v: -v[0]):
        if kind == 0:
            shade = st.z[f, k]
            sh.fill(oval(shade + 12, 20 * st.size[f, k], 4), GREY, 0.35)
            _person(sh, st, f, t, k)
        elif kind == 1:
            sh.fill(oval(q + 20, 88, 12), GREY, 0.4)
            _him(sh, st, f, t)
        else:
            _boy(sh, k, t, _tall(boy[1]), boy[0])
    for k in st.hats:  # hats in the air
        if st.fan[f, k]:
            since = (f - int(np.argmax(st.fan[:, k]))) / 24
            u = (since * 0.8 + 0.1 * (k % 5)) % 1.4
            s = st.size[f, k]
            z = st.body[f, k] + 1j * s * (66 + 420 * u - 300 * u * u) + 30 * np.sin(k) * u
            d = s * np.exp(1j * 6 * u * (-1) ** int(k))
            sh.line([z - 15 * d, z + 15 * d], 5 * s, SOOT)
            sh.fill([z - 9 * d, z + 9 * d, z + 8 * d + 10j * d, z - 8 * d + 10j * d], SOOT)


def finish():
    paint_ = (1 + 0.035 * noise(7, 1.3) + 0.02 * noise(8, 5)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * paint_)
