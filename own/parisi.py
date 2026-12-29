"""Parisi counted the starlings over Rome, and found that each heeds its seven nearest neighbours, however far off they are. Here they are his
hair: nine hundred birds sit on his head until something startles them, make their clouds over the city at dusk, dodge
the falcon, and come home, though not quite to their places. The rule is the real one, seven neighbours, as
springs; the washing in the lanes hangs on double pendulums. After Italian travel posters of the thirties.
"""

import numpy as np
from scipy.spatial import cKDTree

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

SKY = [col(c) for c in ("#26364f", "#4b5a78", "#a86f74", "#e0905e", "#f3b56a", "#f8d590")]
NIGHT, STONE, ROSE, PINE = col("#141a26"), col("#c0714f"), col("#8a4a4c"), col("#1f3a3a")
LIGHT, SHADE, DEEP = col("#eba877"), col("#b5684e"), col("#7c4044")
SHIRT, SHIRT2, WHITE = col("#2f63b8"), col("#1f4585"), col("#fdf3dd")
N = 900
FACE = 540 + 330j
UP, HOME = 2.3, 10.6
WASH = 18


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _inside(z, shape):
    """Which of the points lie in the outline."""
    p, q = shape, np.roll(shape, -1)
    a = (p.imag[:, None] > z.imag) != (q.imag[:, None] > z.imag)
    x = (q.real - p.real)[:, None] * (z.imag - p.imag[:, None]) / (
        (q.imag - p.imag)[:, None] + 1e-9
    ) + p.real[:, None]
    return (a & (z.real < x)).sum(0) % 2 == 1


def _hair(dice, kind):
    """Places on the head: his unruly fringe, or what the birds make of it when they come back."""
    first = [
        (-172, -10),
        (-196, 90),
        (-176, 190),
        (-110, 262),
        (0, 290),
        (112, 268),
        (184, 196),
        (200, 96),
        (174, -10),
        (150, 70),
        (120, 128),
        (74, 104),
        (40, 142),
        (-10, 96),
        (-58, 132),
        (-104, 84),
        (-146, 104),
        (-152, 40),
    ]
    second = [
        (-172, 10),
        (-214, 100),
        (-196, 170),
        (-236, 260),
        (-140, 262),
        (-120, 360),
        (-40, 300),
        (10, 410),
        (62, 304),
        (140, 356),
        (150, 254),
        (240, 250),
        (196, 160),
        (212, 90),
        (172, 10),
        (148, 90),
        (100, 150),
        (30, 128),
        (-40, 154),
        (-100, 126),
        (-146, 96),
    ]
    shape = FACE + loop(np.array(second if kind else first) @ np.array([1, 1j]), 140)
    z = np.zeros(0, complex)
    while len(z) < N:
        p = FACE + dice.uniform(-250, 250, 4000) + 1j * dice.uniform(-20, 420, 4000)
        z = np.concatenate([z, p[_inside(p, shape)]])
    z = z[:N]
    for _ in range(24):  # they sit side by side
        d, k = cKDTree(np.c_[z.real, z.imag]).query(np.c_[z.real, z.imag], 5)
        for i in range(1, 5):
            e = z - z[k[:, i]]
            new = z + 0.10 * e / np.maximum(d[:, i], 1) * np.maximum(12 - d[:, i], 0)
            z = np.where(_inside(new, shape), new, z)
    return z


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    seat, back = _hair(dice, 0), _hair(dice, 1)
    up = UP + 0.9 * np.clip((620 - seat.imag) / 330, 0, 1) + dice.uniform(0, 0.25, N)
    land = HOME + dice.uniform(0, 1.6, N)
    order = np.argsort(back.imag)[
        np.argsort(np.argsort(land))
    ]  # the lowest places are filled first
    back = back[order]
    z, v = seat.copy(), np.zeros(N, complex)
    st.z, st.v, st.fly = (
        np.zeros((T, N), complex),
        np.zeros((T, N), complex),
        np.zeros((T, N), bool),
    )
    st.hawk = np.zeros(T, complex)
    ph = dice.uniform(0, 6.28, N)
    a0 = dice.uniform(0, 6.28)
    sub, h = 4, 1 / 96
    hawk = -260 + 900j
    hv = 0j
    for f in range(T):
        t = f / 24
        fly = (t > up) & (t < land)
        st.z[f], st.v[f], st.fly[f], st.hawk[f] = (
            z,
            v,
            fly | (t >= land) & (abs(z - back) > 14),
            hawk,
        )
        way = 540 + 250 * np.sin(0.95 * t + a0) + 1j * (815 + 80 * np.sin(1.7 * t + 2 * a0))
        hunt = 4.2 < t < 9.6
        for _ in range(sub):
            tree = cKDTree(np.c_[z.real, z.imag])
            d, k = tree.query(np.c_[z.real, z.imag], 8)
            k, d = k[:, 1:], np.maximum(d[:, 1:], 1e-3)
            e = z[k] - z[:, None]
            near = e / d
            heed = (v[k] * fly[k]).sum(1) / np.maximum(fly[k].sum(1), 1)
            F = 7.0 * (heed - v) + (near * np.where(d < 25, 42.0, 2.2) * (d - 25)).sum(1)
            F += 1.1 * (way - z) + 160 * np.exp(1j * (3 * t + ph))
            far = z - hawk
            r = abs(far)
            F += 5200 * far / r * np.exp(-r / 75) * hunt
            F += 1500j * np.maximum(0, (640 - z.imag) / 120) * (t > up + 0.7)
            F += 12 * (
                np.maximum(170 - z.real, 0) - np.maximum(z.real - 910, 0)
            )  # the sky has edges
            F -= 12j * np.maximum(z.imag - 930, 0) + 2.0 * v * (
                (z.imag > 1040) | (abs(z.real - 540) > 500)
            )
            v = np.where(fly, v + h * F, v)
            s = abs(v)
            v = np.where(
                fly, v * np.clip(520 / np.maximum(s, 1), 0.93, 1) * np.where(s < 190, 1.03, 1), v
            )
            down = t >= land
            v = np.where(down, v + h * (34 * (back - z) - 9 * v), v)
            z = np.where(fly | down, z + h * v, z)
            goal = z[fly].mean() if fly.any() and hunt else 1500 + 1000j
            hv = hv + h * (2.6 * (goal - hawk) - 0.5 * hv + 300j * np.sin(2 * t))
            hawk = hawk + h * hv
    st.ph = ph
    t = np.arange(T)[:, None] / 24
    # the washing, on two lines across the lanes
    x = np.concatenate([np.linspace(28, 262, WASH // 2), np.linspace(818, 1052, WASH - WASH // 2)])
    u = np.where(x < 540, (x - 28) / 234, (x - 818) / 234)
    st.line = 398 - 46 * np.sin(np.pi * u) + 0 * x
    hook = np.repeat((x + 1j * st.line)[None], T, 0)
    b = np.stack([dice.uniform(-0.8, 0.8, WASH), dice.uniform(-1.4, 1.4, WASH)])
    gust = 5.5 * np.sin(1.9 * t + x / 90) + 9 * np.exp(-(((t - 3) / 0.8) ** 2))
    st.wash = dangle(hook, b, (34, 32), 0.0, g=9.0, drag=0.04, px=60, extra=gust)
    st.x = x
    m = 26  # what falls from starlings
    st.drop = np.stack([np.sort(dice.uniform(4.0, 11, m)), dice.integers(0, N, m)], 1)
    im = np.zeros((W, W, 3))
    y, x = np.mgrid[0:W, 0:W]
    level = (W - y) / W + 0.05 * np.sin(x / 210) + 0.02 * np.sin(x / 70 + 1)
    for c, lo in zip(SKY[::-1], (-1, 0.50, 0.60, 0.70, 0.81, 0.92)):
        im[level >= lo] = c
    sh = Sheet(_byte(im))
    sh.dot(845 + 610j, 74, col("#fbe3a6"))
    far, near = ROSE * 0.9 + SKY[3] * 0.1, col("#5a3442")
    # domes, a colosseum of a kind, the umbrella pines
    sh.fill([0, W, W + 520j, 0 + 520j], far)
    for q, s in ((205 + 520j, 1.0), (700 + 500j, 0.6), (965 + 510j, 0.75)):
        sh.fill(q + s * np.array([-84, 84, 84 + 62j, -84 + 62j]), far)
        sh.fill(q + s * (62j + 80 * np.exp(1j * np.linspace(0, np.pi, 30))), far)
        sh.fill(q + s * np.array([-13 + 130j, 13 + 130j, 13 + 168j, 190j, -13 + 168j]), far)
        for i in range(-3, 4):
            sh.line(
                curve(
                    [q + s * (24 * i + 62j), q + s * (18 * i + 108j), q + s * (4 * i + 140j)], 10
                ),
                3.5 * s,
                SKY[3],
                0.6,
            )
        for i in range(-3, 4):
            sh.fill(
                q + s * (24 * i + np.array([-6 + 12j, 6 + 12j, 6 + 48j, -6 + 48j])), SKY[3], 0.7
            )
    for q, s in ((70 + 420j, 1.25), (330 + 440j, 0.85), (790 + 430j, 1.0), (1010 + 420j, 1.3)):
        sh.tape(
            curve([q, q + s * (8 + 90j), q + s * (-3 + 175j)], 14), np.linspace(17, 8, 14) * s, PINE
        )
        for i in (-1, 0, 1):
            sh.line(
                curve([q + s * 130j, q + s * (30 * i + 160j), q + s * (56 * i + 184j)], 8),
                6 * s,
                PINE,
            )
        sh.fill(
            loop(
                q
                + s
                * np.array(
                    [
                        -112 + 180j,
                        -70 + 226j,
                        0 + 240j,
                        74 + 224j,
                        114 + 180j,
                        40 + 172j,
                        -40 + 172j,
                    ]
                ),
                40,
            ),
            PINE,
        )
        sh.fill(
            loop(q + s * np.array([-70 + 214j, 0 + 236j, 70 + 214j, 0 + 206j]), 30), col("#3f6a58")
        )
    for s in (0, 1):  # the houses of the lane, left and right
        X = (lambda v: W - v) if s else (lambda v: v)
        sh.fill([X(0), X(292), X(276) + 402j, X(0) + 448j], near if not s else STONE * 0.8)
        sh.fill([X(0) + 440j, X(292) + 396j, X(292) + 416j, X(0) + 466j], DEEP)
        for i in range(3):
            for r in range(3):
                q = X(52 + 86 * i) + 1j * (300 - 112 * r)
                sh.fill(
                    q + np.array([-22 - 32j, 22 - 32j, 22 + 32j, -22 + 32j]),
                    SKY[4] if (i + 2 * r + s) % 4 == 0 else NIGHT,
                )
                for m in (-1, 1):
                    sh.fill(
                        q + m * np.array([24 - 34j, 40 - 34j, 40 + 34j, 24 + 34j]), col("#3f6a58")
                    )
    return sh.image


def _parisi(sh, st, f, t):
    q = FACE + 2j * np.sin(1.5 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    # the blue shirt, in planes
    sh.fill(
        loop(
            P((-420, -360), (-350, -240), (-140, -168), (140, -168), (350, -240), (420, -360)), 60
        ),
        SHIRT,
    )
    sh.fill(P((40, -170), (150, -168), (352, -242), (424, -360), (60, -360)), SHIRT2)
    sh.fill(P((-84, -96), (84, -96), (92, -190), (0, -290), (-92, -190)), SHADE), sh.fill(
        P((-20, -120), (84, -96), (92, -190), (0, -290)), DEEP
    )
    for s in (-1, 1):
        sh.fill(
            P((84 * s, -132), (156 * s, -168), (92 * s, -300), (0, -262)),
            SHIRT * 1.25 if s < 0 else SHIRT,
        )
        sh.fill(
            loop(
                P((150 * s, 36), (184 * s, 48), (182 * s, -20), (158 * s, -60), (142 * s, -40)), 30
            ),
            LIGHT if s < 0 else SHADE,
        )
    face = loop(
        P(
            (-150, 90),
            (-152, -20),
            (-126, -104),
            (-62, -176),
            (0, -192),
            (62, -176),
            (126, -104),
            (152, -20),
            (150, 90),
            (108, 196),
            (0, 232),
            (-108, 196),
        ),
        90,
    )
    sh.fill(face, LIGHT)
    # half of the face lies in shadow; the edge runs down the nose
    sh.fill(
        loop(
            P(
                (20, 226),
                (108, 196),
                (150, 90),
                (152, -20),
                (126, -104),
                (62, -176),
                (18, -186),
                (34, -128),
                (16, -100),
                (46, -62),
                (24, 10),
                (40, 60),
                (28, 130),
            ),
            90,
        ),
        SHADE,
    )
    fly = st.fly[f].mean()
    see = (st.z[f][st.fly[f]].mean() if st.fly[f].sum() > 20 else q + 900j) - q
    see = see / abs(see)
    wide = np.clip(3 * fly, 0, 1)
    for s in (-1, 1):
        e = q + 62 * s + 26j
        sh.fill(
            loop(
                [e - 44 - 6j, e - 22 + 20j, e + 22 + 20j, e + 44 - 4j, e + 14 - 28j, e - 14 - 28j],
                40,
            ),
            SHADE if s < 0 else DEEP,
        )
        sh.fill(oval(e, 28, 13 + 5 * wide), WHITE), sh.dot(
            e + (10 * see.real + 7j * see.imag), 12.5, col("#33211c")
        ), sh.dot(e + (10 * see.real + 7j * see.imag) + 4 + 4j, 3.6, WHITE)
        lid = 13 + 5 * wide
        sh.fill(
            loop(
                [
                    e - 34,
                    e - 16 + 1j * (lid + 7),
                    e + 16 + 1j * (lid + 7),
                    e + 34,
                    e + 14 + 1j * (lid - 5),
                    e - 14 + 1j * (lid - 5),
                ],
                30,
            ),
            LIGHT * 0.86 if s < 0 else SHADE * 0.86,
        )
        sh.tape(
            curve(
                [
                    e - 46 * s + (34 + 20 * wide) * 1j,
                    e + (48 + 22 * wide) * 1j,
                    e + 46 * s + (30 + 16 * wide) * 1j,
                ],
                18,
            ),
            21 * np.sin(np.linspace(0.6, 2.8, 18)) + 3,
            NIGHT,
        )
        sh.line(curve([e - 26 - 30j, e - 38j, e + 28 - 28j], 10), 5, SHADE if s < 0 else DEEP)
        sh.line(
            curve(P((40 * s, -62), (80 * s, -96), (82 * s, -136)), 12), 7, SHADE if s < 0 else DEEP
        )
    # a strong nose with a bend
    sh.fill(
        P((-18, 44), (-6, 50), (24, 10), (46, -62), (20, -84), (-28, -76), (-34, -56), (-16, -40)),
        LIGHT * 1.07,
    )
    sh.fill(P((-6, 50), (26, 48), (30, 6), (48, -60), (22, -84), (6, -74), (18, -46)), DEEP)
    m = 10 * wide
    sh.fill(
        loop(
            P(
                (-46, -124),
                (-12, -114),
                (8, -119),
                (30, -114),
                (56, -126),
                (26, -138 - m),
                (-18, -138 - m),
            ),
            40,
        ),
        col("#8f3a3a"),
    )
    if wide > 0.3:
        sh.fill(loop(P((-30, -124), (0, -122), (36, -124), (10, -132 - m)), 24), NIGHT)
    for y0, w in ((150, 62), (172, 50)):
        sh.line(
            curve(P((-w, y0 - 4 + 8 * wide), (0, y0 + 4 + 8 * wide), (w, y0 - 4 + 8 * wide)), 12),
            4.5,
            SHADE,
        )
    for x0, y0 in (
        (-50, 212),
        (-24, 224),
        (4, 230),
        (34, 222),
    ):  # what stays when the birds have gone
        w = 8 * np.sin(5 * t + x0)
        sh.line(
            curve(P((x0, y0 - 6), (x0 - 8 + w, y0 + 18), (x0 + 6 + 2 * w, y0 + 34)), 8), 3.4, NIGHT
        )


def _bird(sh, z, d, w, s):
    """A starling: a body and two wings, each of two bones."""
    n = 1j * d
    a = 9 * s
    p = [
        z + 1.15 * a * d,
        z + 0.35 * a * d + (1.0 * w + 0.35) * a * n,
        z - 0.35 * a * d + 1.9 * w * a * n,
        z - 0.35 * a * d + 0.25 * a * n,
        z - 1.25 * a * d + 0.3 * a * n,
    ]
    q = [
        z - 1.25 * a * d - 0.3 * a * n,
        z - 0.35 * a * d - 0.25 * a * n,
        z - 0.35 * a * d - 1.9 * w * a * n,
        z + 0.35 * a * d - (1.0 * w + 0.35) * a * n,
    ]
    sh.fill(p + q, NIGHT)


def paint(sh, st, f, t):
    for s in (0, 1):
        x = np.linspace(28, 262, 20)
        x = W - x if s else x
        sh.line(x + 1j * (398 - 46 * np.sin(np.pi * np.linspace(0, 1, 20))), 3, NIGHT)
    for k in range(WASH):
        a, b, c = st.wash[:, f, k]
        d1, d2 = (b - a) / abs(b - a), (c - b) / abs(c - b)
        c0 = (WHITE, col("#d9493a"), SHIRT * 1.3, col("#f1c04b"))[k % 4]
        if k % 3 == 0:  # a vest
            z = [
                a - 5 * d1 + 13j * d1,
                a - 5 * d1 + 7j * d1,
                a + 9 * d1 + 6j * d1,
                a + 9 * d1 - 6j * d1,
                a - 5 * d1 - 7j * d1,
                a - 5 * d1 - 13j * d1,
                b - 13j * d2,
                c - 14j * d2,
                c + 14j * d2,
                b + 13j * d2,
            ]
        elif k % 3 == 1:  # a sock
            z = [
                a + 7j * d1,
                a - 7j * d1,
                b - 7j * d2,
                c - 7j * d2,
                c + 9 * d2 - 5j * d2,
                c + 9 * d2 + 20j * d2,
                c - 5 * d2 + 20j * d2,
                b + 7j * d2,
            ]
        else:
            z = [a + 16j * d1, a - 16j * d1, b - 16j * d2, c - 16j * d2, c + 16j * d2, b + 16j * d2]
        sh.fill(z, c0, 1, NIGHT, 3), sh.dot(a, 3.4, NIGHT)
    _parisi(sh, st, f, t)
    z, v, fly = st.z[f], st.v[f], st.fly[f]
    d = v / np.maximum(abs(v), 1e-6)
    beat = 0.65 + 0.45 * np.sin(15 * t + st.ph)
    sway = 1.5 * np.sin(4 * t + z.real / 40) + 2.5 * np.exp(
        -(((t - UP + 0.25) / 0.2) ** 2)
    ) * np.sin(50 * t + st.ph)
    for k in np.where(~fly)[0]:  # sitting: a dark drop with a beak
        q = z[k] + sway[k]
        e = np.exp(1j * (0.9 + 0.8 * np.sin(st.ph[k]) + (np.pi if st.ph[k] > 3.3 else 0) * 0.55))
        sh.fill(
            [
                q + 11 * e,
                q + 5 * e + 6.5j * e,
                q - 9 * e + 4.5j * e,
                q - 17 * e,
                q - 9 * e - 4.5j * e,
                q + 5 * e - 6.5j * e,
            ],
            NIGHT if k % 5 else col("#2c3a55"),
        )
        if k % 6 == 0:
            sh.line([q + 10 * e, q + 16 * e], 3, col("#f1c04b"))
    for k in np.where(fly)[0]:
        _bird(sh, z[k], d[k], beat[k], 1.02)
    for when, k in st.drop:
        u = t - when
        if u > 0:
            i = min(int(when * 24), st.T - 1)
            if st.fly[i, int(k)]:
                q = st.z[i, int(k)] - 500j * u * u
                on = abs(q.real - FACE.real) < 140 and q.imag < FACE.imag + 205
                if on:
                    q = q.real + 1j * (FACE.imag + 205 - 0.0045 * (q.real - FACE.real) ** 2)
                if t < land_end(st) and q.imag > 0:
                    sh.fill(loop([q + 13j, q + 6, q - 7j, q - 6], 14), WHITE)
    if -200 < st.hawk[f].real < 1280 and t > 3.6:
        w = st.hawk[min(f + 1, st.T - 1)] - st.hawk[max(f - 1, 0)]
        e = w / max(abs(w), 1e-6)
        _bird(sh, st.hawk[f], e, 1.0 + 0.4 * np.sin(9 * t), 4.4)
        sh.fill(
            [st.hawk[f] + 46 * e, st.hawk[f] + 60 * e - 4j * e, st.hawk[f] + 46 * e - 9j * e],
            col("#f1c04b"),
        )


def land_end(st):
    return HOME + 1.0


def finish():
    n = (1 + 0.05 * noise(8, 0.9) + 0.02 * noise(9, 14)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
