"""Francis Bacon, born in Lower Baggot Street, painted himself in threes, and wiped the wet paint across the face with a rag. Here the rag is
sixty double pendulums: each carries off the paint near it and brings it back, never the same way, so the three faces are
alive as he wanted, "as if a human being had passed between them". Naked bulbs swing over them, pendulums too, and
where one comes near the paint runs wild."""

import numpy as np
from scipy.ndimage import map_coordinates, zoom

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

ORANGE, PLUM, BLACK, WHITE = col("#e2571d"), col("#5b2a3d"), col("#17131a"), col("#f3ece2")
FLESH, ROSE, BLOOD, SLATE, BLUE = (
    col("#e6b09a"),
    col("#d2727a"),
    col("#9c1f2c"),
    col("#5a6478"),
    col("#7f9cc0"),
)
HAIR, SAND = col("#3a2119"), col("#d8b48a")
HALF = 176  # half the width of a panel
TALL = 330
RAGS = 20
MID = (180 + 560j, 540 + 560j, 900 + 560j)


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _brush(sh, dice, z, w, c, dry=0.5):
    """A loaded hog-hair brush: one body of paint, and bristles which leave their own colours."""
    z = curve(z, 26)
    n = 1j * np.gradient(z) / np.maximum(abs(np.gradient(z)), 1e-6)
    u = np.linspace(0, 1, 26)
    body = w * np.clip(np.minimum(6 * u + 0.35, 4 * (1 - u) + 0.2), 0, 1)
    sh.tape(z, body, c, 0.92)
    for _ in range(int(w * dry)):
        o = dice.uniform(-0.48, 0.48)
        a, b = np.sort(dice.integers(0, 26, 2))
        if b - a > 4:
            sh.line(
                (z + o * body * n)[a:b], dice.uniform(1.2, 3.4), c * dice.uniform(0.6, 1.25), 0.55
            )


def _likeness(kind, seed):
    """A broad face: a lock of hair across the forehead, eyes wide apart, full cheeks, a small stubborn mouth. In thick paint."""
    dice = np.random.default_rng(seed)
    sh = Sheet(_byte(np.ones((W, W, 3)) * ORANGE))
    q = 540 + 560j
    turn = (-34, 0, 34)[kind]
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    B = lambda z, w, c, dry=0.5: _brush(sh, dice, P(*z), w, c, dry)
    # shoulders, a shirt and a leather jacket
    sh.fill(
        loop(P((-172, -330), (-164, -214), (-70, -166), (70, -166), (164, -214), (172, -330)), 50),
        BLACK,
    )
    for i in range(7):
        B(
            ((-150 + 40 * i, -196 - 5 * abs(i - 3)), (-140 + 42 * i, -250), (-160 + 48 * i, -326)),
            24,
            SLATE * (0.55 + 0.1 * (i % 3)),
        )
    sh.fill(P((-46, -170), (46, -170), (4, -270)), WHITE), B(
        ((-44, -170), (-20, -210), (2, -262)), 16, WHITE
    ), B(((44, -170), (24, -210), (4, -262)), 16, BLUE)
    sh.fill(loop(P((-52, -96), (52, -96), (58, -190), (0, -206), (-58, -190)), 30), ROSE)
    sh.fill(
        loop(
            P(
                (-110, 40),
                (-114, -30),
                (-92, -96),
                (-44, -134),
                (44, -134),
                (92, -96),
                (114, -30),
                (110, 40),
                (70, 112),
                (-70, 112),
            ),
            80,
        ),
        FLESH,
    )
    t = turn
    for z, w, c in (
        (((-100, 30), (-108, -40), (-70, -112)), 40, ROSE),
        (((104, 30), (106, -40), (66, -112)), 44, PLUM),
        (((-88, 0), (-70, -56), (-20 + t, -60)), 44, FLESH * 1.12),
        (((88, 4), (72, -56), (26 + t, -62)), 40, ROSE),
        (((-62, -98), (0, -126), (62, -98)), 42, FLESH),
        (((-46, -112), (4, -134), (52, -106)), 18, BLUE),
        (((-86, 74), (0, 96), (84, 72)), 40, FLESH * 1.1),
        (((-74, 52), (0, 66), (70, 50)), 26, ROSE),
        (((-96, -14), (-60, -30), (-34, -76)), 16, WHITE),
        (((92, -20), (60, -34), (40, -84)), 17, BLOOD),
        (((-60, 100), (-10, 80), (30, 100)), 15, BLUE),
        (((70, -84), (30, -112), (-8, -112)), 13, WHITE),
    ):
        B(z, w, c)
    # the nose, a boxer's, and the sockets
    B(((-6 + t, 34), (-20 + 1.5 * t, -16), (-2 + 1.4 * t, -34)), 30, FLESH * 1.12), B(
        ((8 + t, 30), (18 + 1.4 * t, -14), (24 + 1.3 * t, -32)), 16, BLOOD
    )
    B(((-26 + 1.3 * t, -30), (0 + 1.3 * t, -42), (28 + 1.3 * t, -30)), 14, PLUM)
    for s in (-1, 1):
        e = q + 46 * s + 0.8 * t + 16j
        sh.fill(oval(e, 36, 27), ROSE * 0.85), _brush(
            sh, dice, [e - 32 - 14j, e - 24j, e + 32 - 13j], 13, SLATE
        )
        sh.fill(loop([e - 25, e - 6 + 14j, e + 8 + 14j, e + 25, e - 12j], 30), WHITE), sh.dot(
            e + 0.14 * t, 11.5, SLATE
        ), sh.dot(e + 0.14 * t, 6, BLACK), sh.dot(e + 0.14 * t + 4 + 4j, 2.8, WHITE)
        sh.line(curve([e - 27, e - 6 + 15j, e + 8 + 15j, e + 27], 14), 6, HAIR), _brush(
            sh, dice, [e - 34 * s + 30j, e + 41j, e + 36 * s + 30j], 13, HAIR
        )
    if kind == 1:  # it is this one who screams
        sh.fill(oval(q - 84j, 36, 32), BLACK), sh.fill(
            P((-27, -66), (27, -66), (24, -78), (-24, -78)), WHITE
        ), sh.fill(P((-20, -108), (20, -108), (17, -98), (-17, -98)), WHITE)
        for i in range(-3, 4):
            sh.line(P((7 * i, -66), (7 * i, -78)), 1.8, BLACK)
        sh.line(oval(q - 84j, 36, 32, 0, True), 9, BLOOD)
    else:
        B(((-34 + t, -78), (t, -70), (36 + t, -80)), 15, BLOOD), B(
            ((-26 + t, -90), (t, -98), (28 + t, -90)), 12, ROSE
        ), sh.line(curve(P((-36 + t, -80), (t, -82), (38 + t, -80)), 12), 4.5, BLACK)
    # the lock
    sh.fill(
        loop(
            P(
                (-116, 44),
                (-112, 108),
                (-60, 150),
                (20, 158),
                (92, 124),
                (118, 60),
                (112, 30),
                (94, 84),
                (40, 92),
                (-20, 64),
                (-70, 96),
                (-98, 72),
            ),
            80,
        ),
        HAIR,
    )
    for i in range(7):
        B(
            ((84 - 8 * i, 132 - 3 * i), (10 - 8 * i, 134 - 11 * i), (-64 + 4 * i, 68 - 5 * i)),
            17,
            HAIR * (0.8 + 0.18 * (i % 4)),
            0.8,
        )
    B(((66, 122), (0, 116), (-46, 66)), 7, SAND)
    return sh.image


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    st.face = []
    for k in range(3):
        im = _likeness(k, st.s.seed + k)
        st.face.append(
            im[W - 1 - 560 - 200 : W - 1 - 560 + TALL, 540 - HALF : 540 + HALF].astype(np.float32)
        )
    # bulbs on long flexes, truly chaotic
    st.lamp = dangle(
        np.repeat(np.array([[200, 540, 880]]) + 1100j, T, 0),
        dice.choice([-1, 1], (2, 3)) * dice.uniform(0.8, 1.3, (2, 3)),
        (112, 104),
        0.0,
        g=9.0,
        drag=0.012,
        px=75,
        extra=(5 * np.sin(2.3 * t))[:, None],
    )
    # the rags, twenty to a face
    n = 3 * RAGS
    a = np.sqrt(dice.random(n)) * np.exp(2j * np.pi * dice.random(n))
    st.spot = (92 * a.real + 104j * a.imag - 6j).reshape(3, RAGS)
    go = np.interp(
        t, [0, 1.4, 3.4, 5.6, 6.6, 9.6, 11.0, 12.6, 14.4], [0, 0, 1, 0.9, 0.25, 1.1, 1.1, 0.5, 0.06]
    )
    top = np.repeat(st.spot.reshape(1, n), T, 0)
    push = 9 * np.sin(np.outer(t, dice.uniform(1.2, 3.4, n)) + dice.uniform(0, 6, n))
    p = dangle(
        top,
        dice.uniform(-2, 2, (2, n)),
        (34, 32),
        dice.normal(0, 3, (2, n)),
        g=4.0,
        drag=0.02,
        px=60,
        extra=push,
    )
    pull = (p[2] - top + 30j).reshape(T, 3, RAGS)
    spin = np.gradient(np.angle(p[2] - p[1] + 1e-6), axis=0).reshape(T, 3, RAGS)
    spin = np.clip((spin + 0.5) % 1.0 - 0.5, -0.4, 0.4)
    # they are livelier under a lamp
    near = np.exp(
        -((abs(st.lamp[2].real[:, :, None] - np.array([180, 540, 900])[None, None]) / 150) ** 2)
    ).max(1)
    st.pull = pull * go[:, None, None] * (0.75 + 0.55 * near[:, :, None])
    st.spin = spin * go[:, None, None]
    st.near = near
    st.cord = dangle(
        np.repeat((np.linspace(14, 1066, 46) + 1042j)[None], T, 0),
        dice.uniform(-0.2, 0.2, (2, 46)),
        (dice.uniform(40, 80, 46), 34),
        0.0,
        g=8.0,
        drag=0.03,
        px=70,
        extra=11 * np.sin(1.6 * t[:, None] + np.arange(46) * 0.31),
    )
    sh = Sheet(
        _byte(
            np.clip(
                np.ones((W, W, 3))
                * ORANGE
                * (1 + 0.035 * noise(3, 160) + 0.02 * noise(4, 3))[..., None],
                0,
                1,
            )
        )
    )
    a = np.linspace(0, np.pi, 50)
    for k, m in enumerate(MID):  # in each a round floor, a rail and a cage of white lines
        x = m.real
        sh.fill(
            np.r_[
                x - 176 + 0j,
                x - 176 + 316j,
                x - 176 * np.cos(a) + 316j + 62j * np.sin(a),
                x + 176 + 0j,
            ],
            SAND if k != 1 else ROSE * 0.95,
        )
        for i in range(110):
            q = x + dice.uniform(-170, 160) + 1j * dice.uniform(4, 330)
            sh.line([q, q + dice.uniform(6, 20)], 2, PLUM, 0.22)
        puddle = loop(
            [
                x - 130 + 60j,
                x - 60 + 118j,
                x + 40 + 96j,
                x + 150 + 130j,
                x + 120 + 52j,
                x + 20 + 22j,
                x - 70 + 14j,
            ],
            50,
        )  # a shadow that has run out of him
        sh.fill(puddle, (BLACK, PLUM, SLATE * 0.6)[k])
        for r in (0, 11):
            sh.line(
                np.r_[
                    x - 176 + (430 + r) * 1j,
                    x - 150 * np.cos(a) + (430 + r) * 1j - 74j * np.sin(a),
                    x + 176 + (430 + r) * 1j,
                ],
                5,
                BLACK if r else SLATE,
            )
    return sh.image


def _cage(sh, x, front):
    a = [x - 148 + 262j, x + 148 + 262j, x + 148 + 846j, x - 148 + 846j]
    b = [x - 104 + 330j, x + 104 + 330j, x + 104 + 790j, x - 104 + 790j]
    if not front:
        sh.line([*b, b[0]], 2.4, WHITE, 0.85)
        for p, q in zip(a, b):
            sh.line([p, q], 2.4, WHITE, 0.85)
    else:
        sh.line([*a, a[0]], 3, WHITE, 0.9)


def _stool(sh, x, k):
    """The furniture he designed before he painted: a round seat on a bent tube."""
    c = (SLATE, BLUE, SLATE)[k]
    for s in (-1, 1):
        z = curve([x + 96 * s + 330j, x + 120 * s + 200j, x + 84 * s + 84j, x - 20 * s + 70j], 20)
        sh.line(z, 13, BLACK), sh.line(z, 6, WHITE)
    sh.fill(oval(x + 336j, 158, 40), BLACK), sh.fill(oval(x + 346j, 156, 38), c), sh.line(
        oval(x + 346j, 156, 38, 0, True), 4, BLACK
    )


def _smear(st, f, k):
    """The painted face as the rags have it now."""
    im = st.face[k]
    h, w = im.shape[:2]
    s = 6
    y, x = np.mgrid[0 : h // s + 2, 0 : w // s + 2] * float(s)
    z = (x - HALF) + 1j * (TALL - y)
    move = np.zeros(z.shape, complex)
    for i in range(RAGS):
        d = z - st.spot[k, i] - 0.35 * st.pull[f, k, i]
        g = np.exp(-(abs(d) ** 2) / 1500.0)
        move += 0.62 * g * st.pull[f, k, i] + g * d * (np.exp(5.0j * st.spin[f, k, i]) - 1)
    size = abs(move)
    move = move * np.minimum(1, 74 / np.maximum(size, 1e-6))
    dx, dy = (zoom(v, s, order=1)[:h, :w] for v in (move.real, move.imag))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    at = [yy + dy, xx - dx]
    return np.stack(
        [map_coordinates(im[..., c], at, order=1, mode="nearest") for c in range(3)], -1
    ), np.hypot(dx, dy)


def paint(sh, st, f, t):
    for k, m in enumerate(MID):
        x = m.real
        _cage(sh, x, False)
        _stool(sh, x, k)
        im, size = _smear(st, f, k)
        h, w = im.shape[:2]
        x0, y0 = int(x) - HALF, W - 1 - 560 - 200 - 60
        lamp = st.near[f, k]
        paint_ = abs(im - (255 * ORANGE)).max(-1)
        a = np.clip((paint_ - 26) / 30, 0, 1)[..., None]
        light = 0.86 + 0.24 * lamp
        # where the paint has been dragged furthest the canvas shows through in streaks
        ridge = 1 + 0.10 * np.sin(0.9 * size)[..., None] * np.clip(size / 40, 0, 1)[..., None]
        lo, hi = max(0, -x0), min(w, W - x0)
        box = sh.im[y0 : y0 + h, x0 + lo : x0 + hi, :3]
        box[:] = np.clip(
            box * (1 - a[:, lo:hi]) + im[:, lo:hi] * light * ridge[:, lo:hi] * a[:, lo:hi], 0, 255
        ).astype(np.uint8)
        _cage(sh, x, True)
    for x in (360, 720):  # three canvases in three gold frames
        sh.fill([x - 9 + 0j, x + 9, x + 9 + 1080j, x - 9 + 1080j], WHITE), sh.line(
            [x - 9 + 0j, x - 9 + 1080j], 4, HAIR
        ), sh.line([x + 9 + 0j, x + 9 + 1080j], 4, HAIR)
    sh.fill([0 + 1042j, W + 1042j, W + 1080j, 1080j], PLUM), sh.line(
        [0 + 1042j, W + 1042j], 4, BLACK
    )
    for k in range(st.cord.shape[2]):  # cords of the blinds
        z = curve(st.cord[:, f, k], 8)
        sh.line(z, 2.6, BLACK), sh.dot(z[-1], 6.5, WHITE if k % 3 else BLOOD, 1, 1.0, 0, BLACK, 2)
    for k in range(3):
        a, b, c = st.lamp[:, f, k]
        d = (c - b) / max(abs(c - b), 1e-6)
        sh.line([a, b, c - 24 * d], 6, BLACK), sh.dot(b, 5, BLACK)
        sh.glow(oval(c, 40, 40), WHITE, 34, 0.75)
        sh.line([c - 30 * d, c - 12 * d], 19, BLACK, 1, "butt"), sh.fill(
            loop(
                [
                    c - 14 * d + 8j * d,
                    c + 6 * d + 23j * d,
                    c + 32 * d,
                    c + 6 * d - 23j * d,
                    c - 14 * d - 8j * d,
                ],
                30,
            ),
            WHITE,
            1,
            BLACK,
            3,
        ), sh.line(
            curve(
                [c - 6 * d + 6j * d, c + 10 * d + 7j * d, c + 10 * d - 7j * d, c - 6 * d - 6j * d],
                12,
            ),
            2.5,
            ORANGE,
        )
        n = 1j * d  # one of his arrows points to it
        e = c + 78 * n * (1 if (c + 78 * n).imag < 1000 else -1)
        u = (c - e) / abs(c - e)
        sh.line([e, e + 30 * u], 5, BLACK), sh.fill(
            [e + 44 * u, e + 26 * u + 9j * u, e + 26 * u - 9j * u], BLACK
        )


def finish():
    n = (1 + 0.035 * noise(8, 0.9) + 0.02 * noise(9, 3)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
