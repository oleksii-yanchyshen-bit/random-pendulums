"""Everything is string: a cat, a teapot, an elephant, each of them one closed thread that trembles. What falls
into the black hole comes undone and is wound round the horizon; the horizon keeps the picture in coarse
grains, stirs it, and gives it back. Nothing is lost; not even the beard. San Francisco, 1967."""

import numpy as np
from PIL import Image, ImageDraw

from artists import loop, _byte, _COLS, _ROWS
from oscillators import FPS, network
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

RED, PINK, ORANGE, GREEN = col("#f0203f"), col("#ff5fb0"), col("#ff9a12"), col("#14b866")
BLUE, VIOLET, YELLOW, DARK = col("#1c55e0"), col("#5b1a9c"), col("#ffe03a"), col("#170826")
MINT, WHITE = col("#8ff0d0"), col("#fff6dc")
HOLE = 540 + 325j
N, STRANDS, LINKS, GRAIN = 110, 36, 14, 24
SHAPES = {  # each of them can be drawn without lifting the pen
    "elephant": (
        (-0.9, 0.35),
        (-0.5, 0.62),
        (0.1, 0.62),
        (0.4, 0.75),
        (0.8, 0.62),
        (0.95, 0.2),
        (1.0, -0.3),
        (1.2, -0.42),
        (1.3, -0.2),
        (1.42, -0.3),
        (1.25, -0.68),
        (0.9, -0.6),
        (0.76, -0.1),
        (0.52, -0.12),
        (0.5, -0.8),
        (0.16, -0.8),
        (0.12, -0.3),
        (-0.3, -0.3),
        (-0.34, -0.8),
        (-0.7, -0.8),
        (-0.74, -0.2),
        (-0.95, 0),
        (-1.15, -0.3),
        (-1.05, 0.15),
    ),
    "fish": (
        (1.05, 0.0),
        (0.6, 0.42),
        (0.1, 0.55),
        (-0.3, 0.36),
        (-0.62, 0.1),
        (-1.1, 0.5),
        (-0.95, 0.0),
        (-1.1, -0.5),
        (-0.62, -0.1),
        (-0.3, -0.36),
        (0.1, -0.5),
        (0.6, -0.4),
    ),
    "cat": (
        (-0.55, -0.9),
        (-0.6, -0.2),
        (-0.35, 0.15),
        (-0.5, 0.45),
        (-0.5, 1.0),
        (-0.22, 0.78),
        (0.1, 0.78),
        (0.36, 1.0),
        (0.4, 0.45),
        (0.25, 0.15),
        (0.55, -0.2),
        (0.6, -0.6),
        (0.95, -0.6),
        (1.0, -0.05),
        (0.8, 0.2),
        (1.1, 0.25),
        (1.25, -0.2),
        (1.1, -0.85),
        (0.6, -0.95),
    ),
    "teapot": (
        (-0.6, 0.35),
        (-0.3, 0.55),
        (-0.1, 0.62),
        (0.0, 0.82),
        (0.1, 0.62),
        (0.3, 0.55),
        (0.6, 0.35),
        (0.72, 0.05),
        (1.0, 0.3),
        (1.2, 0.55),
        (1.32, 0.45),
        (1.0, -0.15),
        (0.65, -0.45),
        (0.4, -0.7),
        (-0.4, -0.7),
        (-0.68, -0.4),
        (-1.1, -0.35),
        (-1.25, 0.1),
        (-1.0, 0.42),
    ),
    "guitar": (
        (-0.12, 1.25),
        (0.12, 1.25),
        (0.09, 0.95),
        (0.08, 0.35),
        (0.36, 0.3),
        (0.44, 0.0),
        (0.3, -0.2),
        (0.56, -0.5),
        (0.45, -0.95),
        (0.0, -1.08),
        (-0.45, -0.95),
        (-0.56, -0.5),
        (-0.3, -0.2),
        (-0.44, 0.0),
        (-0.36, 0.3),
        (-0.08, 0.35),
        (-0.09, 0.95),
    ),
    "duck": (
        (1.1, 0.45),
        (0.8, 0.62),
        (0.62, 0.92),
        (0.25, 0.95),
        (0.1, 0.6),
        (0.22, 0.2),
        (-0.3, 0.1),
        (-0.8, 0.3),
        (-1.15, 0.45),
        (-1.0, -0.2),
        (-0.6, -0.62),
        (0.1, -0.68),
        (0.62, -0.4),
        (0.72, 0.1),
        (0.7, 0.38),
    ),
    "mushroom": (
        (-0.95, 0.1),
        (-0.75, 0.62),
        (0.0, 0.95),
        (0.75, 0.62),
        (0.95, 0.1),
        (0.3, 0.0),
        (0.24, -0.4),
        (0.38, -0.85),
        (-0.38, -0.85),
        (-0.24, -0.4),
        (-0.3, 0.0),
    ),
    "hand": (
        (-0.45, -0.95),
        (-0.5, -0.3),
        (-1.0, 0.1),
        (-0.9, 0.35),
        (-0.42, 0.1),
        (-0.45, 0.85),
        (-0.22, 0.88),
        (-0.14, 0.25),
        (-0.05, 1.05),
        (0.17, 1.05),
        (0.16, 0.25),
        (0.32, 0.88),
        (0.52, 0.82),
        (0.42, 0.1),
        (0.68, 0.45),
        (0.84, 0.35),
        (0.55, -0.35),
        (0.42, -0.95),
    ),
    "snail": (
        (-1.1, -0.6),
        (-0.6, -0.4),
        (-0.75, 0.2),
        (-0.35, 0.75),
        (0.2, 0.7),
        (0.5, 0.2),
        (0.4, -0.25),
        (0.75, -0.2),
        (0.85, 0.35),
        (0.75, 0.75),
        (0.9, 0.78),
        (1.0, 0.45),
        (1.15, 0.75),
        (1.28, 0.7),
        (1.15, 0.2),
        (1.1, -0.35),
        (0.8, -0.66),
        (0.0, -0.72),
    ),
    "star": tuple(
        (r * np.sin(k * np.pi / 5), r * np.cos(k * np.pi / 5))
        for k in range(10)
        for r in ((1.05, 0.48)[k % 2],)
    ),
    "heart": (
        (0.0, -0.95),
        (0.75, -0.2),
        (0.95, 0.35),
        (0.6, 0.78),
        (0.2, 0.7),
        (0.0, 0.38),
        (-0.2, 0.7),
        (-0.6, 0.78),
        (-0.95, 0.35),
        (-0.75, -0.2),
    ),
    "bottle": (
        (-0.12, 1.15),
        (0.12, 1.15),
        (0.13, 0.6),
        (0.4, 0.25),
        (0.42, -0.9),
        (-0.42, -0.9),
        (-0.4, 0.25),
        (-0.13, 0.6),
    ),
}
EYES = {
    "elephant": (0.62, 0.38),
    "fish": (0.62, 0.1),
    "cat": (0.08, 0.5),
    "duck": (0.55, 0.62),
    "snail": (1.0, 0.1),
}
SPOTS = [
    540 + m * x + 1j * y
    for x, y in ((448, 655), (448, 475), (448, 290), (452, 100), (296, 545), (285, 95))
    for m in (-1, 1)
]


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 2.95), 0.4, 1.6)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(0.6, 0.9) * rng.choice((-1, 1)), 0.5)
    return s


def _even(points):
    """N points at equal distances along a closed line; the last gap is where it will be cut."""
    z = loop([x + 1j * y for x, y in points], 400)
    z = np.append(z, z[0])
    s = np.append(0, np.cumsum(abs(np.diff(z))))
    u = np.linspace(0, s[-1], N, endpoint=False)
    return np.interp(u, s, z.real) + 1j * np.interp(u, s, z.imag)


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.unit = 15.0 / max((st.T - 1) / FPS, 1e-6) if st.T < 300 else 1.0
    st.names = [list(SHAPES)[i] for i in r.permutation(len(SHAPES))]
    n = len(st.names)
    st.shape = np.stack([_even(SHAPES[k]) for k in st.names])
    st.fall = 0.4 + 0.5 * r.permutation(n)  # when each begins to fall
    st.sink = st.fall + 2.5  # is wound up
    st.back = 9.3 + 0.27 * r.permutation(n)  # and comes out again
    st.side = np.where(np.arange(n) % 2, 1, -1)
    # every thread: a chain of masses, pulled towards what it is just now part of
    q, v = np.zeros((n, N), complex), np.zeros((n, N), complex)
    st.q, st.m = np.zeros((st.T, n, N), complex), np.zeros((st.T, n))
    st.mid, st.eye = np.zeros((st.T, n), complex), np.ones((st.T, n), complex)
    ph = r.uniform(0, 6.28, (4, n, 1))
    j = np.linspace(0, 1, N)[None]
    sub = 6
    h = 1 / FPS / sub
    for f in range(st.T):
        for i in range(sub):
            t = (f + i / sub) / FPS * st.unit
            goal, m, c, e = _where(st, t)
            if f == i == 0:
                q = goal.copy()
            lap = np.zeros_like(q)
            lap[:, 1:-1] = (
                q[:, 2:]
                + q[:, :-2]
                - 2 * q[:, 1:-1]
                - (goal[:, 2:] + goal[:, :-2] - 2 * goal[:, 1:-1])
            )
            out = (q - HOLE) / (abs(q - HOLE) + 1e-9)
            tremble = np.sin(2 * np.pi * 3 * j + 9 * t + ph[0]) * np.sin(4.3 * t + ph[1]) + np.sin(
                2 * np.pi * 5 * j - 13 * t + ph[2]
            )
            wild = np.where(m[:, None] > 0.5, 1.0, 0.33)
            F = (
                95 * (goal - q)
                + 900 * lap
                + 640
                * wild
                * tremble
                * (out * m[:, None] + 1j * np.exp(2j * np.pi * j + 1j * ph[3]) * (1 - m[:, None]))
            )
            v = (v + h * F) / (1 + 2.6 * h)
            q = q + h * v
        st.q[f], st.m[f], st.mid[f], st.eye[f] = q, m, c, e
    # the beard: strings that the hole would like to have
    c = st.Z(st.node[st.s.hero])
    st.root = 0.97 * curve([complex(_at(*p)) for p in CHIN], STRANDS)
    z, edge, held = [], [], []
    for k in range(STRANDS):
        held.append(len(z))
        for i in range(LINKS):
            if i:
                edge.append((len(z) - 1, len(z)))
            z.append(st.root[k] * (1 + 0.12 * i) - 9j * i)
    tip = np.tile(np.arange(LINKS) / (LINKS - 1.0), STRANDS)
    who = np.repeat(np.arange(STRANDS), LINKS)
    way = np.where(st.root.real < st.root.real.mean(), 1, -1)[who]

    def suck(t, z, v):
        f = min(int(t * FPS), st.T - 1)
        d = HOLE - (c[f] + z)
        far = abs(d)
        e = d / (far + 1e-6)
        F = (
            1500 * e * tip**0.5
            - 5200 * e * np.clip(1 - far / 205, 0, 1)
            + 620 * way * 1j * e * np.exp(-((far - 190) ** 2) / 9000)
        )
        return (
            F
            + 900 * tip * np.sin(6.1 * t + 0.7 * who + 7 * tip) * 1j * e
            + 380 * np.sin(2.3 * t + 1.7 * who) * tip
        )

    long = np.repeat(25 + 5 * np.sin(np.linspace(0, np.pi, STRANDS)), LINKS - 1)
    st.beard = network(st.T, z, edge, 2600.0, long, 1.0, 0.0, 0.0, 1.1, held, suck, 24)
    # the grains of the horizon: what was swallowed, as a coarse picture, and its stirring
    st.seen = np.zeros((n, GRAIN, GRAIN), bool)
    for i in range(n):
        im = Image.new("L", (GRAIN * 8, GRAIN * 8))
        z = st.shape[i] - (st.shape[i].real.max() + st.shape[i].real.min()) / 2
        ImageDraw.Draw(im).polygon(
            [(GRAIN * 4 + 62 * p.real, GRAIN * 4 - 62 * p.imag) for p in z], fill=255
        )
        st.seen[i] = np.asarray(im.resize((GRAIN, GRAIN), Image.BOX)) > 110
    st.when = r.uniform(0, 1, (GRAIN, GRAIN))
    st.noise = r.uniform(0, 6.28, (2, GRAIN, GRAIN))
    x, y = _COLS - HOLE.real, (W - 1 - _ROWS) - HOLE.imag
    st.far, st.ang = np.hypot(x, y).astype(np.float32), np.arctan2(y, x).astype(np.float32)
    return np.zeros((W, W, 3), np.uint8)


def _radius(st, t):
    """The horizon grows with everything it has to remember."""
    inside = np.clip((t - st.sink) / 0.4, 0, 1) * (1 - np.clip((t - st.back) / 0.5, 0, 1))
    return 104 + 5.2 * inside.sum(), inside


def _where(st, t):
    """For every thread the place it is drawn to, how far it is undone, its middle and its turn."""
    n = len(st.names)
    k = np.arange(n)
    R, inside = _radius(st, t)
    u = np.clip((t - st.fall) / (st.sink - st.fall), 0, 1)
    # in along a spiral, from the side and underneath
    spot = np.array(SPOTS)[:n]
    b0, r0 = np.angle(spot - HOLE), abs(spot - HOLE)
    r = r0 + (R + 40 - r0) * u**1.8
    a = b0 - st.side * 3.6 * u**2.2
    c = (
        HOLE
        + r * np.exp(1j * a)
        + (1 - u) * (14 * np.sin(1.9 * t + 2 * k) + 14j * np.sin(2.6 * t + k))
    )
    m = np.clip((t - st.sink + 0.75) / 0.75, 0, 1)
    turn = a - b0 + 0.25 * np.sin(2.1 * t + k)
    size = np.full(n, 68.0)
    o = np.clip((t - st.back) / 1.7, 0, 1)
    o = o * o * (3 - 2 * o)
    b = b0
    rr = R + 40 + (abs(spot - HOLE) - R - 40) * o
    leave = HOLE + rr * np.exp(1j * (b + 2.2 * (1 - o) * st.side)) + 9j * np.sin(3 * t + k)
    gone = t > st.back
    c = np.where(gone, leave, c)
    m = np.where(gone, 1 - np.clip((t - st.back) / 0.9, 0, 1), m)
    m = m * m * (3 - 2 * m)
    turn = np.where(gone, 0.22 * np.sin(2.6 * t + k), turn)
    e = size * np.exp(1j * turn)
    body = c[:, None] + e[:, None] * st.shape
    p = body - HOLE
    base = np.angle(c - HOLE)[:, None]
    rad, phi = abs(p), base + np.angle(p * np.exp(-1j * base))
    layer = (inside[None] * (st.sink[None] < st.sink[:, None])).sum(1)
    s = np.linspace(0, 1, N, endpoint=False)[None]
    full = R + 13 + 8.0 * layer[:, None]
    m = m[:, None]
    rad = rad + (full - rad) * m
    phi = phi + (base + 2 * np.pi * (s - 0.5) - phi) * m
    return HOLE + rad * np.exp(1j * phi), m[:, 0], c, e


def _thread(sh, z, w, c, closed):
    if closed:
        z = np.append(z, z[:2])
    sh.line(z, w + 8, DARK)
    sh.line(z, w, c)


def _at(x, y):
    """The points of the head were read off a photograph; here they become a place round its middle."""
    return 0.55 * (np.asarray(x, float) - 668) + 0.55j * (512 - np.asarray(y, float))


CHIN = (
    (492, 800),
    (505, 868),
    (560, 892),
    (640, 884),
    (715, 858),
    (770, 806),
    (806, 742),
    (818, 690),
)


def _susskind(sh, c, t, look, awe):
    """In the manner of the posters: no greys, a swelling line, colours that quarrel."""
    X = lambda *p: c + _at(*np.array(p, float).T)
    G = lambda *p, n=70: loop(list(X(*p)), n)
    L = lambda *p, n=24: curve(list(X(*p)), n)
    fill = lambda p, k, w=0, n=70: sh.fill(G(*p, n=n), k, 1, DARK if w else None, w)
    # the dome, the back of the head and the profile in one line
    head = (
        (430, 470),
        (426, 400),
        (440, 335),
        (480, 278),
        (540, 226),
        (605, 184),
        (672, 166),
        (742, 170),
        (806, 198),
        (862, 246),
        (904, 310),
        (932, 380),
        (940, 452),
        (932, 520),
        (908, 592),
        (862, 660),
        (800, 730),
        (640, 800),
        (520, 760),
        (490, 690),
        (462, 676),
        (438, 660),
        (436, 632),
        (448, 590),
        (458, 548),
        (440, 512),
    )
    fill(head, ORANGE, 9, 190)
    # planes: light on the forehead, shade at the temple, in the socket, below the cheekbone
    fill(
        (
            (462, 338),
            (500, 286),
            (560, 236),
            (622, 200),
            (640, 214),
            (590, 262),
            (548, 318),
            (500, 344),
        ),
        YELLOW,
    )
    fill(
        (
            (652, 214),
            (720, 196),
            (770, 226),
            (772, 280),
            (742, 350),
            (704, 408),
            (716, 470),
            (690, 520),
            (650, 486),
            (664, 420),
            (646, 352),
            (668, 290),
        ),
        PINK,
    )
    fill(
        (
            (640, 560),
            (700, 520),
            (728, 560),
            (706, 632),
            (676, 690),
            (628, 706),
            (604, 666),
            (626, 616),
        ),
        RED,
    )
    fill(((596, 590), (640, 566), (650, 610), (622, 664), (600, 650)), PINK, n=40)
    # cropped hair round the ear
    hair = (
        (768, 268),
        (806, 228),
        (858, 246),
        (902, 312),
        (930, 382),
        (938, 452),
        (930, 520),
        (906, 590),
        (884, 596),
        (892, 500),
        (874, 430),
        (838, 396),
        (796, 404),
        (776, 450),
        (752, 512),
        (722, 470),
        (700, 420),
        (736, 378),
        (764, 330),
    )
    fill(hair, VIOLET, 5, 110)
    r = np.random.default_rng(3)
    for k in range(120):
        x, y = r.uniform(700, 936), r.uniform(236, 590)
        dome = ((x - 790) / 150) ** 2 + ((y - 430) / 205) ** 2
        if (
            dome > 0.94
            or (y > 392 and 748 < x < 896)
            or x < 772 - 0.45 * abs(y - 420) ** 1.0 * (y < 420)
        ):
            continue
        p = X((x, y), (x + 9, y + 21))
        sh.line(p + 0.8 * np.sin(9 * t + k), 3.6, (WHITE, MINT, BLUE)[k % 3])
    # the ear
    ear = (
        (790, 426),
        (812, 400),
        (848, 398),
        (878, 432),
        (890, 490),
        (876, 552),
        (842, 588),
        (816, 566),
        (808, 510),
    )
    fill(ear, PINK, 7, 60)
    sh.line(L((808, 440), (836, 418), (862, 446), (868, 500), (850, 548)), 6, RED)
    sh.line(L((822, 470), (842, 480), (836, 520), (818, 530)), 6, DARK)
    # a forehead that has been raised at many a lecture
    up = -9 * awe
    for p in (
        ((438, 402), (478, 396), (524, 366), (580, 350)),
        ((440, 424), (488, 414), (534, 386), (590, 374)),
        ((446, 444), (490, 436), (520, 418)),
    ):
        sh.line(L(*[(x, y + up) for x, y in p]), 6, RED)
    # the far eye, just seen
    fill(((420, 506), (440, 500), (460, 512), (452, 532), (436, 530)), VIOLET, n=30)
    fill(((424, 512), (442, 506), (454, 514), (442, 522)), WHITE, n=24)
    sh.dot(X((437 + 4 * look.real, 514))[0], 4.5, DARK)
    fill(
        ((406, 468), (430, 462 + up), (456, 486 + up), (462, 506), (440, 496), (416, 492)),
        DARK,
        n=36,
    )
    # the near one lies deep, with a lid and two bags
    fill(
        (
            (474, 512),
            (500, 496),
            (560, 492),
            (612, 506),
            (618, 540),
            (586, 574),
            (540, 572),
            (504, 548),
        ),
        VIOLET,
        n=60,
    )
    wide = 3 + 9 * awe
    if t % 3.4 < 0.13:
        sh.line(L((500, 522), (545, 530), (592, 520)), 7, DARK)
    else:
        rim = [(500, 524), (520, 510 - wide), (552, 506 - wide), (592, 520), (560, 534), (524, 534)]
        fill(rim, WHITE, 5, 50)
        q = X((544 + 15 * look.real, 520 - 5 * look.imag - 0.4 * wide))[0]
        sh.dot(q, 7.5 + 1.2 * awe, BLUE, 1, 1, 0, DARK, 3)
        sh.dot(q, 3.4, DARK)
        sh.line(L((494, 522), (520, 505 - wide), (554, 500 - wide), (602, 518)), 7, DARK)
    sh.line(L((508, 548), (540, 566), (578, 562), (606, 536)), 5, DARK)
    sh.line(L((516, 566), (552, 586), (594, 578), (622, 548)), 5, RED)
    for p in (((622, 508), (652, 496)), ((624, 524), (658, 522))):
        sh.line(X(*p), 4, RED)
    brow = (
        (470, 498),
        (482, 470),
        (520, 454),
        (572, 464),
        (628, 490),
        (606, 500),
        (556, 490),
        (506, 494),
        (486, 512),
    )
    fill([(x, y + up) for x, y in brow], DARK, n=60)
    for k in range(10):
        x = 484 + 14 * k
        y = 476 - 15 * np.sin(np.pi * (k + 2) / 13) + up
        sh.line(X((x, y + 16), (x + 13, y - 9 + 2 * (k > 6) * (k - 6))), 5, DARK)
        sh.line(X((x + 3, y + 13), (x + 11, y + 1)), 2.5, MINT)
    # the beard, full and short
    beard = (
        (752, 508),
        (742, 560),
        (716, 628),
        (690, 690),
        (640, 712),
        (604, 690),
        (556, 668),
        (508, 672),
        (476, 690),
        (472, 716),
        (492, 742),
        (494, 770),
        *CHIN,
        (826, 640),
        (800, 590),
        (770, 548),
    )
    fill(beard, WHITE, 7, 150)
    fill(
        (
            (726, 640),
            (770, 560),
            (806, 610),
            (818, 680),
            (802, 744),
            (762, 806),
            (700, 850),
            (676, 800),
            (700, 730),
        ),
        VIOLET * 0.45 + WHITE * 0.55,
    )
    hue = (YELLOW, MINT, PINK, ORANGE)
    for k in range(230):  # hair by hair, every one trembles
        x, y = r.uniform(478, 822), r.uniform(560, 880)
        left = 494 if y > 742 else 560 + 0 * y
        edge = (
            np.interp(y, (508, 560, 628, 690, 712), (756, 746, 722, 700, 648)) if y < 712 else left
        )
        right = np.interp(
            y, (560, 600, 690, 742, 806, 858, 890), (766, 800, 812, 800, 764, 706, 620)
        )
        if not (edge + 6 < x < right - 6) or (490 < x < 616 and 706 < y < 776):
            continue
        lean = -6 + 16 * (x - 640) / 180
        w = 1.6 * np.sin(8 * t + 0.05 * x + k)
        sh.line(
            X((x, y - 11), (x - 0.4 * lean + w, y), (x - lean + 2 * w, y + 12)),
            4.4,
            hue[k % 4] if x < 720 or k % 3 else BLUE,
        )
    for k in range(13):  # the moustache is cropped and lies in it
        x = 482 + 11 * k
        y = 684 + 0.0011 * (x - 520) ** 2
        sh.line(X((x + 5, y - 6), (x - 2 + np.sin(9 * t + k), y + 21)), 4.4, hue[(k + 1) % 4])
    # half open: he is just explaining it
    o = 8 + 20 * awe + 7 * abs(np.sin(4.4 * t))
    fill(
        (
            (502, 730),
            (540, 722),
            (600, 732),
            (586, 742 + 0.6 * o),
            (546, 746 + o),
            (512, 740 + 0.8 * o),
        ),
        DARK,
        n=44,
    )
    fill(
        (
            (512, 740 + 0.8 * o),
            (546, 742 + o),
            (584, 740 + 0.6 * o),
            (570, 752 + o),
            (542, 760 + o),
            (518, 752 + o),
        ),
        RED,
        n=36,
    )
    # the nose, long and heavy
    nose = (
        (462, 546),
        (478, 520),
        (500, 560),
        (520, 606),
        (544, 622),
        (548, 650),
        (524, 668),
        (486, 676),
        (456, 676),
        (436, 656),
        (438, 626),
        (450, 588),
    )
    fill(nose, ORANGE, 0, 70)
    fill(
        (
            (484, 536),
            (500, 562),
            (520, 606),
            (544, 622),
            (547, 650),
            (522, 664),
            (506, 640),
            (490, 600),
        ),
        RED,
        n=44,
    )
    fill(((446, 610), (458, 580), (468, 600), (462, 636), (448, 646)), YELLOW, n=30)
    sh.line(
        L((462, 540), (450, 588), (438, 626), (436, 656), (456, 676), (488, 676), (512, 664)),
        8,
        DARK,
    )
    sh.line(L((512, 664), (540, 660), (550, 640), (542, 618), (526, 612)), 6, DARK)
    fill(((484, 668), (500, 654), (520, 660), (508, 670)), DARK, n=24)
    sh.line(L((560, 616), (588, 650), (606, 688)), 6, DARK)


def paint(sh, st, f, t0):
    t = t0 * st.unit
    R, inside = _radius(st, t)
    r, a = st.far, st.ang
    # space runs down the drain
    arm = 9 * a + 520 / (r / 60 + 1.2) ** 1.1 * 0.12 + 1.9 * np.log(r / 40 + 1) * 3 + 2.6 * t
    v = np.sin(arm + 0.9 * np.sin(r / 48 - 3.1 * t) + 0.7 * np.sin(4 * a - 1.3 * t))
    cols = np.stack([VIOLET * 0.75, BLUE * 0.8, col("#2a0f5e"), col("#8a1fa8")]).astype(np.float32)
    lev = np.clip((v + 1) * 2, 0, 3.999)
    im = cols[lev.astype(int)]
    line = np.clip((0.05 - abs(lev - np.round(lev))) * 26, 0, 1) * (lev > 0.5) * (lev < 3.5)
    sh.im[..., :3] = _byte(im * (1 - line[..., None]) + DARK * line[..., None])
    c = st.Z(st.node[st.s.hero, f])
    n = len(st.names)
    awe = float(
        np.clip(3 * max((np.exp(-(((t - s) / 0.5) ** 2)) for s in st.sink), default=0) - 1, 0, 1)
    ) * 0.6 + 0.4 * (t > 12.6)
    for i in range(5, -1, -1):
        b = np.linspace(0, 2 * np.pi, 170)
        z = (
            c
            + 14j
            + (212 + 17 * i + (5 + 3 * i) * np.sin(11 * b + 2.4 * t - 0.6 * i)) * np.exp(1j * b)
        )
        sh.fill(z, (YELLOW, ORANGE, PINK, RED, VIOLET, DARK)[i], 1, DARK, 3)
    # the horizon and its grains
    sh.dot(HOLE, R + 9, YELLOW)
    sh.dot(HOLE, R + 3, PINK)
    sh.dot(HOLE, R - 3, DARK)
    if (inside > 0).any() or t > st.sink.min():
        due = [i for i in range(n) if 0 < st.back[i] - t < 0.27 * 1.01]
        done = sorted((i for i in range(n) if st.sink[i] <= t), key=lambda i: st.sink[i])
        last = due[0] if due else done[-1] if done else 0
        age = (
            np.clip((t - st.sink[last]) / 0.9, 0, 1)
            if not due
            else np.clip((st.back[last] - t) / 0.27, 0, 1) * 0.6
        )
        full = inside.sum() / n
        stir = (
            np.sin(5 * t + st.noise[0])
            + np.sin(7.3 * t + st.noise[1])
            + 1.6 * np.sin(0.6 * np.arange(GRAIN) + 4 * t)
            > 2.2 - 2.0 * full
        )
        on = np.where(st.when < 0.85 * age, stir, st.seen[last])
        cell = 2 * (R - 8) / GRAIN
        y, x = np.nonzero(on)
        q = HOLE + cell * (x - GRAIN / 2 + 0.5) - 1j * cell * (y - GRAIN / 2 + 0.5)
        fade = float(np.clip(inside.sum() / 1.0, 0, 1))
        for k in np.flatnonzero(abs(q - HOLE) < R - 0.7 * cell - 5):
            g = 0.40 * cell
            sh.fill(
                [q[k] - g - 1j * g, q[k] + g - 1j * g, q[k] + g + 1j * g, q[k] - g + 1j * g],
                (MINT, GREEN, YELLOW)[(x[k] + 2 * y[k]) % 3],
                fade,
            )
    tint = (GREEN, YELLOW, RED, MINT, ORANGE, PINK)
    order = np.argsort(-st.m[f])
    for i in order[st.m[f][order] > 0.98]:
        _thread(sh, st.q[f, i], 5, tint[i % 6], True)
    near = [
        i
        for i in range(n)
        if st.m[f, i] < 0.5 and t > st.fall[i] and abs(st.mid[f, i] - HOLE) < 640
    ]
    prey = min(near, key=lambda i: abs(st.mid[f, i] - HOLE), default=None)
    d = (st.mid[f, prey] if prey is not None else HOLE) - c
    _susskind(sh, c, t, d / (abs(d) + 1e-9), awe)
    # the beard, hair by hair
    z = c + st.beard[f].reshape(STRANDS, LINKS)
    for k in np.argsort(-abs(np.arange(STRANDS) - STRANDS / 2), kind="stable"):
        p = curve(z[k], 34)
        s = np.linspace(1, 0.35, 34)
        sh.tape(p, 20 * s, DARK)
        sh.tape(p, 12 * s, (WHITE, YELLOW, MINT, WHITE, PINK)[k % 5])
    for i in order[st.m[f][order] <= 0.98]:
        q, m = st.q[f, i], st.m[f, i]
        cc = tint[i % 6]
        whole = m < 0.02
        if m < 0.25:
            sh.fill(q, cc, 1 - m / 0.25)
            for k in (0.72, 0.45):  # rings, as in agate
                sh.fill(
                    q.mean() + k * (q - q.mean()),
                    tint[(i + (2 if k > 0.6 else 4)) % 6],
                    0.9 * (1 - m / 0.25),
                )
        _thread(sh, q, 7, cc if m > 0.3 else WHITE, whole)
        if whole and st.names[i] in EYES:
            p = st.mid[f, i] + st.eye[f, i] * complex(*EYES[st.names[i]])
            sh.dot(p, 9, WHITE, 1, 1, 0, DARK, 4)
            sh.dot(p + 2, 3.5, DARK)
    text = "NOTHING IS LOST"
    for k, ch in enumerate(text):  # as he told Hawking for thirty years
        u = np.clip((t - 13.0 - 0.05 * k) / 0.2, 0, 1)
        if u > 0 and ch != " ":
            b = np.pi * 1.5 + (k - (len(text) - 1) / 2) * 0.2
            rr = R + 70 + 5 * np.sin(7 * t + 0.8 * k)
            q = HOLE + rr * np.exp(1j * b)
            up = np.exp(1j * (b + np.pi))
            for g, cc in ((104, DARK), (86, YELLOW)):
                sh.text(ch, q - 0.36 * g * u * up, g * u, cc, 1, b + np.pi / 2, "poster")
