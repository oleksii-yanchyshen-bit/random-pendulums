"""Pierre is not in the café, and his not being there fills the whole of it. The waiter plays at being a waiter,
and so does the next one, and the next. Then it comes over him: the lamps, the cups, the wall and
the roots of the chestnut tree exist, all of them, softly, too much. Nausea; a flat poster."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from artists import loop, oval, _byte, _COLS, _ROWS
from oscillators import FPS, hang, network, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

SKY, RED, WHITE, BLACK = col("#f3b61f"), col("#d92b20"), col("#fffaf0"), col("#17131a")
BLUE, GREEN, SKIN, GREY = col("#2b5fa8"), col("#2e7d5b"), col("#f3c39b"), col("#8b8791")
BILE, BARK = col("#a9c25d"), col("#3b2320")
GRID, LAMPS, CUPS, LINKS = 20, 11, 6, 20
WAITERS = ((225, 300, 0.92), (418, 402, 0.56), (330, 452, 0.36), (478, 478, 0.24))  # x, y, size
ROOTS = (470, 585, 690, 835, 945, 1040)


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((2.15, 0.75), 0.3, 1.8)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), 0.7)
    return s


def _sick(st, t):
    """How bad it is, from 0 to 1."""
    u = t / max((st.T - 1) / FPS, 1.0)
    return float(np.interp(u, (0, 0.2, 0.62, 0.84, 0.93, 1), (0.10, 0.14, 0.85, 1.0, 0.25, 0.12)))


def ground(st):
    r = np.random.default_rng(st.s.seed)
    # the picture itself is a net of masses on springs that harden as they stretch
    h = 1 / FPS / 6
    d, v = np.zeros((GRID, GRID), complex), np.zeros((GRID, GRID), complex)
    st.sway = np.zeros((st.T, GRID, GRID), complex)
    y, x = np.mgrid[0:GRID, 0:GRID] / (GRID - 1.0)
    p = r.uniform(0, 6.28, 8)
    for f in range(st.T):
        st.sway[f] = d
        k = _sick(st, f / FPS)
        for i in range(6):
            t = (f + i / 6) / FPS
            q = np.pad(d, 1, mode="edge")
            lap = q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4 * d
            wind = np.sin(2.9 * t + 7 * y + p[0]) * np.sin(5 * x + 1.7 * t + p[1])
            wind = wind + 1j * np.sin(3.7 * t + 8 * x + p[2]) * np.sin(6 * y - 2.1 * t + p[3])
            z = (x - 0.64) + 1j * (y - 0.76)  # the cup draws everything round itself
            eddy = 1j * z / (abs(z) + 0.12) * np.exp(-abs(z) / 0.3) * np.sin(1.3 * t)
            F = 70 * lap - 9 * d - 0.012 * abs(d) ** 2 * d + 560 * k * k * wind + 700 * k * k * eddy
            v = (v + h * F) / (1 + 0.9 * h)
            d = d + h * v
    # a string of lamps, each a double pendulum
    b = np.linspace(40, 1040, LAMPS)
    sag = 1000 - 34 * np.sin(np.pi * np.linspace(0, 3, LAMPS)) ** 2
    k = np.array([_sick(st, f / FPS) for f in range(st.T)])[:, None]
    t = np.arange(st.T)[:, None] / FPS
    st.hook = b + 1j * sag + 16 * k * (np.sin(3.1 * t + b / 90) + 1j * np.sin(4.3 * t + b / 60))
    acc = (
        np.gradient(np.gradient(st.hook, axis=0), axis=0) * FPS**2 / 100
        if st.T > 2
        else 0 * st.hook
    )
    ang = swarm(
        st.T, r.uniform(-0.5, 0.5, (2, LAMPS)), 0.0, (0.42, 0.42), 7.0, 0.05, 1.4, 2.2 * acc
    )
    st.lamp = hang(st.hook, ang, 40, 40)
    # trays on springs, towers of cups that are elastic beams
    n = len(WAITERS)
    q, u = np.zeros(n, complex), 60.0 * np.exp(1j * r.uniform(0, 6.28, n))
    c, w = np.zeros((CUPS, n)), np.zeros((CUPS, n))
    st.tray, st.cups = np.zeros((st.T, n), complex), np.zeros((st.T, CUPS, n))
    h = 1 / FPS / 20
    for f in range(st.T):
        st.tray[f], st.cups[f] = q, c
        kk = _sick(st, f / FPS)
        for i in range(20):
            t = (f + i / 20) / FPS
            F = (
                -62 * q
                - 0.02 * abs(q) ** 2 * q
                + (700 + 2100 * kk)
                * (np.cos(5.6 * t + np.arange(n)) + 0.8j * np.sin(8.3 * t + 2 * np.arange(n)))
            )
            u = (u + h * F) / (1 + 0.8 * h)
            q = q + h * u
            low = np.vstack([q.real[None], c[:-1]])
            top = np.vstack([c[1:], c[-1:]])
            w = (w + h * (300 * (low - c) + 300 * (top - c))) / (1 + 2.2 * h)
            c = c + h * w
    # the chestnut root
    z, edges, hold, m = [], [], [], 0
    for x0 in ROOTS:
        hold.append(m)
        for i in range(LINKS):
            z.append(x0 + 14 * np.sin(1.3 * i + x0) + 1j * (-45 - 6 * i))
            if i:
                edges.append((m - 1, m))
            m += 1
    tip = np.tile(np.arange(LINKS) / (LINKS - 1.0), len(ROOTS))
    which = np.repeat(np.arange(len(ROOTS)), LINKS)
    aim = np.array([-120, -40, 30, 30, 60, 20])[which]

    def grow(t, z, v):
        k = _sick(st, t)
        lift = 1j * (1500 * tip * max(k - 0.2, 0)) + 900 * k * tip * np.sin(
            2.6 * t + 1.9 * which + 4.2 * tip
        )
        return lift + 4 * aim * k + 600 * k * tip * np.cos(1.7 * t + 3.1 * which + 7 * tip)

    st.root = network(st.T, z, edges, 2600.0, 25.0, 1.0, 0.0, 260.0, 1.5, hold, grow, 20)
    im = np.ones((W, W, 3)) * SKY
    up = W - 1 - _ROWS
    stripe = (np.floor(_COLS / 54) % 2 == 0)[..., None]  # wallpaper, so that one sees it sway
    im = np.where(stripe, im, col("#efa61a"))
    floor = up < 250
    depth = 1 / (1.18 - np.clip(up, 0, 250) / 250)
    tile = (np.floor((_COLS - 540) * depth / 92) + np.floor(3.2 * depth)) % 2 == 0
    im = np.where(floor[..., None], np.where(tile[..., None], RED, col("#a81d18")), im)
    return _byte(im)


class _At:
    """Draws on the sheet at another place and size."""

    def __init__(self, sh, o, k):
        self.sh, self.o, self.k = sh, o, k

    def z(self, p):
        return self.o + self.k * np.asarray(p, complex)

    def fill(self, p, c):
        self.sh.fill(self.z(p), c)

    def line(self, p, w, c):
        self.sh.line(self.z(p), w * self.k, c)

    def dot(self, p, r, c, sq=1.0):
        self.sh.dot(self.z(p), r * self.k, c, 1, sq)


def _cup(p, q, k=1.0, void=False):
    X = lambda x, y: q + k * (x + 1j * y)
    p.line(curve([X(30, 34), X(60, 34), X(52, 6), X(26, 8)], 10), 10 * k, WHITE)
    p.fill(loop([X(-40, 46), X(-34, 8), X(-14, 0), X(14, 0), X(34, 8), X(40, 46)], 24), WHITE)
    p.fill(oval(X(0, 46), 40 * k, 9 * k), BLACK if void else col("#5a2d17"))
    p.line([X(-52, -3), X(52, -3)], 9 * k, WHITE)


def _waiter(p, t, late, sick, tray, cups):
    """One curve too many; the feet are at 0."""
    step = 6.6 * t - late
    bend = 0.16 + (0.10 + 0.12 * sick) * np.sin(1.6 * t - 0.4 * late)
    hip = 238j + 12j * abs(np.sin(step))
    chest = hip + 212 * np.exp(1j * (np.pi / 2 - bend))
    head = chest + 118 * np.exp(1j * (np.pi / 2 - 1.7 * bend))
    for m in (-1, 1):  # long legs, small quick steps
        a = 0.42 * np.sin(step + (m > 0) * np.pi)
        knee = hip + 118 * np.exp(1j * (-np.pi / 2 + a + 0.15))
        foot = knee + 116 * np.exp(1j * (-np.pi / 2 + 0.4 * a - 0.12))
        p.line([hip, knee, foot], 42, BLACK)
        p.fill(
            loop(
                [
                    foot - 26 + 6j,
                    foot + 20 + 18j,
                    foot + 66 - 10j,
                    foot + 60 - 22j,
                    foot - 26 - 22j,
                ],
                20,
            ),
            BLACK,
        )
        p.line([foot - 20 - 20j, foot + 58 - 20j], 5, WHITE)
    e = np.exp(-1j * bend)
    X = lambda x, y: hip + e * (x + 1j * y)
    p.fill(
        loop(
            [
                X(-62, -6),
                X(-78, 130),
                X(-52, 228),
                X(40, 232),
                X(74, 130),
                X(56, -6),
                X(-20, -30),
                X(-96, -110),
                X(-104, -60),
            ],
            50,
        ),
        BLACK,
    )
    p.fill(loop([X(6, 226), X(46, 196), X(66, 110), X(50, 20), X(20, 90)], 30), WHITE)
    p.fill(
        [X(-20, 6), X(66, 6), X(84 + 8 * np.sin(step), -170), X(-20 + 14 * np.sin(step), -176)],
        WHITE,
    )
    for m in (-1, 1):
        p.fill([X(34, 224), X(34 + 36 * m, 244), X(34 + 36 * m, 206)], RED)
    p.line([chest, head], 34, SKIN)
    H = lambda x, y: head + np.exp(-1.7j * bend) * (x + 1j * y)
    p.fill(
        loop([H(-52, 0), H(-44, 62), H(6, 80), H(50, 58), H(58, 10), H(38, -50), H(-24, -52)], 36),
        SKIN,
    )
    p.fill(loop([H(50, 26), H(104, 14), H(56, 0)], 16), SKIN * 0.93)
    p.fill(loop([H(-58, 6), H(-54, 74), H(8, 96), H(58, 66), H(6, 62), H(-34, 28)], 30), BLACK)
    twirl = 9 * np.sin(5 * t - late)
    for m in (-1, 1):
        p.line(curve([H(46, -10), H(46 + 34 * m, -18), H(46 + 56 * m, 8 + twirl)], 10), 9, BLACK)
    p.dot(H(30, 28), 8, BLACK, 0.15 if (t + late) % 2.3 < 0.12 else 1)
    p.line(H(38, -30) + 15 * np.exp(1j * np.linspace(3.5, 5.6, 9)), 6, RED)
    q = -96 + 652j + tray
    sho = X(-46, 206)
    arm = curve([sho, sho - 118 - 40j, q - 26j], 60)
    d = np.gradient(arm)
    wave = 15 * np.sin(np.linspace(0, 18 * np.pi, 60)) * np.sin(np.linspace(0, np.pi, 60)) ** 0.4
    p.line(arm + 1j * d / abs(d) * wave, 13, BLACK)
    p.dot(q - 22j, 21, SKIN)
    p.line([q - 104, q + 104], 13, GREY)
    for i in range(CUPS):
        _cup(p, q - 40 + (cups[i] - tray.real) + 1j * (12 + 41 * i), 0.8)
    b = q + 62 + 8j
    lean = np.exp(-0.005j * (cups[1] - tray.real) * 4)
    p.fill(
        [
            b + z * lean
            for z in (-17, 17, 17 + 66j, 7 + 92j, 7 + 126j, -7 + 126j, -7 + 92j, -17 + 66j)
        ],
        GREEN,
    )


def _sartre(sh, c, t, sick, look):
    """From the same scissors as the waiter: a few flat shapes, two eyes that do not agree."""
    skin = SKIN + (BILE - SKIN) * np.clip(1.25 * sick - 0.2, 0, 1)
    dark = skin * 0.86
    e = np.exp(1j * (0.05 * np.sin(1.2 * t) + 0.09 * sick * np.sin(2.7 * t)))
    X = lambda x, y: c + e * (x + 1j * y)
    G = lambda *p, n=50: loop([X(*q) for q in p], n)
    left = curve([c - 60 - 112j, c - 215 - 180j, c.real - 268 + 214j], 24)
    right = curve([c.real + 268 + 214j, c + 215 - 180j, c + 60 - 112j], 24)
    sh.fill(np.concatenate([left, right]), BLUE * 0.62)
    sh.fill([c - 46 - 118j, c + 46 - 118j, c + 6 - 320j], WHITE)
    sh.fill([c - 12 - 150j, c + 12 - 150j, c + 20 - 270j, c - 300j, c - 20 - 270j], RED)
    for m in (-1, 1):
        sh.fill([c + 46 * m - 112j, c + 112 * m - 150j, c + 88 * m - 210j, c + 8 * m - 330j], BLACK)
        sh.fill(G((118 * m, 34), (152 * m, 44), (150 * m, -20), (112 * m, -34), n=24), dark)
    puff = 16 * sick * (0.5 + 0.5 * np.sin(5 * t))
    sh.fill(
        G(
            (0, 140),
            (92, 122),
            (126, 40),
            (122 + puff, -52),
            (78, -124),
            (0, -146),
            (-78, -124),
            (-122 - puff, -52),
            (-126, 40),
            (-92, 122),
        ),
        skin,
    )
    sh.fill(G((58, -20), (122 + puff, -40), (80, -122), (10, -144), (62, -84), n=30), dark)
    # hair stuck to a high forehead
    sh.fill(
        G(
            (-128, 26),
            (-138, 104),
            (-70, 166),
            (40, 172),
            (120, 128),
            (134, 34),
            (112, 66),
            (96, 104),
            (30, 112),
            (-40, 128),
            (-98, 96),
        ),
        BLACK,
    )
    for m in (-1, 1):  # glasses; the right eye goes its own way
        o = X(54 * m, 22)
        sh.dot(o, 50, WHITE, 1, 1, 0, BLACK, 12)
        whirl = sick**2 * 24 * np.exp(1j * (4.4 * t * m))
        own = (13 * look if m < 0 else 26 + 10j) * (1 - sick**2) + whirl
        lid = 0.12 if t % 3.3 < 0.12 else 1
        sh.dot(o + own, 12, BLACK, 1, lid)
        if sick > 0.55:
            a = np.linspace(0, 13, 50)
            sh.line(
                o + 3.1 * a * np.exp(1j * (m * a + 5 * t * m)), 4, BLACK, min(1, (sick - 0.55) * 4)
            )
        sh.line(curve([X(20 * m, 88), X(56 * m, 98 + 8 * sick), X(94 * m, 82)], 14), 13, BLACK)
        sh.line([X(103 * m, 26), X(126 * m, 32)], 10, BLACK)
    sh.line([X(-9, 26), X(9, 26)], 10, BLACK)
    sh.fill(G((-12, 6), (12, 6), (32, -36), (0, -50), (-32, -36), n=30), skin * 0.93)
    wob = 6 * sick * np.sin(9 * t)
    sh.fill(
        G((-44, -84 + wob), (-14, -72), (0, -78), (14, -72), (46, -86 - wob), (4, -106), n=30),
        RED * 0.85 + skin * 0.15,
    )
    sh.line(curve([X(-46, -86 + wob), X(0, -86), X(48, -88 - wob)], 16), 6, BLACK)
    a = [X(34, -90), X(104, -116), X(142, -120)]
    sh.line(a, 13, BLACK)
    sh.fill([a[-1] + z for z in (-26 + 30j, 30 + 30j, 22 - 28j, -16 - 28j)], col("#7a3a1c"))
    for k in range(7):  # rings of smoke
        v = (0.3 * t + k / 7) % 1
        q = a[-1] + 34j + 300j * v + (18 + 60 * v) * np.sin(6 * v + 2 * t)
        sh.ring(q, 8 + 26 * v, 7, WHITE, 0.95 * (1 - v))


def _balloon(sh, q, words, k, tip, size=36):
    if k <= 0.02:
        return
    w = max(len(v) for v in words) * size * 0.36 + 34
    h = 0.62 * size * len(words) + 24
    sh.fill([q - 26 * k, q + 26 * k, q + (tip - q) * k], WHITE)
    sh.fill(
        loop(
            [
                q + k * (w * x + 1j * h * y)
                for x, y in (
                    (-1, -0.6),
                    (-1, 0.6),
                    (-0.7, 1),
                    (0.7, 1),
                    (1, 0.6),
                    (1, -0.6),
                    (0.7, -1),
                    (-0.7, -1),
                )
            ],
            60,
        ),
        WHITE,
    )
    for i, line in enumerate(words):
        sh.text(
            line,
            q + 1j * k * (0.58 * size * (len(words) - 1) - 1.16 * size * i - 0.36 * size),
            size * k,
            BLACK,
            1,
            0,
            "clean",
        )


def paint(sh, st, f, t):
    u = t / max((st.T - 1) / FPS, 1.0)
    sick = _sick(st, t)
    pop = lambda a, b: float(np.clip(min((u - a) / 0.02, (b - u) / 0.02), 0, 1))
    for k in range(18):  # the awning
        x = 60 * k + 30
        c = (RED, WHITE)[k % 2]
        sh.fill([x - 30 + 1080j, x + 30 + 1080j, x + 30 + 1034j, x - 30 + 1034j], c)
        sh.dot(x + 1034j, 30, c)
    sh.line(curve(st.hook[f], 60), 6, BLACK)
    for j in range(LAMPS):
        a, b, d = st.hook[f, j], st.lamp[0][f, j], st.lamp[1][f, j]
        sh.line([a, b, d], 6, BLACK)
        sh.dot(b, 8, BLACK)
        e = (d - b) / (abs(d - b) + 1e-9)
        sh.fill(
            [d - 22j * e - 4 * e, d + 22j * e - 4 * e, d + 32j * e + 24 * e, d - 32j * e + 24 * e],
            (GREEN, BLUE, RED)[j % 3],
        )
        sh.dot(d + 25 * e, 15, WHITE)
    for k in (3, 2, 1, 0):
        x, y, size = WAITERS[k]
        _waiter(
            _At(sh, x + 1j * (y - 236 * size + 14), size),
            t,
            1.3 * k,
            sick,
            st.tray[f, k],
            st.cups[f, :, k],
        )
    c = st.Z(st.node[st.s.hero, f])
    for j in (0, 1, 3, 5):
        _root(sh, st, j, f, t)
    cup = 640 + 246j
    d = cup - c
    _sartre(sh, c, t, sick, d / abs(d))
    for j in (2, 4):
        _root(sh, st, j, f, t)
    sh.line([712 + 232j, 712 + 60j], 24, BLACK)
    sh.line([622 + 56j, 802 + 56j], 20, BLACK)
    sh.fill(oval(712 + 232j, 318, 34), WHITE)
    sh.fill(oval(712 + 242j, 318, 32), BLUE)
    if u > 0.2:  # his absence, in a cup
        v = np.clip((u - 0.2) / 0.03, 0, 1)
        z = cup + 200j * (1 - v) ** 2
        _cup(_At(sh, 0, 1.0), z, 1.5, True)
        for k in range(16):
            w = (0.6 * t + k / 16) % 1
            a = 2.4 * k + 6 * w
            p = z + 70j + (90 + 170 * sick) * (1 - w) * (np.cos(a) + 0.42j * np.sin(a) + 0.5j)
            sh.line([p, p + 15 * np.exp(1j * (a + 1.8))], 6, BLACK, w * v)
    # everything there is, sways
    d = st.sway[f] * 0.62
    big = [
        np.asarray(Image.fromarray(x.astype(np.float32)).resize((W, W), Image.BICUBIC))
        for x in (d.real, d.imag)
    ]
    at = [np.clip(_ROWS + big[1], 0, W - 1), np.clip(_COLS + big[0], 0, W - 1)]
    for k in range(3):
        sh.im[..., k] = map_coordinates(sh.im[..., k], at, order=1, mode="nearest")
    top = c + 10 + 175j
    x, y, size = WAITERS[0]
    mouth = x + 110 + 1j * (y + 330 * size)
    _balloon(sh, 560 + 905j, ["IS PIERRE HERE?"], pop(0.02, 0.10), top)
    _balloon(sh, 500 + 850j, ["NO, SIR. SHALL I", "BRING HIS ABSENCE?"], pop(0.11, 0.21), mouth)
    _balloon(sh, 560 + 905j, ["IT EXISTS."], pop(0.45, 0.53), top)
    _balloon(sh, 560 + 905j, ["EVERYTHING EXISTS!"], pop(0.66, 0.78), top, 40)
    _balloon(sh, 500 + 850j, ["ANYTHING ELSE, SIR?"], pop(0.88, 0.99), mouth)


def _root(sh, st, j, f, t):
    z = curve(st.root[f, j * LINKS : (j + 1) * LINKS], 70)
    s = np.linspace(0, 1, 70)
    w = 50 * (1 - s) ** 0.8 + 6 + 6 * np.sin(29 * s + j) * (1 - s)
    sh.tape(z, w + 9, BLACK)
    sh.tape(z, w, BARK)
    for k in range(9, 62, 9):  # knots in the bark
        sh.dot(z[k], 0.2 * w[k], BLACK)
