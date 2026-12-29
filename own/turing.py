"""A processor as those build it who cannot stop playing: belts, grabbing arms, machines, and a long tape on
which a real Turing machine is at work, the busy beaver with four states, that halts after 107 steps.
The bugs come from below. His face is made of lamps; in 1936 he had only pencil and paper."""

import numpy as np

from artists import Sheet, loop, oval, _byte
from oscillators import FPS, hang, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

BLACK, STEEL, DARK, BELT = col("#14120f"), col("#7d8c8c"), col("#46545a"), col("#34332f")
AMBER, ORANGE, RED, CREAM = col("#f2b01e"), col("#e0701c"), col("#d3321f"), col("#f3e6c0")
GREEN, CYAN, COPPER, BUG = col("#7fbf3f"), col("#7fe3ff"), col("#c96f3b"), col("#8c2f5a")
LX, LY, LAMP = 52, 60, 8  # the lamps of the screen
X0, TOP = 540 - LX * LAMP // 2, 512 + LY * LAMP
CELL, TAPE = 68, 404
RULES = {
    "A0": "1RB",
    "A1": "1LB",
    "B0": "1LA",
    "B1": "0LC",
    "C0": "1RH",
    "C1": "1LD",
    "D0": "1RD",
    "D1": "0RA",
}
BUGS, ITEMS = 26, 15
COILS = (108, 324, 540, 756, 972)
ENIGMA = "HELLOWORLDHELLOWORLD"


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 2.1), 0.3, 1.6)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(0.5, 0.8) * rng.choice((-1, 1)), 0.5)
    return s


def _beaver():
    """The tape, the place of the head and its state after every step."""
    tape, at, state, out = {}, 0, "A", []
    while True:
        out.append((dict(tape), at, state))
        if state == "H":
            return out
        rule = RULES[state + str(tape.get(at, 0))]
        tape[at] = int(rule[0])
        at += 1 if rule[1] == "R" else -1
        state = rule[2]


def _track(x0, x1, y0, y1, s):
    """The point at length s on a belt that runs round a rectangle, and its direction."""
    w, h = x1 - x0, y1 - y0
    s = np.asarray(s) % (2 * (w + h))
    a = [s < w, s < w + h, s < 2 * w + h]
    z = np.select(
        a,
        [x0 + s + 1j * y0, x1 + 1j * (y0 + s - w), x1 - (s - w - h) + 1j * y1],
        x0 + 1j * (y1 - (s - 2 * w - h)),
    )
    return z, np.select(a, [1 + 0j, 1j, -1 + 0j], -1j)


LOOPS = ((62, 240, 530, 1022), (840, 1018, 530, 1022))


def _war(st, r):
    """Bugs crawl towards the tape, jostle, and the coils strike them."""
    q = r.uniform(20, 1060, BUGS) + 1j * r.uniform(-260, 40, BUGS)
    v = np.zeros(BUGS, complex)
    ready = r.uniform(0, 1.2, len(COILS))
    ph = r.uniform(0, 6.28, (2, BUGS))
    st.bug, st.way = np.zeros((st.T, BUGS), complex), np.zeros((st.T, BUGS), complex)
    st.bolt, st.mess, st.bite = [[] for _ in range(st.T)], [], np.zeros(st.T)
    coil = np.array(COILS) + 292j
    for f in range(st.T):
        st.bug[f], st.way[f] = q, v
        st.bite[f] = (q.imag > 262).mean() * 5
        for _ in range(2):
            h = 1 / FPS / 2
            t = f / FPS
            d = q[:, None] - q[None]
            e = d / (abs(d) + 1e-6)
            F = (1500 * e * np.clip(1 - abs(d) / 62, 0, 1)).sum(1)
            F = (
                F
                + 240j * np.clip((285 - q.imag) / 40, -1, 1)
                + 300 * np.sin(2.1 * t + ph[0])
                + 130j * np.sin(3.3 * t + ph[1])
            )
            F = F + 9 * np.clip(30 - q.real, 0, 90) - 9 * np.clip(q.real - 1050, 0, 90)
            v = (v + h * F) / (1 + 2.6 * h)
            q = q + h * v
        ready -= 1 / FPS
        for k in range(len(COILS)):
            far = abs(q - coil[k])
            i = int(np.argmin(far))
            if ready[k] <= 0 and far[i] < 175 and q[i].imag > 90:
                for g in range(f, min(f + 4, st.T)):
                    st.bolt[g].append((k, q[i], g - f))
                st.mess.append((f, q[i]))
                q[i], v[i] = r.uniform(20, 1060) - 1j * r.uniform(40, 160), 0
                ready[k] = r.uniform(0.7, 1.5)


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.run = _beaver()
    st.long = max((st.T - 1) / FPS, 1.0)
    # each step of the head knocks at every arm
    base = [(294 + 1j * (560 + 70 * i), 0) for i in range(7)] + [
        (786 + 1j * (560 + 70 * i), np.pi) for i in range(7)
    ]
    base += [(16 + 1j * (590 + 90 * i), 0) for i in range(5)] + [
        (1064 + 1j * (590 + 90 * i), np.pi) for i in range(5)
    ]
    base += [(80 + 102 * i + 484j, -np.pi / 2) for i in range(10)]
    st.base, st.face = np.array([b[0] for b in base]), np.array([b[1] for b in base])
    n = len(base)
    t = np.arange(st.T)[:, None] / FPS
    beat = (t / st.long / 0.88 * (len(st.run) - 1)) % 1
    kick = (
        np.where((beat < 0.5) & (t < 0.88 * st.long), 1.0, 0.0)
        * 20
        * np.exp(1j * r.uniform(0, 6.28, n))
    )
    kick = kick * np.exp(1j * 2.3 * t * r.uniform(0.5, 1.5, n))
    ang = swarm(
        st.T,
        r.uniform(-2.0, 2.0, (2, n)),
        r.uniform(-4, 4, (2, n)),
        (0.30, 0.28),
        7.0,
        0.35,
        0.7,
        kick,
    )
    one, two = hang(np.zeros((st.T, n)), ang, 34, 32)
    e = np.exp(1j * (st.face + np.pi / 2))
    st.one, st.two = st.base + one * e, st.base + two * e
    st.gift = r.integers(0, 4, n)
    # what lies on the belts: it is carried along, pushed from behind and now and then held up
    st.lie = np.zeros((st.T, 2, ITEMS))
    for k, (x0, x1, y0, y1) in enumerate(LOOPS):
        full = 2 * (x1 - x0 + y1 - y0)
        s, v = np.sort(r.uniform(0, full, ITEMS)), np.zeros(ITEMS)
        ph = r.uniform(0, 6.28, ITEMS)
        for f in range(st.T):
            st.lie[f, k] = s
            for i in range(6):
                h, u = 1 / FPS / 6, (f + i / 6) / FPS
                ahead = np.append(s[1:], s[0] + full) - s
                push = 2400 * np.clip(1 - ahead / 52, 0, 1.5)
                want = 150 * (1 + 0.9 * np.sin(1.7 * u + ph))
                v = (v + h * (np.roll(push, 1) - push + 5 * want)) / (1 + 5 * h)
                s = s + h * v
    _war(st, r)
    # the lamps hang on one wire: a sheet of coupled oscillators that hum
    st.hum = r.uniform(0, 6.28, (LY, LX))
    im = np.ones((W, W, 3)) * col("#5d4a30")
    rough = np.repeat(np.repeat(r.uniform(0, 1, (45, 45)), 24, 0), 24, 1)
    im = im * (0.90 + 0.16 * (rough > 0.5) - 0.10 * (rough > 0.86))[..., None]
    sh = Sheet(_byte(im))
    for i in range(70):
        q = complex(*r.uniform(0, 1080, 2))
        sh.dot(q, r.uniform(2, 6), col("#7a6340") if i % 2 else col("#41331f"))
    # the board with the die on it, its legs and wires of gold
    for i in range(16):
        x = 350 + 25 * i
        sh.line([x + 500j, x + 455j], 9, AMBER * 0.85)
    for i in range(18):
        for m in (-1, 1):
            sh.line(
                [540 + 205 * m + 1j * (530 + 26 * i), 540 + 246 * m + 1j * (530 + 26 * i)],
                9,
                AMBER * 0.85,
            )
    sh.fill([310 + 490j, 770 + 490j, 770 + 1014j, 310 + 1014j], col("#1f3b33"), 1, BLACK, 7)
    sh.fill([322 + 502j, 758 + 502j, 758 + 1002j, 322 + 1002j], BLACK)
    return sh.image


def _belt(sh, x0, x1, y0, y1, t):
    z = [x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1, x0 + 1j * y0, x1 + 1j * y0]
    sh.line(z, 60, BLACK)
    sh.line(z, 50, DARK)
    sh.line(z, 40, BELT)
    full = 2 * (x1 - x0 + y1 - y0)
    n = int(full // 44)
    q, d = _track(x0, x1, y0, y1, np.arange(n) * full / n + 150 * t)
    for a, e in zip(q, d):
        sh.line([a - 7 * e + 14j * e, a + 6 * e, a - 7 * e - 14j * e], 5, AMBER * 0.8)


def _gear(sh, q, r, a, c, teeth=8):
    b = np.linspace(0, 2 * np.pi, 8 * teeth, endpoint=False)
    z = q + r * (1 + 0.16 * np.sign(np.sin(teeth * b))) * np.exp(1j * (b + a))
    sh.fill(z, c, 1, BLACK, 4)
    sh.dot(q, 0.34 * r, BLACK)


def _machine(sh, q, k, t, power):
    s = 41 + 1.6 * np.sin(17 * t + k) * power
    c = (col("#56707a"), ORANGE * 0.9, col("#5f7a45"), col("#8a4b3a"))[k % 4]
    sh.fill(
        [
            q + s * z
            for z in (
                -1 - 0.8j,
                -0.8 - 1j,
                0.8 - 1j,
                1 - 0.8j,
                1 + 0.8j,
                0.8 + 1j,
                -0.8 + 1j,
                -1 + 0.8j,
            )
        ],
        c,
        1,
        BLACK,
        6,
    )
    for z in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j):
        sh.dot(q + 31 * z, 4, BLACK)
    a = (1.5 + 0.6 * (k % 3)) * t + 0.5 * np.sin(3 * t + k)
    _gear(sh, q - 7 + 6j, 21, a, STEEL)
    _gear(sh, q + 20 - 18j, 11, -2 * a, AMBER, 6)


def _item(sh, q, k, e=1):
    """Plates, gears, green chips and letters."""
    if k == 0:
        sh.fill(
            [q + 12 * z * e for z in (-1 - 0.7j, 1 - 0.7j, 1 + 0.7j, -1 + 0.7j)],
            COPPER,
            1,
            BLACK,
            4,
        )
    elif k == 1:
        _gear(sh, q, 11, 0.4, STEEL, 6)
    elif k == 2:
        sh.fill([q + 12 * z * e for z in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j)], GREEN, 1, BLACK, 4)
        sh.line([q - 6 * e, q + 6 * e], 4, BLACK)
    else:
        sh.dot(q, 12, CREAM, 1, 1, 0, BLACK, 4)


def _screen(st, f, t, look, bite, halt):
    """He, drawn with a few flat shapes, and then as lamps."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * col("#0f3a3f")))
    SK, SH, HA, LI = col("#f2b277"), col("#cf7d4b"), col("#3a1d14"), col("#7a4124")
    c = 540 + 560j + 60 * (st.Z(st.node[st.s.hero, f]) - st.Z(st.node[st.s.hero, 0])) / 40
    G = lambda *p, n=60: loop([c + x + 1j * y for x, y in p], n)
    for k in range(9):
        y = (120 * k + 60 * t) % 1080
        sh.line([1j * y, 1080 + 1j * y], 26, col("#14494c"))
    sh.fill(
        [
            c - 150 - 300j,
            c - 470 - 420j,
            c - 520 - 700j,
            c + 520 - 700j,
            c + 470 - 420j,
            c + 150 - 300j,
        ],
        col("#6f7d52"),
    )
    sh.fill([c - 150 - 290j, c + 150 - 290j, c + 20 - 620j], CREAM)
    sh.fill([c - 44 - 340j, c + 44 - 340j, c + 60 - 640j, c - 50 - 640j], RED)
    for m in (-1, 1):
        sh.fill(
            [c + 140 * m - 290j, c + 290 * m - 370j, c + 200 * m - 480j, c + 30 * m - 700j],
            col("#4c5a38"),
        )
        sh.fill(G((300 * m, 60), (352 * m, 80), (340 * m, -60), (285 * m, -90)), SH)
    sh.fill(G((-110, -180), (110, -180), (130, -350), (-130, -350)), SH)
    sh.fill(
        G(
            (0, 330),
            (210, 300),
            (302, 120),
            (286, -90),
            (190, -270),
            (70, -340),
            (-70, -340),
            (-190, -270),
            (-286, -90),
            (-302, 120),
            (-210, 300),
        ),
        SK,
    )
    sh.fill(
        G((190, 230), (302, 120), (286, -90), (190, -270), (90, -330), (170, -200), (230, -20)), SH
    )
    # hair parted on his right and combed over
    sh.fill(
        G(
            (-318, 60),
            (-342, 230),
            (-250, 380),
            (-60, 440),
            (150, 430),
            (310, 330),
            (340, 170),
            (312, 50),
            (280, 190),
            (170, 268),
            (0, 236),
            (-130, 300),
            (-200, 316),
            (-270, 210),
        ),
        HA,
    )
    sh.line(curve([c - 190 + 330j, c - 40 + 370j, c + 130 + 350j, c + 260 + 260j], 20), 24, LI)
    sh.line(curve([c - 110 + 384j, c + 60 + 402j, c + 210 + 350j], 20), 20, LI)
    lid = t % 3.1 < 0.14
    for m in (-1, 1):
        sh.line(curve([c + 52 * m + 112j, c + 130 * m + 146j, c + 222 * m + 112j], 14), 32, HA)
        q = c + 128 * m + 36j
        if lid:
            sh.line([q - 56, q + 56], 18, HA)
        else:
            sh.fill(oval(q, 66, 38), CREAM, 1, HA, 14)
            sh.dot(q + 26 * look.real + 14j * look.imag, 28, col("#1d6f8c"))
            sh.dot(q + 26 * look.real + 14j * look.imag, 13, BLACK)
        sh.line(curve([c + 74 * m - 30j, c + 130 * m - 44j, c + 186 * m - 26j], 12), 12, SH)
        sh.line(curve([c + 96 * m - 90j, c + 146 * m - 142j, c + 138 * m - 190j], 12), 14, SH)
    sh.fill(G((-14, 60), (34, 60), (70, -86), (10, -112), (-54, -90)), SH)
    sh.line(curve([c - 46 - 92j, c - 6 - 104j, c + 40 - 96j], 10), 14, HA)
    smile = 16 + 26 * halt
    sh.fill(
        G((-104, -178 + smile), (0, -190), (112, -170 + smile), (60, -222), (-54, -224)), RED * 0.85
    )
    sh.line(
        curve([c - 112 - 1j * (178 - smile), c - 196j, c + 122 - 1j * (166 - smile)], 14), 15, HA
    )
    im = sh.image[60:1020, 124:956].astype(np.float32) / 255  # 52 by 60 fields of 16
    small = im.reshape(LY, 16, LX, 16, 3).mean((1, 3))
    small = np.round(small * 9) / 9
    y, x = np.mgrid[0:LY, 0:LX]
    hum = 1 + 0.07 * np.sin(9 * t + st.hum) + 0.10 * np.sin(0.4 * y - 5 * t)
    small = small * hum[..., None] * 1.12
    if bite > 0.1:  # a bug in the works
        for j in range(LY):
            u = np.sin(3.1 * j + int(9 * t) * 2.7)
            if u > 1.25 - 0.55 * min(bite, 1):
                small[j] = np.roll(small[j], int(9 * u * np.sin(j + t)), 0) * (0.7, 1.1, 1.2)
    return np.clip(small, 0, 1)


def _bugs(sh, st, f, t):
    for g, q in st.mess:
        if 0 <= f - g < 60:
            k = 1 - (f - g) / 60
            for j in range(7):
                sh.dot(
                    q + (9 + 5 * (j % 3)) * np.exp(2.4j * j), 9 * k + 2, GREEN * 0.8, min(1, 2 * k)
                )
    for i in range(BUGS):
        q, v = st.bug[f, i], st.way[f, i]
        if q.imag < -40:
            continue
        e = v / abs(v) if abs(v) > 5 else 1j
        for j in range(6):
            m = 1 if j % 2 else -1
            a = (j // 2 - 1) * 13
            s = 7 * np.sin(17 * t + i + np.pi * (j % 2) + 2 * (j // 2))
            sh.line(
                [q + e * a, q + e * (a + s + 15j * m), q + e * (a + 1.6 * s - 5 + 27j * m)],
                5,
                BLACK,
            )
        sh.fill(
            q + e * np.array([-25, -14 + 14j, 4 + 14j, 14 + 9j, 14 - 9j, 4 - 14j, -14 - 14j]),
            (BUG, ORANGE * 0.75, col("#4a6a8c"))[i % 3],
            1,
            BLACK,
            4,
        )
        sh.line([q - 20 * e, q + 8 * e], 4, BLACK)
        sh.dot(q + 19 * e, 9, BLACK)
        bite = 0.4 + 0.3 * np.sin(20 * t + i)
        for m in (-1, 1):
            sh.line([q + 24 * e, q + e * (32 + 9j * m * bite), q + e * (39 + 2j * m)], 4, BLACK)
            sh.dot(q + e * (20 + 5j * m), 3, AMBER)


def paint(sh, st, f, t):
    u = np.clip(t / st.long / 0.88, 0, 1) * (len(st.run) - 1)
    k = min(int(u), len(st.run) - 1)
    tape, at, state = st.run[k]
    ahead = st.run[min(k + 1, len(st.run) - 1)][1]
    move = np.clip((u - k - 0.45) / 0.5, 0, 1)
    halt = float(state == "H")
    head = 540 + CELL * (at + (ahead - at) * move * move * (3 - 2 * move) + 0) + 1j * TAPE
    seen = [p for _, p, _ in st.run]
    shift = -CELL * (min(seen) + max(seen)) / 2
    head += shift
    power = 1 - 0.9 * halt
    bite = st.bite[f]
    for x0, x1, y0, y1 in LOOPS:
        _belt(sh, x0, x1, y0, y1, t)
        for i in range(5):
            _machine(sh, (x0 + x1) / 2 + 1j * (y0 + 58 + 94 * i), i + (x0 > 540) * 2, t, power)
    for j, (x0, x1, y0, y1) in enumerate(LOOPS):
        q, d = _track(x0, x1, y0, y1, st.lie[f, j])
        for i in range(ITEMS):
            _item(sh, q[i], 3 if i % 2 else (i // 2) % 3, d[i])
            if i % 2:  # scrambled letters come in on the left, and on the right they are words
                word = ENIGMA[i // 2]
                if j == 0:
                    word = chr(65 + (ord(word) - 65 + 7 * i + int(3 * t)) % 26)
                sh.text(word, q[i] - 6j, 17, BLACK, 1, 0, "clean")
    # the tape
    for w, c in ((CELL + 22, BLACK), (CELL + 12, DARK), (CELL, BELT)):
        sh.line([-20 + 1j * TAPE, 1100 + 1j * TAPE], w, c, 1, "butt")
    for i in range(-14, 15):
        x = 540 + shift + CELL * i
        if -50 < x < 1130:
            one = tape.get(i, 0)
            s = 27
            q = x + 1j * TAPE
            sh.fill(
                [q - s - 1j * s, q + s - 1j * s, q + s + 1j * s, q - s + 1j * s],
                (AMBER if one else col("#5b5a52")),
                1,
                BLACK,
                5,
            )
            sh.text(str(one), q - 14j, 40, BLACK if one else col("#a5a294"), 1, 0, "clean")
    # the head: a crane that reads, writes and steps
    press = 9 * np.sin(np.pi * np.clip((u - k) / 0.45, 0, 1)) * (1 - halt)
    for m in (-1, 1):
        sh.line([head + 38 * m - 62j, head + 38 * m + 62j], 17, BLACK)
        sh.line([head + 38 * m - 62j, head + 38 * m + 62j], 9, RED if not halt else GREEN)
        sh.fill(
            [head + 38 * m + z + 58j * m for z in (-16 - 9j, 16 - 9j, 16 + 9j, -16 + 9j)],
            STEEL,
            1,
            BLACK,
            5,
        )
    sh.fill(
        [head + z + 1j * (54 - press) for z in (-46, 46, 46 + 48j, -46 + 48j)],
        RED if not halt else GREEN,
        1,
        BLACK,
        6,
    )
    sh.dot(head + 1j * (78 - press), 19, CREAM, 1, 1, 0, BLACK, 5)
    sh.text(state, head + 1j * (68 - press), 28, BLACK, 1, 0, "clean")
    # the arms
    for i, b in enumerate(st.base):
        a, g = st.one[f, i], st.two[f, i]
        sh.dot(b, 14, DARK, 1, 1, 0, BLACK, 5)
        for w, c in ((14, BLACK), (7, AMBER)):
            sh.line([b, a, g], w, c)
        sh.dot(a, 6, BLACK)
        d = (g - a) / (abs(g - a) + 1e-9)
        for m in (-1, 1):
            sh.line([g, g + d * (8 + 9j * m), g + d * (17 + 5j * m)], 5, BLACK)
        _item(sh, g + 17 * d, int(st.gift[i] + 0.7 * t + 0.37 * i) % 4, d)
    # the wall below, the coils and the bugs
    for i in range(23):
        x = 50 * i - 10
        for y in (306, 326):
            sh.fill(
                [x + 1j * y, x + 46 + 1j * y, x + 46 + 1j * (y + 18), x + 1j * (y + 18)],
                col("#9a948a") * (0.85 + 0.15 * ((i + y // 20) % 2)),
                1,
                BLACK,
                4,
            )
    _bugs(sh, st, f, t)
    for x in COILS:
        q = x + 292j
        sh.fill([q - 24 - 26j, q + 24 - 26j, q + 15 + 12j, q - 15 + 12j], STEEL, 1, BLACK, 5)
        for j in range(3):
            sh.line([q - 15 + 1j * (-14 + 10 * j), q + 15 + 1j * (-10 + 10 * j)], 5, COPPER)
        sh.dot(q + 24j, 15 + np.sin(13 * t + x), CYAN, 1, 1, 0, BLACK, 5)
    r = np.random.default_rng(f)
    for j, q, age in st.bolt[f]:
        a = COILS[j] + 316j
        s = np.linspace(0, 1, 9)
        z = (
            a
            + (q - a) * s
            + 1j * (q - a) / (abs(q - a) + 1e-9) * r.normal(0, 13, 9) * np.sin(np.pi * s)
        )
        sh.line(z, 13 - 2 * age, CYAN, 0.6)
        sh.line(z, 5, CREAM)
        sh.fill(
            q + np.where(np.arange(16) % 2, 36, 16) * np.exp(1j * np.arange(16) * np.pi / 8),
            AMBER,
            1,
            BLACK,
            4,
        )
    d = head - (540 + 760j)
    lamps = _screen(st, f, t, d / abs(d) * (1 - halt) - 0.1j * halt, bite, halt)
    big = np.repeat(np.repeat(lamps, LAMP, 0), LAMP, 1)
    y, x = np.mgrid[0 : LY * LAMP, 0 : LX * LAMP] % LAMP
    big = (
        big
        * np.where(
            (x == 0) | (y == 0),
            0.32,
            np.where((x == 1) | (y == 1) | (x == 7) | (y == 7), 0.86, 1.0),
        )[..., None]
    )
    r0 = W - TOP
    sh.im[r0 : r0 + LY * LAMP, X0 : X0 + LX * LAMP, :3] = _byte(big)
    text = "STEP %d" % k if not halt else "HALT!"
    sh.fill([455 + 484j, 625 + 484j, 625 + 526j, 455 + 526j], BLACK, 1, AMBER, 4)
    sh.text(text, 540 + 494j, 28, GREEN if halt else AMBER, 1, 0, "clean")
