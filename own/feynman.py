"""In Rio Feynman learnt to beat a frying pan in a samba band, and went out with it at carnival. A particle that gets
from here to there takes every path there is: so one dancer leaves the left gate, thirty dance by thirty roads,
each with a tambourine whose arrow turns, and at the right gate there is one again. The roads are built of sines,
as he taught; the arms and legs are double pendulums. A woodcut like those of the fairs of Brazil.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, BLACK = col("#f6ead0"), col("#15120f")
RED, YELLOW, GREEN, BLUE, PINK = (
    col(c) for c in ("#e2382a", "#f7bd1c", "#2f9e57", "#2f7fc4", "#ee6fa0")
)
SHIRTS = (RED, YELLOW, GREEN, BLUE, PINK)
CROWD, RUN, WAIT = 30, 4.4, 0.6
A, B = 92 + 560j, 988 + 560j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _go(t):
    """How far along everybody is, and which passage it is."""
    n = int(t // (RUN + WAIT))
    u = np.clip((t - n * (RUN + WAIT)) / RUN, 0, 1)
    return u, n


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    go = np.array([_go(v) for v in t])
    u, lap = go[:, 0], go[:, 1].astype(int)
    st.way = np.zeros((T, CROWD), complex)
    st.roads = []
    st.pace = np.exp(np.linspace(-0.75, 0.75, CROWD))
    dice.shuffle(st.pace)
    for n in range(4):  # new roads every time: a straight one with sines on it
        k = np.arange(1, 7)
        ax = dice.normal(0, 1, (CROWD, 6)) * 150 / k**1.1
        ay = dice.normal(0, 1, (CROWD, 6)) * 330 / k**1.15
        grid = np.linspace(0, 1, 121)
        wave = np.sin(np.pi * k[None] * grid[:, None])
        z = A + (B - A) * grid[:, None] + wave @ ax.T + 1j * (wave @ ay.T)
        x = np.clip(z.real, 50, 1030)
        y = 560 + 360 * np.tanh((z.imag - 560) / 400) + 60
        ends = np.minimum(1, 8 * np.minimum(grid, 1 - grid))[:, None]
        z = x + 1j * (560 + (y - 560) * ends)
        st.roads.append(z)
        i = np.where(lap == n)[0]
        for f in i:
            p = 120 * u[f] ** st.pace  # some set out early, some late, all arrive together
            a = np.minimum(p.astype(int), 119)
            one, two = z[a, np.arange(CROWD)], z[a + 1, np.arange(CROWD)]
            st.way[f] = one + (p - a) * (two - one)
    jump = np.zeros((T, CROWD), complex)
    root = []
    st.lean = 0.35 * np.sin(5.2 * t[:, None] + dice.uniform(0, 6, CROWD)) + 0j
    e = np.exp(1j * st.lean.real)
    for x, y in ((-15, 20), (15, 20), (-9, -20), (9, -20)):
        root.append(st.way + e * (x + 1j * y))
    root = np.concatenate(root, 1)
    smooth = np.ones(7) / 7
    move = np.stack(
        [np.convolve(np.pad(root[:, k], 3, "edge"), smooth, "valid") for k in range(root.shape[1])],
        1,
    )
    kick = 20j * (np.sin(2 * np.pi * 2.2 * t)[:, None] > 0.86) + jump[:, :1]
    b = np.stack([dice.uniform(-2.8, 2.8, 4 * CROWD), dice.uniform(-2.8, 2.8, 4 * CROWD)])
    far = np.repeat(move.mean(0)[None], T, 0) + 0.25 * (move - move.mean(0))
    j = dangle(far, b, (34, 31), dice.uniform(-6, 6, b.shape), g=6.0, drag=0.02, px=60, extra=kick)
    st.limbs = j - j[:1] + root[None]
    st.clock = dice.uniform(0.7, 2.1, CROWD) * dice.choice((-1, 1), CROWD)
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    sh.fill([0, W, W + 300j, 300j], YELLOW)  # the street, and the hills of Rio
    hill = loop([-60 + 280j, 60 + 520j, 190 + 560j, 300 + 430j, 420 + 330j, 560 + 300j], 60)[:52]
    sh.fill([*hill, -60 + 280j], GREEN)
    sugar = curve(
        [610 + 300j, 690 + 420j, 770 + 700j, 850 + 742j, 920 + 660j, 990 + 420j, 1100 + 330j], 70
    )
    sh.fill([*sugar, 1100 + 300j], BLUE)
    for z in (hill, sugar):
        sh.line(z, 13, BLACK)
    sh.dot(300 + 850j, 92, RED, 1, 1, 0, BLACK, 13)
    for a in np.arange(0, 2 * np.pi, np.pi / 10):
        d = np.exp(1j * a)
        sh.fill(
            [
                300 + 850j + 108 * d * np.exp(0.09j),
                300 + 850j + 168 * d,
                300 + 850j + 108 * d * np.exp(-0.09j),
            ],
            BLACK,
        )
    sh.line([300j, W + 300j], 15, BLACK)
    for y0, sag in ((1075, 60), (1010, 74)):  # little flags of June
        x = np.linspace(-20, W + 20, 23)
        y = y0 - sag * np.sin(np.pi * (x + 20) / (W + 40) * (2 if sag > 60 else 1)) ** 2
        sh.line(x + 1j * y, 6, BLACK)
        for k in range(22):
            a = x[k] + 8 + 1j * y[k]
            sh.fill(
                [a, a + 34, a + 34 - 46j, a + 17 - 30j, a - 46j],
                SHIRTS[(k + int(sag)) % 5],
                1,
                BLACK,
                5,
            )
    return sh.image


def _gate(sh, q, c):
    for m in (-1, 1):
        sh.fill(
            [q + 74 * m - 170j, q + 98 * m - 170j, q + 90 * m + 120j, q + 72 * m + 120j],
            c,
            1,
            BLACK,
            9,
        )
    z = q + 120j + 92 * np.exp(1j * np.linspace(0, np.pi, 26))
    sh.line(z, 38, BLACK)
    sh.line(z, 20, c)


def _dancer(sh, st, f, t, k, big=1.0):
    """Cut in a few strokes: paper, black line and one spot of colour."""
    q, e = st.way[f, k], np.exp(1j * st.lean[f, k].real)
    P = lambda *v: [q + big * e * (x + 1j * y) for x, y in v]
    c = SHIRTS[k % 5]
    j = st.limbs[:, f]
    for i in (2, 3, 0, 1):
        z = q + big * (j[:, i * CROWD + k] - q)
        w = curve(z, 14)
        sh.line(w, 19 * big, BLACK)
        sh.line(w, 9 * big, c if i > 1 and k % 2 == 0 else PAPER)
        if i > 1:
            s = 1 if z[2].real > z[1].real else -1
            sh.line([z[2], z[2] + 13 * s * big], 13 * big, BLACK)
        elif i:  # the arrow of the path, on a tambourine
            d = big * np.exp(1j * (np.pi / 2 - 6.0 * st.clock[k] * t))
            sh.dot(z[2], 25 * big, YELLOW if c is not YELLOW else RED, 1, 1, 0, BLACK, 6 * big)
            sh.line([z[2] - 14 * d, z[2] + 9 * d], 5 * big, BLACK)
            sh.fill([z[2] + 19 * d, z[2] + 5 * d + 9j * d, z[2] + 5 * d - 9j * d], BLACK)
        else:
            sh.dot(z[2], 9 * big, PAPER, 1, 1, 0, BLACK, 5 * big)
    if k % 2:
        sh.fill(
            P((-15, 26), (15, 26), (12, -4), (36, -38), (-36, -38), (-12, -4)), c, 1, BLACK, 6 * big
        )
        for x in (-16, 0, 16):
            sh.line(P((x * 0.4, -8), (x, -32)), 3 * big, BLACK)
    else:
        sh.fill(P((-18, 28), (18, 28), (14, -24), (-14, -24)), PAPER, 1, BLACK, 6 * big)
        for y in (16, 2, -12):
            sh.line(P((-13, y), (13, y)), 5 * big, c)
    h = P((0, 48))[0]
    sh.dot(h, 21 * big, PAPER, 1, 1, 0, BLACK, 6 * big)
    for m in (-1, 1):
        sh.dot(h + big * e * (7 * m + 2j), 3.6 * big, BLACK)
    smile = np.exp(1j * np.linspace(np.pi + 0.4, 2 * np.pi - 0.4, 6))
    sh.line(h + big * e * (-3j + 9 * smile), 4 * big, BLACK)
    if k % 3 == 0:
        sh.fill(
            P((-30, 60), (30, 60), (17, 66), (13, 82), (-13, 82), (-17, 66)),
            YELLOW,
            1,
            BLACK,
            5 * big,
        )
    elif k % 3 == 1:
        for m in (-1, 0, 1):
            z = loop(P((0, 62), (15 * m - 5, 94), (15 * m + 7, 92)), 12)
            sh.fill(z, (RED, GREEN, BLUE)[m + 1], 1, BLACK, 4 * big)
    else:
        sh.fill(loop(P((-21, 50), (-16, 72), (6, 77), (21, 66), (22, 50), (0, 60)), 20), BLACK)


def _him(sh, q, k, t, beat):
    """Hair combed up in waves, raised brows, eyes that laugh, the deep folds of a very wide smile."""
    e = k * np.exp(1j * (0.07 * np.sin(2 * np.pi * 1.1 * t)))
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 90)
    cut = lambda *v, w=7, ink=BLACK: sh.line(curve(P(*v), 8 * len(v)), w * k, ink)
    sh.fill(
        c((-190, -330), (-176, -190), (-70, -140), (70, -140), (176, -190), (190, -330)),
        PAPER,
        1,
        BLACK,
        12,
    )
    for y in range(-330, -150, 34):  # the striped shirt of the samba schools
        w = 186 - 0.16 * max(0, y + 260)
        sh.line(curve(P((-w, y), (0, y - 14), (w, y)), 20), 15 * k, RED)
    sh.fill(c((-46, -110), (46, -110), (56, -160), (0, -196), (-56, -160)), PAPER, 1, BLACK, 10)
    for m in (-1, 1):
        sh.fill(c((104 * m, 40), (126 * m, 44), (124 * m, -8), (102 * m, -26)), PAPER, 1, BLACK, 10)
    sh.fill(
        c(
            (-108, 80),
            (-108, -10),
            (-92, -80),
            (-52, -128),
            (0, -142),
            (52, -128),
            (92, -80),
            (108, -10),
            (108, 80),
            (70, 130),
            (-70, 130),
        ),
        PAPER,
        1,
        BLACK,
        13,
    )
    curls = (
        ((-104, 30), (-124, 84), (-118, 140), (-92, 128), (-88, 92), (-94, 60)),
        ((104, 30), (126, 84), (122, 142), (92, 130), (88, 92), (94, 60)),
        ((-110, 120), (-98, 186), (-44, 206), (-34, 164), (-66, 122), (-90, 104)),
        ((-62, 184), (-24, 236), (30, 226), (22, 174), (-14, 128), (-54, 122)),
        ((2, 216), (56, 244), (92, 206), (64, 150), (22, 118), (-8, 130)),
        ((66, 214), (112, 196), (124, 142), (98, 108), (62, 112), (48, 150)),
    )
    for v in curls:  # thick waves, one over another
        sh.fill(c(*v), BLACK, 1, PAPER, 4)
        x, y = np.mean(v, 0)
        for d in (-9, 7):
            cut((x - 22 + d, y - 22), (x - 8 + d, y + 6), (x + 20 + d, y + 20), w=4, ink=PAPER)
    laugh = 0.5 + 0.5 * np.sin(2.3 * t)
    for m in (-1, 1):
        # strong brows go up at the outside, eyes are narrow with laughter
        up = 7 * laugh + (5 if m > 0 else 0)
        sh.fill(
            c((17 * m, 44 + up), (52 * m, 68 + up), (94 * m, 50 + up), (56 * m, 52 + up)), BLACK
        )
        sh.fill(c((28 * m, 20), (54 * m, 31), (82 * m, 20), (55 * m, 11)), PAPER, 1, BLACK, 5)
        sh.dot(P((55 * m + 5 * np.sin(1.7 * t), 21))[0], 12 * k, BLACK)
        cut((22 * m, 20), (52 * m, 35), (90 * m, 16), w=9)
        cut((32 * m, 2), (56 * m, -4), (80 * m, 4), w=5)
        for i in range(3):
            cut((91 * m, 14 - 8 * i), (101 * m, 18 - 14 * i), w=4)
        cut((26 * m, -26), (62 * m, -40), (76 * m, -78), w=8)
        cut((84 * m, -30), (90 * m, -52), (84 * m, -74), w=4)
    # a long nose, a wide mouth that goes up on one side
    sh.fill(
        c((4, 36), (13, 4), (27, -20), (14, -33), (-8, -34), (-24, -27), (-14, -14), (0, -8)), PAPER
    )
    cut((8, 36), (15, 2), (28, -20), (14, -34), (-6, -30), (-24, -28), (-20, -14), w=8)
    sh.fill(c((-54, -58), (0, -62), (62, -46), (40, -82), (0, -94), (-38, -80)), PAPER, 1, BLACK, 9)
    for x in (-24, -8, 8, 25):
        cut((x, -62 + 0.12 * max(x, 0)), (0.95 * x, -84), w=3)
    cut((-20, -112), (2, -118), (26, -111), w=6)
    cut((-6, -134), (2, -128), (4, -142), w=5)
    # the frying pan and the little stick
    hand = q + k * (-236 - 150j + 20j * beat)
    pan = hand - 20 * k + 150j * k
    arm = curve([P((-150, -230))[0], q + k * (-262 - 262j), hand], 20)
    sh.line(arm, 62 * k, BLACK)
    sh.line(arm, 42 * k, PAPER)
    sh.line([hand - 20j * k, pan], 24 * k, BLACK)
    sh.dot(pan + 40j * k, 88 * k, BLACK)
    sh.dot(pan + 40j * k, 66 * k, col("#8f8a80"), 1, 1, 0, PAPER, 5)
    sh.dot(hand, 34 * k, PAPER, 1, 1, 0, BLACK, 10)
    for i in range(3):
        sh.line([hand + k * (-20 + 12 * i - 4j), hand + k * (-16 + 14 * i + 18j)], 5, BLACK)
    hit = pan + 40j * k + 60 * k
    hold = q + k * (-52 - 70j) * 0 + k * (40 - 210j) + k * (-90 + 80j) * beat
    arm = curve([P((150, -230))[0], q + k * (170 - 330j), hold], 20)
    sh.line(arm, 62 * k, BLACK)
    sh.line(arm, 42 * k, PAPER)
    tip = hold + (hit - hold) * (0.55 + 0.45 * beat)
    sh.line([hold + 0.12 * (hold - tip), tip], 15 * k, BLACK)
    sh.dot(tip, 13 * k, RED, 1, 1, 0, BLACK, 6)
    sh.dot(hold, 33 * k, PAPER, 1, 1, 0, BLACK, 10)
    if beat > 0.55:
        for a in np.arange(0.4, 6.2, 0.62):
            d = np.exp(1j * a)
            sh.line(
                [pan + 40j * k + 108 * k * d, pan + 40j * k + (130 + 50 * beat) * k * d], 11, RED
            )


def paint(sh, st, f, t):
    u, n = _go(t)
    road = st.roads[min(n, 3)]
    if 0 < u < 1:
        for k in range(CROWD):  # where they have been
            now = int(120 * u ** st.pace[k])
            a = max(0, now - 26)
            if now - a > 2:
                sh.line(road[a : now + 1, k], 4, BLACK, 0.55)
    _gate(sh, A, RED)
    _gate(sh, B, GREEN)
    apart = min(u, 1 - u)
    if apart < 0.03:  # one again
        _dancer(sh, st, f, t, 0, 1.6)
    else:
        for k in np.argsort(-st.way[f].imag):
            _dancer(sh, st, f, t, int(k), 0.7 + 0.35 * min(1, 5 * apart))
    b = (t * 4.4) % 1
    _him(sh, 540 + 285j, 0.98, t, float(np.exp(-7 * b) + np.exp(-9 * (1 - b))))


def finish():
    y, x = np.mgrid[0:W, 0:W]
    lean = noise(8, 40)
    grain = np.sin((y + 14 * lean + 0.10 * x) / 2.6) + 0.8 * noise(9, 1.0) + 0.6 * noise(10, 14)
    bare = np.clip((grain - 1.75) * 1.4, 0, 0.72).astype(np.float32)[..., None]
    paper = PAPER.astype(np.float32)

    def press(im):
        v = im.astype(np.float32) / 255
        return _byte(v + (paper - v) * bare)

    return press
