"""Heavy falls faster, he taught, and for two thousand years nobody dropped anything to see. Here the band of
the Lyceum plays, and whatever falls on the drums, an elephant and a mouse, falls in time. The photocopied gig
poster of a post-punk night."""

import numpy as np

from artists import _COLS, _ROWS, Sheet, bobs, loop, noise, oval, _byte
from bouncing import spun
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

BLACK, PAPER = col("#0c0c0c"), col("#f3f1ea")
PINK, ACID, CYAN = col("#ff1f7d"), col("#e6ff1f"), col("#00c8e8")
ROWS = (("HEAVY", 540, 968, 128), ("FALLS", 214, 826, 73), ("FASTER", 846, 826, 73))
HIT = 0.5  # seconds between two beats
FONTS = ("poster", "DejaVu Serif", "poster", "DejaVu Sans Mono", "DejaVu Sans")
DRUMS = (168 + 196j, 912 + 196j)
# at these beats a heavy one and a light one land together, and more and more of them
DROPS = [5, 8, 11, 13, 15, 17, 18.5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
FALL = 0.95  # seconds from the lamps to the drums
TRUTH = 14 * HIT  # when the poster is corrected


def motion(rng):
    s, k = Scene(g=3.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.hero = s.node((0, -1.0), 0.4, 2.0)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(1.4, 2.0) * rng.choice((-1, 1)), 2.0)
    s.letters = []
    for word, x, y, step in ROWS:
        for i in range(len(word)):
            q = s.node(
                ((x + step * (i - (len(word) - 1) / 2) - 540) / 100, (y - 540) / 100), 0.2, 0.3
            )
            _home(s, q, 5)
            s.vel[q] = tuple(rng.normal(0, 1.3, 2))
            s.letters.append(q)
    s.cord = [
        s.node((-4.9 + 0.55 * i, -2.0 - 0.6 * np.sin(np.pi * i / 8)), 0.1, 0.1) for i in range(9)
    ]
    for i, q in enumerate(s.cord):  # the lead of his microphone
        if i in (0, 8):
            s.drive[q] = ((0.1, 0.1), (0.9, 1.0), (0, i))
        else:
            s.vel[q] = (0, rng.uniform(2, 4) * np.sin(2 * np.pi * i / 8))
    for a, b in zip(s.cord, s.cord[1:]):
        s.edge(a, b, 24 * k, "cord")
    for x in (-4.3, 4.4, -2.5, 2.7):
        top = s.node((x, 2.1), 0.1)
        s.drive[top] = _sway(rng, 0.25, 0.06, 0.8, 1.2)
        s.pendulum(top, 0.6, rng.uniform(1.2, 2.2) * rng.choice((-1, 1)), (0.12, 0.28), 1.0)
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    sh = Sheet(_byte(np.ones((W, W, 3)) * BLACK))
    st.wave = [  # every ridge of the noise: where its peaks are, how high, how nervous
        (r.uniform(-250, 250, 9), r.uniform(8, 66, 9), r.uniform(11, 34, 9), r.uniform(2, 9, 9))
        for _ in range(25)
    ]
    st.torn = [r.normal(0, 1, 60) for _ in range(30)]
    st.tilt = r.uniform(-0.16, 0.16, 30)
    st.away = r.uniform(-1, 1, (len(DROPS), 2, 3))
    return sh.image


def _sea(sh, st, t, loud):
    x = np.linspace(40, W - 40, 190)
    for i in range(25):
        base = 660 - 25 * i
        at, high, wide, fast = st.wave[i]
        y = 3 * np.sin(x / 7 + 9 * t + i)
        for a, h, w, v in zip(at, high, wide, fast):
            c = 540 + a + 30 * np.sin(0.7 * v * t + a)
            y = y + h * (0.35 + 0.95 * loud * abs(np.sin(v * t + a))) * np.exp(
                -(((x - c) / w) ** 2)
            )
        z = x + 1j * (base + y)
        sh.fill([*z, W - 40 + 1j * (base - 40), 40 + 1j * (base - 40)], BLACK)
        sh.line(z, 3, PAPER)


def _rag(sh, st, k, z, c, a=8):
    """A torn piece of paper: a rough white rim behind the print."""
    z = np.asarray(z, complex)
    n = len(z)
    z = np.concatenate(
        [z[i] + (z[(i + 1) % n] - z[i]) * np.linspace(0, 1, 9)[:-1] for i in range(n)]
    )
    m = np.mean(z)
    j = st.torn[k % 30][np.arange(len(z)) % 60]
    e = (z - m) / (abs(z - m) + 1e-6)
    sh.fill(z + (0.8 * a + 0.5 * a * j) * e, PAPER)
    sh.fill(z + 0.18 * a * np.roll(j, 7) * e, c)


def _letter(sh, st, ch, q, k, size, turn, pop=1.0):
    back, ink = (
        (PAPER, BLACK),
        (PINK, BLACK),
        (BLACK, PAPER),
        (ACID, BLACK),
        (BLACK, ACID),
        (PAPER, PINK),
    )[(5 * k + k // 3) % 6]
    w, h = (0.45 + 0.04 * (k % 3)) * size, (0.58 + 0.05 * (k % 2)) * size
    e = np.exp(1j * turn) * pop
    _rag(
        sh,
        st,
        k,
        [q + e * (x * w + 1j * y * h) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
        back,
    )
    sh.text(ch, q - 0.36j * size * e, size * pop, ink, 1, turn, FONTS[k % 5])


def _grey(v):
    """The face is a photocopy: only grey goes in, the screen in ``finish`` does the rest."""
    g = float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15)))
    return np.ones(3) * np.clip(0.02 + 1.15 * g, 0.02, 0.97)


def _zoo(sh, kind, q, size, turn, t):
    """Four that are heavy, four that are light."""
    e = size * np.exp(1j * turn)
    X = lambda x, y: q + e * (x + 1j * y)
    P = lambda *v: [X(x, y) for x, y in v]
    kick = 0.25 * np.sin(16 * t + kind)
    w = 7 if kind < 4 else 5
    body = (CYAN, PINK, PAPER, ACID, PAPER, ACID, PINK, CYAN)[kind]

    def eye(x, y, r=0.10):
        sh.dot(X(x, y), r * size + 2, PAPER, 1, 1, 0, BLACK, 0.6 * w)
        sh.dot(X(x + 0.02, y), 0.45 * r * size + 1, BLACK)

    def legs(xs, y, long, fat):
        for j, x in enumerate(xs):
            foot = (x + kick * (1 if j % 2 else -1), y - long)
            sh.line(P((x, y), foot), fat * size + 2 * w, BLACK)
            sh.line(P((x, y), foot), fat * size, body)

    if kind == 0:  # an elephant
        legs((-0.75, -0.35, 0.25, 0.6), -0.3, 0.65, 0.24)
        sh.fill(
            loop(
                P((-1.1, 0), (-0.8, 0.62), (0.2, 0.7), (0.75, 0.3), (0.7, -0.4), (-0.8, -0.45)), 50
            ),
            body,
            1,
            BLACK,
            w,
        )
        z = curve(P((1.1, 0.2), (1.55, -0.2), (1.6, 0.35 + kick), (1.95, 0.6 + kick)), 20)
        sh.tape(z, np.linspace(0.42, 0.16, 20) * size + 2 * w, BLACK)
        sh.tape(z, np.linspace(0.42, 0.16, 20) * size, body)
        sh.dot(X(0.85, 0.42), 0.5 * size, body, 1, 1, 0, BLACK, w)
        sh.fill(
            loop(P((0.6, 0.85), (0.2, 0.75 + kick), (0.1, 0.1), (0.55, 0.0)), 30), PINK, 1, BLACK, w
        )
        eye(1.0, 0.5)
        sh.line(P((-1.05, 0.1), (-1.4, 0.35 + kick)), w, BLACK)
    elif kind == 1:  # a pig
        legs((-0.6, -0.25, 0.3, 0.6), -0.4, 0.45, 0.17)
        sh.fill(oval(q, 1.05 * size, 0.7 * size, turn), body, 1, BLACK, w)
        sh.dot(X(0.95, 0.25), 0.48 * size, body, 1, 1, 0, BLACK, w)
        for x in (0.7, 1.1):
            sh.fill(P((x - 0.12, 0.6), (x + 0.14, 0.58), (x + 0.05, 0.92)), BLACK)
        sh.dot(X(1.28, 0.15), 0.24 * size, ACID, 1, 0.8, turn, BLACK, w)
        for y in (0.07, 0.22):
            sh.dot(X(1.3, y), 0.05 * size, BLACK)
        eye(1.0, 0.42)
        a = np.linspace(0, 4 * np.pi, 30)
        sh.line(X(-1.05, 0.2) + e * (-0.03 * a + 0.12 * np.exp(1j * a)), w, BLACK)
    elif kind == 2:  # a cow
        legs((-0.75, -0.4, 0.35, 0.65), -0.3, 0.6, 0.15)
        sh.fill(
            loop(
                P((-1.05, 0), (-0.95, 0.5), (0.7, 0.55), (0.95, 0.1), (0.75, -0.4), (-0.9, -0.42)),
                50,
            ),
            body,
            1,
            BLACK,
            w,
        )
        sh.fill(oval(X(-0.4, 0.15), 0.33 * size, 0.24 * size, turn), BLACK)
        sh.fill(oval(X(0.35, 0.3), 0.2 * size, 0.17 * size, turn), BLACK)
        sh.fill(
            loop(P((0.8, 0.95), (1.35, 0.95), (1.55, 0.35), (1.25, 0.15), (0.85, 0.35)), 40),
            body,
            1,
            BLACK,
            w,
        )
        sh.dot(X(1.38, 0.35), 0.24 * size, PINK, 1, 0.8, turn, BLACK, w)
        for x in (0.85, 1.25):
            sh.line(P((x, 0.92), (x + (0.18 if x > 1 else -0.18), 1.25)), 1.6 * w, BLACK)
        eye(1.1, 0.72)
    elif kind == 3:  # a whale, why not
        sh.fill(
            loop(
                P((-1.3, 0.25), (-0.4, 0.75), (0.8, 0.7), (1.25, 0.1), (0.8, -0.5), (-0.4, -0.4)),
                60,
            ),
            body,
            1,
            BLACK,
            w,
        )
        sh.fill(
            P((-1.1, 0.25), (-1.85, 0.85 + kick), (-1.6, 0.2), (-1.85, -0.35 + kick)),
            body,
            1,
            BLACK,
            w,
        )
        for y in (-0.12, -0.26, -0.4):
            sh.line(P((0.0, y), (0.95 + 0.4 * y, y)), 0.6 * w, BLACK)
        eye(0.75, 0.25)
        for m in (-1, 1):
            sh.line(
                curve(P((0.2, 0.75), (0.2 + 0.12 * m, 1.1), (0.2 + 0.4 * m, 1.1 + kick)), 10),
                w,
                CYAN,
            )
    elif kind == 4:  # a mouse
        sh.line(curve(P((-0.8, -0.1), (-1.5, 0.2 + kick), (-2.0, -0.2 - kick)), 14), w, PINK)
        sh.fill(
            loop(P((-0.9, -0.3), (-0.6, 0.45), (0.3, 0.45), (1.2, -0.15), (0.6, -0.42)), 40),
            body,
            1,
            BLACK,
            w,
        )
        sh.dot(X(0.2, 0.6), 0.36 * size, PINK, 1, 1, 0, BLACK, w)
        sh.dot(X(1.2, -0.15), 0.13 * size, BLACK)
        eye(0.7, 0.15)
    elif kind == 5:  # a chick
        for m in (-1, 1):
            sh.line(P((0.2 * m, -0.7), (0.3 * m + kick, -1.2)), w, BLACK)
        sh.dot(q, 0.8 * size, body, 1, 1, 0, BLACK, w)
        for m in (-1, 1):
            sh.fill(
                P((0.6 * m, 0.25), (1.3 * m, 0.3 + 2.4 * kick), (0.6 * m, -0.25)), body, 1, BLACK, w
            )
        sh.fill(P((-0.2, 0.05), (0.2, 0.05), (0, -0.28)), PINK, 1, BLACK, 0.7 * w)
        for m in (-1, 1):
            eye(0.3 * m, 0.25, 0.12)
    elif kind == 6:  # a snail
        sh.line(
            curve(P((-1.1, -0.55), (0, -0.6), (1.0, -0.5), (1.3, 0.4)), 20),
            0.36 * size + 2 * w,
            BLACK,
        )
        sh.line(curve(P((-1.1, -0.55), (0, -0.6), (1.0, -0.5), (1.3, 0.4)), 20), 0.36 * size, PAPER)
        sh.dot(X(-0.1, 0.1), 0.72 * size, body, 1, 1, 0, BLACK, w)
        a = np.linspace(0, 4.4 * np.pi, 40)
        sh.line(X(-0.1, 0.1) + e * 0.045 * a * np.exp(1j * a), w, BLACK)
        for x in (1.15, 1.45):
            sh.line(P((x, 0.5), (x + 0.1, 1.0 + kick)), w, PAPER)
    else:  # a goldfish
        sh.fill(P((-0.6, 0), (-1.4, 0.6 + kick), (-1.4, -0.6 + kick)), body, 1, BLACK, w)
        sh.fill(oval(q, 0.95 * size, 0.6 * size, turn), body, 1, BLACK, w)
        eye(0.5, 0.15, 0.13)


def paint(sh, st, f, t):
    s = st.s
    beat = (t / HIT) % 1
    kick = np.exp(-5 * beat)
    count = int(t / HIT)
    lands = np.array([d * HIT for d in DROPS])
    since = np.where(t >= lands, t - lands, 9).min()
    bang = np.exp(-6 * since)  # what the last pair has done to the drums
    c = (PINK, ACID, CYAN)[count // 4 % 3]
    for m in range(6):  # slabs of colour turn behind the stage
        e = np.exp(1j * (0.5 * (count // 4) + 0.05 * bang + np.pi * m / 3))
        sh.fill([540 + 430j, 540 + 430j + 1500 * e, 540 + 430j + 1500 * e * np.exp(0.26j)], c)
    _sea(sh, st, t, 0.35 + 0.5 * kick + 1.1 * bang)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 7, PAPER)
        sh.dot(joints[1], 8, PAPER)
        q = joints[-1]
        X = lambda x, y: q + 34 * up * (y - 1j * x)
        if k == 0:  # a safety pin
            sh.line([X(-0.5, -1.4), X(-0.5, 1.2), X(0.5, 1.2), X(0.55, -1.2)], 13, BLACK)
            sh.line([X(-0.5, -1.4), X(-0.5, 1.2), X(0.5, 1.2), X(0.55, -1.2)], 6, PAPER)
            sh.ring(X(0, -1.5), 17, 7, ACID)
        elif k == 1:  # a razor blade
            sh.fill(
                [X(x, y) for x, y in ((-1.4, 0.75), (1.4, 0.75), (1.4, -0.75), (-1.4, -0.75))],
                PAPER,
                1,
                BLACK,
                5,
            )
            sh.line([X(-0.9, 0), X(0.9, 0)], 8, BLACK)
            sh.dot(X(0, 0), 10, BLACK)
        elif k == 2:  # a cassette
            sh.fill(
                [X(x, y) for x, y in ((-1.5, 1), (1.5, 1), (1.5, -1), (-1.5, -1))],
                ACID,
                1,
                BLACK,
                6,
            )
            for m in (-1, 1):
                sh.dot(X(0.65 * m, 0.1), 12, PAPER, 1, 1, 0, BLACK, 6)
                e = 10 * np.exp(5j * t)
                sh.line([X(0.65 * m, 0.1) - e, X(0.65 * m, 0.1) + e], 4, BLACK)
            sh.line([X(-1, -0.7), X(1, -0.7)], 5, BLACK)
        else:  # a lamp of the stage
            sh.fill([X(-0.5, 0.9), X(0.5, 0.9), X(1.0, -0.8), X(-1.0, -0.8)], CYAN, 1, BLACK, 6)
            sh.dot(X(0, -0.9), 20, PAPER, 1, 1, 0, BLACK, 5)
    # his doctrine, cut out of newspapers
    k = 0
    for word, _, _, size in ROWS:
        for ch in word:
            q = st.Z(st.node[s.letters[k], f])
            q += kick * (
                6 * np.sin(7 * k + count) + 6j * np.cos(5 * k + count)
            ) + 26j * bang * np.sin(3 * k)
            age = t - 0.15 - 0.10 * k
            if word != "HEAVY":  # they stand close until there is something to make room for
                u = max(0.0, t - TRUTH)
                near = 1 - (1 - np.exp(-7 * u) * np.cos(16 * u)) if u > 0 else 1.0
                q += 76 * near * (1 if word == "FALLS" else -1)
            if age > 0:
                turn = st.tilt[k] + 0.12 * np.sin(3 * t + k) + 0.25 * bang * np.sin(5 * k)
                big = size * (1.0 if word == "HEAVY" else 1.16)
                _letter(sh, st, ch, q, k, big, turn, 1 + 1.6 * np.exp(-9 * age))
            k += 1
    # the drums
    drum = 540 + 92j
    boom = 1 + 0.07 * kick
    sh.dot(drum, 128 * boom, BLACK)
    sh.dot(drum, 118 * boom, PAPER)
    sh.ring(drum, 110 * boom, 10, PINK)
    for i, q in enumerate(DRUMS):
        dent = 20 * bang * np.cos(30 * since)
        E = lambda a, b: q + a + 1j * (b - dent)
        sh.fill([E(-128, 0), E(128, 0), E(112, -138), E(-112, -138)], (ACID, CYAN)[i], 1, BLACK, 9)
        for j in range(7):
            sh.line([E(-108 + 36 * j, -12), E(-94 + 31.5 * j, -130)], 6, BLACK)
        sh.dot(E(0, 0), 130, PAPER, 1, 0.24, 0, BLACK, 9)
        if since < 0.3:
            for j in range(9):
                d = np.exp(1j * np.pi * (j + 0.5) / 9)
                sh.line(
                    [q + 26j + (150 + 330 * since) * d, q + 26j + (190 + 520 * since) * d],
                    11 * (1 - 3 * since),
                    PAPER,
                )
    # the singer
    man = st.Z(st.node[s.hero, f]) + 40j * abs(np.sin(np.pi * t / HIT))
    late = float(np.clip((t - TRUTH) / 0.9, 0, 1))
    lean = _tilt(st, s.hero, f) + (0.10 + 0.16 * late) * np.sin(np.pi * t / HIT)
    turned = spun(sh, man - 90j, lean)
    P = lambda x, y: man - 90j + np.exp(1j * lean) * (x + 1j * (y + 90))
    rag = [
        man + x + 1j * y
        for x, y in (
            (-200, -265),
            (-60, -280),
            (195, -262),
            (215, -110),
            (160, 60),
            (150, 170),
            (30, 215),
            (-120, 200),
            (-165, 60),
            (-215, -100),
        )
    ]
    _rag(turned, st, 29, rag, CYAN if late < 0.5 else ACID, 14)
    for j in range(9):  # with the hair for it, once he has been contradicted
        if late == 0:
            break
        b = np.pi / 2 + 0.115 * (4 - j)
        root = man + 112 * np.exp(1j * b)
        far = 112 + 175 * min(1, 1.4 * late) * (1 - 0.035 * (j - 4) ** 2) + 14 * np.sin(11 * t + j)
        e = 1j * np.exp(1j * b)
        turned.fill([root - 16 * e, root + 16 * e, man + far * np.exp(1j * b)], PINK, 1, BLACK, 6)
    fallen = np.flatnonzero((t < lands) & (t > lands - FALL))
    look = 0.2 - 0.1j
    if len(fallen):
        look = (-0.8 if count % 2 else 0.8) + 0.9j
    _sit(turned, st, man, 126, 0, 2.6 * t, look, True, _grey, 1.5)
    # a bass, played as if it had done something to him
    G = lambda x, y: P(18, -232) + np.exp(1j * (lean + 0.34 + 0.13 * np.sin(np.pi * t / HIT))) * (
        x + 1j * y
    )
    body = [
        (-70, 40),
        (0, 60),
        (70, 92),
        (112, 46),
        (86, 0),
        (112, -50),
        (60, -90),
        (0, -58),
        (-70, -40),
        (-52, 0),
    ]
    sh.fill([G(330, 10), G(50, 15), G(50, -15), G(330, -10)], BLACK, 1, PAPER, 6)
    sh.fill([G(330, 16), G(400, 26), G(392, -14), G(330, -16)], PINK, 1, BLACK, 7)
    for j in range(4):
        sh.dot(G(342 + 16 * j, 30), 7, PAPER, 1, 1, 0, BLACK, 4)
    for j in range(10):
        sh.line([G(110 + 23 * j, 10), G(110 + 23 * j, -10)], 3, PAPER)
    sh.fill(loop([G(-x - 20, y) for x, y in body], 70), PINK, 1, BLACK, 10)
    sh.dot(G(-40, 0), 25, BLACK)
    for j in (-7, 0, 7):
        u = np.linspace(-110, 340, 50)
        sh.line([G(a, j + 4 * np.sin(a / 18) * np.sin(60 * t + j)) for a in u], 2.5, PAPER)
    strum = 46 * np.sin(4 * np.pi * t / HIT)
    for shoulder, elbow, hand in (
        (P(-120, -170), P(-215, -250), G(-30, strum)),
        (P(120, -170), P(235, -235), G(235 + 60 * np.sin(1.9 * count), 0)),
    ):
        z = curve([shoulder, elbow, hand], 24)
        sh.line(z, 58, BLACK)
        sh.line(z, 42, np.ones(3) * 0.55)
        for j in (8, 10, 12):  # studs
            sh.dot(z[j], 5, PAPER)
        sh.dot(hand, 28, np.ones(3) * 0.78, 1, 1, 0, BLACK, 7)
        for j in range(4):
            sh.line([hand + 9j * (j - 1.5), hand + 24 + 11j * (j - 1.5)], 8, BLACK)
    # the microphone and its lead
    mic = P(-78, -88) + 5 * np.exp(1j * 13 * t)
    z = st.Z(st.node[s.cord, f])
    z = z + (mic - 46 - 60j - z[-1]) * np.linspace(0, 1, 9) ** 2
    sh.line(curve(z, 90), 12, BLACK)
    sh.line(curve(z, 90), 6, PAPER)
    sh.line([mic, mic - 46 - 60j], 24, BLACK)
    sh.dot(mic, 30, PAPER, 1, 1, 0, BLACK, 7)
    for j in (-10, 0, 10):
        sh.line([mic + j - 20j, mic + j + 20j], 3, BLACK)
    # they fall, heavy and light, and nobody arrives first
    for i, land in enumerate(lands):
        u = t - land
        if not -FALL < u < 1.5:
            continue
        for side in (0, 1):
            light = (i + side) % 2
            kind = (i * 3 + i // 4) % 4 + 4 * light
            size = 33 if light else 74
            d1, d2, d3 = st.away[i, side]
            rest = DRUMS[side] + 1j * (0.8 * size + 6)
            if u < 0:
                y = 1100 * (1 - ((u + FALL) / FALL) ** 2)
                q, turn = rest + 1j * y, 0.5 * np.sin(5 * u + 3 * d1)
            else:
                m = 1 if side else -1
                q = (
                    rest
                    + 1j * ((760 + 160 * d2) * u - 1150 * u * u)
                    + m * (150 + 230 * abs(d1)) * u * (1 if d3 > -0.4 else -0.9)
                )
                turn = (5 + 3 * d3) * u * -m
            _zoo(sh, kind, q, size, turn, t)
    # the correction
    age = t - TRUTH
    if age > 0:
        for i, ch in enumerate("NO"):
            if age > 0.25 * i:
                q = 462 + 112 * i + 1j * (822 + 20 * np.sin(4 * t + i) + 30 * bang) + 0j
                pop = 1 + 2.2 * np.exp(-9 * (age - 0.25 * i))
                w = 132 * pop
                e = np.exp(1j * (0.18 - 0.30 * i + 0.10 * np.sin(5 * t + 2 * i)))
                _rag(
                    sh,
                    st,
                    20 + i,
                    [
                        q + e * (x * 0.40 * w + 1j * y * 0.55 * w)
                        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                    ],
                    PINK,
                    11,
                )
                sh.text(ch, q - 0.37j * w * e, w, BLACK, 1, np.angle(e), "poster")


def finish():
    a = np.deg2rad(38)
    x = (_COLS * np.cos(a) + _ROWS * np.sin(a)) * 2 * np.pi / 9.5
    y = (-_COLS * np.sin(a) + _ROWS * np.cos(a)) * 2 * np.pi / 9.5
    screen = (0.5 + 0.25 * (np.sin(x) + np.sin(y))).astype(np.float32)
    dirt = noise(4, 0.8).astype(np.float32)
    blot = np.clip(1.6 * (noise(6, 3) - 2.1), 0, 1).astype(np.float32)[..., None]

    def treat(im):
        v = im.astype(np.float32) / 255
        grey = np.clip(1 - 9 * (v.max(-1) - v.min(-1)), 0, 1)
        lum = v.mean(-1)
        copy = np.clip((lum - screen) * 7 + 0.5, 0, 1)
        middle = np.clip(12 * (lum - 0.09), 0, 1) * np.clip(12 * (0.9 - lum), 0, 1) * grey
        v = v + ((0.05 + 0.90 * copy) - lum)[..., None] * middle[..., None]
        v = v * (1 + 0.05 * dirt[..., None]) + 0.02 * np.clip(dirt, 0, 3)[..., None]
        return _byte(v + (0.93 - v) * blot * 0.6)

    return treat
