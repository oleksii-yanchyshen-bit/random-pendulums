"""In "Waiting for Godot" nothing happens, twice. Here thirty-six men in bowler hats wait on three benches under one bare tree and
swing their legs, which are double pendulums; out of sheer boredom the legs fall into step. Somebody comes! Everything
stops as it is, every head turns. It is a leaf. The legs begin again. The second time it is a hat. Pencil
that never settles on a line, as Giacometti drew, who made the tree for the play."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

GREY, PAPER, UMBER, PALE = col("#2c2b2e"), col("#d9d4c8"), col("#8d8270"), col("#f1eee6")
LEAF, BLUE = col("#5e8a46"), col("#7fa3bd")
COME = (4.6, 9.8)  # somebody comes
HOLD = 2.5
BENCH = (690.0, 520.0, 350.0)
PER = 12


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    n = 3 * PER
    st.at = np.concatenate(
        [
            np.linspace(66 + 14 * (b % 2), 1000 + 14 * (b % 2), PER) + 1j * y
            for b, y in enumerate(BENCH)
        ]
    )
    keep = ~((abs(st.at.real - 540) < 130) & (st.at.imag < 400))  # he sits there himself
    st.at = st.at[keep]
    n = len(st.at)
    st.size = np.interp(st.at.imag, [350, 690], [1.18, 0.86])
    # the clock of the legs stops whenever there is hope
    still = np.zeros(T, bool)
    for c in COME:
        still |= (t >= c) & (t < c + HOLD)
    st.still = still
    st.clock = np.maximum(np.cumsum(~still) - 1, 0)
    own = dice.normal(1.02, 0.09, n + 1) * 2 * np.pi
    p = dice.uniform(0, 2 * np.pi, n + 1)
    phase = np.zeros((T, n + 1))
    for f in range(T):
        phase[f] = p
        if f in (int(24 * COME[0]), int(24 * (COME[1] - HOLD))):
            p = p + dice.uniform(-2.6, 2.6, n + 1)  # they have lost the thread
        for _ in range(4):
            m = np.exp(1j * p).mean()
            p = p + (own + 3.4 * abs(m) * np.sin(np.angle(m) - p)) / 96
    k = np.r_[st.size, 2.5]
    hip = np.r_[st.at, 540 + 300j]
    hook = np.concatenate([hip - 11 * k - 2j, hip + 11 * k - 2j])
    push = 10.5 * np.sin(np.concatenate([phase, phase + 0.5], 1))
    long = np.tile(k, 2)
    st.leg = dangle(
        np.repeat(hook[None], T, 0),
        dice.uniform(-0.5, 0.5, (2, 2 * n + 2)),
        (30 * long, 30 * long),
        0.0,
        g=9.0,
        drag=0.16,
        px=30 * long.mean() * 1.6,
        extra=push,
    )
    st.nod = phase
    st.beard = dice.random(n) < 0.4
    # the tree
    st.wood = []

    def branch(q, a, r, w, d):
        z = q + np.cumsum(
            np.r_[0, np.full(7, r / 7) * np.exp(1j * (a + np.cumsum(dice.normal(0, 0.13, 7))))]
        )
        st.wood.append((z, np.linspace(w, 0.62 * w, 8)))
        if d:
            for s in (-1, 1):
                branch(
                    z[-1],
                    a + s * dice.uniform(0.3, 0.75),
                    r * dice.uniform(0.6, 0.8),
                    0.6 * w,
                    d - 1,
                )

    branch(250 + 700j, 1.45, 130, 17, 4)
    ends = [z[-1] for z, _ in st.wood if z[-1].imag > 800]
    st.bud = max(ends, key=lambda q: q.real)
    im = np.ones((W, W, 3)) * PAPER * (1 + 0.05 * noise(3, 150) + 0.03 * noise(4, 20))[..., None]
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    for i in range(90):  # rubbed graphite
        q = dice.uniform(-80, W) + 1j * dice.uniform(0, W)
        sh.line(
            [q, q + dice.uniform(80, 340) * np.exp(1j * dice.normal(0.5, 0.06))],
            dice.uniform(6, 26),
            UMBER,
            0.05,
        )
    a = np.linspace(0, 2 * np.pi, 60)
    sh.fill(850 + 930j + 62 * np.exp(1j * a), PALE)
    for r in (60, 63, 66):
        sh.line(850 + 930j + r * np.exp(1j * a) * (1 + 0.012 * np.sin(5 * a + r)), 1.6, GREY, 0.6)
    for i in range(3):  # an edge of the stage
        sh.line([0 + 1j * (110 + 3 * i), W + 1j * (106 + 3 * i)], 1.6, GREY, 0.7)
    return sh.image


class _Pencil:
    """Every line is sought several times, and every sixth of a second anew."""

    def __init__(self, sh, t):
        self.sh, self.r = sh, np.random.default_rng(int(6 * t) % 97)

    def __call__(self, z, w=2.0, c=GREY, times=3, loose=2.2):
        z = np.asarray(z, complex)
        u = np.linspace(0, 1, len(z))
        for _ in range(times):
            a = self.r.normal(0, loose, 6)
            self.sh.line(
                z + a[0] + 1j * a[1] + (a[2] + 1j * a[3]) * u + 0.8 * a[4] * np.sin(5 * u + a[5]),
                w,
                c,
                0.62,
            )


def _hope(t):
    """Which of the two arrivals is under way, and for how long."""
    for i, c in enumerate(COME):
        if c <= t < c + HOLD:
            return i, t - c
    return None, 0.0


def _event(st, t):
    """Where the thing is for which everybody has stopped."""
    i, u = _hope(t)
    if i == 0:
        return st.bud + 190 * u + 60 * np.sin(4.4 * u) - 1j * (130 * u + 26 * abs(np.sin(4.4 * u)))
    if i == 1:
        return -60 + 560 * u + 1j * (142 + 50 * abs(np.sin(5.2 * u)))
    return None


def _man(sh, pen, st, f, t, k):
    q, s = st.at[k], st.size[k]
    P = lambda *v: np.array([q + s * (x + 1j * y) for x, y in v])
    n = len(st.at) + 1
    g = st.clock[f]
    e = _event(st, t)
    slump = 3 * np.sin(st.nod[g, k])
    turn = 0.0 if e is None else np.clip((e - q).real / 160, -1, 1)
    for m in (0, 1):
        z = st.leg[:, g, k + m * n]
        sh.line(z, 9 * s, PAPER * 0.80), pen(z, 2.4, times=3, loose=1.8), sh.line(
            [z[2] - 2, z[2] + 12 * s * (1 if m else -1)], 6 * s, GREY, 0.85
        )
    coat = loop(
        P((-19, -4), (-22, 28), (-15, 50 - slump), (15, 50 - slump), (22, 28), (19, -4)), 26
    )
    sh.fill(coat, PAPER * 0.78), pen(np.append(coat, coat[0]), 1.8, times=3)
    for i in range(3):
        pen(P((-14 + 8 * i, 44), (-10 + 10 * i, 4)), 1.4, times=1)
    for m in (-1, 1):
        pen(curve(P((17 * m, 42), (25 * m, 20), (8 * m, 6)), 8), 2, times=2)
    h = P((7 * turn, 66 - slump + (5 if e is not None else 0)))[0]
    head = oval(h, 11 * s, 15 * s)
    sh.fill(head, PALE), pen(np.append(head, head[0]), 1.7, times=2, loose=1.2)
    for m in (-1, 1):
        sh.dot(h + (4.5 * m + 5 * turn) * s + 2j * s, (2.6 if e is not None else 1.7) * s, GREY)
    pen([h + 5 * turn * s, h + (9 * turn + 1) * s - 4j * s], 1.6, times=1), pen(
        [h + (5 * turn - 4) * s - 8j * s, h + (5 * turn + 4) * s - 8j * s], 1.6, times=1
    )
    if st.beard[k]:
        for i in range(5):
            pen(
                [
                    h + (3 * i - 6 + 3 * turn) * s - 9j * s,
                    h + (3.4 * i - 7 + 3 * turn) * s - 20j * s,
                ],
                1.4,
                times=1,
            )
    hat = h + 9j * s
    sh.fill(
        loop([hat - 11 * s, hat - 10 * s + 13j * s, hat + 10 * s + 13j * s, hat + 11 * s], 18),
        GREY,
        0.92,
    ), sh.line([hat - 17 * s, hat + 17 * s], 4 * s, GREY, 0.95)


def _beckett(sh, pen, st, f, t):
    """A hawk's head: hair standing straight up, a furrowed brow, pale eyes, ears set close, deep lines beside a thin mouth."""
    q = 540 + 300j
    g = st.clock[f]
    n = len(st.at) + 1
    e = _event(st, t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    for m in (0, 1):
        z = st.leg[:, g, n - 1 + m * n]
        s = curve(z, 14)
        sh.tape(s, np.linspace(42, 26, 14), PAPER * 0.62)
        for o in (-1, 1):
            d = 1j * np.gradient(s) / np.maximum(abs(np.gradient(s)), 1e-6)
            pen(s + o * d * np.linspace(21, 13, 14), 2.4, times=3, loose=2)
        d = 1 if m else -1
        b = loop(
            [
                z[2] - 12 * d + 8j,
                z[2] + 14 * d + 8j,
                z[2] + 50 * d - 12j,
                z[2] + 46 * d - 22j,
                z[2] - 14 * d - 22j,
            ],
            24,
        )
        sh.fill(b, GREY, 0.9), pen(np.append(b, b[0]), 2, times=2)
    for m in (-1, 1):  # a stool, too high for him
        for o in (0, 7):
            pen([q + 74 * m + o - 14j, q + 98 * m + o - 188j], 3, times=3)
    pen([q - 90 - 120j, q + 90 - 120j], 2.6, times=3), sh.fill(
        P((-104, -4), (104, -4), (104, -18), (-104, -18)), UMBER
    ), pen(P((-104, -4), (104, -4), (104, -18), (-104, -18), (-104, -4)), 2, times=3)
    body = loop(
        P((-66, -12), (-92, 90), (-78, 158), (-30, 184), (30, 184), (78, 158), (92, 90), (66, -12)),
        50,
    )
    sh.fill(body, PAPER * 0.60), pen(np.append(body, body[0]), 2.6, times=5, loose=3)
    for i in range(9):
        pen(
            curve(P((-60 + 15 * i, 150), (-54 + 14 * i, 80), (-58 + 15 * i, 0)), 10),
            1.6,
            times=2,
            loose=4,
        )
    for m in (-1, 1):
        z = curve(P((80 * m, 140), (112 * m, 60), (30 * m, 22)), 12)
        sh.tape(z, np.linspace(44, 28, 12), PAPER * 0.66)
        for o in (-1, 1):
            d = 1j * np.gradient(z) / abs(np.gradient(z))
            pen(z + o * d * np.linspace(22, 14, 12), 2.2, times=3)
        for i in range(4):
            pen([P((26 * m, 30 - 6 * i))[0], P((-4 * m, 24 - 7 * i))[0]], 2.4, times=2, loose=1.5)
    sh.fill(loop(P((-40, 178), (-36, 208), (36, 208), (40, 178)), 24), PAPER * 0.5), pen(
        curve(P((-38, 196), (0, 188), (38, 196)), 10), 2.2, times=4
    )
    look = 0j if e is None else (e - q - 280j) / abs(e - q - 280j)
    c = q + 282j + 12 * look.real
    H = lambda *v: np.array([c + x + 1j * y for x, y in v])
    r = pen.r
    for m in (-1, 1):
        z = loop(H((62 * m, 24), (76 * m, 34), (74 * m, -14), (62 * m, -26)), 20)
        sh.fill(z, PALE * 0.93), pen(np.append(z, z[0]), 2, times=3)
    face = loop(
        H(
            (-62, 50),
            (-64, 0),
            (-54, -44),
            (-26, -86),
            (0, -92),
            (26, -86),
            (54, -44),
            (64, 0),
            (62, 50),
            (34, 82),
            (-34, 82),
        ),
        70,
    )
    sh.fill(face, PALE), pen(np.append(face, face[0]), 2.6, times=5, loose=2.6)
    lift = 26 if e is not None else 0
    for i in range(64):  # hair, more of it when somebody comes
        x = -60 + 120 * (i % 32) / 31
        y = 62 + 26 * np.sqrt(max(1 - (x / 66) ** 2, 0)) - 16 * (i // 32)
        a = 1.57 - 0.013 * x + r.normal(0, 0.10)
        z = H((x, y))[0]
        sh.line(
            [z, z + (44 + lift + r.normal(0, 9)) * np.exp(1j * a)],
            2.6,
            GREY if i % 3 else UMBER,
            0.8,
        )
    for i in range(4):
        pen(
            curve(H((-44 + 3 * i, 66 - 9 * i), (0, 60 - 9 * i), (44 - 3 * i, 66 - 9 * i)), 12),
            1.8,
            times=2,
            loose=1.4,
        )
    s = 7 * look.real
    for m in (-1, 1):
        z = c + 27 * m + 14j + 0.5 * s
        sh.fill(oval(z, 21, 15), PAPER * 0.76)
        eye = loop([z - 15, z - 3 + 8j, z + 6 + 8j, z + 15, z - 6j], 22)
        sh.fill(eye, PALE), sh.dot(z + 6 * look.real + 4j * look.imag, 7, BLUE), sh.dot(
            z + 6 * look.real + 4j * look.imag, 3.2, GREY
        )
        pen(np.append(eye, eye[0]), 2, times=2, loose=1.2)
        for i in range(8):
            x = z + (-20 + 5.5 * i) + (17 + 4 * np.sin(0.45 * i)) * 1j
            sh.line([x, x + (6 * m + 2) + 9j], 3, GREY, 0.8)
        pen(oval(z, 23, 20, 0, True), 1.7, times=2, loose=1)
        for i in range(3):
            pen(
                curve(
                    H(
                        ((17 + 9 * i) * m, -14 - 6 * i),
                        ((32 + 8 * i) * m, -34 - 5 * i),
                        ((26 + 6 * i) * m, -62),
                    ),
                    10,
                ),
                1.9,
                times=2,
                loose=1.4,
            )
        for i in range(5):
            pen(
                H(((40 + 3 * i) * m, -6 - 8 * i), ((57 - 2 * i) * m, 4 - 11 * i)),
                1.4,
                UMBER,
                times=1,
            )
    pen(H((-5, 18), (5, 18)), 2, times=2, loose=0.8)
    pen(
        curve(
            H((-6 + 0.5 * s, 16), (-15 + s, -20), (-8 + s, -34), (4 + s, -37), (17 + s, -26)), 18
        ),
        2.6,
        times=4,
        loose=1.6,
    )
    pen(
        curve(H((-24 + 0.5 * s, -57), (0.5 * s, -55), (24 + 0.5 * s, -58)), 12),
        3,
        times=3,
        loose=1.2,
    ), pen(H((-10, -68), (12, -67)), 1.8, times=2, loose=1)


def paint(sh, st, f, t):
    pen = _Pencil(sh, t)
    for z, w in st.wood:
        sh.tape(z, w, GREY, 0.7), pen(z, 2, times=2, loose=2.5)
    i, u = _hope(t)
    e = _event(st, t)
    if t < COME[0] + HOLD:  # the only leaf
        q = st.bud if i is None else e
        d = np.exp(1j * (-1.2 + (0 if i is None else 1.1 * np.sin(4.4 * u))))
        z = loop([q, q + (15 + 11j) * d, q + 38 * d, q + (15 - 11j) * d], 20)
        sh.fill(z, LEAF), pen(np.append(z, z[0]), 1.8, times=2, loose=0.8)
    for b, y in enumerate(BENCH):
        for k in np.where(abs(st.at.imag - y) < 1)[0]:
            _man(sh, pen, st, f, t, k)
        sh.fill(
            [12 + 1j * (y - 7), W - 12 + 1j * (y - 7), W - 12 + 1j * (y + 3), 12 + 1j * (y + 3)],
            UMBER,
            0.85,
        ), pen([10 + 1j * (y + 4), W - 10 + 1j * (y + 3)], 2, times=3), pen(
            [10 + 1j * (y - 8), W - 10 + 1j * (y - 7)], 2, times=2
        )
    _beckett(sh, pen, st, f, t)
    if i == 1 and e is not None:  # a hat goes by, by itself
        d = np.exp(-9j * u)
        z = loop([e - 26 * d, e + (-23 + 32j) * d, e + (23 + 32j) * d, e + 26 * d], 24)
        sh.fill(z, GREY), sh.line([e - 42 * d, e + 42 * d], 8, GREY), pen(
            [e - 24 * d + 5j * d, e + 24 * d + 5j * d], 2, PALE, times=2, loose=0.8
        )


def finish():
    n = (1 + 0.05 * noise(8, 0.9) + 0.03 * noise(9, 4)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
