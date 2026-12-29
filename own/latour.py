"""A thing that works is a black box: nobody asks what is inside. Then a door slams, and it turns out that even
Bruno Latour is held together by springs, screws, a sheep and a train. Putting him together again takes
two attempts, and of course one screw is left over. Assembly instructions for a sociologist."""

import numpy as np

from artists import loop, _byte
from oscillators import FPS
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

PAPER, INK, GREY, RED, YELLOW = (
    col("#fcfcfa"),
    col("#17181a"),
    col("#d9dbdc"),
    col("#e0301e"),
    col("#ffcf1a"),
)
SKY, SUIT = col("#bfe0f2"), col("#c9cfd3")
MID = 540 + 655j
BAM = (2.0, 8.4)  # of fifteen seconds
THINGS, SCREWS, BIG = 14, 20, 1.45
# who takes whose place when he is put together wrongly
WRONG = {
    5: "hair",
    0: "nose",
    6: "eye-",
    2: "eye+",
    4: "mouth",
    3: "ear-",
    10: "ear+",
    8: "tie",
    9: "lens+",
}


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    n = s.node((0, 0), 0.1)  # all the rest is moved by ``ground``
    _home(s, n, 9)
    s.vel[n] = (rng.uniform(0.3, 0.6) * rng.choice((-1, 1)), 0.3)
    return s


def _parts():
    """He as a kit: name, where the part belongs, and its strokes."""
    out = []

    def part(name, home, *strokes):
        out.append((name, home[0] + 1j * home[1], strokes))

    F = lambda c, w, *p: ("fill", loop([x + 1j * y for x, y in p], 60), c, w)
    P = lambda c, w, *p: ("fill", np.array([x + 1j * y for x, y in p]), c, w)
    L = lambda w, *p: ("line", curve([x + 1j * y for x, y in p], 24), INK, w)
    part(
        "neck",
        (0, -215),
        F(PAPER, 7, (-62, -150), (-66, -285), (66, -285), (62, -150)),
        L(5, (-30, -205), (-24, -235), (-26, -262)),
    )
    for m in (-1, 1):
        S = lambda *p, m=m: [(m * x, y) for x, y in p]
        part(
            "coat%+d" % m,
            (190 * m, -330),
            P(SUIT, 7, *S((52, -232), (150, -262), (262, -300), (300, -430), (0, -430), (4, -400))),
        )
        part(
            "shirt%+d" % m,
            (34 * m, -300),
            P(PAPER, 6, *S((0, -270), (56, -222), (78, -262), (8, -420), (0, -420))),
        )
        part(
            "lapel%+d" % m,
            (92 * m, -318),
            P(
                SUIT,
                6,
                *S((62, -230), (118, -262), (138, -330), (104, -326), (10, -428), (52, -300)),
            ),
        )
        part(
            "collar%+d" % m,
            (46 * m, -250),
            P(PAPER, 6, *S((4, -262), (58, -206), (84, -240), (42, -302))),
        )
    part(
        "tie",
        (0, -330),
        P(INK, 4, (-15, -262), (15, -262), (22, -400), (0, -426), (-22, -400)),
        P(PAPER, 0, (-11, -300), (13, -290), (15, -304), (-13, -314)),
        P(PAPER, 0, (-14, -340), (16, -330), (18, -344), (-16, -354)),
    )
    for m in (-1, 1):
        S = lambda *p, m=m: [(m * x, y) for x, y in p]
        part(
            "ear%+d" % m,
            (156 * m, 6),
            F(PAPER, 7, *S((132, 48), (170, 62), (178, 14), (160, -52), (132, -56))),
            L(4, *S((148, 40), (164, 30), (156, 2), (150, -26))),
        )
    # a long face with a strong jaw; the back of the skull is a lid
    part(
        "jaw",
        (0, -120),
        (
            "half",
            loop(
                [
                    x + 1j * y
                    for x, y in (
                        (0, 214),
                        (96, 192),
                        (142, 100),
                        (142, 0),
                        (128, -104),
                        (84, -188),
                        (0, -214),
                        (-84, -188),
                        (-128, -104),
                        (-142, 0),
                        (-142, 100),
                        (-96, 192),
                    )
                ],
                160,
            ),
            PAPER,
            7,
            -1,
        ),
        L(5, (-34, -176), (0, -186), (36, -176)),
        L(4, (0, -192), (1, -204)),
    )
    part(
        "skull",
        (0, 110),
        (
            "half",
            loop(
                [
                    x + 1j * y
                    for x, y in (
                        (0, 214),
                        (96, 192),
                        (142, 100),
                        (142, 0),
                        (128, -104),
                        (84, -188),
                        (0, -214),
                        (-84, -188),
                        (-128, -104),
                        (-142, 0),
                        (-142, 100),
                        (-96, 192),
                    )
                ],
                160,
            ),
            PAPER,
            7,
            1,
        ),
        L(4, (-62, 128), (0, 138), (66, 126)),
        L(4, (-46, 152), (4, 160), (52, 150)),
    )
    # grey hair brushed back from a high forehead
    hair = (
        (-150, 40),
        (-160, 130),
        (-118, 214),
        (-30, 252),
        (70, 246),
        (136, 196),
        (160, 118),
        (150, 40),
        (132, 84),
        (112, 142),
        (62, 186),
        (4, 178),
        (-52, 196),
        (-106, 156),
        (-130, 90),
    )
    locks = [
        L(
            4.5,
            (-128 + 12 * k, 128 + 13 * k),
            (-128 + 26 * k, 176 + 9 * k),
            (-96 + 34 * k, 212 + 5 * k),
        )
        for k in range(4)
    ]
    locks += [
        L(
            4.5,
            (30 + 28 * k, 196 - 13 * k),
            (52 + 26 * k, 218 - 16 * k),
            (62 + 24 * k, 238 - 22 * k),
        )
        for k in range(4)
    ]
    part("hair", (0, 200), F(GREY, 7, *hair), *locks)
    for m in (-1, 1):
        S = lambda *p, m=m: [(m * x, y) for x, y in p]
        part(
            "cheek%+d" % m,
            (92 * m, -78),
            L(6, *S((56, -56), (92, -84), (92, -140))),
            L(4, *S((112, -62), (120, -90), (112, -120))),
        )
        part(
            "eye%+d" % m,
            (62 * m, 30),
            ("eye", 62 * m + 30j, INK, 0),
            L(4, *S((26, 2), (60, -10), (92, 4))),
            L(3.5, *S((34, -10), (60, -20), (86, -9))),
        )
        part(
            "lens%+d" % m,
            (62 * m, 28),
            (
                "ring",
                loop(
                    [
                        x + 1j * y
                        for x, y in S(
                            (14, 62), (108, 64), (112, 20), (92, -12), (32, -12), (12, 18)
                        )
                    ],
                    60,
                ),
                INK,
                8,
            ),
            L(6, *S((110, 46), (126, 50), (142, 48))),
        )
    part("bridge", (0, 44), L(8, (-14, 40), (0, 50), (14, 40)))
    part(
        "nose",
        (6, -10),
        F(
            PAPER,
            6,
            (-13, 36),
            (12, 36),
            (24, -22),
            (48, -62),
            (24, -82),
            (-6, -78),
            (-36, -76),
            (-38, -56),
            (-18, -22),
        ),
        L(5, (-20, -72), (-8, -64), (4, -76)),
        L(4, (30, -70), (22, -62), (14, -72)),
    )
    for m in (-1, 1):  # the brows everybody remembers
        S = lambda *p, m=m: [(m * x, y) for x, y in p]
        part(
            "brow%+d" % m,
            (66 * m, 92),
            F(
                INK,
                0,
                *S(
                    (12, 72),
                    (42, 98),
                    (84, 108),
                    (126, 84),
                    (134, 66),
                    (92, 84),
                    (48, 78),
                    (18, 60),
                ),
            ),
            *[
                L(5, *S((30 + 15 * k, 84), (36 + 17 * k, 100), (46 + 17 * k, 112 - 2 * k)))
                for k in range(6)
            ],
        )
    part(
        "mouth",
        (0, -134),
        F(
            PAPER,
            6,
            (-70, -108),
            (-32, -117),
            (0, -112),
            (32, -118),
            (74, -102),
            (40, -136),
            (0, -143),
            (-38, -138),
        ),
        L(4, (-80, -102), (-68, -112), (-34, -124), (0, -127), (36, -123), (72, -108), (84, -96)),
        L(5, (-22, -158), (2, -163), (26, -157)),
    )
    return out


def _stage(t):
    """How firmly he is held together, and whether rightly: 0 loose, 1 firm."""
    hold = float(
        np.interp(
            t,
            (BAM[0], BAM[0] + 0.02, 5.4, 6.4, BAM[1], BAM[1] + 0.02, 11.4, 12.6),
            (1, 0, 0, 1, 1, 0, 0, 1),
        )
    )
    return hold, BAM[0] < t <= BAM[1]


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.kit = _parts()
    names = [p[0].replace("+1", "+").replace("-1", "-") for p in st.kit]
    m = len(names)
    n = m + THINGS + SCREWS
    home = np.zeros(n, complex)
    home[:m] = MID + np.array([p[1] for p in st.kit])
    rim = [(98 + 100 * (i % 2) + 1j * (890 - 92 * i)) for i in range(7)] + [
        (982 - 100 * (i % 2) + 1j * (890 - 92 * i)) for i in range(7)
    ]
    home[m : m + THINGS] = np.array(rim)[r.permutation(14)]
    a = np.linspace(0, 2 * np.pi, SCREWS, endpoint=False)
    home[m + THINGS :] = MID + 345 * np.cos(a) * 1.0 + 330j * np.sin(a) + 20j
    wrong = home.copy()
    for k, name in WRONG.items():
        i = names.index(name)
        wrong[m + k], wrong[i] = home[i], home[m + k]
    st.m, st.n = m, n
    # when all is loose, every piece wanders about some place of its own on the page
    x, y = np.meshgrid(np.linspace(110, 970, 9), np.linspace(330, 985, 7))
    spot = (x + 1j * y).ravel()
    spot = spot[np.linspace(0, len(spot) - 1, n).round().astype(int)]
    stray = np.zeros(n, complex)
    for i in r.permutation(n):  # not far from where it was
        k = int(np.argmin(abs(spot - MID - 1.5 * (home[i] - MID)) + 120 * r.random(len(spot))))
        stray[i] = spot[k]
        spot = np.delete(spot, k)
    # who is tied to whom: everything to its neighbours
    d = abs(home[:, None] - home[None]) + 1e6 * np.eye(n)
    st.ties = sorted(
        {
            (min(i, int(j)), max(i, int(j)))
            for i in range(n)
            for j in np.argsort(d[i])[: 2 if i < m else 3]
        }
    )
    A, B = np.array(st.ties).T
    mass = np.ones(n)
    mass[names.index("jaw")] = mass[names.index("skull")] = 3.0
    size = np.full(n, 46.0)
    size[m + THINGS :] = 18
    size[[names.index("jaw"), names.index("skull")]] = 110
    q, v = home.copy(), np.zeros(n, complex)
    an, w = np.zeros(n), np.zeros(n)
    st.q, st.an = np.zeros((st.T, n), complex), np.zeros((st.T, n))
    st.unit = 15.0 / max((st.T - 1) / FPS, 1e-6) if st.T < 300 else 1.0
    out = r.uniform(0.7, 1.5, n)
    ph = r.uniform(0, 6.28, (2, n))
    door = 160 + 150j
    loose = np.arange(n) >= m
    sub, before = 12, -1.0
    h = 1 / FPS / sub
    far = d < 1e5
    for f in range(st.T):
        st.q[f], st.an[f] = q, an
        for i in range(sub):
            t = (f + i / sub) / FPS * st.unit
            hold, bad = _stage(t)
            for b in BAM:
                if before < b <= t:  # and everybody learns what he is made of
                    e = q - (MID - 40j)
                    e = e / (abs(e) + 30) * np.exp(1j * r.normal(0, 0.5, n))
                    v = v + out * (900 * e + 130 * (q - door) / abs(q - door)) / np.sqrt(mass)
                    w = w + r.normal(0, 9, n) / mass
            before = t
            goal = wrong if bad else home
            firm = np.where(loose & ~(bad & (abs(goal - home) > 1)), 0.34, 1.0)
            F = (30 * hold + 420 * hold**3) * firm * (goal - q)
            F = F + 60 * hold * loose * (np.sin(4.1 * t + ph[0]) + 1j * np.sin(5.3 * t + ph[1])) * 6
            if hold < 1:
                s = q[B] - q[A]
                L = abs(s) + 1e-6
                rest = np.clip(abs(home[B] - home[A]) * 1.25, 60, 170)
                pull = 12 * (1 - hold) * (L - rest) * s / L
                F = F + np.bincount(A, pull.real, n) + 1j * np.bincount(A, pull.imag, n)
                F = F - np.bincount(B, pull.real, n) - 1j * np.bincount(B, pull.imag, n)
                g = q[:, None] - q[None]
                D = np.abs(g) + 1e-6
                near = np.clip(1 - D / (0.8 * (size[:, None] + size[None])), 0, 1) * far
                F = F + 2600 * (1 - hold) * (g / D * near).sum(1)
                z = q - (540 + 620j)
                F = F + (1 - hold) * (
                    17 * (stray - q)
                    + 420 * 1j * z / 400 * np.sin(1.1 * t)
                    + 900 * np.sin(2.9 * t + ph[0])
                    + 900j * np.sin(3.7 * t + ph[1])
                )
                F = (
                    F
                    + 26 * (np.clip(60 - q.real, 0, 300) - np.clip(q.real - 1020, 0, 300))
                    + 26j * (np.clip(290 - q.imag, 0, 300) - np.clip(q.imag - 1010, 0, 300))
                )
            drag = 0.5 + 13 * hold**2 * (firm > 0.5)
            v = (v + h * F / mass) / (1 + h * drag)
            q = q + h * v
            w = (w - h * (6 + 260 * hold * (firm > 0.5)) * np.sin(an)) / (1 + h * (0.4 + 14 * hold))
            an = an + h * w
    return _byte(np.ones((W, W, 3)) * PAPER)


class _Big:
    """The sheet, seen through a magnifying glass."""

    def __init__(self, sh, o, k):
        self.sh, self.o, self.k = sh, o, k

    def _z(self, p):
        return self.o + self.k * (np.asarray(p, complex) - self.o)

    def fill(self, p, c, a=1, edge=None, w=0):
        self.sh.fill(self._z(p), c, a, edge, w)

    def line(self, p, w, c):
        self.sh.line(self._z(p), w, c)

    def dot(self, p, r, c, a=1, sq=1.0, rot=0, edge=None, w=0):
        self.sh.dot(self._z(p), self.k * r, c, a, sq, rot, edge, w)


def _spring(sh, a, b, n=7, w=13, c=RED, width=6):
    d = b - a
    s = np.linspace(0, 1, 10 * n)
    sh.line(
        a
        + d * s
        + 1j
        * d
        / max(abs(d), 1)
        * w
        * np.sin(2 * np.pi * n * s)
        * np.minimum(1, 8 * np.minimum(s, 1 - s)),
        width,
        c,
    )


def _closer(sh, q, t, mood, k=1.0):
    """The groom himself."""
    sh.fill(
        loop([q + k * z for z in (-38 - 20j, -38 + 20j, 38 + 20j, 38 - 20j)], 40), YELLOW, 1, INK, 5
    )
    for m in (-1, 1):
        sh.dot(q + k * (13 * m + 5j), 5 * k, INK, 1, 0.2 if t % 2.7 < 0.13 else 1)
    v = np.linspace(0, np.pi, 9)
    sh.line(q + k * (10 * np.cos(v) - 6j - 6j * mood * np.sin(v)), 4 * k, INK)


def _man(sh, q, t, face, walk, arm=None, mood=0, k=1.0):
    """The round little man of all assembly instructions."""
    X = lambda x, y: q + k * (face * x + 1j * y)
    for m in (-1, 1):
        a = 0.45 * np.sin(8 * t + (m > 0) * np.pi) * walk
        hip = X(12 * m, 62)
        foot = hip + k * 58 * np.exp(1j * (-np.pi / 2 + a))
        sh.line([hip, foot, foot + k * 14 * face], 30 * k, INK)
        sh.line([hip, foot], 19 * k, PAPER)
    sh.fill(
        loop([X(-32, 56), X(-34, 130), X(0, 152), X(34, 130), X(32, 56)], 40), PAPER, 1, INK, 6 * k
    )
    sh.dot(X(4, 186), 41 * k, PAPER, 1, 1, 0, INK, 6 * k)
    sh.fill(
        loop([X(40, 192), X(62, 184), X(40, 174)], 16), RED if mood < 0 else PAPER, 1, INK, 5 * k
    )
    if mood < 0:  # hit on the nose
        for m in (-1, 1):
            sh.line([X(10, 198 + 9 * m), X(26, 198 - 9 * m)], 5 * k, INK)
    else:
        sh.dot(X(19, 197), 5.5 * k, INK)
    turn = 1 if mood > 0 else -1
    sh.line(
        [X(12 + 13 * np.cos(v), 172 - 7 * turn * np.sin(v)) for v in np.linspace(0, np.pi, 9)],
        5 * k,
        INK,
    )
    hand = arm if arm is not None else X(38, 76)
    for w, c in ((24, INK), (13, PAPER)):
        sh.line(curve([X(4, 128), (X(4, 128) + hand) / 2 - 12j * k, hand], 12), w * k, c)


def _thing(sh, k, q, e, t):
    """The actors: q is where they hang, e points up along them."""
    X = lambda x, y: q + e / 1j * (x + 1j * y)
    F = lambda pts, c=PAPER, w=5: sh.fill([X(*p) for p in pts], c, 1, INK, w)
    R = lambda pts, c=PAPER, n=30, w=5: sh.fill(loop([X(*p) for p in pts], n), c, 1, INK, w)
    L = lambda pts, w=5, c=INK: sh.line([X(*p) for p in pts], w, c)
    C = lambda x, y, r, c=PAPER, sq=1.0, w=5: sh.dot(X(x, y), r, c, 1, sq, np.angle(e / 1j), INK, w)
    k %= 16
    if k == 0:  # the key of Berlin, with a bit at both ends
        L([(0, -8), (0, -76)], 9)
        L([(0, -14), (18, -14), (18, -26)], 8)
        L([(0, -70), (18, -70), (18, -58)], 8)
    elif k == 1:  # Pasteur's flask
        F([(-7, 0), (7, 0), (7, -26), (30, -68), (-30, -68), (-7, -26)])
        F([(-20, -48), (20, -48), (30, -68), (-30, -68)], YELLOW)
    elif k == 2:  # and what lived in it
        for i in range(9):
            a = i * 0.698 + 0.3 * np.sin(5 * t)
            L(
                [
                    (20 * np.cos(a), -36 + 20 * np.sin(a)),
                    (35 * np.cos(a + 0.2), -36 + 35 * np.sin(a + 0.2)),
                ],
                5,
            )
        C(0, -36, 24, YELLOW)
        C(-8, -32, 3, INK)
        C(8, -32, 3, INK)
        L([(-6, -44), (0, -47), (6, -44)], 4)
    elif k == 3:  # a scallop of Saint-Brieuc
        F(
            [
                (-9, -4),
                (9, -4),
                (30, -24),
                (34, -48),
                (18, -64),
                (0, -68),
                (-18, -64),
                (-34, -48),
                (-30, -24),
            ]
        )
        for x in (-24, -12, 0, 12, 24):
            L([(0.2 * x, -10), (x, -56)], 4)
    elif k == 4:  # Aramis, the train that was not loved enough
        F([(-40, -14), (40, -14), (40, -54), (-40, -54)], RED)
        for x in (-26, 0, 26):
            F([(x - 9, -22), (x + 9, -22), (x + 9, -38), (x - 9, -38)], SKY, 4)
        for x in (-22, 22):
            C(x, -58, 9)
    elif k == 5:  # a sheep
        for x in (-16, 14):
            L([(x, -44), (x + 5 * np.sin(7 * t + x), -72)], 7)
        R([(-34, -30), (-22, -10), (0, -6), (22, -10), (34, -30), (22, -52), (0, -56), (-22, -52)])
        C(36, -20, 12, INK)
        C(39, -17, 2.4, PAPER, 1, 0)
    elif k == 6:  # a bulb
        F([(-9, 0), (9, 0), (9, -18), (-9, -18)], GREY)
        C(0, -42, 25, YELLOW)
        L([(-8, -20), (-5, -42), (0, -34), (5, -42), (8, -20)], 3.5)
    elif k == 7:  # a plug
        F([(-20, -18), (20, -18), (20, -48), (-20, -48)])
        L([(-9, -50), (-9, -66)], 6)
        L([(9, -50), (9, -66)], 6)
        L([(0, 0), (0, -16)], 7)
    elif k == 8:  # his book
        F([(-32, -8), (0, -16), (32, -8), (32, -56), (0, -64), (-32, -56)])
        L([(0, -16), (0, -64)], 4)
        for y in (-24, -34, -44):
            L([(-25, y + 2), (-7, y - 3)], 3)
            L([(7, y - 3), (25, y + 2)], 3)
    elif k == 9:  # a baboon
        C(-25, -30, 9)
        C(25, -30, 9)
        C(0, -32, 27, GREY)
        R([(-15, -36), (15, -36), (17, -58), (0, -68), (-17, -58)], PAPER, 24)
        C(-9, -26, 3.4, INK, 1, 0)
        C(9, -26, 3.4, INK, 1, 0)
        L([(-9, -58), (0, -61), (9, -58)], 4)
    elif k == 10:  # coffee
        L([(24, -24), (40, -28), (36, -46), (22, -46)], 6)
        F([(-26, -14), (26, -14), (20, -56), (-20, -56)])
        L([(-32, -60), (32, -60)], 6)
    elif k == 11:  # a sleeping policeman
        F([(0, -2), (34, -60), (-34, -60)], YELLOW)
        sh.line(curve([X(-20, -50), X(-9, -50), X(0, -36), X(9, -50), X(20, -50)], 16), 5, INK)
    elif k == 12:  # a hammer
        L([(0, -18), (0, -78)], 9)
        F([(-24, -2), (20, -2), (28, -12), (20, -22), (-24, -22)], GREY)
    elif k == 13:  # an umbrella
        L([(0, 0), (0, -66), (8, -74), (15, -66)], 5)
        F([(38 * np.cos(a), -34 + 32 * np.sin(a)) for a in np.linspace(0, np.pi, 14)], RED)
    elif k == 14:  # a map
        F(
            [
                (-34, -10),
                (-11, -17),
                (11, -10),
                (34, -17),
                (34, -56),
                (11, -49),
                (-11, -56),
                (-34, -49),
            ],
            SKY,
        )
        L([(-11, -17), (-11, -56)], 3)
        L([(11, -10), (11, -49)], 3)
        L([(-26, -40), (-4, -26), (24, -42)], 4, RED)
    else:  # the groom
        _spring(sh, X(0, -30), X(0, -74), 4, 10)
        _closer(sh, X(0, -20), t, 1, 0.8)


def _part(sh, st, i, f, t, look, wide):
    name, home, strokes = st.kit[i]
    e = np.exp(1j * st.an[f, i])
    X = lambda z: st.q[f, i] + e * (np.asarray(z) - home)
    for kind, p, c, w, *more in strokes:
        if kind == "fill":
            sh.fill(X(p), c, 1, INK if w else None, w)
        elif kind == "line":
            sh.line(X(p), w, c)
        elif kind == "ring":
            sh.fill(X(p), SKY, 0.28)
            sh.line(X(np.append(p, p[:2])), w, c)
        elif kind == "half":  # one half of the head: a line only where the outline is
            up = more[0] * (p.imag + 26) >= -4
            k = int(np.flatnonzero(up & ~np.roll(up, 1))[0])
            q = np.roll(p, -k)[: int(up.sum())]
            sh.fill(X(q), c)
            sh.line(X(q), w, c * 0 + INK)
        else:
            q = X(p)
            sh.fill(q + 27 * wide * np.exp(1j * np.linspace(0, 6.28, 30)) * 1.0, PAPER, 1, INK, 4)
            lid = 0.12 if t % 2.7 < 0.12 and wide < 1.05 else 1
            sh.dot(q + 12 * look.real + 9j * look.imag, 11, INK, 1, lid)


def _screw(sh, q, e):
    X = lambda x, y: q + e * (x + 1j * y)
    sh.line([X(0, 10), X(0, -20)], 10, INK)
    for k in range(4):
        sh.line([X(-9, 3 - 6 * k), X(9, 6 - 6 * k)], 4, INK)
    sh.fill([X(-15, 10), X(15, 10), X(11, 22), X(-11, 22)], GREY, 1, INK, 4)


def _nut(sh, q, e):
    sh.fill([q + 15 * e * np.exp(1j * k * np.pi / 3) for k in range(6)], GREY, 1, INK, 4)
    sh.dot(q, 6, PAPER, 1, 1, 0, INK, 4)


def _door(sh, t):
    """The one that does it."""
    late = min((b for b in BAM if t < b + 0.0), default=99)
    p = t - late
    a = float(np.interp(p, (-1.5, -0.7, -0.12, 0), (0, 1.15, 1.25, 0)))
    H, w, h = 96 + 34j, 118, 178
    sh.fill(
        [H - 12, H + w + 12, H + w + 12 + 1j * (h + 12), H - 12 + 1j * (h + 12)], GREY, 1, INK, 5
    )
    sh.fill([H, H + w, H + w + 1j * h, H + 1j * h], SKY, 1, INK, 4)
    d, out = w * np.cos(a), w * np.sin(a)
    away = -0.7 < p < 0
    man = lambda: _man(
        sh, 150 + 70 * np.clip((p + 0.7) / 0.5, 0, 1) + 34j, t, 1, 1.0, None, 1, 0.62
    )
    if away and p < -0.3:
        man()
    sh.fill(
        [H, H + d - 0.28j * out, H + d - 0.28j * out + 1j * (h + 0.14 * out), H + 1j * h],
        PAPER,
        1,
        INK,
        6,
    )
    sh.dot(H + 0.84 * d - 0.24j * out + 0.44j * h, 7, YELLOW, 1, 1, 0, INK, 4)
    g = H + 59 + 1j * (h + 20)
    _spring(sh, g + 30, H + 0.7 * d - 0.2j * out + 1j * (h - 14), 5, 8)
    late = t - max((b for b in BAM if b <= t), default=-99)
    _closer(sh, g, t, -1 if late < 1.2 else 1, 0.95)
    # he who went through
    if late < 90 and p < -1.5:
        fly = min(1, late / 0.4)
        q = 220 + 60 * fly + 1j * (34 + 90 * fly * (1 - fly))
        _man(sh, q, t, 1, 0, None, -1 if late < 2 else 1, 0.62)
    elif away and p >= -0.3:
        man()


def _helper(sh, st, f, t, hold):
    """The one who has the instructions and the key."""
    x = 700 + 130 * np.sin(1.9 * t) * (1 - hold)
    face = 1 if np.cos(1.9 * t) > 0 else -1
    end = t > 13.0
    if hold > 0.5:
        x, face = 800, -1
    jump = 26 * (1 - hold) * abs(np.sin(9 * t))
    q = x + 1j * (34 + jump)
    hand = q + 0.62 * (face * 62 + 1j * (176 + 26 * np.sin(8 * t) * (1 - hold)))
    _man(sh, q, t, face, 1 - hold, hand, 1 if hold > 0.5 and not 6 < t < BAM[1] else 0, 0.62)
    if end:  # there is always one left over
        _screw(sh, hand + 14j, np.exp(0.2j * np.sin(4 * t)))
        sh.text("?", hand + 34 * face + 46j, 58, INK, 1, 0, "clean")
    else:
        e = np.exp(0.5j * np.sin(8 * t))
        sh.line(hand + e * np.array([-26 - 10j, -26 + 14j, 42 + 14j]), 13, INK)
        sh.line(hand + e * np.array([-26 - 10j, -26 + 14j, 42 + 14j]), 6, GREY)


def paint(sh, st, f, t0):
    t = t0 * st.unit
    hold, bad = _stage(t)
    q, m = st.q[f], st.m
    sh.line([24 + 24j, 1056 + 24j, 1056 + 1056j, 24 + 1056j, 24 + 24j, 60 + 24j], 5, INK)
    sh.line([24 + 34j, 1056 + 34j], 5, INK)
    first = np.array([p[1] for p in st.kit]) + MID
    # what holds things together
    for i, j in st.ties:
        both = i < m and j < m
        if both and hold > 0.9:
            continue
        L = abs(q[i] - q[j])
        if L > 26:
            _spring(sh, q[i], q[j], int(np.clip(L / 16, 3, 12)), 7, RED, 4)
    if hold < 0.9:  # dashed: where it ought to go
        for i in range(m):
            a, b = q[i], first[i]
            n = int(abs(b - a) / 26)
            for k in range(n):
                sh.line([a + (b - a) * (k + 0.25) / n, a + (b - a) * (k + 0.7) / n], 3, INK, 0.45)
    late = t - max((b for b in BAM if b <= t), default=-9)
    wide = 1.0 + 0.35 * (late < 5) * (hold < 1)
    far = q[m + int(0.7 * t) % THINGS] - q[0]
    look = far / (abs(far) + 1e-9)

    def thing(k, big=BIG):
        i = m + k
        e = 1j * np.exp(1j * st.an[f, i])
        _thing(_Big(sh, q[i], big), k, q[i] + 36 * e, e, t)

    taken = set(WRONG) if bad and t > 5 else set()
    for k in range(THINGS):
        if k not in taken:
            thing(k)
    for i in range(m):
        _part(sh, st, i, f, t, look, wide)
    for k in taken:
        thing(k, 1.9 if k == 5 else BIG)
    for k in range(SCREWS):
        i = m + THINGS + k
        if k == 0 and t > 13.0:
            continue
        (_screw, _nut)[k % 2](sh, q[i], np.exp(1j * st.an[f, i]))
    _door(sh, t)
    _helper(sh, st, f, t, hold)
    if 0 <= late < 1.0:
        z = 330 + 250j
        n = np.arange(28)
        k = min(1, late / 0.06) * (1 - 0.25 * late)
        sh.fill(
            z + np.where(n % 2, 158, 100) * k * np.exp(1j * n * np.pi / 14) * 1.0, YELLOW, 1, INK, 7
        )
        sh.text("BAM", z - 27j * k, 80 * k, INK, 1, 0, "poster")
    step = 1 if t < BAM[0] else 2 if t < 5.4 else 3 if t < BAM[1] else 4 if t < 11.4 else 5
    sh.text(str(step), 74 + 978j, 74, INK, 1, 0, "clean")
    z = 984 + 986j
    if bad and t > 6.5:
        k = min(1, (t - 6.5) / 0.12)
        for g in (-1, 1):
            sh.line([z - 36 * k * (1 + 1j * g), z + 36 * k * (1 + 1j * g)], 19, RED)
    if t > 12.7:
        k = min(1, (t - 12.7) / 0.12)
        sh.line([z - 42 * k, z - 10 - 35j * k, z + 44 + 40j * k], 19, col("#2f9b4a"))
