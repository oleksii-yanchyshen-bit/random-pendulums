"""The more a white dwarf eats, the smaller it gets, and at 1.44 suns it is over: the last thing it swallows is
the hat of Eddington, who had called that absurd, and then goes everything else. He alone waits. 53 years
later there is a medal. A cosmic comic book of the sixties, after Jack Kirby."""

import numpy as np

from artists import SNOW, Flat, bobs, loop, noise, oval, _byte
from bouncing import Through
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

INK, RED, YEL = col("#120d1c"), col("#ee2f36"), col("#ffd21f")
CYAN, MAG, NIGHT = col("#19b4e6"), col("#d92a8a"), col("#271a63")
ORANGE, GREEN, SKIN = col("#ff8a1e"), col("#2fae62"), col("#f7c79c")
STAR = 670 + 590j
MEALS = 1.0 + 0.82 * np.arange(8)  # when each course leaves for the mouth
END = MEALS[-1] + 0.95
LATE = 11.9  # 53 years afterwards
WAY = 0.75


def motion(rng):
    s = Scene(g=6.0, d=0.004, half=5.4)
    s.hero = s.node((-2.95, -1.45), 0.4, 2.0)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.9, 1.4) * rng.choice((-1, 1)), 1.0)
    s.star = s.node((1.3, 0.5), 0.3, 1.0)
    _home(s, s.star, 8)
    s.vel[s.star] = (rng.uniform(1.4, 2.2) * rng.choice((-1, 1)), 2.2)
    s.lord = s.node((3.6, -3.0), 0.3, 1.0)
    _home(s, s.lord, 9)
    s.vel[s.lord] = (rng.uniform(1.4, 2.0) * rng.choice((-1, 1)), 2.0)
    for x, long in ((-3.9, 0.8), (-1.9, 0.62), (4.3, 0.75)):
        top = s.node((x, 5.0), 0.1)
        s.drive[top] = _sway(rng, 0.2, 0.05, 0.6, 1.0)
        s.pendulum(top, long, rng.uniform(1.2, 2.3) * rng.choice((-1, 1)), (0.12, 0.28), 1.0)
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.stars = [
        (r.uniform(60, 1000), r.uniform(0, 2 * np.pi), r.uniform(3, 9), r.integers(4))
        for _ in range(150)
    ]
    st.crackle = [
        (
            r.uniform(0, 2 * np.pi),
            abs(r.normal(0, 1)),
            5 + 21 * r.uniform() ** 2.2,
            r.uniform(0.6, 1.5),
        )
        for _ in range(330)
    ]
    st.blast = r.uniform(0.62, 1.0, 40)
    st.loose = [
        (r.uniform(330, 900), r.uniform(0, 2 * np.pi), r.integers(5), r.uniform(-3, 3))
        for _ in range(16)
    ]
    return _byte(np.ones((W, W, 3)) * NIGHT)


def _mass(t):
    done = np.sum(1 / (1 + np.exp(-18 * (t - MEALS - WAY - 0.1))))
    return 0.40 + 1.05 * done / len(MEALS)


def _radius(m):
    """Nauenberg's formula: a heavier white dwarf is a smaller one."""
    x = min(m / 1.44, 0.99999)
    return 232 * 0.62 * x ** (-1 / 3) * np.sqrt(max(1 - x ** (4 / 3), 0))


class _Ageing(Flat):
    """His hair is black in 1930 and white in 1983."""

    def __init__(self, sheet, tone, old):
        super().__init__(sheet, tone, 1.5)
        self.old = old

    def stroke(self, z, w, c, dry=0, jit=0, a=1.0, wob=0, taper=0):
        c = np.clip(c, 0, 1)
        if c.min() > 0.45 and np.ptp(c) < 0.16:
            c = np.ones(3) * (0.13 + 0.12 * (c.mean() > 0.7)) * (
                1 - self.old
            ) + self.old * np.minimum(1.2 * c, 1)
            keep, self.tone = self.tone, lambda v: v
            super().stroke(z, w, c, dry, jit, a, wob, taper)
            self.tone = keep
        else:
            super().stroke(z, w, c, dry, jit, a, wob, taper)


def _thing(sh, kind, q, size, turn, t):
    """What is on the menu."""
    e = size * np.exp(1j * turn)
    X = lambda x, y: q + e * (x + 1j * y)
    w = max(1.5, 0.09 * size)
    path = lambda *v: [X(x, y) for x, y in v]
    if kind == 0:  # a planet with a ring
        sh.dot(q, 0.8 * size, ORANGE, 1, 1, 0, INK, w)
        for y in (0.3, -0.15):
            h = np.sqrt(0.62 - y * y)
            sh.line(path((-h, y), (0, y - 0.12), (h, y)), 1.6 * w, RED)
        ring = oval(q, 1.45 * size, 0.38 * size, turn + 0.3, False, 50)
        sh.line(np.append(ring[24:], ring[0]), 2.6 * w, INK)
        sh.line(np.append(ring[24:], ring[0]), 1.3 * w, YEL)
    elif kind == 1:  # a teapot, as Englishmen will have
        sh.line(oval(X(-0.95, 0.05), 0.4 * size, 0.42 * size, turn, True), 2.4 * w, INK)
        sh.fill(path((0.6, -0.2), (1.35, 0.55), (1.55, 0.42), (0.8, -0.6)), CYAN, 1, INK, w)
        sh.dot(q, 0.85 * size, CYAN, 1, 0.85, turn, INK, w)
        sh.dot(X(0, 0.78), 0.17 * size, YEL, 1, 1, 0, INK, w)
        sh.line(path((-0.5, 0.45), (0, 0.58), (0.5, 0.45)), w, INK)
    elif kind == 2:  # a chair from the hall of the society
        for x in (-0.5, 0.5):
            sh.line(path((x, -0.1), (1.25 * x, -1.0)), 2.2 * w, INK)
        sh.fill(path((-0.65, -0.15), (0.65, -0.15), (0.65, 0.12), (-0.65, 0.12)), RED, 1, INK, w)
        sh.fill(path((-0.6, 0.12), (0.6, 0.12), (0.5, 1.15), (-0.5, 1.15)), YEL, 1, INK, w)
        for x in (-0.2, 0.2):
            sh.line(path((x, 0.3), (x, 1.0)), w, INK)
    elif kind == 3:  # a book of tables
        sh.fill(path((-0.9, -0.65), (0.9, -0.65), (0.9, 0.65), (-0.9, 0.65)), MAG, 1, INK, w)
        sh.fill(path((-0.75, -0.5), (0.8, -0.5), (0.8, 0.5), (-0.75, 0.5)), SNOW, 1, INK, 0.6 * w)
        for y in (0.25, 0, -0.25):
            sh.line(path((-0.5, y), (0.5, y)), w, INK)
    elif kind == 4:  # a whole cow
        for x in (-0.6, -0.25, 0.35, 0.65):
            sh.line(path((x, -0.3), (x + 0.12 * np.sin(14 * t + 9 * x), -0.95)), 2.4 * w, INK)
        sh.fill(
            loop(
                path((-0.95, 0), (-0.8, 0.45), (0.6, 0.5), (0.9, 0.1), (0.7, -0.35), (-0.8, -0.35)),
                40,
            ),
            SNOW,
            1,
            INK,
            w,
        )
        sh.dot(X(-0.2, 0.1), 0.24 * size, INK, 1, 0.8)
        sh.dot(X(0.45, 0.25), 0.15 * size, INK)
        sh.dot(X(1.05, 0.5), 0.34 * size, SNOW, 1, 0.8, turn, INK, w)
        sh.dot(X(1.25, 0.42), 0.17 * size, SKIN, 1, 0.8, turn, INK, 0.6 * w)
        sh.dot(X(1.02, 0.62), 0.05 * size, INK)
        for x in (0.85, 1.12):
            sh.line(path((x, 0.76), (x + 0.03, 1.0)), 1.6 * w, YEL)
    elif kind == 5:  # a telescope
        sh.fill(path((-1.2, -0.2), (0.2, -0.27), (0.2, 0.27), (-1.2, 0.2)), GREEN, 1, INK, w)
        sh.fill(path((0.2, -0.38), (1.2, -0.45), (1.2, 0.45), (0.2, 0.38)), YEL, 1, INK, w)
        sh.fill(oval(X(1.2, 0), 0.16 * size, 0.45 * size, turn), CYAN, 1, INK, w)
    elif kind == 6:  # the Moon
        a = np.linspace(-2.1, 2.1, 24)
        sh.fill(
            [
                *(q + 0.95 * e * np.exp(1j * (a + np.pi))),
                *(q + e * (0.28 + 0.75 * np.exp(1j * (a[::-1] * 0.93 + np.pi)))),
            ],
            YEL,
            1,
            INK,
            w,
        )
    else:  # and a hat
        sh.fill(path((-0.62, 0), (0.62, 0), (0.55, 1.1), (-0.55, 1.1)), INK, 1, CYAN, 0.7 * w)
        sh.fill(path((-0.60, 0.08), (0.60, 0.08), (0.59, 0.32), (-0.59, 0.32)), RED)
        sh.fill(oval(X(0, 0), 1.05 * size, 0.18 * size, turn), INK, 1, CYAN, 0.7 * w)


def _sink(t, hole):
    """The plane runs out through the hole like water, turning as it goes."""
    u = max(0.0, t - END - 0.45)
    lost = (165 * u**1.35) ** 2

    def flow(z):
        d = z - hole
        r = abs(d) + 1e-3
        left = np.sqrt(np.maximum(r * r - lost, 0) + 1)
        twist = 0.9 * np.log(r / left) + 38 * min(u, 1.0) / (left + 40)
        return hole + d / r * left * np.exp(1j * twist)

    return flow, np.sqrt(lost)


def _crackle(sh, st, q, r0, spread, t, a=1.0, size=1.0, speed=0.35):
    """The black dots in which he drew energy itself."""
    for th, d, r, v in st.crackle:
        e = np.exp(1j * (th + speed * v * t))
        sh.dot(
            q + e * (r0 + spread * d + 6 * np.sin(3 * t + 9 * th)),
            size * r * np.exp(-0.32 * d),
            INK,
            a,
        )


def _bolt(sh, q, n, r, turn, jag, c, w=7):
    a = turn + 2 * np.pi * np.arange(2 * n) / (2 * n)
    k = np.where(np.arange(2 * n) % 2, 0.62, 1.0) * np.resize(jag, 2 * n)
    sh.fill(q + r * k * np.exp(1j * a), c, 1, INK, w)


def _balloon(sh, q, words, tail, t, size=50):
    a = np.linspace(0, 2 * np.pi, 27)[:-1]
    jag = np.where(np.arange(26) % 2, 0.80, 1.06 + 0.05 * np.sin(9 * t + np.arange(26)))
    z = q + jag * (178 * np.cos(a) + 82j * np.sin(a))
    k = int(np.argmin(abs(z - tail)))
    z[k] = tail
    sh.fill(z, SNOW, 1, INK, 7)
    sh.text(words, q - 19j, size, RED, 1, 0.05 * np.sin(8 * t), "poster")


def _eddington(sh, q, t, hat, afraid):
    P = lambda x, y: q + x + 1j * y
    sh.fill(
        loop(
            [P(-140, -230), P(-128, -110), P(-52, -72), P(52, -72), P(128, -110), P(140, -230)], 60
        ),
        CYAN * 0.7,
        1,
        INK,
        9,
    )
    sh.fill([P(-36, -70), P(36, -70), P(0, -190)], SNOW, 1, INK, 6)
    sh.fill([P(-12, -84), P(12, -84), P(16, -165), P(0, -188), P(-16, -165)], RED, 1, INK, 5)
    for m in (-1, 1):
        hand = P(m * (150 + 12 * np.sin(9 * t)), -30 + 120 * afraid + 38 * np.sin(11 * t + 2 * m))
        arm = curve([P(118 * m, -130), P(178 * m, -110), hand], 14)
        sh.line(arm, 52, INK)
        sh.line(arm, 36, CYAN * 0.7)
        sh.dot(hand, 25, SKIN, 1, 1, 0, INK, 6)
        sh.line([hand, hand + 44 * np.exp(1j * (np.pi / 2 - 0.5 * m))], 15, INK)
    for m in (-1, 1):
        sh.dot(P(74 * m, 4), 17, SKIN, 1, 1.3, 0, INK, 6)
    sh.fill(
        loop(
            [
                P(-68, 60),
                P(-74, 0),
                P(-50, -66),
                P(0, -92),
                P(50, -66),
                P(74, 0),
                P(68, 60),
                P(0, 92),
            ],
            70,
        ),
        SKIN,
        1,
        INK,
        8,
    )
    for x in (-36, -12, 12, 36):  # not much hair
        sh.line(curve([P(x, 82), P(x + 12, 96), P(x + 28 + 5 * np.sin(6 * t + x), 88)], 8), 6, INK)
    for m in (-1, 1):
        sh.dot(P(29 * m, 14), 24, SNOW, 1, 1, 0, INK, 6)
        sh.dot(P(29 * m - 8 + 0.2, 14 + 9), 6 + 3 * afraid, INK)
        sh.line(
            [P(29 * m - 18, 48 + 12 * afraid + 7 * m), P(29 * m + 18, 48 + 12 * afraid - 7 * m)],
            8,
            INK,
        )
    sh.line([P(-6, 14), P(6, 14)], 5, INK)
    sh.line(curve([P(2, 2), P(12, -18), P(-4, -22)], 8), 5, INK)
    sh.fill(oval(P(0, -50), 24, 7 + 17 * abs(np.sin(8 * t)) + 6 * afraid), INK, 1, RED, 5)
    if hat:
        _thing(sh, 7, P(0, 74 + 5 * abs(np.sin(8 * t))), 82, 0.04 * np.sin(6 * t), t)


def paint(sh, st, f, t):
    s = st.s
    over = t >= END
    u = t - END
    m = _mass(t)
    r = _radius(m)
    sun = STAR + 0.8 * (st.Z(st.node[s.star, f]) - st.Z(st.node[s.star, 0]))
    if not over:
        sun += 7 * np.clip((m - 1.1) / 0.3, 0, 1) * np.exp(37j * t)
    flow, lost = _sink(t, sun)
    sky = Through(sh, flow) if over else sh
    if t > LATE:  # it gives everything back
        flow, lost, sky = (lambda z: z), 0.0, sh
    far = 1300 * (min(1.0, (t - LATE) / 0.45) if t > LATE else 1.0)
    # space, as printed in four colours
    for k in range(15):
        a = 2 * np.pi * k / 15 + 0.06 * t
        z = sun + np.concatenate(
            [
                np.linspace(40, 40 + far, 24) * np.exp(1j * (a - 0.10)),
                np.linspace(40 + far, 40, 24) * np.exp(1j * (a + 0.10)),
            ]
        )
        sky.fill(
            z, ((MAG, ORANGE, RED) if t > LATE else (MAG * 0.62, NIGHT * 1.35, CYAN * 0.45))[k % 3]
        )
    for d, a, size, c in st.stars:
        q = sun + d * np.exp(1j * (a + 0.03 * t))
        if d > lost + 15:
            sky.dot(q, size, (SNOW, YEL, CYAN, SNOW)[c])
    if over:
        for d, a, kind, spin in st.loose:
            if d > lost + 8:
                size = 44 * np.clip((d - lost) / 200, 0.1, 1)
                q = complex(flow(np.array([sun + d * np.exp(1j * a)]))[0])
                _thing(sh, kind, q, size, spin * u + a, t)
    if not over:  # the glow round the star
        a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        for k, c in enumerate((MAG, ORANGE, YEL)):
            rim = r * 1.05 + (150 - 45 * k) * (
                1 + 0.16 * np.sin(5 * a + 3 * t + k) + 0.10 * np.sin(11 * a - 5 * t)
            )
            sh.fill(sun + rim * np.exp(1j * a), c)
        _crackle(sh, st, sun, r + 78, 62, t)
        sh.dot(sun, r, SNOW, 1, 1, 0, INK, 7)
        hot = np.clip((m - 0.9) / 0.5, 0, 1)
        sh.fill(sun + 0.88 * r * np.exp(1j * a), SNOW * (1 - hot) + hot * (0.4 * CYAN + 0.6 * SNOW))
        e = r / 100
        near = np.min(abs(t - MEALS - WAY))
        gape = np.clip(1 - near / 0.3, 0, 1)
        for d in (-1, 1):
            p = sun + e * (36 * d + 30j)
            sh.dot(p, 21 * e + 2, SNOW, 1, 1.2, 0, INK, 3 + 3 * e)
            sh.dot(p + e * (6 * np.sin(2 * t) - 4j), 9 * e + 1, INK)
            sh.line(
                [p + e * (-22 * d + 38j - 8j * hot), p + e * (18 * d + 32j + 16j * (0.5 - hot))],
                3 + 5 * e,
                INK,
            )
            sh.dot(sun + e * (66 * d - 8j), 15 * e, RED, 0.8)
        chew = 0.35 * abs(np.sin(17 * t))
        mouth = oval(sun - 32j * e, (34 + 12 * gape) * e, (7 + 34 * gape + 14 * chew) * e)
        sh.fill(mouth, RED, 1, INK, 3 + 4 * e)
        sh.fill(
            [
                sun + e * (x - 32j + 1j * y)
                for x, y in ((-24, 12 * gape + 5), (24, 12 * gape + 5), (18, 2), (-18, 2))
            ],
            SNOW,
        )
    else:  # and now there is nothing, which is hungry
        a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        grow = 1 - np.exp(-2.2 * u)
        hole = 40 + 78 * grow
        for k, c in enumerate((RED, ORANGE, YEL, SNOW)):
            rim = hole + (96 - 24 * k) * grow * (
                1 + 0.22 * np.sin(4 * a + 6 * t + k) + 0.12 * np.sin(9 * a + 9 * t)
            )
            sh.fill(sun + rim * np.exp(1j * a), c)
        _crackle(sh, st, sun, hole + 34, 70, 5 * t, size=0.9)
        disk = [
            oval(
                sun,
                (265 - 24 * k) * grow,
                (62 - 9 * k) * grow,
                0.22 + 0.05 * np.sin(2 * t),
                True,
                70,
            )
            for k in range(4)
        ]
        for z, c in zip(disk, (MAG, ORANGE, YEL, SNOW)):
            sh.line(z, 19, INK)
            sh.line(z, 12, c)
        sh.dot(sun, hole, INK)
        for z, c in zip(disk, (MAG, ORANGE, YEL, SNOW)):
            half = z[len(z) // 2 :]
            sh.line(half, 19, INK)
            sh.line(half, 12, c)
    # the man who said so in 1935, loudly
    lord = st.Z(st.node[s.lord, f])
    there = t < LATE and abs(lord - sun) + 150 > lost
    if there:
        held = Through(sh, flow) if over else sh
        _eddington(held, lord, t, t < MEALS[-1], float(np.clip((t - MEALS[-1]) / 0.3, 0, 1)))
        if t < END + 0.8 and (t % 2.6) < 2.0:
            word = "ABSURD!" if t < MEALS[-1] else "MY HAT!"
            _balloon(sh, 812 + 408j if t < MEALS[-1] else 800 + 400j, word, lord - 26 + 100j, t)
    # courses fly
    fork = st.Z(st.node[s.hero, f]) + 205 + 40j
    for k, start in enumerate(MEALS):
        v = (t - start) / WAY
        if 0 <= v < 1.12:
            a = lord + 74j if k == 7 else fork
            w = min(v, 1.0)
            q = a + (sun - 0.3j * r - a) * w + 1j * (330 if k < 7 else 480) * w * (1 - w)
            _thing(
                sh,
                k,
                q,
                (74 + 0 * k) * (1 - 0.72 * w**3) * (1 if v < 1 else max(0, 1 - 9 * (v - 1))),
                7 * v,
                t,
            )
    if over and u < 0.55:
        w = np.sin(np.pi * min(1, u / 0.55))
        for q, c in ((1.0, RED), (0.78, YEL), (0.52, SNOW)):
            _bolt(sh, sun, 20, 20 + 760 * w * q, 0.4 + 0.3 * q, st.blast, c, 9)
    # what hangs from the top of the page
    for joints, up, k in bobs(st, f):
        if over and t < LATE:
            joints = joints + (sun - joints) * np.array([0, 0.14, 0.30]) * min(1, 1.2 * u)
            up = (joints[-2] - joints[-1]) / (abs(joints[-2] - joints[-1]) + 1)
        sh.line(joints, 12, INK)
        sh.line(joints, 5, SNOW)
        _thing(sh, (0, 6, 5)[k], joints[-1], (52, 50, 48)[k], np.angle(up) - np.pi / 2, t)
    # he had worked it out on the boat
    c = st.Z(st.node[s.hero, f])
    old = float(np.clip((t - END - 1.2) / (LATE - END - 1.2), 0, 1))

    def tone(v):
        v = np.clip(v, 0, 1)
        g = float(np.dot(v, (0.35, 0.5, 0.15)))
        if v[0] - v[2] > 0.10 and g > 0.22:
            return (col("#b06a3c"), col("#8a4c2c"), col("#cf8850"))[
                0 if 0.32 < g < 0.52 else (1 if g <= 0.32 else 2)
            ]
        if g < 0.075:
            return INK
        return (
            CYAN * 0.55 + 0.1
            if g < 0.4 and v[2] >= v[0]
            else (SNOW if g > 0.6 else np.ones(3) * (0.35 + 0.3 * g))
        )

    look = (sun - c) / abs(sun - c)
    lean = _tilt(st, s.hero, f) - (0.10 * min(1, u) if over and t < LATE else 0)
    glow = oval(c - 40j, 235, 300)
    sh.fill(glow, YEL if t > LATE else CYAN, 1, INK, 8)
    _crackle(sh, st, c - 60j, 262, 24, t, size=0.55, speed=0.2)
    gaze = look if t < LATE else 0.6 - 0.8j
    gap = 0.13 + 0.09 * np.sin(4 * t)
    portrait(_Ageing(sh, tone, old), c, 128, lean, gap, gaze, t, "chandrasekhar", True)
    # the scale of masses, then the years, in the boxes where a comic has them
    year = (
        1930 + int(np.clip(5 * (t / END), 0, 5))
        if not over
        else 1935 + int(round(48 * np.clip((u - 0.9) / (LATE - END - 1.0), 0, 1) ** 1.6))
    )
    box = 520 + 960j
    shake = 5 * np.exp(41j * t) * (1.2 < m) * (not over)
    sh.fill(
        [box + shake + z for z in (-150 - 52j, 150 - 58j, 154 + 52j, -146 + 48j)], YEL, 1, INK, 8
    )
    if not over:
        sh.text("%.2f" % m, box + shake - 22j - 38, 74, RED if m > 1.25 else INK, 1, 0, "poster")
        sun_ = box + shake + 88 - 1j
        sh.ring(sun_, 24, 7, INK)
        sh.dot(sun_, 7, INK)
    else:
        sh.text(str(year), box - 22j, 80, INK, 1, 0, "poster")
    if t > LATE:  # Stockholm calls
        v = t - LATE
        goal = c + 6 - 235j
        w = min(1.0, v / 0.55)
        q = sun + (goal - sun) * w + 260j * w * (1 - w)
        if v > 0.55:
            q += 50j * np.exp(-2.6 * (v - 0.55)) * np.sin(13 * (v - 0.55)) + 16 * np.sin(4 * v)
            for m_ in (-1, 1):
                sh.tape(
                    curve([c + 92 * m_ - 142j, 0.5 * (c + 80 * m_ - 142j + q) - 8j, q + 44j], 14),
                    np.full(14, 25),
                    INK,
                )
                sh.tape(
                    curve([c + 92 * m_ - 142j, 0.5 * (c + 80 * m_ - 142j + q) - 8j, q + 44j], 14),
                    np.full(14, 15),
                    CYAN,
                )
        _bolt(sh, q, 14, 118 + 12 * np.sin(12 * t), 2 * t, np.ones(4), RED, 6)
        sh.dot(q, 64, YEL, 1, 1, 0, INK, 8)
        sh.ring(q, 49, 5, ORANGE)
        sh.text("1.44", q - 14j, 42, INK, 1, 0.1 * np.sin(5 * t), "poster")
        if v > 0.6:
            _balloon(sh, 790 + 270j, "HM. YES.", sun + 40 - 125j, t, 46)


def finish():
    """Newsprint, and a blue plate that has slipped by a pixel or two."""
    paper = (1 + 0.035 * noise(9, 0.9)).astype(np.float32)[..., None]
    yellow = col("#fff4d6").astype(np.float32)

    def treat(im):
        v = im.astype(np.float32) / 255
        v[..., 0] = np.roll(v[..., 0], (2, -2), (0, 1))
        return _byte((0.035 + 0.965 * v * yellow) * paper)

    return treat
