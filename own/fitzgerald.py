"""In 1895 FitzGerald, professor in Dublin, put on Lilienthal's wings in College Park, and students pulled him along by a rope; he did
not leave the ground. He had also supposed, in 1889, that whatever moves fast is shorter in the direction of its motion.
Here both are done together, with light no faster than a racehorse: for those who run with the rope it is the College
that rushes by, so the trees, the bell tower and the crowd get thinner and more of them fit in. Then the rope
breaks. Painted on glass for a magic lantern."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, SKY, DUSK, GRASS = col("#1a1420"), col("#2c5f8c"), col("#f2b56b"), col("#3f7a3a")
STONE, SAIL, RED, SKIN = col("#cdb894"), col("#f3e6c2"), col("#c23a2c"), col("#f0c49c")
BLUE, GREEN, GOLD, PLUM = col("#3d6fb0"), col("#5a9a58"), col("#e6ae3c"), col("#8a4470")
RUN = 7
SNAP = 11.6
LIGHT = 1050.0  # pixels to a second
FEET = 214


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
    v = np.interp(t, [0, 0.8, 3, 6, 9, SNAP, SNAP + 0.9, 16], [0, 0, 0.55, 0.84, 0.95, 0.972, 0, 0])
    k = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    st.v = np.convolve(np.pad(v, 2, mode="edge"), k, "valid")
    st.thin = np.sqrt(1 - st.v**2)
    st.gone = np.concatenate([[0], np.cumsum(st.v * LIGHT / st.thin / 24)])[:T] % (2100 * 40)
    # the runners, tied by a rope that is a chain of springs
    st.x = np.zeros((T, RUN + 1), complex)
    x = np.r_[330.0, np.linspace(560, 1010, RUN)] + 0j
    u = np.zeros(RUN + 1, complex)
    rest = np.diff(x.real)
    home = x.copy()
    fall = np.zeros(T)
    for f in range(T):
        st.x[f] = x
        pull = 1.0 if t[f] < SNAP else 0.0
        fall[f] = max(t[f] - SNAP, 0)
        for s in range(10):
            d = np.diff(x)
            F = np.zeros(RUN + 1, complex)
            e = 130 * np.maximum(d.real - rest, -4) * pull
            F[:-1] += e
            F[1:] -= e
            w = np.sin(9 * t[f] + 1.7 * np.arange(RUN + 1))
            F += 40 * (home - x) * (0.25 if pull else 0) + 420 * w * st.v[f] - 3 * u
            if not pull and f - int(SNAP * 24) < 3:
                F[1:] += 1500 + 260 * np.arange(RUN)
                F[0] += -200
            u = u + F / 240
            x = x + u / 240
        x = np.clip(x.real, 120, 1200) + 0j
    st.fall = fall
    beat = 2 * np.pi * np.cumsum(0.3 + 1.6 * st.v) / 24
    st.beat = beat
    st.hop = 13 * abs(np.sin(beat[:, None] + 0.9 * np.arange(RUN + 1))) * (st.v[:, None] > 0.02)
    hip = st.x + 1j * (FEET + 74 + st.hop)
    hip[:, 0] += 30j * np.minimum(st.v / 0.9, 1)
    drop = np.clip(fall[:, None] * 2.4 - 0.18 * np.arange(RUN + 1), 0, 1)
    st.drop = drop
    hip = hip - 1j * 46 * drop
    st.hip = hip
    n = np.arange(RUN + 1)
    hook = np.concatenate([hip - 4, hip + 4], 1)
    push = (
        34
        * st.v[:, None]
        * np.sin(beat[:, None] + np.tile(0.9 * n, 2) + np.pi * np.repeat([0, 1], RUN + 1))
    )
    st.leg = dangle(
        hook,
        dice.uniform(-0.1, 0.1, (2, 2 * RUN + 2)),
        (38, 38),
        0.0,
        g=9.0,
        drag=0.10,
        px=62,
        extra=push - 7 * st.v[:, None],
    )
    shoulder = st.hip + 48j
    st.arm = dangle(
        shoulder,
        dice.uniform(-0.6, 0.6, (2, RUN + 1)),
        (25, 24),
        0.0,
        g=8.0,
        drag=0.05,
        px=50,
        extra=22 * st.v[:, None] * np.sin(beat[:, None] + n),
    )
    # what hangs from the wings
    rib = np.linspace(-1, 1, 15)
    st.rib = rib
    q = _wing(st, rib)
    st.cloth = dangle(
        q,
        dice.uniform(-0.2, 0.2, (2, 15)),
        (30, 26),
        0.0,
        g=8.0,
        drag=0.05,
        px=55,
        extra=-13 * st.v[:, None] + 7 * np.sin(7 * t[:, None] + np.arange(15)),
    )
    st.hat = np.array([dice.integers(0, 4, 60), dice.integers(0, 5, 60)])
    st.wild = dice.uniform(0, 6, 60)
    y = np.linspace(0, 1, W)[:, None, None]
    im = SKY * (1 - y) ** 0.7 + DUSK * (1 - (1 - y) ** 0.7)
    im = np.broadcast_to(im, (W, W, 3)) * (1 + 0.05 * noise(3, 90))[..., None]
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    sh.glow(oval(540 + 470j, 300, 130), DUSK * 1.05, 120, 0.8)
    return sh.image


def _wing(st, s):
    """Points along the spar for s from -1 to 1: it bends when it carries."""
    lift = np.minimum(st.v / 0.9, 1)[:, None]
    q = st.hip[:, :1] + 92j
    broken = np.clip(st.fall[:, None] * 1.5, 0, 1)
    up = (
        62 * lift * s * s
        + 14 * np.sin(5 * np.arange(st.T) / 24)[:, None] * lift * abs(s)
        - 70 * broken * abs(s) * (1 + 0.4 * s)
    )
    return q + 262 * s * (1 - 0.16 * broken) + 1j * (up + 26 - 40 * broken)


def _past(sh, st, f, t):
    """The College: it stands still in its own frame, and we go by."""
    c, s = st.thin[f], st.gone[f]
    near = lambda gap, far: np.arange(
        int((far * s - 620 / c) // gap), int((far * s + 620 / c) // gap) + 2
    )
    X = lambda x, far: 540 + (x - far * s) * c
    F = lambda x, far, *v: np.array([X(x, far) + a * c + 1j * b for a, b in v])
    for i in near(430, 1.0):  # clouds, and they too are shorter
        k = i % 7
        x, y = 430 * i + 90 * (k % 3), 760 + 75 * (k % 4)
        puffs = ((-92, 0, 46), (-34, 30, 66), (38, 22, 58), (98, -4, 40), (0, -14, 60))
        for a, b, r in puffs:
            sh.fill(oval(X(x + a, 1) + 1j * (y + b), r * c, 0.86 * r), INK)
        for a, b, r in puffs:
            sh.fill(
                oval(X(x + a, 1) + 1j * (y + b), r * c - 3 * c, 0.86 * r - 3),
                SAIL * (1.0 if b > 10 else 0.9),
            )
    for i in near(170, 1.0):  # gulls, as everywhere in Dublin
        k = i % 11
        q, b = X(170 * i + 60 * (k % 2), 1) + 1j * (640 + 33 * k), 15 * np.sin(8 * t + 2 * k)
        z = curve(
            [q - 34 * c + 1j * b, q - 15 * c + 13j, q, q + 15 * c + 13j, q + 34 * c + 1j * b], 14
        )
        sh.line(z, 7, INK), sh.line(z, 3.5, SAIL)
    for i in near(2100, 1.0):  # far buildings; the same speed, so that the same law holds for all
        o = 2100 * i + 900
        for k in range(8):  # a range with windows
            x = o - 720 + 180 * k
            if 2 < k < 5:
                continue
            sh.fill(
                F(x, 1, (-90, 300), (90, 300), (90, 520), (-90, 520)),
                STONE * (0.86 if k % 2 else 0.95),
                1,
                INK,
                3,
            ), sh.fill(F(x, 1, (-98, 520), (98, 520), (78, 566), (-78, 566)), PLUM * 0.7, 1, INK, 3)
            for a in (-52, 0, 52):
                for b in (340, 430):
                    sh.fill(
                        F(x, 1, (a - 14, b), (a + 14, b), (a + 14, b + 56), (a - 14, b + 56)),
                        DUSK if (k + a + b) % 3 else INK,
                        1,
                        INK,
                        2,
                    )
        # the campanile
        sh.fill(F(o, 1, (-92, 300), (92, 300), (92, 480), (-92, 480)), STONE, 1, INK, 4)
        a = np.linspace(0, np.pi, 16)
        sh.fill(
            np.r_[
                F(o, 1, (44, 300)),
                X(o, 1) + 44 * c * np.cos(a) + 400j + 44j * np.sin(a),
                F(o, 1, (-44, 300)),
            ],
            INK,
        )
        for y, w in ((480, 104), (500, 80)):
            sh.fill(F(o, 1, (-w, y), (w, y), (w, y + 18), (-w, y + 18)), SAIL, 1, INK, 3)
        for k in range(-2, 3):
            sh.fill(
                F(o, 1, (30 * k - 7, 518), (30 * k + 7, 518), (30 * k + 7, 660), (30 * k - 7, 660)),
                SAIL,
                1,
                INK,
                2,
            )
        sh.fill(F(o, 1, (-82, 660), (82, 660), (82, 680), (-82, 680)), SAIL, 1, INK, 3)
        sh.fill(
            np.r_[X(o, 1) + 66 * c * np.cos(a) + 680j + 84j * np.sin(a)], STONE, 1, INK, 4
        ), sh.line(F(o, 1, (0, 764), (0, 830)), 5, INK), sh.line(
            F(o, 1, (-14, 806), (14, 806)), 5, INK
        )
        ring = 26 * np.sin(5 * t)
        sh.fill(
            F(
                o,
                1,
                (-20 + ring, 580),
                (20 + ring, 580),
                (11 + 0.5 * ring, 622),
                (-11 + 0.5 * ring, 622),
            ),
            GOLD,
            1,
            INK,
            2.5,
        )
    sh.fill([0 + 306j, W + 306j, W + 0j, 0j], GRASS)
    for i in near(350, 1.0):  # planes
        if i % 6 == 2:
            continue
        x = 350 * i + 60
        sh.fill(F(x, 1, (-12, 290), (12, 290), (8, 470), (-8, 470)), INK)
        for a, b, r, g in (
            (-46, 500, 60, 0.8),
            (46, 510, 62, 0.95),
            (0, 580, 74, 1.1),
            (0, 500, 60, 1.0),
        ):
            sh.fill(oval(X(x + a, 1) + 1j * b, r * c, r), GREEN * g * 0.86, 1, INK, 3)
    for i in near(84, 1.0):  # everybody has come to watch
        k = i % 60
        x = 84 * i
        h = 334 + 8 * abs(np.sin(4 * t + st.wild[k])) * (1 + st.v[f])
        coat = (RED, BLUE, PLUM, GOLD, INK)[st.hat[1, k]]
        sh.fill(F(x, 1, (-22, 270), (22, 270), (17, h - 6), (-17, h - 6)), coat, 1, INK, 2.5)
        a = 1.2 + 0.9 * np.sin(6 * t + st.wild[k])
        e = X(x, 1) + (16 + 34 * np.cos(a)) * c + 1j * (h - 16 + 40 * np.sin(a))
        sh.line([X(x, 1) + 14 * c + 1j * (h - 16), e], 6 * c + 2, coat), sh.fill(
            [e, e + 16 * c + 8j, e + 20 * c - 8j, e + 5 * c - 11j], SAIL, 1, INK, 1.5
        )
        q = X(x, 1) + 1j * (h + 10)
        sh.fill(oval(q, 13 * c, 15), SKIN, 1, INK, 2)
        for m in (-1, 1):
            sh.dot(q + 5 * m * c + 2j, 1.8, INK)
        sh.fill(oval(q - 6j, 4 * c, 2 + 3 * st.v[f]), INK)
        if st.hat[0, k] < 2:
            sh.fill(
                [q - 11 * c + 10j, q + 11 * c + 10j, q + 11 * c + 34j, q - 11 * c + 34j], INK
            ), sh.line([q - 18 * c + 10j, q + 18 * c + 10j], 4, INK)
        else:
            sh.fill(oval(q + 13j, 25 * c, 6), SAIL, 1, INK, 2), sh.fill(
                oval(q + 17j, 11 * c, 7), RED if st.hat[0, k] == 2 else BLUE, 1, INK, 2
            )
    sh.fill([0 + 286j, W + 286j, W + 262j, 262j], SAIL * 0.9, 1, INK, 3)
    for i in near(42, 1.0):
        sh.line(F(42 * i, 1, (0, 286), (0, 262)), 2.5, INK)
    for i in near(60, 1.0):  # mown stripes and daisies
        x = 60 * i
        if i % 2:
            sh.fill(F(x, 1, (0, 260), (60, 260), (60, 0), (0, 0)), GRASS * 1.14)
        b = 20 + 200 * ((0.618 * i) % 1)
        sh.fill(oval(X(x + 20, 1) + 1j * b, 6 * c, 5), SAIL), sh.fill(
            oval(X(x + 20, 1) + 1j * b, 2.4 * c, 2), GOLD
        )


def _student(sh, st, f, t, k):
    q = st.hip[f, k]
    lean = np.exp(-1j * (0.10 + 0.34 * st.v[f] + 1.15 * st.drop[f, k]))
    P = lambda *v: np.array([q + (x + 1j * y) * lean for x, y in v])
    c = (RED, BLUE, GOLD, PLUM, GREEN)[k % 5]
    for m in (0, 1):
        z = st.leg[:, f, k + m * (RUN + 1)]
        sh.line(curve(z, 8), 18, INK), sh.line(curve(z, 8), 12, SAIL), sh.line(
            [z[2] - 3, z[2] + 17], 10, INK
        )
    sh.fill(loop(P((-17, -4), (-17, 50), (0, 58), (17, 50), (17, -4)), 26), c, 1, INK, 3.5)
    for i in range(3):
        sh.line(P((-15, 8 + 14 * i), (15, 8 + 14 * i)), 4, SAIL)
    h = P((5, 78))[0]
    sh.dot(h, 18, SKIN, 1, 1, 0, INK, 3), sh.dot(h + 8 + 3j, 2.4, INK), sh.line(
        curve([h + 4 - 7j, h + 9 - 9j, h + 13 - 6j], 5), 3, INK
    )
    sh.fill([h - 17 + 6j, h + 13 + 9j, h + 30 + 5j, h + 12 + 17j, h - 12 + 18j], c, 1, INK, 2.5)
    a = st.arm[:, f, k]
    sh.line(curve(a, 8), 13, INK), sh.line(curve(a, 8), 8, c), sh.dot(
        a[-1], 7, SKIN, 1, 1, 0, INK, 2
    )


def _fitzgerald(sh, st, f, t):
    """A large calm head with a very full square beard, hair brushed back, in shirt sleeves: he had taken off his coat, though not his tie."""
    q = st.hip[f, 0]
    s = st.rib
    w = _wing(st, s)[f]
    fold = np.clip(st.fall[f] * 1.5, 0, 1)
    for a, b in ((0, 7), (7, 14)):  # behind him, cloth on ribs of willow
        z = w[a : b + 1]
        back = z - 1j * (74 - 30 * fold) * (1 - 0.35 * abs(s[a : b + 1])) - 20
        sh.fill(np.r_[z, back[::-1]], SAIL, 0.94, INK, 4)
        for i in range(len(z)):
            sh.line(curve([z[i], 0.5 * (z[i] + back[i]) + 9j, back[i]], 6), 3, col("#8a6238"))
    sh.line(w, 9, INK), sh.line(w, 5, col("#a87a48"))
    for x in (-0.6, 0.6):  # stays
        e = _wing(st, np.array([x]))[f, 0]
        sh.line([e, q + 170j], 2, INK), sh.line([e, q + 10j], 2, INK)
    sh.line([q + 90j, q + 176j], 6, INK)
    for k in range(len(s)):
        z = curve(st.cloth[:, f, k], 8)
        sh.tape(z, np.linspace(9, 3, 8), RED if k % 2 else BLUE)
    for m in (0, 1):
        z = curve(st.leg[:, f, m * (RUN + 1)], 10)
        z = q + 1.18 * (z - q)
        sh.line(z, 28, INK), sh.line(z, 21, col("#4a4450")), sh.fill(
            loop([z[-1] - 11 + 7j, z[-1] + 9 + 8j, z[-1] + 28 - 6j, z[-1] - 11 - 9j], 18), INK
        )
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(
        loop(P((-28, -6), (-38, 48), (-30, 84), (30, 84), (38, 48), (28, -6)), 34), SAIL, 1, INK, 4
    )
    for x in (-15, 15):
        sh.line(P((x, -2), (1.3 * x, 82)), 6, RED)
    for x in (-1, 1):  # his arms are through the loops
        e = q + 108 * x + 1j * (92 + 40 * st.v[f] * 0.4 - 30 * fold)
        z = curve([q + 32 * x + 74j, q + 72 * x + 56j, e], 10)
        sh.line(z, 27, INK), sh.line(z, 20, SAIL), sh.dot(e, 12, SKIN, 1, 1, 0, INK, 3)
    c = q + 142j + 3 * np.sin(st.beat[f])
    H = lambda *v: np.array([c + 0.98 * (x + 1j * y) for x, y in v])
    blow = -16 * st.v[f]
    for x in (-1, 1):
        sh.fill(
            loop(H((46 * x, 12), (58 * x, 16), (55 * x, -14), (46 * x, -18)), 18), SKIN, 1, INK, 3
        )
    sh.fill(
        loop(
            H(
                (-48, 30),
                (-50, -14),
                (-34, -50),
                (34, -50),
                (50, -14),
                (48, 30),
                (28, 64),
                (-28, 64),
            ),
            60,
        ),
        SKIN,
        1,
        INK,
        4,
    )
    hair = col("#5a4030")
    sh.fill(
        loop(
            H(
                (-50, 20),
                (-58 + blow, 56),
                (-30 + blow, 82),
                (20, 82),
                (50, 60),
                (51, 20),
                (42, 46),
                (0, 58),
                (-40, 44),
            ),
            50,
        ),
        hair,
        1,
        INK,
        4,
    )
    beard = loop(
        H(
            (-50, 8),
            (-60 + 0.4 * blow, -44),
            (-46 + 1.4 * blow, -100),
            (0 + 1.6 * blow, -112),
            (44 + blow, -98),
            (58, -44),
            (50, 8),
            (38, -14),
            (18, -22),
            (-18, -22),
            (-38, -14),
        ),
        70,
    )
    sh.fill(beard, hair, 1, INK, 4)
    for i in range(-5, 6):
        sh.line(
            curve(
                H(
                    (7 * i, -44),
                    (8.5 * i + 0.6 * blow, -70),
                    (7 * i + 1.4 * blow, -96 + 0.6 * i * i),
                ),
                8,
            ),
            2.4,
            GOLD,
            0.55,
        )
    for x in (-1, 1):
        sh.tape(
            curve(H((0, -20), (18 * x, -24), (38 * x, -36)), 10),
            np.linspace(17, 3, 10),
            hair * 1.25,
        ), sh.line(curve(H((0, -28), (18 * x, -33), (38 * x, -38)), 8), 2.4, INK)
        e = H((20 * x, 10))[0]
        wide = 1 + 0.4 * st.v[f]
        sh.fill(oval(e, 11.5, 7.5 * wide), SAIL, 1, INK, 3), sh.dot(e + 3.5, 4.8, INK), sh.tape(
            curve([e - 15 + 14j * wide, e + 19j * wide, e + 15 + 13j * wide], 8),
            8 * np.sin(np.linspace(0.6, 2.6, 8)),
            hair,
        )
    sh.line(curve(H((-5, 10), (-9, -11), (1, -16), (11, -10)), 12), 4, INK)
    sh.fill(
        oval(H((0.4 * blow, -44))[0], 13, 3 + 7 * st.v[f] + 8 * (0 < st.fall[f] < 0.8)),
        RED * 0.8,
        1,
        INK,
        3,
    )


def paint(sh, st, f, t):
    _past(sh, st, f, t)
    v = st.v[f]
    for i in range(int(16 * v)):  # wind
        y = 40 + 960 * ((0.618 * i) % 1)
        x = 1200 - ((1400 * t * v + 377 * i) % 1500)
        sh.line([x + 1j * y, x + 130 * v + 1j * y], 3, SAIL, 0.4)
    g = st.hip[f] + 40j + 14
    if st.fall[f] <= 0:
        r = np.concatenate(
            [
                curve([g[k], 0.5 * (g[k] + g[k + 1]) - 1j * max(9 - 9 * v, 0), g[k + 1]], 8)
                for k in range(RUN)
            ]
        )
        sh.line(r, 8, INK), sh.line(r, 4, GOLD)
    else:
        for a, b in ((0, 1), (1, RUN)):
            if a == 0:
                z = curve([g[0], g[0] + 60 - 60j, g[0] + 105 - 84j], 12)
                sh.line(z, 8, INK), sh.line(z, 4, GOLD)
            else:
                sh.line(g[a : b + 1] - 20j, 8, INK), sh.line(g[a : b + 1] - 20j, 4, GOLD)
    for k in range(1, RUN + 1):
        _student(sh, st, f, t, k)
    _fitzgerald(sh, st, f, t)
    for i in range(12):  # dust
        r = (3 * t + i / 12) % 1
        x = st.hip[f, i % (RUN + 1)].real - 60 * r * (1 + v)
        sh.dot(x + 1j * (FEET - 6 + 26 * r), 5 + 13 * r, DUSK, 0.4 * (1 - r) * v)


def finish():
    y, x = np.mgrid[0:W, 0:W] / W - 0.5
    d = (abs(x) ** 5 + abs(y) ** 5) ** 0.2
    glass = np.clip((0.488 - d) / 0.012, 0, 1) * (1.12 - 0.55 * np.hypot(x, y) ** 2)
    n = (glass * (1 + 0.03 * noise(8, 0.9) + 0.05 * noise(9, 26))).astype(np.float32)[..., None]
    glow = np.array([0.03, 0.018, 0.01], np.float32)
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n + glow, 0, 1))
