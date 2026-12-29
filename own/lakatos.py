"""A research programme has a hard core and a belt that takes the blows: whatever hits it, only the belt is
mended. Rabbits and snails, the usual besiegers of margins, bring anomalies; the king is
not refuted, and one day even foretells a comet. An illuminated manuscript."""

import numpy as np

from artists import Sheet, bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

VELLUM, INK, GOLD = col("#ecdcb4"), col("#2c1a12"), col("#dba11c")
AZURE, GULES, VERT, ROSE = col("#23509b"), col("#b9281f"), col("#3f7a3c"), col("#e08a7a")
WHITE = col("#faf3e0")
N, C, RING = 10, 540 + 560j, 292
FIRST, EVERY, FLY = 0.9, 1.0, 0.85  # the shots
SHOTS = FIRST + EVERY * np.arange(10)
AT = (3, 8, 2, 9, 4, 7, 3, 8, 2, 9)  # which shield is hit, from the left and the right
COMET = 11.6


def motion(rng):
    s, k = Scene(g=0.6, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.belt = []
    for i in range(N):
        a = np.pi / 2 + 2 * np.pi * (i + 0.5) / N
        q = s.node((2.92 * np.cos(a), 0.2 + 2.92 * np.sin(a)), 0.1, 0.45)
        _home(s, q, 2.6)
        s.vel[q] = tuple(rng.normal(0, 0.9, 2))
        s.belt.append(q)
    for i in range(N):
        s.edge(s.belt[i], s.belt[(i + 1) % N], 16 * k, "coil")
    s.hero = s.node((0, 0.35), 0.3, 1.5)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.6, 0.9) * rng.choice((-1, 1)), 0.4)
    for x in (-3.9, 3.9):  # censers from the vine
        top = s.node((x, 4.75), 0.1)
        s.drive[top] = _sway(rng, 0.08, 0.03, 0.4, 0.8)
        s.pendulum(top, 0.55, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.24), 0)
    return s


def _vine(sh, z, seed):
    r = np.random.default_rng(seed)
    sh.line(z, 12, INK)
    sh.line(z, 6.5, VERT)
    e = np.gradient(z)
    e /= abs(e)
    for i in range(10, len(z) - 6, 17):
        m = 1 if (i // 17) % 2 else -1
        q = z[i] + 1j * m * e[i] * 26
        sh.line(curve([z[i], z[i] + 14 * e[i] + 12j * m * e[i], q], 10), 5, INK)
        c = (AZURE, GULES, GOLD, ROSE)[int(r.integers(4))]
        if i % 2:
            for k in range(3):
                sh.dot(q + 11 * np.exp(1j * (2.1 * k)), 10, c, 1, 1, 0, INK, 3)
        else:
            sh.fill(
                loop([q + 22 * e[i], q + 13j * e[i], q - 20 * e[i], q - 13j * e[i]], 20),
                VERT,
                1,
                INK,
                3,
            )


def ground(st):
    im = np.ones((W, W, 3)) * VELLUM * (1 + 0.03 * noise(2, 40) + 0.02 * noise(3, 1.2))[..., None]
    sh = Sheet(_byte(im))
    sh.fill([92 + 92j, 988 + 92j, 988 + 988j, 92 + 988j], AZURE, 1, INK, 6)
    st.leaf = np.zeros((W, W), bool)
    for i in range(18):  # diapered gold sky
        for j in range(18):
            q = 117 + 49.8 * i + 1j * (117 + 49.8 * j)
            if (i + j) % 2:
                sh.fill([q - 25, q + 25j, q + 25, q - 25j], GOLD)
            else:
                sh.dot(q, 6, GULES)
    sh.line([92 + 92j, 988 + 92j, 988 + 988j, 92 + 988j, 92 + 92j, 988 + 92j], 20, GOLD)
    for d in (-10, 10):
        a, b = 92 + d, 988 - d
        sh.line([a + 1j * a, b + 1j * a, b + 1j * b, a + 1j * b, a + 1j * a, b + 1j * a], 4, INK)
    hill = [
        102 + 102j,
        978 + 102j,
        *curve([978 + 262j, 760 + 296j, 540 + 330j, 320 + 296j, 102 + 262j], 40),
    ]
    sh.fill(hill, VERT, 1, INK, 5)
    r = np.random.default_rng(5)
    for _ in range(46):  # a thousand flowers
        q = r.uniform(120, 960) + 1j * r.uniform(118, 262)
        for k in range(5):
            sh.dot(q + 7 * np.exp(0.4j * np.pi * k), 4.5, (WHITE, ROSE, GOLD)[int(r.integers(3))])
    u = np.linspace(60, 1020, 200)
    w = 11 * np.sin(u / 34)
    for k, z in enumerate(
        (u + 1j * (45 + w), u + 1j * (1035 + w), 45 + w + 1j * u, 1035 + w + 1j * u)
    ):
        _vine(sh, z, k)
    return sh.image


def _castle(sh, c):
    P = lambda x, y: c + x + 1j * y
    for x, w, y in ((-150, 62, 95), (150, 62, 95)):
        sh.fill(
            [P(x - w / 2, -235), P(x + w / 2, -235), P(x + w / 2, y), P(x - w / 2, y)],
            ROSE,
            1,
            INK,
            6,
        )
        sh.fill([P(x - w / 2 - 12, y), P(x + w / 2 + 12, y), P(x, y + 88)], GULES, 1, INK, 6)
        sh.dot(P(x, y + 90), 9, GOLD, 1, 1, 0, INK, 4)
        for k in range(2):
            sh.fill(
                [
                    P(x - 7, -150 + 110 * k),
                    P(x + 7, -150 + 110 * k),
                    P(x + 7, -105 + 110 * k),
                    P(x, -92 + 110 * k),
                    P(x - 7, -105 + 110 * k),
                ],
                INK,
            )


def _wall(sh, c):
    P = lambda x, y: c + x + 1j * y
    z = [P(-172, -240), P(172, -240), P(172, -112)]
    for k in range(6, -1, -1):  # battlements
        x = -172 + 49.2 * k
        z += [P(x + 49, -112), P(x + 49, -86), P(x + 22, -86), P(x + 22, -112)]
    sh.fill([*z, P(-172, -112)], WHITE, 1, INK, 6)
    for j in range(3):
        sh.line([P(-172, -140 - 32 * j), P(172, -140 - 32 * j)], 2.5, INK, 0.6)
        for k in range(7):
            x = -160 + 50 * k + 25 * (j % 2)
            if x < 170:
                sh.line([P(x, -140 - 32 * j), P(x, -172 - 32 * j)], 2.5, INK, 0.6)
    g = [
        P(-38, -240),
        P(38, -240),
        P(38, -190),
        *[P(38 * np.cos(a), -190 + 42 * np.sin(a)) for a in np.linspace(0, np.pi, 12)],
        P(-38, -190),
    ]
    sh.fill(g, INK)
    for k in range(3):
        sh.line([P(-20 + 20 * k, -238), P(-20 + 20 * k, -156)], 4, GOLD)


ARMS = [(AZURE, WHITE), (GULES, GOLD), (VERT, WHITE), (GOLD, INK), (WHITE, GULES)]


def _shield(sh, q, a, kind, broken=0.0, fresh=False, r=58):
    e = np.exp(1j * a)
    X = lambda x, y: q + r * e * (x + 1j * y)
    z = np.array(
        [
            X(-0.8, 0.9),
            X(0, 0.78),
            X(0.8, 0.9),
            X(0.86, 0.1),
            X(0.55, -0.6),
            X(0, -1.05),
            X(-0.55, -0.6),
            X(-0.86, 0.1),
        ]
    )
    f, m = ARMS[kind % 5]
    sh.fill(z, f, 1, INK, 6)
    k = kind % 4
    if k == 0:
        sh.fill([X(-0.14, 0.76), X(0.14, 0.76), X(0.14, -0.86), X(-0.14, -0.86)], m)
        sh.fill([X(-0.8, 0.22), X(0.8, 0.22), X(0.8, -0.06), X(-0.8, -0.06)], m)
    elif k == 1:
        sh.line([X(-0.55, 0.0), X(0, 0.42), X(0.55, 0.0)], 15, m)
        sh.line([X(-0.45, -0.42), X(0, -0.05), X(0.45, -0.42)], 15, m)
    elif k == 2:
        sh.fill(
            [
                X(
                    0.52 * np.sin(np.pi * i / 5) * (1 if i % 2 == 0 else 0.42),
                    0.52 * np.cos(np.pi * i / 5) * (1 if i % 2 == 0 else 0.42),
                )
                for i in range(10)
            ],
            m,
        )
    else:
        for x, y in ((-0.35, 0.35), (0.35, 0.35), (0, -0.3)):
            sh.dot(X(x, y), 0.2 * r, m)
    if fresh:  # mended: a patch with stitches
        p = [X(-0.42, -0.05), X(0.30, -0.12), X(0.36, 0.42), X(-0.36, 0.46)]
        sh.fill(p, ROSE, 1, INK, 4)
        for i in range(4):
            v = (p[i] + p[(i + 1) % 4]) / 2
            d = (v - q) / abs(v - q)
            sh.line([v - 8 * d, v + 8 * d], 4, INK)
    if broken:
        sh.line([X(-0.5, 0.86), X(-0.1, 0.3), X(-0.35, 0.0), X(0.2, -0.3), X(0, -1.0)], 9, INK)


def _rabbit(sh, q, t, since, awe):
    """Works the sling on the left."""
    P = lambda x, y: q + x + 1j * (y + (12 * abs(np.sin(9 * t)) if awe else 0))
    fur = WHITE
    sh.fill(loop([P(-40, 0), P(-44, 52), P(-14, 92), P(18, 60), P(28, 0)], 40), fur, 1, INK, 5)
    sh.dot(P(-46, 18), 14, fur, 1, 1, 0, INK, 4)
    h = P(4, 112)
    for m in (-6, 14):
        w = 0.10 * np.sin(4 * t + m)
        sh.fill(oval(h + m + 48j * np.exp(1j * w), 10, 36, w), fur, 1, INK, 4)
    sh.dot(h, 28, fur, 1, 0.9, 0, INK, 5)
    sh.dot(h + 11 + 5j, 4.5, INK)
    sh.dot(h + 27 - 3j, 5, ROSE)
    swing = -2.2 + 2.7 * np.exp(-3.0 * since) if since < 9 else -2.2
    sh.line([P(6, 66), P(6, 66) + 46 * np.exp(1j * (0.9 if awe else swing + np.pi))], 14, INK)
    sh.line([P(6, 66), P(6, 66) + 46 * np.exp(1j * (0.9 if awe else swing + np.pi))], 7, fur)


def _engine(sh, q, m, since):
    """A trebuchet; its arm flies up when it shoots."""
    P = lambda x, y: q + m * x + 1j * y
    sh.line([P(-46, 0), P(0, 88), P(46, 0)], 17, INK)
    sh.line([P(-46, 0), P(0, 88), P(46, 0)], 9, GOLD)
    a = 3.75 - 2.35 * np.exp(-2.6 * since) * (1 + 0.15 * np.cos(14 * since))
    e = complex(m * np.cos(a), np.sin(a))
    z = P(0, 88)
    sh.line([z - 44 * e, z + 100 * e], 15, INK)
    sh.line([z - 44 * e, z + 100 * e], 7, ROSE)
    sh.fill([z - 44 * e + v for v in (-20 + 4j, 20 + 4j, 20 - 34j, -20 - 34j)], GULES, 1, INK, 5)
    return z + 100 * e


def _snail(sh, q, t, awe):
    """The other besieger wears a helmet."""
    P = lambda x, y: q - x + 1j * (y + (9 * abs(np.sin(9 * t + 1)) if awe else 0))
    s = 6 * np.sin(3 * t)
    sh.fill(
        loop(
            [
                P(-66, 0),
                P(-10, 22),
                P(38 + s, 20),
                P(52 + s, 74),
                P(76 + s, 76),
                P(80 + s, 10),
                P(66, -4),
            ],
            50,
        ),
        ROSE,
        1,
        INK,
        5,
    )
    c = P(-14, 52)
    sh.dot(c, 46, GOLD, 1, 1, 0, INK, 6)
    a = np.linspace(0, 5 * np.pi, 80)
    sh.line(c + 40 * (1 - a / (5.6 * np.pi)) * np.exp(1j * a), 6, GULES)
    h = P(66 + s, 88)
    sh.fill(
        [h - 25 - 10j, h + 25 - 10j, *[h + 25 * np.exp(1j * v) for v in np.linspace(0, np.pi, 12)]],
        WHITE * 0.85,
        1,
        INK,
        5,
    )
    sh.line([h - 22 + 2j, h + 6 + 2j], 6, INK)
    sh.fill([h + 24j, h + 22 + 50j, h + 6 + 58j, h - 6 + 30j], GULES, 1, INK, 4)


STONES = ("snail", "boot", "egg", "fish")


def _stone(sh, q, a, k):
    e = np.exp(1j * a)
    X = lambda x, y: q + 27 * e * (x + 1j * y)
    if k % 4 == 0:
        sh.fill(
            [
                X(*p)
                for p in ((-0.9, -0.5), (-0.2, -1), (0.8, -0.7), (1, 0.2), (0.3, 0.9), (-0.8, 0.6))
            ],
            WHITE * 0.7,
            1,
            INK,
            5,
        )
    elif k % 4 == 1:
        sh.fill(
            [
                X(*p)
                for p in (
                    (-0.7, 1.2),
                    (0.1, 1.2),
                    (0.2, -0.1),
                    (1.2, -0.3),
                    (1.3, -0.9),
                    (-0.7, -0.9),
                )
            ],
            GULES,
            1,
            INK,
            5,
        )
    elif k % 4 == 2:
        sh.fill(oval(q, 23, 30, a), WHITE, 1, INK, 5)
        sh.line([X(-0.8, 0.1), X(-0.4, -0.2), X(0, 0.15), X(0.4, -0.2), X(0.8, 0.1)], 4, INK)
    else:
        sh.fill(oval(q, 36, 16, a), AZURE * 1.3, 1, INK, 5)
        sh.fill([X(-1.2, 0), X(-1.9, 0.6), X(-1.9, -0.6)], AZURE * 1.3, 1, INK, 5)
        sh.dot(X(0.8, 0.15), 4, WHITE)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.25:
        return INK
    if v[0] - v[2] > 0.12:
        return col("#d99a72") if g < 0.55 else col("#f0c79c")
    return AZURE if g < 0.36 else (WHITE * 0.72 if g < 0.6 else WHITE)


def paint(sh, st, f, t):
    s = st.s
    awe = t > COMET
    if awe:  # the programme predicts something nobody had asked for
        u = np.clip((t - COMET) / 2.6, 0, 1)
        q = 1010 - 640 * u + 1j * (900 + 70 * np.sin(np.pi * u))
        tail = [q, q + 250 + 1j * (34 - 60 * u)]
        for k, (w, c) in enumerate(((96, INK), (78, GULES), (48, GOLD), (20, WHITE))):
            sh.tape(np.linspace(*tail, 20), np.linspace(24, w, 20), c)
        z = [
            q + (50 if i % 2 == 0 else 25) * np.exp(1j * (np.pi * i / 8 + 0.5 * t))
            for i in range(16)
        ]
        sh.fill(z, GOLD, 1, INK, 6)
        sh.im[:92, :, :3] = st.back[:92]
        sh.im[:, 988:, :3] = st.back[:, 988:]
    c = C + 0.35 * (st.Z(st.node[s.hero, f]) - C - 15j)
    past = SHOTS[SHOTS + FLY <= t]
    ago = t - past[-1] - FLY if len(past) else 9.0
    side = -1 if (len(past) - 1) % 2 == 0 else 1
    jolt = -side * 10 * np.exp(-5 * ago) * np.sin(24 * ago)
    _castle(sh, c + 0.4 * jolt)
    face = c + 30j + jolt
    look = 0.4 - 0.2j if not awe else np.exp(1j * (0.9 + 0.9 * np.clip((t - COMET) / 2.6, 0, 1)))
    if not awe and ago < 0.5:
        look = side + 0.0j
    _sit(sh, st, face, 104, _tilt(st, s.hero, f) + 0.05 * np.sin(2 * t), t, look, True, _tone, 1.3)
    X = lambda x, y: face + 104 * (x + 1j * y)
    top = 1.28
    crown = [
        X(-0.62, top - 0.2),
        X(-0.74, top + 0.42),
        X(-0.36, top + 0.12),
        X(0, top + 0.56),
        X(0.36, top + 0.12),
        X(0.74, top + 0.42),
        X(0.62, top - 0.2),
    ]
    if not st.hat:
        sh.fill(crown, GOLD, 1, INK, 6)
        for k, v in enumerate((-0.35, 0, 0.35)):
            sh.dot(X(v, top - 0.03), 8, (GULES, AZURE, GULES)[k], 1, 1, 0, INK, 3)
    _wall(sh, c + 0.4 * jolt)
    # the belt
    P = st.Z(st.node[np.array(s.belt), f])
    out = (P - P.mean()) / abs(P - P.mean())
    kick = np.zeros(N)
    count = np.zeros(N, int)
    last = np.full(N, 99.0)
    for k, start in enumerate(SHOTS):
        v = t - start - FLY
        if v > 0:
            i = AT[k]
            count[i] += 1
            last[i] = v
            for d, share in ((0, 1.0), (1, 0.5), (-1, 0.5)):
                kick[(i + d) % N] -= 46 * share * np.exp(-3.2 * v) * np.cos(13 * v) * min(1, 12 * v)
    P = P + kick * out
    for i in range(N):
        a, b = P[i], P[(i + 1) % N]
        d = (b - a) / abs(b - a)
        u = np.linspace(0, 1, 150)
        z = a + 44 * d + (b - a - 88 * d) * u + 13j * d * np.sin(2 * np.pi * 6 * u)
        sh.line(z, 10, INK)
        sh.line(z, 4.5, GOLD)
    for i in range(N):
        a = np.angle(out[i]) - np.pi / 2
        a = 0.35 * np.sin(a)
        old, new = i + 3 * (count[i] - 1), i + 3 * count[i]
        if count[i] and last[i] < 0.75:  # it falls away, a new one is put up
            v = last[i]
            q = P[i] + (150 * out[i].real * v) + 1j * (150 * v - 900 * v * v)
            if q.imag > 130:
                _shield(sh, q, a + 5 * v * np.sign(out[i].real), old, 1.0, count[i] > 1)
            r = (
                58
                * np.clip((v - 0.28) / 0.2, 0, 1)
                * (1 + 0.3 * np.sin(np.pi * np.clip((v - 0.28) / 0.4, 0, 1)))
            )
            if r > 6:
                _shield(sh, P[i], a, new, 0.0, True, r)
        else:
            _shield(sh, P[i], a, new, 0.0, count[i] > 0)
    # the besiegers
    for m, x in ((1, 262), (-1, 818)):
        mine = SHOTS[(0 if m > 0 else 1) :: 2]
        gone = mine[mine <= t]
        since = t - gone[-1] if len(gone) else 9.0
        _engine(sh, x + 188j, m, since)
        if m > 0:
            _rabbit(sh, 164 + 150j, t, since, awe)
        else:
            _snail(sh, 902 + 150j, t, awe)
    for k, start in enumerate(SHOTS):
        v = (t - start) / FLY
        if 0 <= v < 1:
            left = k % 2 == 0
            a = (262 if left else 818) + (30 if left else -30) + 372j
            goal = P[AT[k]] + 34 * out[AT[k]]
            q = a + (goal - a) * v + 4j * 85 * v * (1 - v)
            _stone(sh, q, 7 * v * (1 if left else -1), k)
        elif 1 <= v < 1.35:
            i = AT[k]
            z = P[i] + 40 * out[i]
            for a in np.arange(8) * np.pi / 4:
                sh.line(
                    [z + 40 * np.exp(1j * a), z + (62 + 90 * (v - 1)) * np.exp(1j * a)], 9, GULES
                )
    for joints, up, k in bobs(st, f):
        sh.line(joints, 6, INK)
        sh.line(joints, 2.5, GOLD)
        q = joints[2]
        sh.dot(joints[1], 14, GULES, 1, 1, 0, INK, 4)
        sh.dot(q, 31, GOLD, 1, 1, 0, INK, 5)
        sh.line([q - 30j * up, q + 30j * up], 6, INK)
        for v in range(3):
            w = (0.6 * t + v / 3) % 1
            z = q + 1j * (36 + 60 * w) + 10 * np.sin(5 * w + k + 2 * t)
            sh.ring(z, 5 + 9 * w, 3.5, WHITE, 1 - w)


_ground = ground


def ground(st):
    st.back = _ground(st)
    return st.back


def finish():
    skin = (1 + 0.04 * noise(31, 1.6) + 0.03 * noise(32, 30)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * skin)
