"""Whoever looks long into an abyss is looked at: this one screams back, and it has grown a moustache too. An
infinite scream passing through nature, with a hammer and a snake on the tips of it. After Edvard Munch, who
also painted him."""

import numpy as np

from artists import bobs, loop, noise, oval, _byte
from bouncing import Through
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

SKY = [
    col(c) for c in ("#d23a1c", "#e65a22", "#f08a34", "#f3b04a", "#b92a1c", "#f0cf7c", "#7f9a93")
]
DEEP = [col(c) for c in ("#141c33", "#1d3152", "#2b5470", "#3f7a80", "#23294e", "#0f1526")]
WOOD = [col(c) for c in ("#6b3f26", "#8f5a30", "#4a2a24", "#b07a40", "#35424f")]
DARK, HAIR, HAIR2, PALE = col("#15111d"), col("#4a2814"), col("#86501f"), col("#dfcf98")
EYE, FAR = 800 + 420j, 40 + 690j  # the middle of the abyss; where the bridge comes from
HORIZON = 640


def motion(rng):
    s, k = Scene(g=4.5, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.rail = [s.node((-5.0 + 10.2 * i / 13, 1.35 - 4.3 * i / 13), 0.1, 0.14) for i in range(14)]
    for i, q in enumerate(s.rail):
        if i in (0, 13):
            s.drive[q] = ((0, 0.05), (1, 0.7), (0, 0))
        else:
            _home(s, q, 0.6)
            s.vel[q] = (0, rng.uniform(1.6, 2.6) * np.sin(3 * np.pi * i / 13) * i / 8)
    for a, b in zip(s.rail, s.rail[1:]):
        s.edge(a, b, 60 * k, "rail")
    s.hero = s.node((-0.95, -0.35), 0.4, 2.0)
    _home(s, s.hero, 11)
    s.vel[s.hero] = (rng.uniform(1.6, 2.3) * rng.choice((-1, 1)), 1.0)
    s.lash = []
    for m in (-1, 1):  # the moustache, five joints on either side
        line = [s.hero]
        for j in range(1, 6):
            q = s.node((-0.95 + 0.66 * m * j, -1.35 + 0.10 * j), 0.1, 0.13)
            _home(s, q, 0.75)
            s.edge(line[-1], q, 14 * k, "whisker")
            s.vel[q] = (0, rng.uniform(1.4, 2.6) * m * np.sin(1.3 * j))
            line.append(q)
        s.lash.append(line)
        s.pendulum(line[-1], 0.6, rng.uniform(1.0, 1.8) * rng.choice((-1, 1)), (0.10, 0.2), 1.0)
    return s


def _head(sh, c, t, loud, look):
    """Friedrich Nietzsche: the forehead, the brows, the eyes far back under them."""
    P = lambda x, y: c + 142 * (x + 1j * y)
    line = lambda *v: curve([P(x, y) for x, y in v], 18)
    taper = np.sin(np.linspace(0.25, np.pi - 0.25, 18))
    drop = 0.16 * loud  # the jaw
    # a head of hair, brushed straight back
    mane = [
        (-0.72, -0.12),
        (-0.82, 0.30),
        (-0.86, 0.80),
        (-0.70, 1.22),
        (-0.30, 1.46),
        (0.16, 1.52),
    ]
    mane += [(0.60, 1.34), (0.86, 0.92), (0.82, 0.35), (0.72, -0.12)]
    sh.fill(loop([P(x, y) for x, y in mane], 70), HAIR * 0.55, 1, DARK, 6)
    skin = [(-0.62, 0.10), (-0.66, 0.55), (-0.52, 0.92), (-0.18, 1.06), (0.20, 1.05), (0.54, 0.90)]
    skin += [(0.67, 0.52), (0.63, 0.08), (0.57, -0.45 - 0.5 * drop), (0.36, -0.92 - drop)]
    skin += [(0.0, -1.10 - drop), (-0.36, -0.92 - drop), (-0.57, -0.45 - 0.5 * drop)]
    sh.fill(loop([P(x, y) for x, y in skin], 90), PALE, 1, DARK, 6)
    for k in range(110):  # hair, from the hairline back over the crown
        a = np.pi * ((k * 0.618) % 1)
        root = np.array([0.62 * np.cos(a), 0.50 + 0.46 * np.sin(a) + 0.08 * np.sin(2 * a) ** 2])
        tip = np.array([0.84 * np.cos(a) - 0.12 * np.sin(a), 0.42 + 1.03 * np.sin(a)])
        start = 0.75 * ((k * 7) % 10) / 10
        root, tip = root + (tip - root) * start, root + (tip - root) * min(1, start + 0.6)
        side = np.array([0.07 if root[0] > -0.15 else -0.07, 0.03])
        ends = [root, 0.5 * (root + tip) + side * np.sin(a), tip]
        z = curve([P(x, y + 0.012 * np.sin(5 * t + k)) for x, y in ends], 18)
        sh.tape(z, 14 * taper, (HAIR, HAIR2, HAIR * 0.65, WOOD[0], HAIR)[k % 5])
    for k in range(14):  # and down in front of the ears
        m, y = (-1) ** k, 0.52 - 0.045 * k
        z = line((m * 0.62, y + 0.12), (m * 0.69, y), (m * 0.66, y - 0.14))
        sh.tape(z, 12 * taper, (HAIR, HAIR2, HAIR * 0.65)[k % 3])
    # modelled with a few colours laid side by side, as Munch did
    warm, cool, rust = col("#e9b684"), col("#a9ad85"), col("#c9793f")
    for k in range(7):  # the great forehead
        y = 0.95 - 0.075 * k
        w = 0.42 + 0.02 * k
        sh.tape(
            line((-w, y - 0.06), (0, y + 0.03), (w, y - 0.06)),
            11 * taper,
            (PALE * 1.1, warm, PALE * 1.06)[k % 3],
            0.8,
        )
    for y in (0.62, 0.51):
        sh.tape(line((-0.30, y - 0.02), (0.0, y + 0.02), (0.32, y - 0.03)), 4.5 * taper, rust, 0.8)
    for k in range(6):
        for m in (-1, 1):  # temples and hollow cheeks
            sh.tape(
                line(
                    (m * (0.60 - 0.035 * k), 0.50),
                    (m * (0.61 - 0.035 * k), 0.12),
                    (m * (0.53 - 0.03 * k), -0.38),
                ),
                9 * taper,
                (cool, rust, warm)[k % 3] if m > 0 else (warm, cool, PALE)[k % 3],
                0.75,
            )
            sh.tape(
                line(
                    (m * (0.50 - 0.05 * k), -0.45),
                    (m * (0.42 - 0.045 * k), -0.80 - drop),
                    (m * (0.24 - 0.03 * k), -1.0 - drop),
                ),
                9 * taper,
                (cool, warm, rust)[k % 3],
                0.65,
            )
    # eyes: deep, dark, and not blinking
    wide = 1 + 0.55 * loud
    for m in (-1, 1):
        q = P(0.285 * m, 0.10)
        sh.fill(oval(q + 5j, 39, 27, -0.12 * m), rust * 0.75)
        sh.fill(oval(q - 2j, 33, 19, -0.10 * m), HAIR)
        u = np.linspace(-1, 1, 16)
        h = 9.5 * wide * (0.12 if (t % 3.9) < 0.12 else 1.0)
        lid = np.concatenate(
            [q + 25 * u + 1j * h * (1 - u * u), q - 25 * u - 0.75j * h * (1 - u * u)]
        )
        sh.fill(lid, PALE * 1.13)
        p = q + 7 * look.real + 3j * look.imag
        sh.dot(p, min(9.0, 0.95 * h + 1), DARK)
        sh.dot(p + 2.5 + 3j, 2.4, PALE * 1.13)
        sh.line(q + 27 * u + 1j * h * (1 - u * u), 5, DARK)
        sh.tape(line((0.13 * m, -0.06), (0.30 * m, -0.13), (0.47 * m, -0.04)), 5 * taper, rust, 0.9)
        # the brows, like two more moustaches
        for k in range(11):
            v = k / 10
            x, y = 0.09 + 0.43 * v, 0.205 + 0.155 * np.sin(2.2 * v) + 0.06 * loud * v
            z = line((m * x, y), (m * (x + 0.07), y + 0.07), (m * (x + 0.17), y + 0.05 - 0.10 * v))
            sh.tape(z, 15 * taper, (HAIR * 0.7, HAIR, HAIR2)[k % 3])
    for m in (-0.6, 0.7):  # a frown between them
        sh.tape(line((0.05 * m, 0.40), (0.075 * m, 0.30), (0.05 * m, 0.20)), 6 * taper, rust * 0.8)
    # a strong straight nose
    sh.fill(
        [
            P(x, y)
            for x, y in (
                (-0.075, 0.20),
                (0.075, 0.20),
                (0.115, -0.18),
                (0.17, -0.31),
                (0.0, -0.38),
                (-0.17, -0.31),
                (-0.115, -0.18),
            )
        ],
        PALE * 1.08,
    )
    sh.tape(line((0.085, 0.20), (0.12, -0.12), (0.175, -0.30)), 13 * taper, rust)
    sh.tape(line((0.13, 0.06), (0.17, -0.14), (0.23, -0.30)), 9 * taper, cool, 0.8)
    sh.tape(line((-0.02, 0.18), (-0.015, -0.08), (-0.01, -0.28)), 9 * taper, PALE * 1.16)
    sh.line(line((-0.085, 0.12), (-0.115, -0.15), (-0.18, -0.28), (-0.13, -0.37)), 5, DARK)
    for m in (-1, 1):
        sh.dot(P(0.085 * m, -0.345), 6, DARK, 1, 0.6)
        sh.tape(line((0.19 * m, -0.24), (0.36 * m, -0.38), (0.42 * m, -0.58)), 6 * taper, rust, 0.9)
    # what he has to say comes from under the moustache
    sh.fill(oval(P(0, -0.80 - 0.7 * drop), 31, 6 + 32 * loud), DARK, 1, SKY[4], 5)
    sh.tape(line((-0.10, -1.0 - drop), (0, -0.965 - drop), (0.10, -1.0 - drop)), 6 * taper, rust)


def _swell(x, v):
    return 58 * np.sin(x / 150 + 2.4 * v) + 30 * np.sin(x / 74 - 3.6 * v)


def _loud(t):
    """The scream comes in breaths and gets longer."""
    u = t % 3.75
    return float(np.clip((u - 0.9) / 0.35, 0, 1) * np.clip((3.6 - u) / 0.4, 0, 1))


def ground(st):
    r = np.random.default_rng(4)
    st.sky = []  # every stroke of the brush: path, width, colour, how fast it creeps
    x = np.linspace(-90, W + 90, 60)
    for v in np.sort(r.uniform(0, 1, 190)):
        z = x + 1j * (HORIZON - 15 + 500 * v + _swell(x, v) * (0.35 + 0.9 * v))
        band = int(7 * (0.5 + 0.5 * np.sin(21 * v + 1)) * 0.99)
        c = SKY[band if r.uniform() < 0.6 else r.integers(7)] * r.uniform(0.9, 1.08)
        st.sky.append((z, r.uniform(9, 21), c, r.uniform(4, 11), r.uniform(0, 60)))
    st.deep = []
    for v in np.sort(r.uniform(0, 1, 150))[::-1]:  # the fjord coils round something
        a = np.linspace(0, 2 * np.pi, 70) + r.uniform(0, 6)
        z = EYE + (60 + 760 * v) * (np.cos(a) + 0.50j * np.sin(a)) * (
            1 + 0.07 * np.sin(3 * a + 7 * v)
        )
        c = DEEP[
            int(6 * (0.5 + 0.5 * np.sin(17 * v)) * 0.99) if r.uniform() < 0.6 else r.integers(6)
        ]
        st.deep.append(
            (z, r.uniform(10, 22), c * r.uniform(0.9, 1.2), r.uniform(4, 12), r.uniform(0, 70))
        )
    st.wood = [
        (
            r.uniform(0, 1),
            r.uniform(0, 0.7),
            r.uniform(0.15, 0.5),
            r.integers(5),
            r.uniform(0.6, 1.3),
        )
        for _ in range(190)
    ]
    return _byte(np.ones((W, W, 3)) * SKY[1])


def _part(z, start, n):
    i = np.arange(n) + int(start)
    return z[np.clip(i, 0, len(z) - 1)]


def _friend(sh, q, size, t, fear, k):
    """Two who went on; until they turn round."""
    q = q + 1j * size * 0.7 * fear * abs(np.sin(9 * t + k)) + 5 * np.sin(2.4 * t + k)
    P = lambda x, y: q + size * (x + 1j * y)
    sh.fill(
        loop(
            [P(-0.26, 0), P(-0.34, 0.9), P(-0.2, 1.42), P(0.2, 1.42), P(0.34, 0.9), P(0.26, 0)], 40
        ),
        DARK,
    )
    for m in (-1, 1):
        a = 0.12 * np.sin(5 * t + m) + 2.5 * fear * (1 + 0.1 * np.sin(17 * t + m))
        sh.line(
            [
                P(0.24 * m, 1.28),
                P(0.24 * m, 1.28) + size * 0.7 * np.exp(1j * (-np.pi / 2 + m * (0.12 + a))),
            ],
            0.16 * size,
            DARK,
        )
    sh.dot(P(0, 1.62), 0.22 * size, PALE)
    if fear > 0.3:
        for m in (-1, 1):
            sh.dot(P(0.08 * m, 1.68), 0.035 * size, DARK)
        sh.fill(oval(P(0, 1.54), 0.05 * size, 0.09 * size), DARK)
    hat = 1j * size * 0.6 * fear * abs(np.sin(7 * t + 2 * k))
    sh.fill(
        [
            P(-0.3, 1.74) + hat,
            P(0.3, 1.74) + hat,
            P(0.3, 1.82) + hat,
            P(0.19, 1.82) + hat,
            P(0.19, 2.2) + hat,
            P(-0.19, 2.2) + hat,
            P(-0.19, 1.82) + hat,
            P(-0.3, 1.82) + hat,
        ],
        DEEP[4],
    )


def _abyss(sh, t, to):
    """What looks back."""
    wake = float(np.clip((t - 3.2) / 0.8, 0, 1)) * (0.1 if (t % 4.1) < 0.16 else 1.0)
    grown = float(np.clip((t - 5.6) / 1.8, 0, 1))
    grown = grown * grown * (3 - 2 * grown)
    howl = float(np.clip((t - 8.4) / 0.4, 0, 1)) * (0.45 + 0.55 * _loud(t - 0.5))
    if howl > 0:
        m = oval(EYE - 135j - 30j * howl, 62 + 12 * np.sin(17 * t), 20 + 85 * howl)
        sh.fill(m, DEEP[5], 1, DEEP[3], 14)
        sh.fill(EYE - 135j - 30j * howl + 0.62 * (m - (EYE - 135j - 30j * howl)), SKY[4])
    for m in (-1, 1):
        q = EYE + 100 * m + 34j + 20j * howl
        h = 62 * wake * (1 + 0.25 * howl) + 1
        sh.dot(q, 74, PALE * 1.05, 1, h / 74, 0, DEEP[3], 13)
        if wake > 0.3:
            p = q + 26 * to
            sh.dot(p, 25, SKY[0], 1)
            sh.dot(p, 12, DARK)
        v = np.linspace(-1, 1, 20)
        sh.tape(
            q + 92 * v + 1j * (h + 14 + 26 * (1 - v * v) + 16 * m * v), 18 * (1.2 - v * v), DEEP[3]
        )
    for m in (-1, 1) if grown > 0.02 else ():
        for k in range(15):
            u = k / 14
            w = np.linspace(0, 1, 26)
            a = EYE + 5 * m - 1j * (62 + 34 * u)
            tip = (
                EYE
                + m * (285 - 90 * abs(u - 0.4)) * grown
                + 1j * (-120 * u + 60 * np.sin(1.9 * t + 1.6 * m) + 70 * howl)
            )
            mid = 0.5 * (a + tip) + 1j * (62 - 80 * u)
            z = (1 - w) ** 2 * a + 2 * w * (1 - w) * mid + w * w * tip
            z += 9j * w * np.sin(9 * w - 7 * t + k)
            sh.tape(z, np.linspace(20, 4, 26), (DEEP[2], DEEP[3], DEEP[0], DEEP[3] * 1.35)[k % 4])


def paint(sh, st, f, t):
    s = st.s
    c = st.Z(st.node[s.hero, f])
    loud = _loud(t)
    mouth = c - 95j

    def tremble(z):  # what he screams goes through everything
        d = z - mouth
        r = abs(d) + 1
        push = (5 + 21 * loud) * np.sin(r / 34 - 10 * t) * np.exp(-r / 620)
        return z + push * d / r

    air = Through(sh, tremble)
    lift = np.sin(np.linspace(0.15, np.pi - 0.15, 34))
    for z, w, ink, v, at in st.sky:
        for far in (0, 34):
            air.tape(_part(z, (at + v * t + far) % 90 - 32, 34), w * lift, ink, 0.95)
    fjord = [
        250 + 1j * (HORIZON + 8),
        420 + 1j * (HORIZON - 22),
        640 + 1j * (HORIZON + 12),
        860 + 1j * (HORIZON - 12),
        W + 40 + 1j * (HORIZON + 16),
    ]
    shore = curve(fjord, 40)
    air.fill([*shore, W + 40 - 40j, -40 - 40j, -40 + 1j * (HORIZON - 40)], DEEP[1])
    for z, w, ink, v, at in st.deep:
        q = np.roll(z[:-1], -int(at + v * t))[:34]
        q = np.where(
            q.imag > HORIZON - 26, q.real + 1j * (HORIZON - 26 - 0.12 * (q.imag - HORIZON)), q
        )
        air.tape(q, w * lift, ink, 0.95)
    air.tape(shore, np.full(40, 13), SKY[5])
    to = c - EYE
    _abyss(air, t, to / abs(to))
    # the bridge swings; its boards run to one point
    rail = st.Z(st.node[s.rail, f])
    near = curve(rail, 70)
    low = near - 1j * np.linspace(38, 330, 70)
    sh.fill([*low, W + 80 - 40j, -40 - 40j, -40 + 640j], WOOD[2])
    for v, a, long, ink, w in st.wood:
        u = np.linspace(a, min(1.0, a + long), 16)
        end = 1250 * v - 160 - 60j if v < 0.75 else W + 60 + 1j * (1900 * (v - 0.75) - 420)
        z = FAR - 60j + (end - FAR + 60j) * u**1.5
        i = np.clip((z.real - near[0].real) / (near[-1].real - near[0].real) * 69, 0, 69).astype(
            int
        )
        top = low[i].imag
        z = z.real + 1j * np.minimum(z.imag, top - 5) + 9j * np.sin(6 * u + 3 * t + 9 * v) * u
        sh.tape(z, w * np.linspace(5, 34, 16) * (0.6 + 0.4 * u), WOOD[ink], 0.95)
    late = np.clip((t - 8.4) / 0.5, 0, 1)
    _friend(sh, 92 + 545j + 0.4j * (near[8].imag - 610), 78, t, late, 0)
    _friend(sh, 172 + 510j + 0.4j * (near[12].imag - 580), 90, t, late, 1)
    for k, (depth, w) in enumerate(((0.95, 0.8), (0.48, 0.7), (0.0, 1.0))):
        z = near - 1j * depth * np.linspace(38, 330, 70)
        width = w * np.linspace(9, 54, 70)
        sh.tape(z, width + 7, DARK)
        for j, ink in ((-0.3, WOOD[1]), (0.02, SKY[1]), (0.3, WOOD[3])):
            sh.tape(z + 1j * j * width, 0.36 * width, ink if k == 2 else ink * 0.8)
    for i in (9, 24, 42, 63):
        w = np.interp(i, (0, 69), (9, 50))
        q = near[i] - 1j * np.interp(i, (0, 69), (38, 330))
        sh.line([near[i] + 0.4j * w, q], w + 6, DARK, 1, "butt")
        sh.line([near[i] + 0.4j * w - 0.1 * w, q - 0.1 * w], 0.55 * w, WOOD[1], 1, "butt")
    # he, who is made of the same waves
    sway = lambda y: 17 * np.sin(y / 88 + 2.6 * t) + 9 * loud * np.sin(y / 23 - 21 * t)
    B = lambda x, y: c + x + sway(y) + 1j * y
    side = [(62, -118), (118, -190), (104, -300), (140, -420), (178, -640)]
    robe = [B(x, y) for x, y in side] + [B(-x, y) for x, y in side[::-1]]
    sh.fill(loop(robe, 90), DARK)
    for k in range(17):
        u = k / 16 * 2 - 1
        z = curve(
            [B(48 * u, -128), B(98 * u, -200), B(86 * u, -310), B(120 * u, -430), B(155 * u, -640)],
            36,
        )
        sh.tape(z, np.linspace(7, 17, 36), (DEEP[1], DEEP[4], DEEP[2] * 0.8, WOOD[2])[k % 4], 0.95)
    calm = lambda y: 0.45 * sway(y)
    face = Through(sh, lambda z: z + calm((z - c).imag))
    _head(face, c, t, loud, (EYE - c) / abs(EYE - c))
    for m in (-1, 1):  # hands at his ears, against that noise
        cheek = B(118 * m, -62)
        arm = curve([B(118 * m, -205), B(176 * m, -190), B(150 * m, -125), cheek], 22)
        sh.tape(arm, np.linspace(74, 40, 22), DARK)
        for j, ink in enumerate((DEEP[2], DEEP[4], DEEP[1])):
            sh.tape(arm + 12 * (j - 1), np.linspace(17, 8, 22), ink)
        palm = loop(
            [
                cheek - 34j,
                cheek + 26 * m - 4j,
                cheek + 16 * m + 40j,
                cheek - 14 * m + 38j,
                cheek - 20 * m,
            ],
            30,
        )
        sh.fill(palm, PALE, 1, DARK, 6)
        for j in range(4):
            root = cheek + m * (17 - 11 * j) + 30j
            tip = cheek + m * (12 - 15 * j) + 1j * (88 + 9 * (j in (1, 2)) + 5 * np.sin(13 * t + j))
            sh.line([root, 0.5 * (root + tip) + 4 * m, tip], 19, DARK)
            sh.line([root, 0.5 * (root + tip) + 4 * m, tip], 12, PALE * (1.0 - 0.05 * j))
    # the moustache: from under his nose down over the mouth, and then away
    lip = c - 68j + calm(-68)
    ends = {}
    for m, line in zip((-1, 1), s.lash):
        z = st.Z(st.node[line, f])
        z = z + (lip - z[0]) * np.linspace(1, 0, 6) + 60j * loud * np.linspace(0, 1, 6) ** 2
        z[1] = lip + m * 74 - 46j + 0.15 * (z[1] - lip)
        z = curve([z[0] + 8 * m, lip + m * 34 - 14j, *z[1:]], 60)
        n = -1j * m * np.gradient(z) / (abs(np.gradient(z)) + 1e-6)  # downwards
        fat = np.interp(np.arange(60), (0, 9, 20, 38, 59), (34, 60, 54, 34, 5))
        sh.tape(z + 0.18 * n * fat, fat + 11, DARK)
        for j in range(15):
            u = j / 14 - 0.32
            q = z + n * u * fat + 2.5 * n * np.sin(np.arange(60) / 4 - 9 * t + j)
            sh.tape(q, np.linspace(9, 3, 60), (HAIR, HAIR2, HAIR * 0.65, WOOD[0], HAIR)[j % 5])
        ends[m] = z[-1]
    for j in range(-9, 10):  # it hangs over the lip like a curtain
        u = j / 9
        root = lip + 30 * u + 1j * (12 - 10 * u * u)
        tip = lip + 82 * u - 1j * (74 - 14 * abs(u) + 5 * np.sin(8 * t + j)) + 20j * loud
        z = curve([root, 0.5 * (root + tip) + 9 * u + 10j * abs(u), tip], 14)
        sh.tape(
            z,
            17 * np.sin(np.linspace(0.5, 2.8, 14)),
            (HAIR, HAIR * 0.65, HAIR2, HAIR, WOOD[0])[j % 5],
        )
    for joints, up, k in bobs(st, f):
        joints = joints + ends[(-1, 1)[k]] - joints[0]
        sh.line(joints, 7, DARK)
        q = joints[-1]
        X = lambda a, b: q + 42 * up * (b - 1j * a)
        if k:  # a hammer to philosophize with
            sh.line([X(0, 0.9), X(0, -0.7)], 15, WOOD[3])
            sh.fill([X(-1, -0.4), X(1, -0.4), X(1.05, -1.25), X(-1.05, -1.25)], DEEP[2], 1, DARK, 6)
        else:  # and the snake of what returns
            a = np.linspace(0, 2 * np.pi - 0.35, 50) - 1.7 * t
            ring = q + 40 * np.exp(1j * a)
            sh.line(ring, 21, DARK)
            sh.line(ring, 13, col("#8a9c3c"))
            sh.dot(ring[-1], 15, col("#8a9c3c"), 1, 0.8, a[-1] + np.pi / 2, DARK, 4)
            sh.dot(ring[-1] + 4, 4, SKY[5])


def finish():
    r = noise(3, 0.9).astype(np.float32)
    bare = np.clip(0.9 * (noise(5, 2.2, 14) - 1.7), 0, 0.55).astype(np.float32)[..., None]
    board = col("#b98d5a").astype(np.float32)  # it was painted on cardboard

    def treat(im):
        v = im.astype(np.float32) / 255
        return _byte((v + (board - v) * bare) * (1 + 0.06 * r[..., None]))

    return treat
