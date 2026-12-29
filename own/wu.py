"""Wu before a mirror which does not obey. Forty lanterns are double pendulums, and those in the glass begin as exact reflections; only
the law in the glass prefers one side, by a few parts in a hundred, as the weak force does. That is enough: chaos makes the
difference grow, the two worlds part, and in the end the reflection itself stops copying her. Painted like the
calendar posters of Shanghai, where she was at school."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

ROSE, CREAM, JADE, GOLD = col("#e9b9a6"), col("#fbeed8"), col("#4f9a86"), col("#d9a544")
RED, PLUM, INK, SKIN = col("#c8382f"), col("#54233a"), col("#2a1a1e"), col("#f8dcc4")
GLASS, HAIR, SILK = col("#bcd8d2"), col("#1d1519"), col("#27405e")
N = 38
MID = 540.0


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
    t = np.arange(T)[:, None] / 24
    x = np.concatenate(
        [np.linspace(56, 500, 12), np.linspace(76, 512, 11), np.linspace(50, 470, 15)]
    )
    y = np.concatenate([np.full(12, 1030.0), np.full(11, 962.0), np.full(15, 890.0)])
    y[23:] = np.where((x[23:] > 150) & (x[23:] < 420), 1040, y[23:])
    st.size = np.concatenate([np.full(12, 1.25), np.full(11, 1.35), np.full(15, 1.15)])
    top = np.repeat((x + 1j * y)[None], T, 0)
    a = np.stack([dice.uniform(1.2, 2.7, N), dice.uniform(1.2, 3.0, N)]) * dice.choice((-1, 1), N)
    w = dice.uniform(-3, 3, (2, N))
    kick = 5.0 * np.sin(2.9 * t + x / 70)
    left = dangle(top, a, (76, 70), w, g=9.0, drag=0.02, px=88, extra=kick)
    wrong = 0.35 + 5.0 * np.clip((t - 7) / 5, 0, 1)  # the preference of the glass
    right = dangle(top, a, (76, 70), w, g=9.0, drag=0.02, px=88, extra=kick + wrong)
    st.here = left
    st.there = 2 * MID - right.real + 1j * right.imag
    st.off = np.clip((t[:, 0] - 6.2) / 2.0, 0, 1)
    # the electrons: from the cobalt in her hand most fly against the spin; in the glass they go the wrong way
    m = 900
    st.born = np.sort(dice.uniform(1.5, max(T / 24, 1.5) + 0.1, m))
    c = dice.uniform(-1, 1, m)
    st.dir = np.where(dice.random(m) < (1 - 0.95 * c) / 2, c, -c)
    st.turn = dice.uniform(0.35, 1.0, m) * dice.choice((-1, 1), m)
    root = np.array([0.0, 0.0])
    st.ear = dangle(
        np.repeat((root + 0j)[None], T, 0),
        np.array([[0.3, -0.3], [0.4, -0.2]]),
        (14, 14),
        0.0,
        g=9.0,
        drag=0.06,
        px=26,
        extra=6 * np.sin(4 * t + np.array([0, 1])),
    )
    v = np.linspace(0, 1, W)[:, None, None]
    im = np.ones((W, W, 3)) * (ROSE * (1 - v) + CREAM * v)
    im[:, 540:] = im[:, 540:] * 0.35 + GLASS * 0.65
    sh = Sheet(_byte(im))
    for s in (0, 1):  # clouds in curls, on both sides alike
        for cx, cy, r in (
            (90, 640, 60),
            (180, 610, 46),
            (40, 560, 50),
            (470, 560, 52),
            (420, 600, 40),
            (500, 470, 46),
            (60, 380, 48),
            (130, 350, 34),
        ):
            q = (cx if not s else W - cx) + 1j * cy
            sh.fill(oval(q, r, 0.8 * r), CREAM, 0.75)
            a = np.linspace(0, 9, 40)
            sh.line(
                q
                + (0.88 * r * (1 - a / 10))
                * np.exp(1j * a * (1 if not s else -1))
                * (1 - 0.2 * abs(np.sin(a))),
                3.5,
                JADE,
                0.8,
            )
    return sh.image


def _lantern(sh, a, b, c, s, kind, glass):
    sh.line([a, b, c], 2.6, INK)
    d = (c - b) / max(abs(c - b), 1e-6)
    n = 1j * d
    tone = (RED, GOLD, JADE, PLUM)[kind % 4]
    tone = tone * 0.72 + GLASS * 0.28 if glass else tone
    q = c + 12 * s * d
    if kind % 3 == 0:
        z = loop(
            [
                q - 20 * s * d,
                q - 13 * s * d + 19 * s * n,
                q + 13 * s * d + 19 * s * n,
                q + 20 * s * d,
                q + 13 * s * d - 19 * s * n,
                q - 13 * s * d - 19 * s * n,
            ],
            26,
        )
    elif kind % 3 == 1:
        z = np.array(
            [
                q - 19 * s * d + 9 * s * n,
                q + 19 * s * n,
                q + 19 * s * d + 9 * s * n,
                q + 19 * s * d - 9 * s * n,
                q - 19 * s * n,
                q - 19 * s * d - 9 * s * n,
            ]
        )
    else:
        z = loop([q - 21 * s * d, q + 14 * s * n, q + 21 * s * d, q - 14 * s * n], 24)
    sh.fill(z, tone, 1, INK, 3.4)
    sh.line([q - 15 * s * d, q + 15 * s * d], 5 * s, CREAM, 0.75)
    for m in (-1, 1):
        sh.line([q - 14 * s * d + 7 * m * s * n, q + 14 * s * d + 7 * m * s * n], 2.4, GOLD)
    for u in (-20, 20):
        sh.line([q + u * s * d - 8 * s * n, q + u * s * d + 8 * s * n], 5, GOLD)
    for m in (-4, 0, 4):
        sh.line([q + 21 * s * d + m * s * n, q + 40 * s * d + 1.5 * m * s * n - 3j], 2.4, tone)


def _wu(sh, st, f, t, m):
    """m = 1 is she; m = -1 the one in the glass, who after a while has ideas of her own."""
    own = st.off[f] if m < 0 else 0.0
    q = MID - m * 262 + 330j
    late = 0.9 * own
    lean = 0.05 * np.sin(1.6 * (t - late)) * (1 - 2 * own)
    e = np.exp(1j * lean)
    P = lambda *v: np.array([q + (m * x + 1j * y).real + 1j * y for x, y in v])
    Q = lambda *v: q + e * (P(*v) - q)
    dim = (lambda c: c * 0.80 + GLASS * 0.20) if m < 0 else (lambda c: c)
    # a dress of dark silk with flowers
    z = loop(
        Q(
            (-138, -340),
            (-104, -160),
            (-122, -30),
            (-104, 62),
            (-34, 92),
            (34, 92),
            (104, 62),
            (122, -30),
            (104, -160),
            (138, -340),
        ),
        80,
    )
    sh.volume(z, dim(SILK), 0.6, dim(INK), dim(col("#7f9ab5")))
    g = np.random.default_rng(6)
    for _ in range(26):
        x, y = g.uniform(-88, 88), g.uniform(-320, 40)
        for i in range(5):
            sh.dot(
                Q((x + 9 * np.cos(1.2566 * i), y + 9 * np.sin(1.2566 * i)))[0],
                6,
                dim((ROSE, CREAM, RED)[int(x) % 3]),
            )
        sh.dot(Q((x, y))[0], 4, dim(GOLD))
    sh.fill(Q((-34, 82), (34, 82), (36, 124), (-36, 124)), dim(SKIN * 0.95))
    sh.fill(
        loop(Q((-42, 78), (-38, 112), (0, 96), (38, 112), (42, 78), (0, 70)), 30),
        dim(SILK),
        1,
        dim(GOLD),
        4,
    )
    sh.line(curve(Q((0, 84), (44, 56), (98, 10)), 12), 5, dim(GOLD))
    h = q + e * 192j
    wag = 0.10 * np.sin(1.9 * (t - late)) * (1 - own) + own * 0.17 * np.sin(5 * t)
    r = e * np.exp(1j * wag)
    H = lambda *v: h + r * np.array([m * x + 1j * y for x, y in v])
    sh.volume(
        loop(
            H((-80, -10), (-86, 50), (-50, 98), (10, 106), (66, 84), (86, 34), (80, -14), (0, -50)),
            60,
        ),
        dim(HAIR),
        0.8,
        dim(INK),
        dim(col("#5a5560")),
    )
    sh.volume(
        loop(H((92, -20), (122, 8), (108, 44), (76, 40), (66, 0)), 30),
        dim(HAIR),
        0.8,
        dim(INK),
        dim(col("#5a5560")),
    )
    face = loop(
        H((-66, 20), (-62, -34), (-36, -76), (0, -90), (36, -76), (62, -34), (66, 20), (0, 74)), 70
    )
    sh.volume(face, dim(SKIN), 0.30, dim(col("#e6a88c")), dim(CREAM))
    for s in (-1, 1):
        sh.glow(oval(H((40 * s, -26))[0], 20, 14), dim(col("#ee8f80")), 8, 0.7)
    sh.volume(
        loop(
            H(
                (-74, 0),
                (-78, 48),
                (-40, 88),
                (16, 92),
                (66, 66),
                (76, 6),
                (56, 36),
                (20, 52),
                (-28, 58),
                (-58, 34),
            ),
            60,
        ),
        dim(HAIR),
        0.8,
        dim(INK),
        dim(col("#5a5560")),
    )
    sh.line(curve(H((-48, 62), (-12, 80), (34, 72)), 14), 6, dim(col("#6a6470")), 0.8)
    look = (
        own * np.exp(1j * (np.pi if m > 0 else np.pi)) * 6
        if m < 0
        else (6 if t > 7.5 else 6 * np.sin(1.1 * t))
    )
    blink = abs(np.sin(1.3 * t + own)) < 0.05
    for s in (-1, 1):
        c = H((27 * s, 4))[0]
        sh.line(
            curve(H((27 * s - 17, 25 + 4 * own * s), (27 * s, 32), (27 * s + 17, 26)), 10),
            5,
            dim(HAIR),
        )
        if blink:
            sh.line(curve(H((27 * s - 15, 5), (27 * s, 0), (27 * s + 15, 6)), 8), 5, dim(HAIR))
            continue
        sh.fill(
            loop(
                H(
                    (27 * s - 17, 3),
                    (27 * s - 4, 14),
                    (27 * s + 11, 12),
                    (27 * s + 17, 5),
                    (27 * s, -6),
                ),
                24,
            ),
            dim(CREAM),
        )
        sh.dot(c + look + 3j, 8.5, dim(HAIR)), sh.dot(c + look + 3 + 6j, 2.6, CREAM)
        sh.line(
            curve(H((27 * s - 19, 3), (27 * s - 4, 15), (27 * s + 12, 13), (27 * s + 20, 7)), 14),
            5,
            dim(HAIR),
        )
    sh.line(curve(H((3, -10), (6, -27), (-4, -31)), 8), 3.5, dim(col("#d08f74")))
    mouth = H((-18, -51), (-6, -46), (0, -48), (6, -46), (18, -51), (0, -62))
    sh.fill(loop(mouth, 30), dim(RED))
    if own > 0.6 and int(t * 1.1) % 3 == 1:  # well!
        sh.fill(
            loop(H((-10, -54), (10, -54), (9, -78), (0, -84), (-9, -78)), 24),
            dim(col("#ef7f86")),
            1,
            dim(RED),
            3,
        )
        sh.line(H((0, -58), (0, -76)), 2.5, dim(RED))
    for i, s in enumerate((-1, 1)):  # jade at the ears
        p = H((68 * s, -22))[0] + st.ear[:, f, i]
        sh.line(p, 2.5, dim(GOLD)), sh.dot(p[2], 9, dim(JADE), 1, 1.3, 0, dim(INK), 2.5)
    # the arm, and the cobalt on her palm
    lift = 26 * np.sin(1.4 * (t - late))
    if own > 0.5:
        lift = 44 * np.sin(5.2 * t)
    w = q + m * (158) + 70j + 1j * lift
    a = curve([q + m * 112 + 40j, q + m * 178 - 44j, w], 20)
    sh.line(a, 46, dim(INK)), sh.line(a, 40, dim(SKIN)), sh.line(a[:8], 56, dim(SILK))
    sh.fill(
        loop([w - 32, w - 12 + 12j, w + 14 + 12j, w + 34, w + 10 - 15j, w - 14 - 15j], 26),
        dim(SKIN),
        1,
        dim(col("#c98b72")),
        3,
    )
    return w + 34j


def _cobalt(sh, st, f, t, p, m):
    way = 1  # the spin is turned over by the mirror, the electrons do not care
    age = t - st.born
    for i in np.where((age > 0) & (age < 0.9))[0]:
        u = age[i]
        v = way * st.dir[i] * (1 if m > 0 else -1)
        z = p + 330 * u * (np.sqrt(1 - 0.6 * v * v) * st.turn[i] + 1.5j * v)
        z2 = z - 26 * (np.sqrt(1 - 0.6 * v * v) * st.turn[i] + 1.5j * v)
        if (z.real < MID - 8) == (m > 0):
            sh.line([z2, z], 6, GOLD, 1 - u), sh.dot(z, 8, CREAM, 1 - 0.8 * u, 1, 0, RED, 2)
    sh.glow(oval(p, 30, 30), CREAM, 12, 0.9)
    a = 7 * t * m
    sh.dot(p, 17, col("#3f6fc0"), 1, 1, 0, INK, 3)
    for i in range(3):
        s = np.cos(a + 2.094 * i)
        if np.sin(a + 2.094 * i) > 0:
            sh.line(curve([p + 14j + 0 * s, p + 15 * s, p - 14j], 8), 3, CREAM)
    b = np.linspace(0.4, 5.4, 20) * m
    ring = p + 27 * np.cos(b + a) + 8j * np.sin(b + a)
    sh.line(ring, 3.5, RED)


def paint(sh, st, f, t):
    kinds = np.arange(N) * 5 % 7
    for z, glass in ((st.here[:, f], False), (st.there[:, f], True)):
        for k in range(N):
            if (z[2, k].real < MID - 14) != glass:
                _lantern(sh, *z[:, k], st.size[k], int(kinds[k]), glass)
    for m in (1, -1):
        p = _wu(sh, st, f, t, m)
        _cobalt(sh, st, f, t, p, m)
    # the frame of the glass
    for w, c in ((30, INK), (24, GOLD), (8, PLUM)):
        sh.line([MID + 0j, MID + 1080j], w, c)
    for y in range(30, 1080, 60):
        sh.dot(MID + 1j * y, 8, RED, 1, 1, 0, CREAM, 3)
    for r, c, w in ((12, PLUM, 26), (27, GOLD, 6), (36, CREAM, 6), (44, RED, 5)):
        z = np.array(
            [r + 1j * r, W - r + 1j * r, W - r + 1j * (W - r), r + 1j * (W - r), r + 1j * r]
        )
        for a in range(4):
            sh.line(z[a : a + 2], w, c)
    for sx in (0, 1):
        for sy in (0, 1):
            c = (W if sx else 0) + 1j * (W if sy else 0)
            i = (-1 if sx else 1) + 1j * (-1 if sy else 1)
            for r in (92, 66, 40):
                u = np.linspace(0, np.pi / 2, 14)
                sh.line(
                    c + r * (np.cos(u) * i.real + 1j * np.sin(u) * i.imag),
                    7,
                    (GOLD, RED, GOLD)[r % 3],
                )


def finish():
    y, x = np.mgrid[0:W, 0:W]
    dots = 0.018 * (np.sin(x * 2.1 + y * 0.9) * np.sin(y * 2.1 - x * 0.9))
    n = (1 + dots + 0.05 * noise(9, 60) + 0.02 * noise(8, 0.9)).astype(np.float32)[..., None]
    warm = np.array([1.0, 0.985, 0.93], np.float32)
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n * warm, 0, 1))
