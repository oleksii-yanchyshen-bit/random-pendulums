"""The Dean of St Patrick's as his own Gulliver. Eighty Lilliputians hold him down by eighty ropes, and he is about to sneeze. A rope pulls only
when it is taut; then whoever holds it goes up with it, legs and all, and comes down where he can. At the third sneeze the ropes
break. Engraved and coloured by hand, like the maps in the first edition, where the islands are put somewhere near Sumatra.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER, SEA, LAND = col("#3b2a1e"), col("#f0e4c6"), col("#a9c4bd"), col("#dcd59a")
RED, BLUE, YELLOW, SKIN = col("#c4553f"), col("#5a7fa0"), col("#e0b04a"), col("#f0cfae")
BLACK = col("#2d2a30")
N = 80
SNEEZE = (3.9, 7.9, 11.9)


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _sigh(t):
    """How far he is off the ground, from the breath to the sneeze."""
    y = 9 * np.sin(1.7 * t)
    for i, c in enumerate(SNEEZE):
        u = t - c
        y = (
            y
            + 26 * np.clip((u + 1.5) / 1.5, 0, 1) * (u < 0)
            + (u >= 0)
            * (150 + 34 * i)
            * np.exp(-3.1 * np.maximum(u, 0))
            * np.cos(7.5 * np.maximum(u, 0))
            * np.clip(np.maximum(u, 0) / 0.05, 0, 1)
        )
    return y


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    n = N
    st.grip = np.sort(dice.uniform(300, 1030, n))  # where the rope goes over him
    st.back = dice.random(n) < 0.28  # some have climbed up
    top = _top(st.grip)
    home = st.grip + dice.normal(0, 60, n) + 1j * dice.uniform(66, 262, n)
    st.floor = home.imag.copy()
    z, v = home.copy(), np.zeros(n, complex)
    long = abs(z + 26j - st.grip - 1j * top) * 1.03
    free = np.zeros(n, bool)
    st.z, st.free = np.zeros((T, n), complex), np.zeros((T, n), bool)
    sub = 24
    h = 1 / 24 / sub
    for f in range(T):
        st.z[f], st.free[f] = z, free
        for s in range(sub):
            t = f / 24 + s * h
            free = free | ((t > SNEEZE[2] + 0.10) & (np.arange(n) % 4 > 0))
            e = st.grip + 1j * (top + _sigh(t) * _part(st.grip)) - (z + 26j)
            d = np.maximum(abs(e), 1)
            pull = np.where(free, 0, np.maximum(d - long, 0) * 420) * e / d
            low = z.imag <= st.floor
            F = pull - 900j - 0.35 * v
            v = v + h * F
            hit = low & (v.imag < 0)
            v = np.where(hit, v.real * (1 - 7 * h) - 0.30j * v.imag * (v.imag < -80), v)
            v = np.where(low, v + h * 9 * (home.real - z.real), v)
            z = z + h * v
            z = np.where(z.imag < st.floor, z.real + 1j * st.floor, z)
            speed = abs(v)
            v = np.where(speed > 900, v * 900 / np.maximum(speed, 1), v)
    st.z += 0j
    hip = st.z + 11j
    hook = np.concatenate([hip - 3, hip + 3], 1)
    t = np.arange(T)[:, None] / 24
    st.leg = dangle(
        hook,
        dice.uniform(-0.3, 0.3, (2, 2 * n)),
        (13, 12),
        0.0,
        g=9.0,
        drag=0.10,
        px=40,
        extra=3 * np.sin(6 * t + np.arange(2 * n)),
    )
    st.hue = dice.integers(0, 4, n)
    st.hat = dice.integers(0, 3, n)
    root = np.array(
        [(-92, 60), (-104, 24), (-106, -14), (-98, -52), (92, 60), (104, 24), (106, -14), (98, -52)]
    )
    st.root = root[:, 0] + 1j * root[:, 1]
    head = 176 + 1j * (468 + _sigh(np.arange(T) / 24))
    st.wig = dangle(
        head[:, None] + st.root[None],
        dice.uniform(-0.2, 0.2, (2, 8)),
        (32, 30),
        0.0,
        g=9.0,
        drag=0.06,
        px=60,
    )
    im = np.ones((W, W, 3)) * PAPER * (1 + 0.04 * noise(3, 130) + 0.03 * noise(4, 16))[..., None]
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    _chart(sh, dice)
    return sh.image


def _part(x):
    """The head and the chest are thrown up most."""
    return np.interp(x, [150, 420, 800, 1080], [1.0, 1.0, 0.55, 0.25])


def _top(x):
    return np.interp(
        x, [220, 300, 380, 520, 640, 800, 1000, 1080], [470, 520, 560, 600, 560, 500, 470, 440]
    )


def _chart(sh, dice):
    """Above, the sea of the map: an island, rhumb lines, a whale, a rose of the winds and a border in degrees."""
    sh.fill([0 + 560j, W + 560j, W + 1080j, 1080j], SEA, 0.75)
    c = 880 + 890j
    for k in range(32):
        d = np.exp(1j * np.pi * k / 16)
        sh.line([c + 60 * d, c + 1300 * d], 1.3, INK, 0.35)
    for i in range(30):
        y = 580 + 17 * i
        for x in range(-1, 12):
            q = 100 * x + 50 * (i % 2) + 1j * y
            sh.line(curve([q, q + 13 + 5j, q + 26, q + 39 - 4j, q + 52], 10), 1.3, INK, 0.25)
    a = np.linspace(0, 2 * np.pi, 60)[:-1]
    isle = (
        330
        + 880j
        + (150 + 30 * np.sin(3 * a) + 18 * np.sin(7 * a + 1) + 9 * np.sin(13 * a))
        * (np.cos(a) + 0.62j * np.sin(a))
    )
    for r in (1.16, 1.11, 1.06):
        z = 330 + 880j + r * (isle - 330 - 880j)
        sh.line(np.append(z, z[0]), 1.6, INK, 0.5)
    sh.fill(isle, LAND, 1, INK, 4)
    for k in range(9):  # hills, trees and a town
        q = 250 + 46 * (k % 4) + 14 * (k // 4) + 1j * (850 + 34 * (k // 4))
        sh.line(curve([q, q + 14 + 22j, q + 28], 8), 2.5, INK), [
            sh.line(
                [q + 17 + 3 * i + (19 - 4 * i) * 1j, q + 19 + 3 * i + (5 - 1 * i) * 1j], 1.5, INK
            )
            for i in range(3)
        ]
    for k in range(5):
        q = 330 + 20 * k + 800j + 8j * (k % 2)
        sh.fill([q, q + 14, q + 14 + 20j, q + 7 + 32j, q + 20j], RED, 1, INK, 2)
    for k in range(16):  # the rose
        r = 78 if k % 4 == 0 else (58 if k % 2 == 0 else 38)
        d = np.exp(1j * np.pi * k / 8)
        sh.fill(
            [c, c + 15 * d * np.exp(0.6j), c + r * d], (RED, BLUE, YELLOW)[k % 3], 1, INK, 1.8
        ), sh.fill([c, c + 15 * d * np.exp(-0.6j), c + r * d], PAPER, 1, INK, 1.8)
    q = 620 + 780j  # a whale that has seen everything
    sh.fill(
        loop(
            [
                q - 80,
                q - 56 + 40j,
                q + 6 + 46j,
                q + 62 + 12j,
                q + 96 + 44j,
                q + 110 + 36j,
                q + 84 - 6j,
                q + 30 - 22j,
                q - 60 - 20j,
            ],
            50,
        ),
        BLUE,
        1,
        INK,
        3.5,
    ), sh.dot(q - 50 + 10j, 5, INK)
    for s in (-1, 0, 1):
        sh.line(curve([q - 24 + 44j, q - 24 + 18 * s + 76j, q - 24 + 40 * s + 66j], 10), 3.5, INK)
    for i in range(5):
        sh.line(
            curve([q - 74 + 14 * i - 5j, q - 60 + 14 * i - 13j, q - 48 + 14 * i - 14j], 6), 2, INK
        )
    z = [0 + 566j] + [40 * k + 1j * (560 + 9 * np.sin(1.7 * k)) for k in range(28)] + [W + 0j, 0j]
    sh.fill(z, LAND, 1, INK, 4)
    for _ in range(420):
        q = dice.uniform(0, W) + 1j * dice.uniform(20, 540)
        sh.line([q, q + dice.uniform(8, 22)], 1.4, INK, 0.35)
    for x0, x1, y0, y1 in ((0, W, 0, 16), (0, W, 1064, W), (0, 16, 0, W), (1064, W, 0, W)):
        sh.fill([x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1], PAPER)
    for k in range(27):
        if k % 2:
            for q, d in (
                (40 * k + 8j, 40),
                (40 * k + 1072j, 40),
                (8 + 40j * k, 40j),
                (1072 + 40j * k, 40j),
            ):
                sh.line([q, q + d], 10, INK, 1, "butt")


def _swift(sh, st, f, t):
    """A full face under a long grey wig, blue eyes under black brows, a double chin; bands and a black gown."""
    y = _sigh(t)
    X = lambda x: x + 1j * (_top(x) + y * _part(x))
    x = np.linspace(226, 1000, 30)
    low = 292 + 0.25 * y
    body = np.r_[X(x), 1000 + 1j * low, 226 + 1j * low]
    sh.fill(body, BLACK, 1, INK, 5)
    for i in range(15):  # hatching along the folds
        a = 300 + 48 * i
        sh.line(
            curve([X(a) - 12j, a + 16 + 0.5j * (_top(a) + y + low), a - 8 + 1j * (low + 14)], 12),
            2.2,
            PAPER,
            0.45,
        )
    sh.line(X(x) - 7j, 2.5, PAPER, 0.5)
    for k, x0 in enumerate((940, 1010)):  # shoes with buckles
        q = x0 + 1j * (low + 70 + 0.25 * y)
        sh.fill(
            loop(
                [
                    q - 60 - 66j,
                    q - 50 + 80j,
                    q - 6 + 150j + 20j * k,
                    q + 40 + 140j,
                    q + 34 + 20j,
                    q + 40 - 66j,
                ],
                40,
            ),
            INK,
            1,
            PAPER,
            3,
        ), sh.fill([q - 34 + 60j, q + 10 + 66j, q + 12 + 100j, q - 32 + 94j], YELLOW, 1, INK, 4)
    # an arm along his side
    z = curve([X(330) - 70j, 470 + 1j * (low + 86 + 0.5 * y), 640 + 1j * (low + 60 + 0.4 * y)], 16)
    sh.tape(z, np.linspace(96, 70, 16), PAPER), sh.tape(z, np.linspace(90, 64, 16), BLACK), sh.line(
        z[-2:], 62, PAPER
    )
    h = z[-1] + 26
    sh.fill(
        loop([h - 22 - 26j, h - 20 + 26j, h + 22 + 28j, h + 44, h + 20 - 28j], 26), SKIN, 1, INK, 4
    )
    for i in range(4):
        w = 8 * np.sin(5 * t + i) * (y > 20)
        sh.line([h + 26 + (22 - 14 * i) * 1j, h + 66 + (24 - 16 * i + w) * 1j], 14, INK), sh.line(
            [h + 26 + (22 - 14 * i) * 1j, h + 65 + (24 - 16 * i + w) * 1j], 8, SKIN
        )
    c = 176 + 1j * (468 + y)
    H = lambda *v: np.array([c + a + 1j * b for a, b in v])
    for a in (0, 1):
        sh.fill(
            H((22 + 52 * a, -86), (66 + 52 * a, -78), (70 + 56 * a, -168), (24 + 52 * a, -172)),
            PAPER,
            1,
            INK,
            4,
        )
    sh.fill(
        loop(
            H((-104, -40), (-116, 40), (-84, 112), (0, 142), (84, 112), (116, 40), (104, -40)), 60
        ),
        PAPER * 0.92,
        1,
        INK,
        5,
    )
    for k in range(8):
        z = curve(st.wig[:, f, k], 12)
        sh.tape(z, np.linspace(64, 46, 12), INK), sh.tape(z, np.linspace(56, 38, 12), PAPER * 0.92)
        for m in (0, 6, 11):
            a = np.linspace(0, 4.6, 14)
            sh.line(z[m] + (17 - 0.4 * m) * np.exp(1j * a) * np.linspace(1, 0.4, 14), 2.6, INK)
    sh.fill(
        loop(
            H(
                (-70, 50),
                (-76, -14),
                (-62, -66),
                (-30, -94),
                (30, -94),
                (62, -66),
                (76, -14),
                (70, 50),
                (36, 86),
                (-36, 86),
            ),
            70,
        ),
        SKIN,
        1,
        INK,
        5,
    )
    sh.line(curve(H((-46, -78), (0, -112), (46, -78)), 14), 4, INK)
    for i in range(5):
        for s in (-1, 1):
            z = curve(
                H(
                    ((4 + 14 * i) * s, 88 - 2 * i * i),
                    ((10 + 19 * i) * s, 118 - 4 * i),
                    ((22 + 19 * i) * s, 96 - 9 * i),
                ),
                12,
            )
            sh.line(z, 3, INK)
    u = max([np.clip(1 + (t - s) / 1.5, 0, 1) for s in SNEEZE if t < s <= t + 1.5], default=0)
    boom = max([np.exp(-3 * (t - s)) for s in SNEEZE if t >= s], default=0)
    for s in (-1, 1):
        e = c + 31 * s + 12j
        if boom > 0.25 or u > 0.55:
            sh.line(curve([e - 18 + 5j, e - 2j, e + 18 + 5j], 10), 5, INK)
            for i in range(3):
                sh.line([e + s * 17 + (4 - 5 * i) * 1j, e + s * 32 + (9 - 11 * i) * 1j], 2.8, INK)
        else:
            sh.fill(
                loop([e - 18, e - 4 + 11j, e + 6 + 11j, e + 18, e - 8j], 24), PAPER, 1, INK, 3.5
            ), sh.dot(e + 6 - 3j, 7, BLUE, 1, 1, 0, INK, 2.5), sh.dot(e + 6 - 3j, 3, INK)
        sh.tape(
            curve([e - 25 * s + (20 + 16 * u) * 1j, e + (33 + 12 * u) * 1j, e + 25 * s + 24j], 12),
            12 * np.sin(np.linspace(0.6, 2.6, 12)),
            INK,
        )
        sh.dot(c + 47 * s - 30j, 16, RED, 0.35 + 0.4 * u)
        sh.line(curve(H((25 * s, -22), (45 * s, -46), (36 * s, -66)), 10), 3.2, INK)
    sh.fill(
        loop(H((-7, 14), (-20 - 4 * u, -18), (0, -31), (20 + 4 * u, -18), (7, 14)), 26),
        RED,
        0.25 + 0.55 * u,
    ), sh.line(curve(H((-21, -14), (-16, -27), (0, -31), (16, -27), (21, -14)), 16), 4.5, INK)
    if boom > 0.15:
        sh.fill(oval(c - 56j, 20, 6 + 20 * boom), INK)
        for i in range(26):  # the gale
            a = 0.25 + 1.5 * ((0.618 * i) % 1)
            r = (1 - boom) * (420 + 300 * ((0.37 * i) % 1))
            z = c - 50j + (30 + r) * np.exp(1j * a)
            sh.dot(z, 9 * boom + 2, SEA, 1, 1, 0, INK, 2.5), sh.line(
                [z - 34 * boom * np.exp(1j * a), z - 12 * np.exp(1j * a)], 2.5, INK, boom
            )
    elif u > 0.2:
        sh.fill(oval(c - 58j, 9 + 8 * u, 5 + 13 * u), INK)
    else:
        sh.line(curve(H((-24, -54), (-8, -58), (8, -57), (26, -50)), 14), 5, INK), sh.line(
            curve(H((-12, -68), (0, -71), (12, -68)), 8), 3, INK
        )


def _folk(sh, st, f, t, k):
    q = st.z[f, k]
    c = (RED, BLUE, YELLOW, col("#7d9a6a"))[st.hue[k]]
    fly = q.imag > st.floor[k] + 6
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    for m in (0, 1):
        z = (
            st.leg[:, f, k + m * N]
            if fly
            else np.array(P((-3 + 6 * m, 11), (-5 + 10 * m, 5), (-7 + 14 * m, 0)))
        )
        sh.line(z, 6, INK), sh.line(z, 2.6, PAPER), sh.line([z[2], z[2] + (6 if m else -6)], 4, INK)
    sh.fill(P((-7, 26), (7, 26), (9, 8), (-9, 8)), c, 1, INK, 2.4)
    g = q + 30j
    if st.free[f, k]:
        for s in (-1, 1):
            sh.line([q + 24j, q + s * 15 + (30 + 6 * np.sin(17 * t + k)) * 1j], 4, INK)
    else:
        sh.line([q - 6 + 23j, g + 3], 4, INK), sh.line([q + 6 + 23j, g - 2], 4, INK)
    h = q + 34j - 5
    sh.dot(h, 6.5, SKIN, 1, 1, 0, INK, 2.2), sh.dot(h + 2 + 1j, 1.2, INK)
    if fly:
        sh.dot(h + 2 - 3j, 1.9, INK)
    if st.hat[k] == 0:
        sh.fill([h - 10 + 4j, h + 10 + 4j, h + 12j], INK)
    elif st.hat[k] == 1:
        sh.fill([h - 6 + 5j, h + 6 + 5j, h + 4 + 16j, h - 4 + 16j], c, 1, INK, 2)
    else:
        sh.line([h - 6 + 5j, h + 7 + 5j], 5, INK), sh.line([h + 5 + 6j, h + 10 + 17j], 3, RED)


def paint(sh, st, f, t):
    _swift(sh, st, f, t)
    y = _sigh(t)
    for k in np.argsort(-st.floor):
        x = st.grip[k]
        top = x + 1j * (_top(x) + y * _part(x))
        q = st.z[f, k] + 30j
        if not st.free[f, k]:
            sag = max(0.0, 40 - 0.2 * abs(top - q)) * (y < 15)
            z = curve([top, 0.5 * (top + q) - 1j * sag, q], 8)
            sh.line(z, 4.5, INK), sh.line(z, 2, YELLOW), sh.line([top, top + 14 - 4j], 4, INK)
        elif t < SNEEZE[2] + 1.4:  # what is left of the rope
            z = curve([q, q + 14 + 30j * np.sin(9 * t + k), q + 30 + 10j], 8)
            sh.line(z, 3.5, INK)
        _folk(sh, st, f, t, k)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.03 * noise(9, 8)).astype(np.float32)[..., None]
    y, x = np.mgrid[0:W, 0:W]
    fold = 1 - 0.07 * np.exp(-(((x - 540) / 5.0) ** 2)) - 0.05 * np.exp(-(((y - 540) / 5.0) ** 2))
    n = n * fold.astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
