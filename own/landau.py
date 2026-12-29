"""Cats are known to be a liquid. Landau explained what a liquid does when it is cooled enough: it loses all friction, creeps up the wall of its
glass, over the rim, and drips from the bottom until the glass is empty. So he turns the tap, and sixty cats, who had been
lying in a heap, flow out of the jar he is trying to keep them in. Tails and paws are double pendulums. Drawn
in the manner of Heorhii Narbut's alphabet: a blue night, clouds in curls, a baroque tower."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

NIGHT, BLUE, SKY, CREAM = col("#16213d"), col("#2b4a7c"), col("#7fa3c4"), col("#f4ead2")
INK, RED, GOLD, GREEN = col("#0f1220"), col("#c23b2c"), col("#dda63a"), col("#4d7a5a")
SKIN, GREY = col("#f1cda6"), col("#8b93a0")
COATS = (col("#e08a3c"), INK * 1.6, CREAM, GREY, col("#b8663a"))
N, R = 64, 33.0
L, RT, B, TOP = 96.0, 586.0, 480.0, 930.0  # the glass
BL, BR, BB = 60.0, 622.0, 92.0  # the bowl under it
COLD, EVERY = 3.4, 0.165


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _path(side):
    """The way of the film: up the wall, over the rim, down outside and under the bottom."""
    x0, x1, out = (L + R - 6, L - 24, -1) if side < 0 else (RT - R + 6, RT + 24, 1)
    rim = TOP + 24
    c = 0.5 * (x0 + x1)
    a = np.linspace(0, np.pi, 14)
    over = c - out * 0.5 * abs(x1 - x0) * np.cos(a) + 1j * (rim + 26 * np.sin(a))
    a = np.linspace(0, np.pi / 2, 8)
    turn = x1 - out * 34 * (1 - np.cos(a)) + 1j * (B - 8 - 34 * np.sin(a))
    drip = 341 + 62 * out
    z = np.concatenate([[x0 + 1j * (B + 60)], over, turn, [drip + 1j * (B - 42)]])
    s = np.concatenate([[0], np.cumsum(abs(np.diff(z)))])
    return z, s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    way = {m: _path(m) for m in (-1, 1)}
    k = np.arange(N)
    z = L + 45 + (RT - L - 90) * ((k * 0.618) % 1) + 1j * (B + 50 + 6.2 * k)
    v = np.zeros(N, complex)
    state, s = np.zeros(N, int), np.zeros(N)  # in the glass, in the film, falling, in the bowl
    side = np.zeros(N, int)
    pace = np.zeros(N)
    st.z, st.v, st.state = (
        np.zeros((T, N), complex),
        np.zeros((T, N), complex),
        np.zeros((T, N), int),
    )
    st.spin = np.zeros((T, N))
    spin, turn = dice.uniform(-0.5, 0.5, N), np.zeros(N)
    due, last = COLD + 0.5, -1
    sub, h = 8, 1 / 24 / 8
    for f in range(T):
        t = f / 24
        st.z[f], st.v[f], st.state[f], st.spin[f] = z, v, state, spin
        if t > due and (state == 0).any():
            w = np.where(state == 0)[0]
            last = -last  # the one who lies nearest to the wall is next
            wall = L if last < 0 else RT
            i = w[np.argmin(abs(z[w].real - wall) + 0.25 * abs(z[w].imag - B))]
            state[i], side[i], pace[i] = 1, last, 60
            p, q = way[last]
            s[i] = max(z[i].imag - (B + 60), 0)
            due += EVERY * (1.6 if t < 6 else 1.0)
        for _ in range(sub):
            free = state != 1
            F = np.where(free, -900j, 0) + 0j
            d = z[:, None] - z[None]
            r = abs(d) + 1e3 * np.eye(N)
            same = (state[:, None] == state[None]) | (state[:, None] >= 2) & (state[None] >= 2)
            push = np.where(same & free[:, None] & free[None], np.maximum(2 * R - 7 - r, 0), 0)
            F += (520 * push * d / r).sum(1)
            stick = 4.5 if t < COLD else 0.7
            F -= stick * v * free
            if t < COLD:  # he stirs them, and they do not like it
                F += (
                    (state == 0)
                    * 900
                    * np.exp(1j * (5.0 * t + z.real / 60))
                    * (np.sin(1.3 * t) > -0.2)
                )
            else:  # cold: they go round without rubbing
                c = 341 + 1j * (B + 120)
                F += (state == 0) * 560 * 1j * (z - c) / (abs(z - c) + 60)
            x, y = z.real, z.imag
            for lo, hi, base, on in (
                (L + R, RT - R, B + R, state == 0),
                (BL + R + 8, BR - R - 8, BB + R, state >= 2),
            ):
                F += (
                    on
                    * (1400 * np.maximum(lo - x, 0) - 1400 * np.maximum(x - hi, 0))
                    * ((state == 0) | (y < 230))
                )
                F += on * 1400j * np.maximum(base - y, 0)
            v = np.where(free, v + h * F, v)
            v = v * np.minimum(1, 900 / np.maximum(abs(v), 1))
            z = np.where(free, z + h * v, z)
            m = state == 1
            pace = np.where(m, np.minimum(pace + 900 * h, 470), pace)
            s = s + m * pace * h
            spin = spin + h * turn
        turn = (
            0.90 * turn
            + np.where(state == 1, 0, 0.10 * dice.normal(0, 3, N))
            - 0.15 * np.where(state >= 3, spin, 0)
        )
        for i in np.where(state == 1)[0]:
            p, q = way[side[i]]
            new = np.interp(s[i], q, p.real) + 1j * np.interp(s[i], q, p.imag)
            v[i], z[i] = (new - z[i]) * 24, z[i] + 0.75 * (new - z[i])
            if s[i] >= q[-1]:
                state[i], v[i] = 2, dice.normal(0, 50) - 60j
        state = np.where((state == 2) & (z.imag < 210), 3, state)
    lean = np.where(st.state == 1, 0, st.spin)
    d = np.where(st.state == 1, st.v / np.maximum(abs(st.v), 1e-6), np.exp(1j * lean))
    for f in range(1, T):  # nobody turns round at once
        e = 0.72 * d[f - 1] + 0.28 * d[f]
        d[f] = e / np.maximum(abs(e), 1e-6)
    st.d = d
    back = st.z - 25 * d
    b = np.stack([dice.uniform(-2.4, 2.4, N), dice.uniform(-2.8, 2.8, N)])
    t = np.arange(T)[:, None] / 24
    st.tail = dangle(
        back,
        b,
        (27, 25),
        dice.uniform(-3, 3, b.shape),
        g=7.0,
        drag=0.05,
        px=60,
        extra=8 * np.sin(3.4 * t + k),
    )
    hook = np.concatenate([st.z + 13 * d - 14j, st.z - 13 * d - 14j], 1)
    b = np.stack([dice.uniform(-0.6, 0.6, 2 * N), dice.uniform(-0.9, 0.9, 2 * N)])
    st.paw = dangle(hook, b, (13, 12), 0.0, g=9.0, drag=0.06, px=34)
    st.coat = dice.permutation(N) % 5
    root = (
        838
        + 640j
        + np.array([-88 + 60j, -66 + 92j, -38 + 112j, -4 + 122j, 30 + 118j, 62 + 100j, 86 + 70j])
    )
    b = np.stack(
        [
            np.array([-2.0, -2.4, -2.8, -3.3, -3.7, -4.1, -4.5]),
            np.array([-1.5, -1.9, -2.3, -3.6, -4.1, -4.6, -5.0]),
        ]
    )
    lift = -13j + 5 * np.sin(1.7 * t + np.arange(7) / 2)
    st.hair = dangle(
        np.repeat(root[None], T, 0), b, (50, 44), 0.0, g=7.0, drag=0.35, px=80, extra=lift
    )
    # the night after Narbut
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT))
    for i in range(70):
        q = dice.uniform(20, 1060) + 1j * dice.uniform(420, 1060)
        r = dice.uniform(3, 9)
        sh.fill(
            q + r * np.where(np.arange(8) % 2, 0.32, 1) * np.exp(1j * np.pi * np.arange(8) / 4),
            CREAM if i % 3 else GOLD,
        )
    # a tower with pear-shaped domes
    for x, s in ((930, 1.0), (1020, 0.72), (846, 0.72)):
        q = x + 300j
        sh.fill(q + s * np.array([-44, 44, 44 + 410j, -44 + 410j]), CREAM, 1, INK, 4)
        sh.fill(q + s * np.array([6, 44, 44 + 410j, 6 + 410j]), SKY)
        sh.fill(
            loop(
                q
                + s
                * np.array(
                    [
                        -56 + 410j,
                        -66 + 452j,
                        -26 + 500j,
                        -14 + 530j,
                        14 + 530j,
                        26 + 500j,
                        66 + 452j,
                        56 + 410j,
                    ]
                ),
                40,
            ),
            GREEN,
            1,
            INK,
            4,
        )
        sh.fill(
            loop(q + s * np.array([-18 + 530j, -28 + 552j, 0 + 590j, 28 + 552j, 18 + 530j]), 30),
            GOLD,
            1,
            INK,
            4,
        )
        sh.line([q + s * 588j, q + s * 632j], 5, GOLD), sh.line(
            [q + s * (-11 + 614j), q + s * (11 + 614j)], 5, GOLD
        )
    for x, y, r, m in (
        (60, 300, 74, 1),
        (190, 270, 58, -1),
        (640, 330, 70, 1),
        (740, 300, 52, -1),
        (1040, 330, 76, -1),
        (930, 292, 54, 1),
        (400, 280, 64, 1),
        (520, 300, 50, -1),
    ):
        q = x + 1j * y
        sh.fill(oval(q, 1.25 * r, 0.8 * r), BLUE, 1, INK, 4)
        a = np.linspace(0, 10, 50)
        sh.line(q + (r * (1 - a / 10.5)) * (np.cos(a) * m + 0.72j * np.sin(a)), 6, SKY)
    sh.fill([0, W, W + 250j, 0 + 250j], BLUE), sh.line([0 + 250j, W + 250j], 6, INK)
    for i in range(16):  # an ornament of leaves along the sill
        q = 34 + 68 * i + 226j
        for m in (-1, 1):
            sh.fill(loop([q, q + 14 * m + 11j, q + 32 * m + 2j, q + 14 * m - 6j], 16), SKY)
        sh.dot(q, 5, GOLD)
    for x in (L - 2, RT + 2):  # chains from which the glass hangs
        for y in np.arange(TOP + 10, 1090, 26):
            sh.line(oval(x + 1j * y, 6, 12), 4, GOLD)
    sh.fill([L + 1j * B, RT + 1j * B, RT + 1j * TOP, L + 1j * TOP], SKY, 0.30)
    return sh.image


def _cat(sh, st, f, t, k):
    q, d, state = st.z[f, k], st.d[f, k], st.state[f, k]
    c = COATS[st.coat[k]]
    n = 1j * d if d.real >= 0 else -1j * d
    fast = min(abs(st.v[f, k]) / 470, 1.0) if state in (1, 2) else 0.0
    a, b = 31 * (1 + 0.55 * fast), 23 * (1 - 0.32 * fast)
    tail = curve(st.tail[:, f, k], 12)
    sh.tape(tail, np.linspace(14, 9, 12), INK), sh.tape(tail, np.linspace(8, 4, 12), c)
    for i in (0, 1):
        p = curve(st.paw[:, f, i * N + k], 8)
        sh.line(p, 13, INK), sh.line(p, 7, c), sh.dot(p[-1], 5, CREAM)
    sh.fill(
        loop(
            [
                q - a * d,
                q - 0.55 * a * d + b * n,
                q + 0.5 * a * d + 0.9 * b * n,
                q + a * d,
                q + 0.5 * a * d - 0.8 * b * n,
                q - 0.6 * a * d - 0.9 * b * n,
            ],
            32,
        ),
        c,
        1,
        INK,
        4.5,
    )
    light = st.coat[k] in (2,)
    mark = RED if light else (GOLD if st.coat[k] == 1 else INK)
    if k % 3 != 1:
        for i in (-1, 0, 1):
            sh.line(
                [q + (-8 + 11 * i) * d + 0.80 * b * n, q + (-6 + 11 * i) * d + 0.15 * b * n],
                4,
                mark,
            )
    else:
        sh.line(curve([q - 14 * d - 4 * n, q + 2 * n, q + 6 * d - 7 * n], 8), 4, mark)
    h = q + (a - 3) * d + 9 * n
    u = 1j if state != 1 else n  # the head keeps upright if it can
    r = u / 1j
    for m in (-1, 1):
        sh.fill(
            [h + r * (19 * m + 4j), h + r * (18 * m + 25j), h + r * (4 * m + 15j)], c, 1, INK, 4
        )
    sh.fill(
        loop(
            [
                h - 21 * r,
                h + r * (-13 + 15j),
                h + r * (13 + 15j),
                h + 21 * r,
                h + r * (11 - 14j),
                h + r * (-11 - 14j),
            ],
            30,
        ),
        c,
        1,
        INK,
        4,
    )
    eye = CREAM if c is not CREAM else GOLD
    asleep = f / 24 < COLD and k % 3 and abs(st.v[f, k]) < 120
    for m in (-1, 1):
        e = h + r * (8.5 * m + 2j)
        if asleep:
            sh.line(
                curve([e - 5 * r, e - 3j * r, e + 5 * r], 6), 3, INK if st.coat[k] != 1 else CREAM
            )
        else:
            sh.dot(e, 5.5, eye, 1, 1, 0, INK, 2.2), sh.dot(
                e + 1.5 * np.exp(1j * (t + k)), 2.4 if state < 2 else 3.6, INK
            )
    sh.dot(h - 5j * r, 3, RED)
    for m in (-1, 1):
        sh.line(
            [h + r * (9 * m - 6j), h + r * (25 * m - 4j)], 1.8, INK if st.coat[k] != 1 else CREAM
        ), sh.line(
            [h + r * (9 * m - 8j), h + r * (24 * m - 11j)], 1.8, INK if st.coat[k] != 1 else CREAM
        )


def _landau(sh, st, f, t):
    """A thin face under a great quiff, thick brows, large dark eyes, a long nose, always about to say something sharp."""
    q = 838 + 640j + 4j * np.sin(1.4 * t)
    move = q - (838 + 640j)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(
        loop(
            P(
                (-150, -640),
                (-162, -330),
                (-134, -206),
                (-52, -168),
                (52, -168),
                (134, -206),
                (162, -330),
                (170, -640),
            ),
            60,
        ),
        INK,
        1,
        SKY,
        4,
    )
    sh.fill(P((-46, -166), (46, -166), (0, -330)), CREAM), sh.fill(
        P((-14, -176), (14, -176), (20, -320), (0, -346), (-20, -320)), RED, 1, INK, 4
    )
    for s in (-1, 1):
        sh.fill(
            P((44 * s, -164), (88 * s, -186), (62 * s, -290), (2 * s, -372)), INK * 1.8, 1, SKY, 3
        )
    sh.fill(P((-40, -96), (40, -96), (46, -172), (0, -204), (-46, -172)), SKIN * 0.86, 1, INK, 4)
    for s in (-1, 1):
        sh.fill(
            loop(P((90 * s, 20), (116 * s, 30), (114 * s, -26), (94 * s, -50)), 24), SKIN, 1, INK, 5
        )
    face = loop(
        P(
            (-92, 66),
            (-94, -8),
            (-78, -74),
            (-40, -138),
            (0, -152),
            (40, -138),
            (78, -74),
            (94, -8),
            (92, 66),
            (52, 126),
            (-52, 126),
        ),
        70,
    )
    sh.fill(face, SKIN, 1, INK, 6)
    for i in range(7):  # shading in a few even strokes, as Narbut did
        sh.line(P((58 + 4.5 * i, -84 + 13 * i), (76 + 2 * i, -66 + 13 * i)), 3, INK, 0.85)
    cats = st.z[f][st.state[f] == 1]
    see = (cats[np.argmax(cats.imag)] if len(cats) else 341 + 600j) - q
    see = see / abs(see)
    cross = np.clip((t - COLD - 0.6) / 1.2, 0, 1)
    for s in (-1, 1):
        e = q + 41 * s + 8j
        sh.fill(
            loop([e - 27, e - 12 + 17j, e + 12 + 17j, e + 27, e + 11 - 14j, e - 11 - 14j], 34),
            CREAM,
            1,
            INK,
            5,
        )
        sh.dot(e + 9 * see.real + 5j * see.imag, 11, INK), sh.dot(
            e + 9 * see.real + 5j * see.imag + 3 + 4j, 3.2, CREAM
        )
        w = P((14 * s, 34 + 8 * cross), (42 * s, 50 + 8 * cross), (80 * s, 32 + 4 * cross))
        sh.tape(curve(w, 16), 19 * np.sin(np.linspace(0.7, 2.9, 16)) + 3, INK)
        sh.line(curve([e - 18 - 21j, e - 27j, e + 18 - 20j], 8), 3, INK)
        sh.line(curve(P((26 * s, -46), (48 * s, -74), (44 * s, -102)), 10), 4, INK)
    sh.line(curve(P((-6, 26), (-20, -30), (-28, -52), (-10, -62), (14, -56)), 18), 6, INK), sh.line(
        curve(P((16, -44), (22, -52), (15, -58)), 8), 4, INK
    )
    m = 9 * cross * abs(np.sin(6 * t))
    sh.fill(
        loop(P((-34, -96), (-8, -90), (8, -93), (36, -90), (10, -104 - m), (-10, -104 - m)), 30),
        RED,
        1,
        INK,
        4,
    )
    for y in (84, 97):
        sh.line(curve(P((-34, y), (0, y + 5), (34, y)), 8), 3, INK)
    sh.fill(
        loop(
            P(
                (-98, 40),
                (-112, 96),
                (-80, 142),
                (-6, 162),
                (74, 146),
                (110, 98),
                (98, 40),
                (84, 86),
                (50, 116),
                (-10, 108),
                (-56, 116),
                (-84, 86),
            ),
            70,
        ),
        INK,
    )
    for i in range(7):
        z = curve(st.hair[:, f, i] + move, 18)
        sh.tape(z, np.linspace(62, 9, 18), INK)
        sh.line(z[1:15] + 4, 4, (GREY, SKY)[i % 2]), sh.line(z[2:13] - 9, 3, GREY)
    # the left hand keeps the lid on the glass, the right one is on the tap
    lid = (
        341
        + 1j * (TOP + 62 + (30 * abs(np.sin(7 * t)) if t > COLD + 1 else 0))
        + (9 * np.sin(11 * t) if t > COLD + 1 else 0)
    )
    z = curve([q - 118 - 238j, q - 210 - 60j, lid + 150 + 26j], 20)
    sh.line(z, 50, SKY), sh.line(z, 43, INK), sh.line(z[-4:], 41, CREAM)
    sh.line([lid - 176, lid + 176], 26, INK), sh.line([lid - 172, lid + 172], 17, GOLD), sh.dot(
        lid + 22j, 17, RED, 1, 1, 0, INK, 5
    )
    for i in range(4):
        sh.line([lid + 118 + 15 * i + 24j, lid + 108 + 15 * i + 2j], 15, INK), sh.line(
            [lid + 118 + 15 * i + 24j, lid + 108 + 15 * i + 2j], 9, SKIN
        )
    sh.dot(lid + 148 + 27j, 21, SKIN, 1, 0.8, 0, INK, 4)


def _tap(sh, t):
    """The pipe that brings the cold, and a glass tube in which the red goes down."""
    q = 724 + 330j
    a = 4.5 * np.clip((t - 1.6) / 1.8, 0, 1)
    sh.line([BR - 6 + 330j, W + 330j], 40, INK), sh.line([BR - 6 + 330j, W + 330j], 29, GOLD)
    for i in range(4):
        d = np.exp(1j * (a + i * np.pi / 2))
        sh.line([q + 42j, q + 42j + 38 * d], 15, INK), sh.line(
            [q + 42j, q + 42j + 36 * d], 8, RED
        ), sh.dot(q + 42j + 40 * d, 9, RED, 1, 1, 0, INK, 4)
    h = 742 + 350j + 26 * np.exp(1j * (a + 0.5))
    z = curve([838 + 118 + 390j, 838 + 60 + 270j, h + 30 + 8j], 16)
    sh.line(z, 48, SKY), sh.line(z, 41, INK), sh.line(z[-3:], 39, CREAM), sh.dot(
        h + 12 + 8j, 21, SKIN, 1, 1, 0, INK, 4
    )
    for i in range(3):
        sh.line([h + 10 + (14 * i - 6) * 1j, h - 14 + (12 * i - 4) * 1j], 13, INK), sh.line(
            [h + 10 + (14 * i - 6) * 1j, h - 13 + (12 * i - 4) * 1j], 7, SKIN
        )
    warm = 1 - np.clip((t - 1.6) / 2.2, 0, 1)
    p = 34 + 520j
    sh.line([p, p + 330j], 30, INK), sh.line([p, p + 330j], 21, CREAM), sh.line(
        [p, p + 1j * (34 + 270 * warm)], 11, RED
    ), sh.dot(p, 23, RED, 1, 1, 0, INK, 5)
    for i in range(9):
        sh.line(
            [p + 15 + 1j * (50 + 32 * i), p + (30 if i % 2 else 24) + 1j * (50 + 32 * i)], 4, CREAM
        )


def paint(sh, st, f, t):
    s = st.state[f]
    sh.fill(
        loop(
            [
                BL - 26 + 236j,
                BL + 1j * (BB + 40),
                BL + 110 + 1j * (BB - 22),
                BR - 110 + 1j * (BB - 22),
                BR + 1j * (BB + 40),
                BR + 26 + 236j,
            ],
            60,
        ),
        NIGHT,
        1,
        INK,
        7,
    )
    for k in np.where(s == 0)[0][np.argsort(-st.z[f, s == 0].imag)]:
        _cat(sh, st, f, t, int(k))
    _landau(sh, st, f, t), _tap(sh, t)
    # the glass itself
    for x in (L - 4, RT + 4):
        sh.line([x + 1j * (B - 6), x + 1j * (TOP + 10)], 13, INK), sh.line(
            [x + 1j * (B - 6), x + 1j * (TOP + 10)], 7, CREAM
        )
    sh.line([L - 10 + 1j * (B - 8), RT + 10 + 1j * (B - 8)], 20, INK), sh.line(
        [L - 6 + 1j * (B - 8), RT + 6 + 1j * (B - 8)], 11, CREAM
    )
    sh.line([L + 30 + 1j * (B + 60), L + 30 + 1j * (TOP - 60)], 7, CREAM, 0.6), sh.line(
        [L + 46 + 1j * (B + 190), L + 46 + 1j * (TOP - 110)], 4, CREAM, 0.5
    )
    if t > 2.4:  # frost
        for i in range(12):
            q = L + 24 + (RT - L - 48) * ((i * 0.618) % 1) + 1j * (TOP - 30 - 90 * ((i * 0.37) % 1))
            r = 13 * np.clip((t - 2.4 - 0.1 * i) / 0.8, 0, 1)
            for j in range(3):
                d = r * np.exp(1j * (np.pi * j / 3 + i))
                sh.line([q - d, q + d], 3, CREAM, 0.9)
    for k in np.where(s == 1)[0]:
        _cat(sh, st, f, t, int(k))
    for k in np.where(s >= 2)[0]:
        _cat(sh, st, f, t, int(k))
    # the front of the bowl
    front = curve([BL - 26 + 196j, BL + 60 + 140j, 341 + 122j, BR - 60 + 140j, BR + 26 + 196j], 40)
    low = curve(
        [
            BR + 1j * (BB + 30),
            BR - 120 + 1j * (BB - 40),
            341 + 1j * (BB - 52),
            BL + 120 + 1j * (BB - 40),
            BL + 1j * (BB + 30),
        ],
        40,
    )
    sh.fill(np.concatenate([front, low]), CREAM, 1, INK, 7)
    for i in range(9):  # painted pottery
        q = 90 + 63 * i + 1j * (96 + 0.00026 * (90 + 63 * i - 341) ** 2)
        for m in range(5):
            d = np.exp(1j * (np.pi * (m + 0.5) / 5))
            sh.fill(
                loop([q, q + 13 * d + 5j * d, q + 26 * d, q + 13 * d - 5j * d], 14),
                (RED, BLUE, GREEN)[i % 3],
            )
        sh.dot(q, 6, GOLD, 1, 1, 0, INK, 2)


def finish():
    n = (1 + 0.035 * noise(8, 0.9) + 0.025 * noise(9, 12)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
