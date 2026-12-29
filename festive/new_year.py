"""A clock whose hands are a double pendulum. Nobody can say when it will be midnight, and it is midnight again and again:
each time the end of the long hand sweeps past the twelve, forty glasses on double pendulums go up, corks
fly, and rockets burst into sparks that swing on their own threads. A poster of 1910 on black."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from festive.base import dice_of, motion  # noqa: F401
from oscillators import dangle, hang, swarm
from painting import W, col

BLACK, CREAM, GOLD, RED = col("#0d0b10"), col("#fff3d6"), col("#ffbf2e"), col("#ef3b24")
GREEN, BLUE, PINK, ORANGE = col("#1fa86a"), col("#2b7bd6"), col("#ff7fa6"), col("#ff8a1f")
SUITS = (RED, GREEN, BLUE, ORANGE, PINK, GOLD)
DIAL, R = 540 + 640j, 268
L1, L2 = 128.0, 112.0
FOLK = 22


def _hands(T, dice):
    """The heavier they are thrown the more midnights there will be; take a night with enough of them."""
    best = None
    for _ in range(12):
        a = np.array([[dice.uniform(2.2, 3.1) * dice.choice((-1, 1))], [dice.uniform(2.0, 3.6)]])
        w = np.array([[dice.uniform(4, 7) * dice.choice((-1, 1))], [dice.uniform(-6, 6)]])
        s = swarm(T, a, w, (L1 / 100, L2 / 100), 7.5, 0.004, 0.8)
        z = np.array(hang(np.zeros((T, 1)), s, L1, L2))[:, :, 0]
        end = z[1]
        turn = np.angle(end / 1j)
        cross = (
            np.where(
                (np.sign(turn[1:]) != np.sign(turn[:-1]))
                & (end[1:].imag > 90)
                & (abs(turn[1:]) < 1)
            )[0]
            + 1
        )
        hits = []
        for f in cross:
            if not hits or f - hits[-1] > 22:
                hits.append(int(f))
        if best is None or abs(len(hits) - 6) < abs(len(best[1]) - 6):
            best = z, hits
    return best


def ground(st):
    T, dice = st.T, dice_of(st)
    st.hand, st.hits = _hands(T, dice)
    t = np.arange(T) / 24
    st.joy = np.zeros(T)
    for f in st.hits:
        u = t[f:] - t[f]
        st.joy[f:] = np.maximum(st.joy[f:], np.exp(-1.5 * u))
    # guests in two rows
    st.x = np.concatenate([np.linspace(40, 1040, FOLK // 2), np.linspace(-5, 1085, FOLK // 2)])
    st.y = np.concatenate([np.full(FOLK // 2, 226.0), np.full(FOLK // 2, 104.0)]) + dice.uniform(
        -14, 14, FOLK
    )
    ph = dice.uniform(0, 6, FOLK)
    st.jump = 62 * st.joy[:, None] * abs(np.sin(8.5 * t[:, None] + ph)) + 5 * np.sin(
        2.4 * t[:, None] + ph
    )
    st.sway = 0.10 * np.sin(2.1 * t[:, None] + ph) + 0.22 * st.joy[:, None] * np.sin(
        9 * t[:, None] + ph
    )
    st.q = st.x[None] + 1j * (st.y[None] + st.jump)
    e = np.exp(1j * st.sway)
    roots = np.concatenate([st.q + e * (-34 + 18j), st.q + e * (34 + 18j)], 1)
    n = 2 * FOLK
    b = np.stack([dice.uniform(-1.2, 1.2, n), dice.uniform(-1.4, 1.4, n)])
    # joy turns gravity over for the arms: up go the glasses
    up = 15j * np.minimum(1, 1.9 * st.joy)[:, None] * -1
    st.arm = dangle(
        roots, b, (52, 50), dice.uniform(-3, 3, b.shape), g=7.5, drag=0.22, px=85, extra=up
    )
    # rockets: each spark swings on a thread, and all of them start as one
    st.rocket = []
    for f in [0, *st.hits]:
        for k in range(2 if f else 1):
            m = 26
            c = (
                dice.uniform(90, 250) if (k + len(st.rocket)) % 2 else dice.uniform(830, 990)
            ) + 1j * dice.uniform(640, 960)
            a = np.stack([np.linspace(-np.pi, np.pi, m, endpoint=False)] * 2)
            s = swarm(60, a, dice.normal(0, 1.6, (2, m)), (1.0, 0.8), 6.0, 0.05, 1.0)
            grow = 1 - np.exp(-0.16 * np.arange(60))
            st.rocket.append(
                (
                    f + 5 * k + int(dice.integers(0, 6)),
                    c,
                    np.array(hang(np.zeros((60, m)), s, 78.0, 62.0)) * grow[None, :, None],
                    int(dice.integers(6)),
                )
            )
    st.cork = [
        (
            f,
            dice.uniform(80, 1000, 7),
            dice.uniform(-260, 260, 7) + 1j * dice.uniform(900, 1350, 7),
            dice.uniform(-20, 20, 7),
        )
        for f in st.hits
    ]
    sh = Sheet(_byte(np.ones((W, W, 3)) * BLACK))
    for k in range(36):
        a = np.exp(1j * (k * np.pi / 18 + 0.04))
        sh.fill(
            [
                DIAL + 300 * a,
                DIAL + 1200 * a,
                DIAL + 1200 * a * np.exp(0.085j),
                DIAL + 300 * a * np.exp(0.085j),
            ],
            col("#1d1726"),
        )
    return sh.image


def _guest(sh, st, f, t, k):
    q, e = st.q[f, k], np.exp(1j * st.sway[f, k])
    P = lambda *v: q + e * np.array(v, complex)
    c = SUITS[(k * 5 + k // 11) % 6]
    joy = st.joy[f]
    cat = k in (4, 15)
    sh.fill(
        loop(P(-46 + 24j, 0 + 40j, 46 + 24j, 58 - 90j, 60 - 230j, -60 - 230j, -58 - 90j), 60),
        c,
        1,
        BLACK,
        7,
    )
    if k % 2:
        sh.fill(P(-15 + 34j, 15 + 34j, -34j), CREAM), sh.fill(
            P(-15 + 20j, 1 + 13j, -15 + 5j), BLACK
        ), sh.fill(P(15 + 20j, -1 + 13j, 15 + 5j), BLACK)
    else:
        for i in range(-3, 4):  # beads
            sh.dot(P(9 * i + 1j * (16 + 1.6 * i * i))[0], 6, CREAM)
    skin = (CREAM, col("#f1b48b"), col("#a9683f"))[k % 3] if not cat else CREAM
    h = P(74j)[0]
    if k % 2 == 0 and not cat:  # bobbed hair
        sh.fill(
            loop(P(-42 + 50j, -46 + 90j, 0 + 122j, 46 + 90j, 42 + 50j, 24 + 62j, -24 + 62j), 40),
            (BLACK if k % 4 else ORANGE),
            1,
            BLACK if k % 4 == 0 else CREAM,
            3,
        )
    if cat:
        for m in (-1, 1):
            sh.fill(P(12 * m + 104j, 30 * m + 138j, 38 * m + 92j), CREAM, 1, BLACK, 5)
    sh.fill(oval(h, 34, 38, st.sway[f, k]), skin, 1, BLACK, 6)
    look = (
        5 * (st.hand[1, f] + DIAL - h) / abs(st.hand[1, f] + DIAL - h)
    )  # everybody watches the hand
    for m in (-1, 1):
        z = P(13 * m + 82j)[0]
        sh.dot(z, 10, CREAM if skin is not CREAM else col("#ffffff"), 1, 1, 0, BLACK, 4), sh.dot(
            z + 0.8 * look, 5, BLACK
        )
        sh.dot(P(21 * m + 64j)[0], 6, RED, 0.7)
    sh.fill(oval(P(57j)[0], 8 + 5 * joy, 3 + 12 * joy), RED, 1, BLACK, 4)
    if k % 2 and not cat:
        sh.line(P(-46 + 104j, 46 + 104j), 11, c if k % 4 == 1 else CREAM), sh.fill(
            P(-28 + 104j, 28 + 104j, 31 + 158j, -31 + 158j), BLACK, 1, c if k % 4 == 1 else CREAM, 5
        )
    elif not cat:
        sh.line(curve(P(-44 + 94j, 0 + 104j, 44 + 94j), 12), 9, GOLD)
        sh.line(
            curve(P(30 + 98j, 44 + 140j, 30 + 172j + 8 * np.sin(5 * t + k)), 12), 11, SUITS[k % 6]
        )
    for i in (0, 1):
        z = st.arm[:, f, i * FOLK + k]
        w = curve(z, 14)
        sh.line(w, 28, BLACK), sh.line(w, 18, c)
        sh.dot(z[2], 12, skin, 1, 1, 0, BLACK, 4)
        if (i + k) % 2 == 0:
            d = (
                1j * np.exp(1j * 0.5 * np.sin(4 * t + k))
                if joy < 0.2
                else (z[2] - z[1]) / max(abs(z[2] - z[1]), 1)
            )
            g = z[2]
            sh.line([g - 20 * d, g + 24 * d], 5, CREAM), sh.line(
                [g - 20 * d - 12j * d, g - 20 * d + 12j * d], 5, CREAM
            )
            sh.fill(
                [
                    g + 24 * d,
                    g + 44 * d + 17j * d,
                    g + 74 * d + 14j * d,
                    g + 74 * d - 14j * d,
                    g + 44 * d - 17j * d,
                ],
                CREAM,
                0.35,
            )
            sh.fill(
                [
                    g + 24 * d,
                    g + 44 * d + 16j * d,
                    g + 60 * d + 15j * d,
                    g + 60 * d - 15j * d,
                    g + 44 * d - 16j * d,
                ],
                GOLD,
            )
            for n in range(3):
                u = (1.3 * t + 0.33 * n + 0.1 * k) % 1
                sh.dot(g + (62 + 50 * u) * d + 8j * d * np.sin(9 * u + n), 5 * (1 - u) + 2, CREAM)


def paint(sh, st, f, t):
    for at, c, z, k in st.rocket:
        n = f - at
        if -12 <= n < 0 and at:
            u = (n + 12) / 12
            y = 200 + (c.imag - 200) * u
            sh.line([c.real + 1j * y, c.real + 1j * (y - 90)], 8, GOLD)
        if 0 <= n < 60:
            a = min(1.0, (60 - n) / 22)
            for i in range(z.shape[2]):
                ink = (SUITS[k], CREAM)[i % 2]
                sh.line(curve([c, c + z[0, n, i], c + z[1, n, i]], 12), 5, ink, 0.75 * a)
                sh.dot(c + z[0, n, i], 6, ink, a), sh.dot(c + z[1, n, i], 11, ink, a)
    joy = st.joy[f]
    shake = 9 * joy * np.exp(1j * 41 * t)
    c = DIAL + shake
    for m in (-1, 1):  # bells of an alarm clock
        z = c + m * 168 + 262j + 8 * joy * np.exp(1j * (55 * t + m))
        sh.fill(z + 84 * np.exp(1j * (np.linspace(0, np.pi, 24) - 0.55 * m)), GOLD, 1, RED, 12)
        sh.line([c + m * 170 - 210j, c + m * 214 - 296j], 34, RED)
    sh.line([c + 268j, c + 330j + 40 * np.sin(38 * t) * joy], 15, CREAM), sh.dot(
        c + 336j + 44 * np.sin(38 * t) * joy, 21, CREAM
    )
    sh.dot(c, R + 24, RED), sh.dot(c, R + 4, GOLD), sh.dot(c, R - 8, CREAM)
    for k in range(60):
        e = 1j * np.exp(-1j * k * np.pi / 30)
        sh.line(
            [c + (R - 20) * e, c + (R - (50 if k % 5 == 0 else 32)) * e],
            13 if k % 5 == 0 else 4,
            BLACK if k else RED,
        )
    top = c + (R - 58) * 1j
    sh.fill([top - 26 + 34j, top + 26 + 34j, top - 22j], RED)
    # a face that would like to know as well
    for m in (-1, 1):
        z = c + 78 * m + 46j
        sh.fill(oval(z, 42, 48 + 9 * joy), col("#ffffff"), 1, BLACK, 8)
        d = st.hand[1, f] - (z - c)
        sh.dot(z + 20 * d / max(abs(d), 1), 17, BLACK)
        sh.line(
            curve(
                [
                    z - 40 + (62 + 16 * joy) * 1j,
                    z + (76 + 20 * joy) * 1j,
                    z + 40 + (62 + 16 * joy) * 1j,
                ],
                12,
            ),
            12,
            BLACK,
        )
        sh.dot(c + 134 * m - 44j, 31, PINK, 0.85)
    sh.fill(
        loop(
            [
                c - 74 - 82j,
                c - 66j,
                c + 74 - 82j,
                c + (52 - 30 * joy) - (108 + 62 * joy) * 1j,
                c - (52 - 30 * joy) - (108 + 62 * joy) * 1j,
            ],
            50,
        ),
        RED,
        1,
        BLACK,
        9,
    )
    trail = c + st.hand[1, max(0, f - 14) : f + 1]
    if len(trail) > 2:
        sh.tape(curve(trail, 40), np.linspace(2, 17, 40), ORANGE)
    a, b = c + st.hand[0, f], c + st.hand[1, f]
    for p, q, w in ((c, a, 34), (a, b, 24)):
        d = (q - p) / max(abs(q - p), 1e-6)
        sh.fill(
            [
                p - 14 * d,
                p + 0.45 * (q - p) + w * 1j * d * 0.8,
                q,
                p + 0.45 * (q - p) - w * 1j * d * 0.8,
            ],
            BLACK,
            1,
            CREAM,
            4,
        )
    d = (b - a) / max(abs(b - a), 1e-6)
    sh.fill([b - 6 * d + 22j * d, b + 34 * d, b - 6 * d - 22j * d], RED, 1, BLACK, 5)
    sh.dot(c, 17, GOLD, 1, 1, 0, BLACK, 6), sh.dot(a, 13, GOLD, 1, 1, 0, BLACK, 5)
    for k in range(FOLK):
        _guest(sh, st, f, t, k)
    for at, x, v, spin in st.cork:
        u = (f - at) / 24
        if 0 <= u < 2.6:
            for i in range(len(x)):
                z = x[i] + 260j + v[i] * u - 620j * u * u
                d = 17 * np.exp(1j * spin[i] * u)
                sh.line([z - d, z + 0.3 * d], 24, BLACK), sh.line(
                    [z - d, z + 0.3 * d], 16, col("#d9a066")
                ), sh.line([z + 0.4 * d, z + d], 25, col("#d9a066"))


def finish():
    grain = noise(21, 0.9) + 0.5 * noise(22, 2.2)
    chalk = (0.024 * grain).astype(np.float32)[..., None]
    return lambda im: _byte(
        np.clip(im.astype(np.float32) / 255 * (1 + 1.6 * chalk) + 0.3 * chalk, 0, 1)
    )
