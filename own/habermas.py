"""Sixty people round one table, and every one of them beats his own time. At first each hears only himself.
Then they begin to listen, hand to hand along the springs; and with nobody giving the beat, not
even the one with the crown, they fall into step. Metronomes on one board, after Keith Haring."""

import numpy as np

from artists import loop, _byte
from oscillators import FPS, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

YELLOW, BLACK, WHITE, RED = col("#ffd60a"), col("#0a0a0a"), col("#ffffff"), col("#f0281e")
BLUE, GREEN, PINK, ORANGE = col("#1f8fff"), col("#17b04a"), col("#ff6fb5"), col("#ff8c1a")
MID = 540 + 540j
RINGS = ((246, 13), (392, 21), (556, 28))  # where they stand: distance, number


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 0), 0.3, 1.6)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(0.4, 0.7) * rng.choice((-1, 1)), 0.5)
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    at, ring = [], []
    for k, (d, n) in enumerate(RINGS):
        for i in range(n):
            a = 2 * np.pi * (i + 0.5 * (k % 2)) / n + 0.2 * k
            q = MID + (d + 60) * np.exp(1j * a)
            if abs(q.real - 540) < 525 and abs(q.imag - 540) < 525:
                at.append(a)
                ring.append(k)
    st.at, st.ring = np.array(at), np.array(ring)
    n = len(at)
    foot = MID + np.array([RINGS[k][0] for k in ring]) * np.exp(1j * st.at)
    st.foot = foot
    head = foot + 95 * np.exp(1j * st.at)
    d = abs(head[:, None] - head[None])
    # hand to hand: the neighbours on the ring, and whoever stands before or behind
    st.pairs = [
        (i, j) for i in range(n) for j in range(i + 1, n) if ring[i] == ring[j] and d[i, j] < 170
    ]
    near = [(i, j) for i in range(n) for j in range(n) if ring[j] == ring[i] + 1 and d[i, j] < 185]
    P, Q = np.array(st.pairs + near).T
    st.king = int(np.argmin(abs(np.exp(1j * st.at) - np.exp(2.3j)) + 9 * (st.ring != 0)))
    own = 5.4 * (1 + 0.17 * r.uniform(-1, 1, n))
    own[st.king] = 8.0
    x, v = r.uniform(-0.4, 0.4, n), r.uniform(-2.4, 2.4, n)
    long, h = max((st.T - 1) / FPS, 1.0), 1 / FPS / 24
    st.x, st.v = np.zeros((st.T, n)), np.zeros((st.T, n))
    st.hear = np.zeros(st.T)
    for f in range(st.T):
        st.x[f], st.v[f] = x, v
        u = np.clip((f / FPS / long - 0.27) / 0.4, 0, 1)
        st.hear[f] = u
        for i in range(24):
            F = -own * own * x * (1 - u * 0.0) + 2.6 * (1 - (x / 0.36) ** 2) * v
            pull = u * (9.0 * (v[Q] - v[P]) + 14 * (x[Q] - x[P]))
            F += np.bincount(P, pull, n) - np.bincount(Q, pull, n)
            if u < 0.35:  # those who stand close tread on each other's toes
                F += 16 * np.sin(3.1 * x[(np.arange(n) * 7 + 3) % n] - 2 * x)
            v = v + h * F
            x = x + h * v
    phase = np.exp(1j * np.arctan2(-st.v / 5.4, st.x))
    mean = phase.mean(1)
    st.order = abs(mean)
    st.off = np.angle(phase / (mean / (abs(mean) + 1e-9))[:, None])
    acc = np.gradient(st.v, axis=0) * 0.5 if st.T > 2 else 0 * st.v
    left = swarm(st.T, r.uniform(-2.2, 2.2, (2, n)), 0.0, (0.3, 0.3), 5.0, 0.15, 1.0, acc + 0j)
    right = swarm(st.T, r.uniform(-2.2, 2.2, (2, n)), 0.0, (0.3, 0.3), 5.0, 0.15, 1.0, acc + 0j)
    st.arms = np.stack([left, right])
    st.hue = r.integers(0, 4, n)
    return _byte(np.ones((W, W, 3)) * YELLOW)


def _springy(sh, a, b, w):
    d = b - a
    n = 9
    z = a + d * np.arange(n + 1) / n
    z[1:-1] += 1j * d / (abs(d) + 1e-9) * 7 * (-1.0) ** np.arange(1, n)
    sh.line(z, w, BLACK)


def _person(sh, st, i, f, t, calm):
    """A figure in one fat line; returns where the hands are."""
    e = np.exp(1j * st.at[i])
    lean = np.exp(1j * st.x[f, i])
    q = st.foot[i]
    big = (0.94, 1.0, 1.04)[st.ring[i]]
    X = lambda x, y: q + big * e * (y - 1j * x)
    hip = q + big * e * 34 * lean**0.5
    Y = lambda x, y: hip + big * e * lean * (y - 1j * x)
    step = 9 * np.sin(np.arctan2(-st.v[f, i] / 5.4, st.x[f, i]))
    legs = [[hip, X(-17, 16 + max(step, 0)), X(-15, max(step, 0)), X(-25, max(step, 0))]]
    legs += [[hip, X(17, 16 + max(-step, 0)), X(15, max(-step, 0)), X(25, max(-step, 0))]]
    hands, arms = [], []
    for k, m in enumerate((-1, 1)):
        a, b = st.arms[k, f, :, i]
        sho = Y(11 * m, 38)
        # flailing about, or up in the air with the others
        one = -1j * np.exp(1j * a) * 26
        two = one - 1j * np.exp(1j * b) * 24
        up1, up2 = m * 23 + 12j, m * 29 + 38j
        one, two = one * (1 - calm) + up1 * calm, two * (1 - calm) + up2 * calm
        g = big * e * lean / 1j
        arms.append([sho, sho + one * g, sho + two * g])
        hands.append(arms[-1][-1])
    off = abs(st.off[f, i])
    c = RED if off < 0.7 else (BLUE, GREEN, PINK, ORANGE)[st.hue[i]]
    head = Y(0, 66)
    for w, cc in ((23, BLACK), (12, c)):
        for z in legs + arms:
            sh.line(z, w * big, cc)
        sh.line([hip, Y(0, 40)], (w + 11) * big, cc)
        sh.dot(head, (w * 0.5 + 12.5) * big, cc)
    return head, hands


def _king(sh, q, e, t, calm):
    X = lambda x, y: q + e * (y - 1j * x)
    sh.fill(
        [X(-16, 14), X(16, 14), X(20, 38), X(9, 26), X(0, 42), X(-9, 26), X(-20, 38)],
        ORANGE,
        1,
        BLACK,
        5,
    )
    if calm < 0.6:  # he shouts
        for k in range(5):
            a = np.exp(1j * (-0.9 + 0.45 * k))
            z = 1j * a
            r = 52 + 8 * np.sin(20 * t + k)
            sh.line([q + e * z / 1j * r, q + e * z / 1j * (r + 22)], 7, BLACK)


def _habermas(sh, c, t, look, calm):
    """White hair combed over, heavy brows, glasses, the lip; no shade, one line."""
    e = np.exp(0.06j * np.sin(5.4 * t) * calm + 0.03j * np.sin(1.3 * t))
    X = lambda x, y: c + e * (x + 1j * y)
    G = lambda *p, n=40: curve([X(*q) for q in p], n)
    skin = col("#ffc9a0")
    for m in (-1, 1):
        sh.fill(
            loop([X(92 * m, 24), X(122 * m, 30), X(118 * m, -22), X(90 * m, -28)], 24),
            skin,
            1,
            BLACK,
            10,
        )
    face = loop(
        [
            X(0, 118),
            X(74, 96),
            X(98, 30),
            X(90, -44),
            X(56, -106),
            X(0, -130),
            X(-56, -106),
            X(-90, -44),
            X(-98, 30),
            X(-74, 96),
        ],
        80,
    )
    sh.fill(face, skin, 1, BLACK, 11)
    hair = [
        X(-108, 22),
        X(-116, 92),
        X(-70, 148),
        X(10, 160),
        X(84, 136),
        X(116, 84),
        X(107, 22),
        X(88, 62),
        X(58, 92),
        X(4, 84),
        X(-44, 106),
        X(-84, 74),
    ]
    sh.fill(loop(hair, 90), WHITE, 1, BLACK, 11)
    for k in range(4):
        sh.line(
            G(
                (-52 + 26 * k, 108 - 4 * k),
                (-28 + 27 * k, 134 - 3 * k),
                (20 + 24 * k, 138 - 10 * k),
            ),
            7,
            BLACK,
        )
    for m in (-1, 1):
        lift = 10 * calm + 3 * np.sin(3 * t + m)
        sh.line(G((18 * m, 50 + lift), (46 * m, 64 + lift), (76 * m, 48 + lift)), 15, BLACK)
        sh.fill(
            loop(
                [
                    X(42 * m + 32 * np.cos(a), 18 + 25 * np.sin(a))
                    for a in np.linspace(0, 6.28, 13)[:-1]
                ],
                40,
            ),
            WHITE,
            1,
            BLACK,
            9,
        )
        lid = 0.12 if t % 2.9 < 0.12 else 1
        sh.dot(X(42 * m, 18) + 13 * look.real + 9j * look.imag, 11, BLACK, 1, lid)
        sh.line(G((56 * m, -22), (66 * m, -44), (58 * m, -64)), 6, BLACK)
    sh.line([X(-11, 22), X(11, 22)], 8, BLACK)
    sh.line(G((6, 6), (24, -28), (12, -42), (-12, -40)), 9, BLACK)
    o = 7 + 6 * abs(np.sin(7 * t)) * (1 - calm)
    sh.fill(
        loop(
            [
                X(-36, -70 + 8 * calm),
                X(-8, -62),
                X(-2, -66),
                X(6, -62),
                X(36, -70 + 8 * calm),
                X(4, -80 - o),
            ],
            40,
        ),
        RED,
        1,
        BLACK,
        8,
    )
    sh.line([X(-2, -64), X(-4, -50)], 6, BLACK)  # the lip


def paint(sh, st, f, t):
    calm = float(np.clip((st.order[f] - 0.72) / 0.22, 0, 1)) * float(st.hear[f] > 0.5)
    beat = np.sin(5.4 * t)
    q = st.Z(st.node[st.s.hero, f])
    # the table, with nobody at its head, for it has none
    tilt = (st.x[f] * 1j * np.exp(1j * st.at)).mean() * 34
    c = MID + tilt + 0.25 * (q - MID)
    for k in range(40):
        e = np.exp(1j * (k * np.pi / 20))
        r = 222 + 6 * np.sin(5.4 * t + k * (1 - calm) * 2.3)
        sh.line([c + e * (r - 8), c + e * (r + 10)], 7, BLACK)
    sh.dot(c, 204, WHITE, 1, 1, 0, BLACK, 13)
    grip = np.clip(st.hear[f] / 0.25, 0, 1)
    drawn = []
    n = len(st.at)
    hands = []
    for i in range(n):
        own = float(np.clip((0.9 - abs(st.off[f, i])) / 0.4, 0, 1)) * calm
        head, h = _person(sh, st, i, f, t, max(own, 0.0) if calm else 0.0)
        hands.append(h)
        drawn.append((head, own))
    if grip > 0:
        for i, j in st.pairs:
            a, b = min(((a, b) for a in hands[i] for b in hands[j]), key=lambda p: abs(p[0] - p[1]))
            if abs(a - b) > 8:
                _springy(sh, a, a + (b - a) * grip, 5)
    for i, (head, own) in enumerate(drawn):
        e = np.exp(1j * st.at[i])
        if i == st.king:
            _king(sh, head, e, t, calm)
            continue
        u = (0.62 * t + 0.618 * i) % 1
        if (
            u < 0.42 and calm < 0.5 and (i + int(0.62 * t + 0.618 * i)) % 3 == 0
        ):  # everybody at once
            z = head + 40 * e + 16 * u * e
            k = min(1, u / 0.06)
            sh.dot(z, 30 * k, WHITE, 1, 0.7, 0, BLACK, 5)
            sh.text("BLA", z - 7.5j * k, 21 * k, BLACK, 1, 0, "poster")
        if own > 0.6 and st.ring[i] < 2:  # joy
            for k in (-1, 0, 1):
                g = e * np.exp(0.5j * k)
                sh.line([head + 25 * g, head + (33 + 4 * beat) * g], 5, BLACK)
    loud = drawn[st.king][0] if calm < 0.5 else q + 60 * np.exp(1j * t)
    d = loud - c
    _habermas(sh, c + 4j, t, d / abs(d), calm)
