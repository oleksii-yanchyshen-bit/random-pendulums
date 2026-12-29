"""A long and very boring talk. He numbers the squares of his notepad in a spiral, marks the
primes, and they line up. Felt pens on graph paper, and the paper is elastic."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, loop, noise, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

CELL, C0 = 23.0, 385 + 612j
BLUE, RED, GREEN, GOLD, GRID = (
    col(c) for c in ("#2350b5", "#e0342b", "#2a9a58", "#f2a71b", "#f0a06a")
)
N = 29 * 29
KN = 5  # knots of the elastic page on a side


def motion(rng):
    s, k = Scene(g=0.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.g = 6.0
    s.net = []
    c = ((C0.real - 540) / 100, (C0.imag - 540) / 100)
    for j in range(KN):
        for i in range(KN):
            q = s.node((c[0] + 1.75 * (i - 2), c[1] + 1.75 * (j - 2)), 0.1, 0.3)
            _home(s, q, 5)
            s.net.append(q)
            w = np.sin(np.pi * (i + 1) / 6) * np.sin(np.pi * (j + 1) / 6)
            s.vel[q] = tuple(rng.normal(0, 1.3, 2) * w)
    for j in range(KN):
        for i in range(KN):
            if i + 1 < KN:
                s.edge(s.net[j * KN + i], s.net[j * KN + i + 1], 8 * k, "page")
            if j + 1 < KN:
                s.edge(s.net[j * KN + i], s.net[j * KN + i + KN], 8 * k, "page")
    s.hero = s.node((3.45, -3.05), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2), 0)
    top = s.node((4.75, 1.4), 0.1)
    s.drive[top] = _sway(rng, 0.1, 0.1, 0.3, 0.6)
    s.pendulum(top, 0.6, rng.uniform(0.7, 1.2) * rng.choice((-1, 1)), (0.14, 0.22), 0)
    return s


def ground(st):
    im = col("#fbf8ec") * (1 + 0.012 * noise(2, 1, 40))[..., None]
    sh = Sheet(_byte(im))
    for k in range(0, 48):
        w = 2.2 if k % 5 == 0 else 1.0
        a = 0.75 if k % 5 == 0 else 0.55
        x = (C0.real - CELL / 2) % CELL + k * CELL
        y = (C0.imag - CELL / 2) % CELL + k * CELL
        sh.line([x, x + W * 1j], w, GRID, a)
        sh.line([1j * y, W + 1j * y], w, GRID, a)
    # the spiral, and which of its squares are primes
    z, q, d, step = [0j], 0j, 1 + 0j, 1
    while len(z) < N:
        for _ in range(2):
            for _ in range(step):
                q += d
                z.append(q)
            d *= 1j
        step += 1
    st.spiral = np.array(z[:N])
    n = np.arange(1, N + 1)
    st.prime = np.array([m > 1 and all(m % p for p in range(2, int(m**0.5) + 1)) for m in n])
    return sh.image


def _marker(sh, z, w, c, a=0.85):
    sh.line(z, w, c, a)
    sh.line(np.asarray(z) + 0.18 * w * (1 - 1j) / 1.4, 0.35 * w, c * 0.75, 0.5)


def paint(sh, st, f, t):
    s = st.s
    now = st.Z(st.node[s.net, f])
    rest = st.Z(np.array([complex(*s.pts[q]) for q in s.net]))
    D = 1.7 * ((now - rest) - np.mean(now - rest)).reshape(KN, KN)

    def bend(u):  # where the elastic page has taken a point (in squares from the middle)
        x, y = np.clip(u.real * CELL / 175 + 2, 0, 3.999), np.clip(
            u.imag * CELL / 175 + 2, 0, 3.999
        )
        i, j = x.astype(int), y.astype(int)
        a, b = x - i, y - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        d = (D[j, i] * (1 - a) + D[j, i + 1] * a) * (1 - b) + (
            D[j + 1, i] * (1 - a) + D[j + 1, i + 1] * a
        ) * b
        return C0 + CELL * u + d

    n = int(np.clip(8 + 4.3 * t**1.93, 0, N))
    z = bend(st.spiral[:n])
    sh.line(z, 3.2, BLUE, 0.35)
    birth = (np.maximum(np.arange(1, N + 1) - 8, 0) / 4.3) ** (1 / 1.93)
    for k in np.flatnonzero(st.prime[:n]):
        age = max(0.0, t - birth[k])
        r = 0.46 * CELL * (1 + 1.5 * np.exp(-3.2 * age) * np.cos(11 * age))
        u = st.spiral[k]
        c = RED if (u.real - u.imag) % 2 == 0 and (u.real == u.imag or u.real == -u.imag) else BLUE
        e = np.exp(1j * 0.9 * np.exp(-2.5 * age) * np.sin(9 * age))
        sh.fill(z[k] + r * e * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), c, 0.88)
        if k < 60:
            sh.text(str(k + 1), z[k] - 5j, 13 if k < 9 else 12, SNOW)
    for k in np.flatnonzero(~st.prime[: min(n, 60)]):
        sh.text(str(k + 1), z[k] - 5j, 12, BLUE, 0.8)
    # the speaker
    q = 965 + 905j
    nod = 4 * np.sin(5 * t)
    sh.fill([q + v for v in (-66 - 135j, 62 - 135j, 48 - 40j, -52 - 40j)], GOLD, 0.9)
    sh.line([q - 66 - 135j, q + 62 - 135j, q + 48 - 40j, q - 52 - 40j, q - 66 - 135j], 5, K)
    sh.fill(loop([q + v for v in (-34 - 40j, 34 - 40j, 24 + 18j, -24 + 18j)], 24), GREEN, 0.9)
    head = q + 48j + 1j * nod
    sh.dot(head, 31, col("#f6c9a4"), 1, 1.1, 0, K, 5)
    for m in (-1, 1):
        sh.line([head + 11 * m + 6j - 6, head + 11 * m + 6j + 6], 4, K)
    sh.dot(head - 13j, 9, K, 1, 0.25 + 0.75 * abs(np.sin(6 * t)))
    arm = q - 30 + 5j
    tip = q - 95 + 1j * (20 + 25 * np.sin(1.4 * t))
    sh.line([arm, tip], 11, GREEN)
    for k in range(9):  # bla, bla, bla
        u = (0.5 * t + k) % 9 / 9
        p = 905 + 960j - 860 * u + 1j * (12 * np.sin(7 * u + t) + 36 * np.sin(3 * u))
        sh.text(
            "bla",
            p,
            44 - 14 * u,
            GREEN,
            float(np.clip(5 * (1 - u), 0, 0.9)),
            0.12 * np.sin(5 * k + t),
            "DejaVu Sans",
        )
    for k in range(3):  # the audience
        p = 82 + 128 * k + 112j + 5j * np.sin(1.3 * t + k)
        c = (RED, GOLD, BLUE)[k]
        sh.fill(
            loop([p - 56 - 130j, p - 46 - 42j, p - 34j, p + 46 - 42j, p + 56 - 130j], 30),
            c,
            0.85,
            K,
            5,
        )
        sh.dot(p + 10j, 40, col("#f6c9a4"), 1, 1, 0, K, 5)
        sh.fill(p + 10j + 40 * np.exp(1j * np.linspace(0.1, np.pi - 0.1, 14)), K)
        for m in (-1, 1):
            sh.line(p + 15 * m + 1j + 8 * np.exp(1j * np.linspace(np.pi, 2 * np.pi, 7)), 4, K)
        for j in range(3):
            u = (0.35 * t + j / 3 + 0.2 * k) % 1
            sh.text("z", p + 34 + 46 * u + 1j * (44 + 70 * u), 20 + 18 * u, c, float(1 - u) * 0.9)
    c = st.Z(st.node[s.hero, f])
    d = z[-1] - c
    _sit(sh, st, c, 130, _tilt(st, s.hero, f), t, d / (abs(d) + 60), True)
    # his hand with a pen that has just got here
    pen = z[-1]
    e = np.exp(1j * (-1.15 + 0.06 * np.sin(23 * t)))
    X = lambda a, b: pen + e * (a + 1j * b)
    sh.fill([X(0, 0), X(20, 7), X(20, -7)], K)
    sh.fill([X(20, 12), X(150, 12), X(150, -12), X(20, -12)], RED, 1, K, 5)
    hand = X(95, 0)
    elbow = c + (-120 - 130j)
    sleeve = curve([hand, 0.5 * (hand + elbow) - 40 - 40j, elbow, c - 60 - 170j], 24)
    sh.line(sleeve, 52, K)
    sh.line(sleeve, 42, col("#4a5a68"))
    sh.dot(hand, 27, col("#f0b48c"), 1, 0.85, 0.4, K, 5)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, K)
        X = lambda x, y: joints[-1] + 50 * up * (y - 1j * x)
        for w, suit in ((0.22, "♠"), (-0.12, "♥")):  # the patience that led to Monte Carlo
            r = np.exp(1j * w)
            card = [
                X((v * r).real, (v * r).imag)
                for v in (-0.62 - 0.95j, 0.62 - 0.95j, 0.62 + 0.95j, -0.62 + 0.95j)
            ]
            sh.fill(card, SNOW, 1, K, 5)
            a = np.angle(card[1] - card[0])
            sh.text(suit, X(0, 0) - 17j * np.exp(1j * a), 48, RED if suit == "♥" else K, 1, a)


def finish():
    tooth = (0.028 * noise(4, 0.8) + 0.012 * noise(5, 3))[..., None].astype(np.float32)
    return lambda im: _byte(im / 255.0 + tooth)
