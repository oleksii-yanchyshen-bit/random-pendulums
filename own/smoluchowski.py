"""Smoluchowski rides a grain of pollen. He and Einstein found why it can never sit still: three hundred molecules, none of which can be
felt, hit it from every side, and now and then more from one side than the other. The collisions are worked out one by one; the gold
line is where he has been. His passengers hold on by double pendulums. A poster
such as were pasted up in Vienna and Lviv about 1906."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CREAM, INK, GOLD, GREEN = col("#efe4c8"), col("#17191c"), col("#c79a35"), col("#2f6b52")
RED, WHITE, SKIN, LILAC = col("#b8402e"), col("#faf5e6"), col("#f0cda6"), col("#8b86b0")
N, R, SMALL = 300, 150.0, 15.0
LO, HI = 92.0, 988.0
RIDERS = 12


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
    z = LO + SMALL + (HI - LO - 2 * SMALL) * (dice.random(3 * N) + 1j * dice.random(3 * N))
    Z, V = 540 + 420j, 0j
    z = z[abs(z - Z) > R + SMALL + 4][:N]
    v = dice.normal(0, 1, N) * 330 + 1j * dice.normal(0, 1, N) * 330
    m, M = 1.0, 9.0
    st.z, st.Z, st.hit = np.zeros((T, N), complex), np.zeros(T, complex), np.zeros((T, N))
    sub = 8
    h = 1 / 24 / sub
    glow = np.zeros(N)
    for f in range(T):
        st.z[f], st.Z[f], st.hit[f] = z, Z, glow
        glow = glow * 0.78
        for _ in range(sub):
            z, Z = z + h * v, Z + h * V
            d = z - Z
            r = abs(d)
            for k in np.where(r < R + SMALL)[0]:
                n = d[k] / r[k]
                rel = ((v[k] - V) * np.conj(n)).real
                if rel < 0:
                    p = 2 * rel * m * M / (m + M)
                    v[k] -= p / m * n
                    V += p / M * n
                    glow[k] = 1
                z[k] = Z + (R + SMALL) * n
            v = np.where(
                (z.real < LO + SMALL) & (v.real < 0) | (z.real > HI - SMALL) & (v.real > 0),
                -np.conj(v),
                v,
            )
            v = np.where(
                (z.imag < LO + SMALL) & (v.imag < 0) | (z.imag > HI - SMALL) & (v.imag > 0),
                np.conj(v),
                v,
            )
            lo, hi = LO + R + 34, HI - R - 34
            top = HI - R - 330
            V = complex(
                -V.real if Z.real < lo and V.real < 0 or Z.real > hi and V.real > 0 else V.real,
                (-V.imag if Z.imag < lo and V.imag < 0 or Z.imag > top and V.imag > 0 else V.imag),
            )
        z = np.clip(z.real, LO + SMALL, HI - SMALL) + 1j * np.clip(z.imag, LO + SMALL, HI - SMALL)
        # the molecules also meet one another
        d = z[:, None] - z[None]
        r = abs(d) + 9e9 * np.eye(N)
        a, b = np.where(np.triu(r < 2 * SMALL))
        n = d[a, b] / r[a, b]
        rel = ((v[a] - v[b]) * np.conj(n)).real
        rel = np.minimum(rel, 0)
        np.add.at(v, a, -rel * n), np.add.at(v, b, rel * n)
        v = v * (330 * np.sqrt(2) / np.sqrt((abs(v) ** 2).mean())) ** 0.2
    t = np.arange(T)[:, None] / 24
    rim = np.pi * (1.10 + 0.80 * np.arange(RIDERS) / (RIDERS - 1))
    st.hold = st.Z[:, None] + (R - 6) * np.exp(1j * rim)
    a = dice.uniform(-1.6, 1.6, (2, RIDERS))
    st.rider = dangle(
        st.hold, a, (46, 44), dice.uniform(-4, 4, (2, RIDERS)), g=9.0, drag=0.04, px=70
    )
    seat = st.Z + 1j * (R + 4)
    st.seat = seat
    st.tilt = 0.10 * np.sin(2.3 * t[:, 0]) - 0.0007 * np.gradient(st.Z.real) * 24
    hook = np.stack([seat - 52 + 104j, seat + 52 + 104j, seat - 24 + 12j, seat + 24 + 12j], 1)
    st.limb = dangle(
        hook,
        np.array([[-1.6, 1.6, -0.9, 0.9], [-2.4, 2.4, -0.2, 0.2]]),
        (52, 50),
        0.0,
        g=9.0,
        drag=0.05,
        px=84,
        extra=5 * np.sin(3.1 * t + np.arange(4)),
    )
    im = np.ones((W, W, 3)) * CREAM
    sh = Sheet(_byte(im))
    sh.fill([0, W, W + W * 1j, W * 1j], INK), sh.fill(
        [LO + LO * 1j, HI + LO * 1j, HI + HI * 1j, LO + HI * 1j], CREAM
    )
    for k in range(27):  # a border of squares
        for q in (20 + 40j * k + 20j, 1060 + 40j * k + 20j, 40 * k + 20 + 20j, 40 * k + 20 + 1060j):
            sh.dot(q, 1, CREAM)
            sh.fill(q + 13 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), CREAM if k % 2 else GOLD)
            if k % 2:
                sh.fill(q + 6 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), INK)
    for r in (56, 70):
        c = np.array(
            [r + 1j * r, W - r + 1j * r, W - r + 1j * (W - r), r + 1j * (W - r), r + 1j * r]
        )
        for a in range(4):
            sh.line(c[a : a + 2], 5, GOLD if r == 56 else CREAM)
    for x in np.arange(130, 980, 82):  # trees in a row, cut to one pattern
        sh.line([x + LO * 1j, x + 300j], 7, INK, 0.16)
        for i in range(4):
            for m in range(-i, i + 1):
                sh.fill(
                    x
                    + 17 * m
                    + 1j * (590 - 62 * i)
                    + 7 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]),
                    GREEN,
                    0.20,
                )
    st.colour = dice.integers(0, 5, N)
    return sh.image


def _rider(sh, st, f, t, k):
    a, b, c = st.rider[:, f, k]
    d = (c - b) / max(abs(c - b), 1e-6)
    n = 1j * d
    coat = (GREEN, INK, RED, LILAC)[k % 4]
    sh.line([a, b], 13, INK), sh.line([a, b], 7, coat)
    sh.fill([b - 11 * n - 4 * d, b + 11 * n - 4 * d, c + 22 * n, c - 22 * n], coat, 1, INK, 4)
    for i in range(3):
        sh.fill(c - (8 + 13 * i) * d + 4.5 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), GOLD)
    for m in (-1, 1):
        w = 0.35 * np.sin(8 * t + k + m)
        foot = c + 9 * m * n + 25 * d * np.exp(1j * w)
        sh.line([c + 9 * m * n, foot], 8, INK)
    h = b + 0.2 * (a - b) + 20 * n * (1 if k % 2 else -1)
    sh.dot(h, 14, SKIN, 1, 1, 0, INK, 4)
    sh.fill(loop([h - 15, h - 11 + 13j, h + 11 + 13j, h + 15, h + 4j], 20), GOLD if k % 3 else INK)
    for m in (-1, 1):
        sh.dot(h + 5 * m, 2.2, INK)
    sh.dot(h - 7j, 3, RED), sh.dot(a, 9, SKIN, 1, 1, 0, INK, 3)


def _him(sh, st, f, t):
    e = np.exp(1j * st.tilt[f])
    q = st.seat[f]
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    for i in (2, 3):
        z = curve(st.limb[:, f, i], 12)
        sh.line(z, 34, INK), sh.fill(
            loop([z[-1] - 14, z[-1] + 12j, z[-1] + (34 if i == 3 else -34) - 4j, z[-1] - 14j], 18),
            INK,
        )
    sh.fill(
        loop(P((-46, -4), (-60, 90), (-44, 128), (44, 128), (60, 90), (46, -4)), 50),
        INK,
        1,
        CREAM,
        4,
    )
    sh.fill(P((-20, 128), (20, 128), (0, 56)), WHITE), sh.fill(
        P((-6, 122), (6, 122), (4, 66), (-4, 66)), GREEN
    )
    for i in range(4):
        sh.fill(P((-5, 44 - 12 * i))[0] + np.array([0, 10, 10 + 7j, 7j]), GOLD)
    for i in (0, 1):
        z = curve(st.limb[:, f, i], 12)
        sh.line(z, 31, CREAM), sh.line(z, 25, INK), sh.dot(z[-1], 15, SKIN, 1, 1, 0, INK, 4)
    h = q + e * 192j
    H = lambda *v: [h + e * (x + 1j * y) for x, y in v]
    for m in (-1, 1):
        sh.fill(oval(H((59 * m, 0))[0], 11, 18), SKIN, 1, INK, 4)
    sh.fill(
        loop(
            H((-56, 40), (-57, -14), (-42, -58), (0, -78), (42, -58), (57, -14), (56, 40), (0, 62)),
            60,
        ),
        SKIN,
        1,
        INK,
        6,
    )
    # hair like a brush, moustache, a beard on the chin
    sh.fill(
        H(
            (-60, 26),
            (-61, 60),
            (-48, 92),
            (-20, 102),
            (20, 102),
            (48, 92),
            (61, 60),
            (60, 26),
            (46, 52),
            (0, 60),
            (-46, 52),
        ),
        INK,
    )
    for i in range(-5, 6):
        sh.fill(
            H(
                (9 * i - 4.5, 92 - 0.5 * i * i),
                (9 * i + 4.5, 92 - 0.5 * i * i),
                (9 * i, 110 - 0.6 * i * i),
            ),
            INK,
        )
    d = st.z[f] - h
    k = int(np.argmin(abs(d)))
    look = d[k] / abs(d[k])
    for m in (-1, 1):
        sh.line(curve(H((9 * m, 24), (27 * m, 31), (45 * m, 23)), 8), 8, INK)
        z = H((26 * m, 8))[0]
        sh.fill(oval(z, 15, 9), WHITE, 1, INK, 4), sh.dot(z + 5 * look, 6, INK)
        sh.tape(curve(H((0, -26), (22 * m, -26), (42 * m, -36)), 14), np.linspace(20, 3, 14), INK)
    sh.line(curve(H((2, 8), (9, -14), (-5, -18)), 10), 5, INK)
    sh.line(H((-10, -40), (10, -40)), 6, RED)
    sh.fill(loop(H((-20, -50), (0, -46), (20, -50), (14, -78), (0, -92), (-14, -78)), 30), INK)


def paint(sh, st, f, t):
    tone = (GREEN, GOLD, RED, LILAC, INK)
    for k in range(N):
        q, s = st.z[f, k], 1 + 0.5 * st.hit[f, k]
        c = tone[st.colour[k]]
        sh.fill(q + SMALL * 0.88 * s * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), c, 1, INK, 3)
        if st.hit[f, k] > 0.3:
            sh.fill(q + 0.5 * SMALL * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), WHITE)
        else:
            sh.dot(q, 5.5, CREAM)
    path = st.Z[: f + 1]
    if len(path) > 2:
        sh.line(path[::2] if len(path) > 6 else path, 15, INK)
        sh.line(path[::2] if len(path) > 6 else path, 8, GOLD)
    Z = st.Z[f]
    sh.dot(Z, R, GOLD, 1, 1, 0, INK, 8)
    roll = np.exp(-1j * (Z.real - 540) / R)
    for r, n, w in (
        (122, 18, 15),
        (88, 13, 13),
        (54, 8, 12),
        (20, 3, 9),
    ):  # a grain of pollen, chequered
        for i in range(n):
            a = roll * np.exp(2j * np.pi * i / n)
            sh.fill(
                Z + a * (r + w * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])),
                (INK, WHITE, GREEN)[i % 3 if n % 3 == 0 else i % 2],
            )
    for k in range(RIDERS):
        _rider(sh, st, f, t, k)
    _him(sh, st, f, t)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.03 * noise(9, 16)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
