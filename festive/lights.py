"""Last year somebody put the string of lights away without winding it up. A cat and a dog pull it at both ends; it is a
hundred and sixty lamps on springs, in one knot, and every third of them carries a double pendulum.
The more they pull, the worse it gets, then a fuse blows. All of it is stuck in lamps on a black board.
"""

import numpy as np

from artists import curve, loop, _byte
from festive.base import dice_of, motion  # noqa: F401
from oscillators import dangle, network
from painting import W, col

BLACK, WHITE = col("#000000"), col("#ffffff")
LAMPS = [col(c) for c in ("#ff2a2a", "#ffc400", "#1ee64c", "#26a8ff", "#ff45c8", "#ff7a00")]
CORD, SNOW = col("#1f8a4a"), col("#9fd8ff")
N, FUSE, BACK = 160, 9.6, 11.6
CAT, DOG = 175 + 250j, 905 + 250j


def _pull(t):
    """Where the two hold the ends; they lean back by turns and at last together."""
    a = 34 * np.sin(2.6 * t) + 60 * np.clip((t - 6) / 3, 0, 1) * (t < FUSE)
    b = 34 * np.sin(2.6 * t + 2.0) + 60 * np.clip((t - 6) / 3, 0, 1) * (t < FUSE)
    return CAT + 118 + 56j - a + 9j * np.sin(5 * t), DOG - 118 + 56j + b + 9j * np.sin(4.4 * t)


def ground(st):
    T, dice = st.T, dice_of(st)
    u = np.linspace(0, 1, N)
    k = np.arange(1, 9)
    knot = np.zeros(N, complex)
    for part in (1, 1j):  # a closed heap: slow waves, one over another
        knot += (
            part
            * (
                np.sin(2 * np.pi * u[:, None] * k * 1.6 + dice.uniform(0, 6, 8))
                @ (dice.normal(0, 1, 8) / k**0.25)
            )
            * 86
        )
    knot = 540 + 640j + knot.real * 1.15 + 1j * knot.imag * 0.9
    mix = np.clip(np.minimum(u, 1 - u) * 9, 0, 1)
    ends = np.where(u < 0.5, _pull(0)[0], _pull(0)[1])
    z = ends + (knot - ends) * mix
    rest = np.maximum(24.0, 0.72 * abs(np.diff(z)))
    edges = [(i, i + 1) for i in range(N - 1)]
    stiff = [900.0] * (N - 1)
    tie = dice.permutation(np.arange(12, N - 12))[:28].reshape(-1, 2)  # where it is knotted
    edges += [tuple(p) for p in tie]
    stiff += [26.0] * len(tie)
    length = np.concatenate([rest, dice.uniform(30, 110, len(tie))])

    def force(t, z, v):
        F = np.zeros(N, complex) - 330j
        a, b = _pull(t)
        F[0] += 5200 * (a - z[0]) - 60 * v[0]
        F[-1] += 5200 * (b - z[-1]) - 60 * v[-1]
        F += 1j * np.where(z.imag < 330, 60 * (330 - z.imag), 0)
        F += np.where(z.imag > 1010, -60j * (z.imag - 1010), 0)
        F += np.where(z.real < 90, 60 * (90 - z.real), 0) - np.where(
            z.real > 990, 60 * (z.real - 990), 0
        )
        d = z[:, None] - z[None]
        r = abs(d) + 1e3 * np.eye(N)
        F += (np.where(r < 74, 9.0 * (74 - r), 0) * d / r).sum(1)  # no two lamps in one place
        F += 9 * (540 + 770j - z) * mix
        F += 520 * np.sin(2.1 * t + z.imag / 120) + 430j * np.sin(1.7 * t + z.real / 95)
        if FUSE < t < FUSE + 0.2:
            F += 22000 * (z - 540 - 600j) / np.maximum(abs(z - 540 - 600j), 40)
        return F

    v = dice.normal(0, 260, N) + 1j * dice.normal(0, 260, N)
    st.z = network(T, z, edges, stiff, length, 1.0, v, 0.0, 0.5, force=force, steps=20)
    st.of = np.arange(3, N - 3, 3)
    m = len(st.of)
    b = np.stack([dice.uniform(-2.4, 2.4, m), dice.uniform(-2.8, 2.8, m)])
    st.bob = dangle(
        st.z[:, st.of], b, (34, 32), dice.uniform(-5, 5, b.shape), g=8.0, drag=0.03, px=80
    )
    st.snow = dice.uniform(0, W, 70) + 1j * dice.uniform(0, W, 70)
    return _byte(np.zeros((W, W, 3)))


def _cat(sh, q, t, hand, shock):
    ink = LAMPS[5] if not shock else WHITE
    P = lambda *v: [q + x + 1j * y for x, y in v]
    w = curve(
        [
            *P((-90, -120), (-140, -40)),
            q - 120 + 60j + 30 * np.sin(4 * t),
            q - 90 + 130j + 40 * np.sin(4 * t + 1),
        ],
        24,
    )
    sh.line(w, 30, ink)
    sh.fill(loop(P((-92, -170), (-84, -20), (-20, 40), (60, 10), (84, -90), (80, -170)), 60), ink)
    for a in (30j, -6j):
        sh.line([q + 40 + a, (q + 40 + hand) / 2 - 20j, hand], 30, ink)
    h = q + 6 + 104j
    r = 82
    if shock:
        ang = np.linspace(0, 2 * np.pi, 45)
        sh.fill(h + r * (1 + 0.35 * (np.arange(45) % 2)) * np.exp(1j * ang), ink)
    sh.dot(h, r, ink)
    for m in (-1, 1):
        sh.fill([h + 24 * m + 60j, h + 66 * m + 132j, h + 80 * m + 28j], ink)
        sh.dot(h + 34 * m + 14j, 25, BLACK), sh.dot(
            h + 34 * m + 14j, 17 if not shock else 24, LAMPS[2]
        )
        sh.dot(h + 34 * m + 14j + 8 * np.exp(0.3j), 8, BLACK)
        sh.line([h + 40 * m - 28j, h + 112 * m - 20j], 9, WHITE if not shock else BLACK)
    sh.dot(h - 16j, 12, LAMPS[4])
    sh.line(h - 34j + 26 * np.exp(1j * np.linspace(0.3, np.pi - 0.3, 10)), 10, BLACK)


def _dog(sh, q, t, hand, shock):
    ink = LAMPS[3] if not shock else WHITE
    P = lambda *v: [q + x + 1j * y for x, y in v]
    sh.line([q + 80 - 110j, q + 140 - 20j + 40 * np.sin(11 * t)], 28, ink)
    sh.fill(loop(P((92, -170), (84, -20), (20, 40), (-60, 10), (-84, -90), (-80, -170)), 60), ink)
    for a in (30j, -6j):
        sh.line([q - 40 + a, (q - 40 + hand) / 2 - 20j, hand], 30, ink)
    h = q - 6 + 104j
    sh.dot(h, 80, ink)
    flap = 0.35 * np.sin(6 * t) + (1.5 if shock else 0)
    for m in (-1, 1):
        d = np.exp(1j * (-np.pi / 2 + m * (0.35 + flap)))
        sh.line([h + 66 * m + 40j, h + 78 * m + 40j + 96 * d], 40, LAMPS[1])
        sh.dot(h + 30 * m + 20j, 25, BLACK), sh.dot(
            h + 30 * m + 20j, 17 if not shock else 24, WHITE
        )
        sh.dot(h + 30 * m + 20j - 8, 8, BLACK)
    sh.dot(h - 14j - 8, 19, BLACK)
    sh.line([h - 38 - 46j, h + 34 - 46j], 13, BLACK)
    sh.line([h - 10 - 56j, h - 8 - 84j], 24, LAMPS[0])


def paint(sh, st, f, t):
    dark = FUSE + 0.35 < t < BACK
    shock = FUSE <= t <= FUSE + 0.35
    for k, q in enumerate(st.snow):  # snow in the window
        y = (q.imag - 46 * t * (1 + (k % 3) / 2)) % W
        sh.dot((q.real + 20 * np.sin(t + k)) % W + 1j * y, 7, SNOW, 0.0 if dark else 0.75)
    z = st.z[f]
    a, b = z[0], z[-1]
    if not dark:
        _cat(sh, CAT + 0.35 * (a - CAT - 118 - 56j), t, a, shock)
        _dog(sh, DOG + 0.35 * (b - DOG + 118 - 56j), t, b, shock)
        sh.line([0 + 66j, W + 66j], 30, LAMPS[0]), sh.line([24j, W + 24j], 30, LAMPS[2])
        sh.line(z, 11, CORD)
    else:  # only four eyes are left
        for h, c in ((CAT + 6 + 104j, LAMPS[2]), (DOG - 6 + 104j, WHITE)):
            if np.sin(3.1 * t + h.real) > -0.8:
                for m in (-1, 1):
                    sh.dot(h + 32 * m + 16j, 22, c), sh.dot(h + 32 * m + 16j, 9, BLACK)
        for k in range(7):  # sparks where the fuse was
            u = (1.7 * t + k / 7) % 1
            sh.dot(
                540 + 600j + 190 * u * np.exp(1j * (2.4 * k + int(1.7 * t))) - 200j * u * u,
                8,
                LAMPS[1],
            )
    since = t - BACK
    j = st.bob[:, f]
    for i, k in enumerate(st.of):
        c = LAMPS[k % 6]
        on = shock or (np.sin(5 * t - 0.21 * k) > -0.35 if t < FUSE else since > 0.012 * k)
        if not dark and on:
            sh.line(j[:, i], 8, CORD)
            sh.dot(j[2, i], 17, c)
    for k in range(N):
        on = shock or (np.sin(5 * t - 0.21 * k) > -0.55 if t < FUSE else since > 0.012 * k)
        if on and not dark:
            sh.dot(z[k], 10, WHITE if shock else LAMPS[k % 6])


def finish():
    """Everything is seen only where there is a peg: a lamp in each, six neighbours to one."""
    step = 11.0
    rows, cols_ = int(W / (step * 0.866)) + 1, int(W / step) + 1
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    r = np.round(y / (step * 0.866)).astype(int)
    c = np.round(x / step - 0.5 * (r % 2)).astype(int)
    px, py = (c + 0.5 * (r % 2)) * step, r * step * 0.866
    d = np.hypot(x - px, y - py)
    ix, iy = np.clip(px, 0, W - 1).astype(int), np.clip(py, 0, W - 1).astype(int)
    core = np.clip(4.6 - d, 0, 1)[..., None]
    glow = (0.36 * np.exp(-((d / 4.3) ** 2)))[..., None]
    spark = np.clip(2.0 - np.hypot(x - px + 1.6, y - py + 1.6), 0, 1)[..., None]
    del rows, cols_

    def pegs(im):
        v = im.astype(np.float32) / 255
        v = (v + np.roll(v, 3, 0) + np.roll(v, -3, 0) + np.roll(v, 3, 1) + np.roll(v, -3, 1)) / 5
        lamp = v[iy, ix]
        lit = lamp.max(-1, keepdims=True)
        out = lamp * (core + glow) + 0.65 * spark * lit
        return _byte(np.clip(out + 0.075 * core * (1 - lit) + 0.02, 0, 1))

    return pegs
