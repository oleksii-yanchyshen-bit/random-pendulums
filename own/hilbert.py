"""Hilbert's hotel: every room is taken, and there is always one more. The tower stands on
springs and has no top; at each ring of the bell all the guests move up by one."""

import numpy as np

from artists import (
    K,
    SNOW,
    Sheet,
    bobs,
    helix,
    loop,
    springs,
    zigzag,
    _ROWS,
    _blur,
    _byte,
)
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

NEON = [col(c) for c in ("#ff3d7f", "#ffc23d", "#35e0d0", "#ff7a3d", "#a87bff")]
BEAT, SHRINK, ROOMS = 3.0, 0.80, 15


def motion(rng):
    s, k = Scene(g=0.6, d=0.010, half=5.4), rng.uniform(0.9, 1.1)
    s.floors, y, h = [], -4.35, 1.95
    s.base = s.node((2.15, y), 0.1)
    s.drive[s.base] = ((0.10, 0.13), (0.45, 0.62), (0, 1))
    under = s.base
    for i in range(ROOMS):  # a tower of springs, heavy below
        w = SHRINK**i
        q = s.node((2.15, y + h), 0.2, 0.9 * w * w + 0.02)
        s.edge(under, q, 120 * k * w, "hide")
        guy = s.node((2.15 + 3, y + h), 0.1), s.node((2.15 - 3, y + h), 0.1)
        for g in guy:
            s.drive[g] = ((0, 0), (1, 1), (0, 0))
            s.edge(g, q, 34 * w * w + 1.5, "hide")
        s.vel[q] = (1.7 * np.sin(0.55 * i) * w, 1.6 * np.cos(0.8 * i) * w)
        s.floors.append(q)
        under, y, h = q, y + h, h * SHRINK
    s.letters = []
    for i, x in enumerate(np.linspace(-4.55, -1.05, 5)):
        top, q = s.node((x, 5.0), 0.1), s.node((x, 3.6), 0.2, 0.5)
        s.drive[top] = _sway(rng, 0.06, 0.12, 0.4, 0.9)
        s.edge(top, q, 26 * k, "coil")
        s.vel[q] = rng.normal(0, 1.9, 2)
        _home(s, q, 5)
        if s.letters:
            s.edge(s.letters[-1], q, 14, "coil")
        s.letters.append(q)
    s.no = s.node((-2.8, 2.05), 0.2, 0.7)
    for i in (1, 3):
        s.edge(s.letters[i], s.no, 15, "coil")
    s.vel[s.no] = (2.2, 0)
    _home(s, s.no, 5)
    s.hero = s.node((-2.75, -1.55), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(1, 1.8), 0)
    for i in (0, 4):  # keys that have been waiting for a door
        s.bob(s.letters[i], rng, 0.62, 3)
    return s


def ground(st):
    y = (W - _ROWS) / W
    im = np.stack([0.05 + 0.10 * (1 - y), 0.05 + 0.03 * (1 - y), 0.14 + 0.12 * (1 - y)], -1)
    sh = Sheet(_byte(im))
    r = np.random.default_rng(8)
    for x, y, v in zip(r.uniform(0, W, 130), r.uniform(330, W, 130), r.uniform(0.3, 1, 130)):
        sh.dot(x + 1j * y, 1 + 1.6 * v, SNOW, v)
    for x in range(-20, W, 74):  # an ordinary, finite town
        h = r.uniform(120, 300)
        sh.fill([x + 0j, x + 66, x + 66 + 1j * h, x + 1j * h], col("#141228"))
        for a in range(2):
            for b in range(int(h // 38)):
                if r.random() < 0.35:
                    q = x + 14 + 26 * a + 1j * (14 + 36 * b)
                    sh.fill([q, q + 12, q + 12 + 17j, q + 17j], col("#8a6a3c"), 0.8)
    return sh.image


def _guest(sh, q, h, kind, walk):
    """Someone with a suitcase; the hat tells who."""
    r = np.random.default_rng(kind)
    c = NEON[kind % 5] * 0.78
    X = lambda x, y: q + h * (x + 1j * y)
    step = 0.10 * np.sin(18 * walk) if 0 < walk < 1 else 0
    for m in (-1, 1):
        sh.line([X(0.05 * m, 0.30), X(0.09 * m + step * m, 0.02)], 0.09 * h, K)
    sh.fill(
        loop([X(x, y) for x, y in ((-0.17, 0.62), (0.17, 0.62), (0.2, 0.25), (-0.2, 0.25))], 24), c
    )
    sh.dot(X(0, 0.75), 0.14 * h, col("#f0c8a4") * r.uniform(0.55, 1))
    if kind % 3 == 0:
        sh.fill(
            [
                X(-0.2, 0.84),
                X(0.2, 0.84),
                X(0.12, 0.86),
                X(0.12, 1.02),
                X(-0.12, 1.02),
                X(-0.12, 0.86),
            ],
            K,
        )
    elif kind % 3 == 1:
        sh.dot(X(0, 0.85), 0.13 * h, col("#6a3420"), 1, 0.6)
    else:
        sh.fill([X(-0.14, 0.85), X(0.14, 0.85), X(0, 1.08)], NEON[(kind + 2) % 5])
    sh.fill([X(0.22, 0.05), X(0.42, 0.05), X(0.42, 0.24), X(0.22, 0.24)], col("#9a5a2c"), 1, K, 1.5)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    beat, u = int(t // BEAT), (t % BEAT) / BEAT
    move = np.clip((u - 0.62) / 0.33, 0, 1)
    move = move * move * (3 - 2 * move)
    line = [s.base, *s.floors]
    P = z[line]
    for i in range(ROOMS, 0, -1):
        w, a, b = SHRINK ** (i - 1), P[i - 1], P[i]
        half = 172 * w
        d = (b - a) / abs(b - a)
        n = -1j * d
        q = [a - half * n, a + half * n, b + half * SHRINK * n, b - half * SHRINK * n]
        sh.fill(q, col("#3a2450"), 1, col("#0c0818"), max(1, 5 * w))
        inner = [a + (v - a) * 0.86 + 0.07 * (b - a) for v in q]
        lamp = 1.0 if (i + beat) % 7 else 0.75
        sh.fill(inner, col("#dca650") * lamp)
        sh.fill(
            [inner[0], inner[1], inner[1] + 0.12 * (b - a), inner[0] + 0.12 * (b - a)],
            col("#a8483c"),
        )
        if w > 0.15:
            for m in (-1, 1):  # the walls are springs
                e0, e1 = a + m * half * 1.07 * n, b + m * half * SHRINK * 1.07 * n
                sh.line(zigzag(e0, e1, 6, 11 * w), max(1, 5 * w), NEON[2])
            num = str(i)
            sh.text(
                num,
                a + 0.66 * (b - a) - 0.62 * half * n,
                46 * w,
                col("#7a3a3c"),
                1,
                np.angle(n),
                "DejaVu Serif",
            )
    for i in range(ROOMS):  # n -> n+1; room 1 becomes free
        a, b = P[i], P[min(i + 1, ROOMS)]
        w = SHRINK**i
        side = 45 * w
        at = a + 0.14 * (b - a) + side
        to = b + (0.14 * (P[min(i + 2, ROOMS)] - b) if i + 1 < ROOMS else 0) + side * SHRINK
        jump = at + (to - at) * move + 0.10 * abs(b - a) * np.sin(np.pi * move) * 1j
        if w > 0.06:
            _guest(sh, jump, abs(b - a) * 0.68 * (1 + (SHRINK - 1) * move), 40 + i - beat, move)
    x = -120 + (P[0].real + 45 + 120) * np.clip((u - 0.0) / 0.95, 0, 1)
    start, goal = 430.0, P[0].real + 45  # and here comes the next one
    x = start + (goal - start) * move
    y = 34 + (P[0].imag + 0.14 * abs(P[1] - P[0]) - 34) * np.clip(move * 1.3 - 0.3, 0, 1)
    if u > 0.3:
        _guest(
            sh,
            x + 1j * y - 160 * (1 - np.clip((u - 0.3) / 0.2, 0, 1)),
            150,
            39 - beat,
            (u - 0.3) * 1.4,
        )
    for a, b, v in springs(st, f, "coil"):
        sh.line(helix(a, b, 6, 9), 4, col("#9aa4c8"))
    for i, q in enumerate(s.letters):
        e = 0.12 * np.sin(2 * t + i)
        for w, a in ((0, 1.0),):
            sh.text("HOTEL"[i], z[q] - 40j, 112, NEON[0], 1, e)
        sh.text("HOTEL"[i], z[q] - 36j, 98, col("#ffe0ec"), 0.85, e)
    p = z[s.no]
    sh.fill(
        loop([p + v for v in (-150 - 44j, 150 - 44j, 150 + 44j, -150 + 44j)], 40),
        col("#120c24"),
        1,
        NEON[1],
        6,
    )
    sh.text("NO", p - 98 - 13j, 34, NEON[1] if move == 0 else NEON[1] * 0.22)
    sh.text("VACANCY", p + 32 - 13j, 34, NEON[1])
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, col("#9aa4c8"))
        sh.dot(joints[1], 8, NEON[3])
        X = lambda x, y: joints[-1] + 32 * up * (y - 1j * x)
        sh.ring(X(0, 0.4), 17, 8, NEON[1])
        sh.line([X(0, -0.1), X(0, -1.6)], 8, NEON[1])
        for y0 in (-1.1, -1.5):
            sh.line([X(0, y0), X(0.45, y0)], 7, NEON[1])
        sh.text(("1", "∞", "2")[k], X(0.75, 0.2), 34, SNOW)
    c = z[s.hero]
    _sit(sh, st, c, 146, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f))
    desk = [20 + 0j, 505 + 0j, 505 + 118j, 20 + 118j]
    sh.fill(desk, col("#6a2c34"), 1, col("#2a0c18"), 5)
    sh.fill([6 + 112j, 519 + 112j, 519 + 138j, 6 + 138j], col("#b8643c"), 1, col("#2a0c18"), 4)
    b = 395 + 138j  # the bell
    hit = np.exp(-6 * (u - 0.6)) * (u > 0.6)
    sh.fill(
        np.concatenate([[b + 42], b + 42 * np.exp(1j * np.linspace(0, np.pi, 20))]),
        NEON[1],
        1,
        K,
        3,
    )
    sh.dot(b + 1j * (48 - 7 * hit), 8, NEON[1], 1, 1, 0, K, 2)
    for j in range(3):
        sh.line((b + 20j) + (62 + 20 * j) * np.exp(1j * np.linspace(0.6, 2.5, 14)), 4, NEON[1], hit)
    sh.text("n → n+1", 215 + 45j, 58, NEON[2])


def finish():
    lamp = np.array([1.0, 1.0, 1.0], np.float32)

    def go(im):
        v = im.astype(np.float32) / 255
        top, low = v.max(-1), v.min(-1)
        glow = v * (np.clip(top - 0.88, 0, 1) * np.clip((top - low) * 1.7, 0, 1) * 8.0)[..., None]
        for s, k in ((9, 0.55), (34, 0.65)):
            v = v + k * np.stack([_blur(glow[..., i], s) for i in range(3)], -1)
        return _byte(v * lamp)

    return go
