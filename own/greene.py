"""Mirror symmetry at a gala: two Calabi-Yau gowns could not look less alike, and the
strings under them play the very same note. Black lacquer and gold, 1925."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

GOLD, PALE, NIGHT = col("#d9a94a"), col("#f7e3ae"), col("#0f1220")


def motion(rng):
    s, k = Scene(g=3.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    kick = 4.4 * np.array(
        [np.sin(np.pi * u) + 0.9 * np.sin(3 * np.pi * u) for u in np.linspace(0, 1, 11)]
    )
    kick *= rng.choice((-1, 1))
    s.wires, s.gowns = [], []
    swing = rng.uniform(1.2, 2.0), rng.uniform(1.5, 2.4)
    beat = (0.12, 0.12), (rng.uniform(0.3, 0.5), rng.uniform(0.4, 0.7)), (0, 1)
    tilt = rng.uniform(0.7, 1.2)
    for m in (-1, 1):  # everything twice, mirrored
        flip = (0.12 * m, 0.12), beat[1], beat[2]
        a, b = s.node((1.15 * m, -0.15), 0.1), s.node((5.05 * m, -0.15), 0.1)
        s.drive[a] = s.drive[b] = flip
        wire = [a]
        for i, u in enumerate(np.linspace(0, 1, 11)[1:-1], 1):
            q = s.node(((1.15 + 3.9 * u) * m, -0.15), 0.1, 0.10)
            s.vel[q] = (0, kick[i])
            wire.append(q)
        wire.append(b)
        for p, q in zip(wire, wire[1:]):
            s.edge(p, q, 60 * k, "wire")
        s.wires.append(wire)
        gown = s.node((3.1 * m, 2.45), 0.4, 1.2)
        for x in (-1.1, 1.1):
            top = s.node(((3.1 + x) * m, 5.3), 0.1)
            s.drive[top] = flip
            s.edge(top, gown, 15 * k, "coil")
        _home(s, gown, 2)
        s.vel[gown] = (swing[0] * m, swing[1])
        s.gowns.append(gown)
        s.pendulum(wire[8], 0.6, tilt * m, (0.15, 0.24), 0.0)
    s.hero = s.node((0, -2.2), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(1, 1.6), 0)
    top = s.node((0, 5.0), 0.1)  # the chandelier hangs on the mirror line
    s.drive[top] = _sway(rng, 0.1, 0.1, 0.2, 0.4)
    s.pendulum(top, 0.75, rng.uniform(0.7, 1.1), (0.2, 0.3), 0)
    return s


def _shape(n, alpha, res=9):
    """Hanson's picture of z1^n + z2^n = 1: n*n patches in three dimensions."""
    x, y = np.meshgrid(np.linspace(0, np.pi / 2, res), np.linspace(-1, 1, res), indexing="ij")
    w = x + 1j * y
    out, tint = [], []
    for a in range(n):
        for b in range(n):
            z1 = np.exp(2j * np.pi * a / n) * np.cos(w) ** (2 / n)
            z2 = np.exp(2j * np.pi * b / n) * np.sin(w) ** (2 / n)
            P = np.stack([z1.real, z2.real, np.cos(alpha) * z1.imag + np.sin(alpha) * z2.imag], -1)
            quads = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
            out.append(quads)
            tint += [(a + b) % n] * len(quads)
    return np.concatenate(out), np.array(tint)


def ground(st):
    st.shapes = _shape(5, 0.8), _shape(3, 0.25, 12)
    im = NIGHT * (1 + 0.06 * noise(3, 1, 30))[..., None]
    sh = Sheet(_byte(im))
    for k in range(-8, 9):  # a sunrise behind the man
        a = np.pi / 2 + k * np.pi / 17
        e, n = np.exp(1j * a), 0.030
        sh.fill(
            [
                540 + 250j + 250 * e,
                540 + 250j + 900 * np.exp(1j * (a - n)),
                540 + 250j + 900 * np.exp(1j * (a + n)),
            ],
            GOLD,
            0.16 if k % 2 else 0.30,
        )
    for q, w in ((22, 7), (38, 2.5), (48, 2.5)):
        sh.line(
            [q + 1j * q, W - q + 1j * q, W - q + 1j * (W - q), q + 1j * (W - q), q + 1j * q],
            w,
            GOLD,
        )
    for sx in (0, 1):  # stepped corners
        for sy in (0, 1):
            for j, r in enumerate((96, 72, 48)):
                c = complex(sx * W, sy * W)
                d = complex(1 - 2 * sx, 1 - 2 * sy)
                P = [
                    complex(d.real * a, d.imag * b) + c
                    for a, b in (
                        (22, 22),
                        (22 + r, 22),
                        (22 + r, 22 + r / 3),
                        (22 + r / 1.6, 22 + r / 1.6),
                        (22 + r / 3, 22 + r),
                        (22, 22 + r),
                    )
                ]
                sh.fill(P, (GOLD, NIGHT, PALE)[j])
    for y in np.arange(60, 1000, 16):  # the edge of the mirror
        sh.line([540 + 1j * y, 540 + 1j * (y + 8)], 2.5, PALE, 0.55)
    return sh.image


def _gown(sh, c, shape, size, a, b, hues, m):
    quads, tint = shape
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R2 = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Q = quads @ R1.T @ R2.T
    n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    lit = 0.35 + 0.65 * np.abs(n @ np.array([-0.4 * m, 0.5, 0.77]))
    order = np.argsort(Q[..., 2].mean(1))
    P = c + size * (Q[..., 0] * m + 1j * Q[..., 1])
    for i in order:
        base = hues[tint[i] % len(hues)]
        hi = np.clip((lit[i] - 0.82) * 4, 0, 1)
        sh.fill(P[i], base * lit[i] * (1 - hi) + PALE * hi, 1, NIGHT, 0.8)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 8, 12), 4.5, GOLD)
    hues = [col(c) for c in ("#0f8a7e", "#d9a94a", "#14506e", "#e8c878", "#1fb09a")], [
        col(c) for c in ("#c02a5a", "#d9a94a", "#6a1c5e")
    ]
    for q, shape, size, h, m in zip(s.gowns, st.shapes, (142, 128), hues, (-1, 1)):
        _gown(sh, z[q], shape, size, 0.5 * t, 0.35 + 0.25 * np.sin(0.5 * t), h, m)
    for wire in s.wires:
        p = z[wire]
        for a, b in zip(p, p[1:]):
            sh.line(helix(a, b, 4, 10), 5, PALE)
        for q in (p[0], p[-1]):
            sh.fill([q - 13, q - 18j, q + 13, q + 18j], GOLD, 1, NIGHT, 3)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, GOLD)
        sh.dot(joints[1], 8, PALE)
        X = lambda x, y: joints[-1] + (44 if k == 2 else 32) * up * (y - 1j * x)
        if k < 2:  # a drop of crystal
            sh.fill(
                [X(0, 1.0), X(0.5, 0.1), X(0, -1.1), X(-0.5, 0.1)], hues[k][0] * 1.3, 1, PALE, 3
            )
            sh.fill([X(0, 1.0), X(0.12, 0.1), X(0, -1.1), X(-0.5, 0.1)], SNOW, 0.35)
        else:
            for j, r in enumerate((1.5, 1.0, 0.5)):
                y0 = 0.4 - 0.5 * j
                sh.fill(
                    [X(-r, y0), X(r, y0), X(r * 0.8, y0 - 0.4), X(-r * 0.8, y0 - 0.4)],
                    (GOLD, PALE, GOLD)[j],
                    1,
                    NIGHT,
                    2,
                )
            sh.glow(oval(X(0, -0.2), 95, 80), PALE, 34, 0.35)
    c = z[s.hero]
    for r, w in ((236, 6), (222, 2.5)):
        sh.line(c + r * np.exp(1j * np.linspace(-0.4, np.pi + 0.4, 70)), w, GOLD)
    _sit(sh, st, c, 146, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f))
    q = c - 146 * 1.42j  # a bow tie for the evening
    for m in (-1, 1):
        sh.fill(loop([q, q + m * 42 + 24j, q + m * 46, q + m * 42 - 24j], 24), K, 1, GOLD, 2.5)
    sh.dot(q, 9, K, 1, 1, 0, GOLD, 2)


def finish():
    y, x = _ROWS / W - 0.5, _COLS / W - 0.5
    edge = (1.05 - 0.45 * (x * x + y * y))[..., None]
    return lambda im: _byte(im / 255.0 * edge)
