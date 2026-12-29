"""Unification as a net of springs: blue stars and golden crosses have no edge of their own,
every spring belongs to both, so when one dances the other has to."""

import numpy as np

from artists import K, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

BLUE, TURQ, GOLD, LINE = col("#1c4a9c"), col("#1a8f98"), col("#dda532"), col("#fbf1d8")
A = 2.16  # the pitch of the wall


def _star(R):
    a = np.arange(16) * np.pi / 8
    return np.where(np.arange(16) % 2, 0.7654, 1.0) * R * np.exp(1j * a)


def motion(rng):
    s, k = Scene(g=0.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    at, s.stars, s.crosses = {}, [], []

    def corner(z):
        key = round(z.real, 2) + 0.0, round(z.imag, 2) + 0.0
        if key not in at:
            at[key] = q = s.node((z.real, z.imag), 0.1, 0.10)
            if max(abs(z.real), abs(z.imag)) > 6.0:  # the wall ends outside the picture
                s.drive[q] = ((0, 0), (1, 1), (0, 0))
        return at[key]

    phase = rng.uniform(0, 6.28, 2)
    done = set()
    for i in range(-3, 4):
        for j in range(-3, 4):
            c = A * complex(i, j)
            hub = s.node((c.real, c.imag), 0.2, 0.3)
            if max(abs(i), abs(j)) == 3:
                s.drive[hub] = ((0, 0), (1, 1), (0, 0))
            ring = [corner(c + v) for v in _star(A / 2)]
            turn = 1.9 * (-1) ** (i + j)  # neighbours turn against each other
            push = 1.35 * np.array([np.sin(0.9 * j + phase[0]), np.sin(0.9 * i + phase[1])])
            for q, v in zip(ring, _star(A / 2)):
                s.edge(hub, q, 14 * k, "hide")
                if q not in s.drive:
                    s.vel[q] = np.array([-v.imag, v.real]) * turn + push
            for a, b in zip(ring, ring[1:] + ring[:1]):
                if (a, b) not in done and (b, a) not in done:
                    done.add((a, b))
                    s.edge(a, b, 42 * k, "coil")
            for a, b in zip(ring, ring[2:] + ring[:2]):
                s.edge(a, b, 18 * k, "hide")
            s.stars.append((hub, ring, (i + j) % 2))
    S = _star(A / 2)
    corners = (
        (-1 - 1j, (4, 3, 2, 1, 0)),
        (1 - 1j, (8, 7, 6, 5, 4)),
        (1 + 1j, (12, 11, 10, 9, 8)),
        (-1 + 1j, (0, 15, 14, 13, 12)),
    )
    for i in range(-3, 3):
        for j in range(-3, 3):
            c = A * complex(i + 0.5, j + 0.5)
            s.crosses.append([corner(c + v * A / 2 + S[n]) for v, ids in corners for n in ids])
    s.hero = s.node((0, 0), 0.4, 2.5)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(1.2, 1.8), 0.6)
    s.g = 2.0
    for x in (-3.3, 3.3):
        top = s.node((x, 4.6), 0.1)
        s.drive[top] = _sway(rng, 0.2, 0.1, 0.25, 0.5)
        s.bob(top, rng, 0.8, 1.5)
    s.g = 0.35
    return s


def ground(st):
    return _byte(col("#0c1530") * (1 + 0.10 * noise(5, 2, 30))[..., None])


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    for ring in s.crosses:
        p = z[ring]
        c = p.mean()
        sh.fill(p, GOLD)
        sh.fill(c + 0.58 * (p - c), col("#b8502c"), 1, LINE, 2.5)
        for m in range(4):  # leaves point where the arms point now
            d = (p[5 * m + 2] - c) * 0.42
            sh.fill(
                loop(
                    [c + 0.15 * d, c + d * (0.6 + 0.28j), c + 1.15 * d, c + d * (0.6 - 0.28j)], 16
                ),
                TURQ * 1.2,
                1,
                LINE,
                1.5,
            )
        sh.dot(c, 8, LINE)
    for hub, ring, kind in s.stars:
        p, c = z[ring], z[hub]
        v = TURQ if kind else BLUE
        sh.fill(p, v)
        sh.fill(c + 0.66 * (p - c) * np.exp(1j * np.pi / 8), v * 1.4 + 0.05, 1, LINE, 2.5)
        for m in range(0, 16, 2):
            d = 0.46 * (p[m] - c)
            sh.fill([c + 0.2 * d, c + d * (0.6 + 0.2j), c + d, c + d * (0.6 - 0.2j)], LINE)
        sh.dot(c, 11, GOLD, 1, 1, 0, K, 2)
    for k, (a, b) in enumerate(s.edges):
        if s.look[k] == "coil":
            p, q = z[a], z[b]
            if -30 < p.real < W + 30 and -30 < p.imag < W + 30:
                u = np.clip(st.strain(k, f) * 1.6, -1, 1)
                hot = LINE + ((col("#ff6a4a") if u > 0 else col("#7fd8ff")) - LINE) * abs(u)
                coil = helix(p, q, 5, 7.5, 12)
                sh.line(coil, 6.5, col("#0c1530"))
                sh.line(coil, 3.4, hot)
    for ring in {q for _, r, _ in s.stars for q in r[::2]}:
        sh.dot(z[ring], 7.5, GOLD, 1, 1, 0, col("#0c1530"), 2)
    c, R = z[s.hero], 196
    for k in range(16):
        w = np.exp(1j * (np.pi * k / 8 + 0.10 * t))
        sh.fill(
            c + w * np.array([R - 24, R + 6 + 32j, R + 52, R + 6 - 32j]),
            (BLUE, GOLD)[k % 2],
            1,
            LINE,
            4,
        )
    sh.dot(c, R + 6, col("#0f3f4a"), 1, 1, 0, LINE, 7)
    for r0, n, v in ((R - 14, 48, GOLD), (R - 30, 32, TURQ)):
        for w in np.exp(1j * (2 * np.pi * np.arange(n) / n - 0.10 * t)):
            sh.dot(c + r0 * w, 5, v)
    _sit(sh, st, c + 12j, 118, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), False)
    for joints, up, k in bobs(st, f):  # mosque lamps, W+ and W-
        sh.line(joints, 5, GOLD)
        sh.dot(joints[1], 10, GOLD, 1, 1, 0, K, 2)
        X = lambda x, y: joints[-1] + 44 * up * (y - 1j * x)
        sh.glow(oval(joints[-1], 85, 85), col("#ffdf8a"), 34, 0.5)
        body = [
            X(x, y)
            for x, y in (
                (-0.75, 0.95),
                (0.75, 0.95),
                (0.4, 0.35),
                (0.9, -0.2),
                (0.45, -0.85),
                (-0.45, -0.85),
                (-0.9, -0.2),
                (-0.4, 0.35),
            )
        ]
        sh.fill(loop(body, 60), col("#fff0c0"), 0.96, K, 4)
        sh.line([X(-0.5, 0.35), X(0.5, 0.35)], 7, BLUE)
        sh.text(("W⁺", "W⁻")[k], X(0, -0.45), 36, BLUE, 1, np.angle(up) - np.pi / 2)


def finish():
    glaze = 1 + 0.015 * noise(6, 1.5, 9)[..., None]
    y, x = _ROWS / W - 0.5, _COLS / W - 0.5
    edge = (1.06 - 0.45 * (x * x + y * y))[..., None]
    return lambda im: _byte(im / 255.0 * glaze * edge)
