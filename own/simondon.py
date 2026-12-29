"""A machine becomes a being of its own when every part of it does several jobs at once. A page of a
workshop manual: the engine and he himself come in parts, draw together, and then both run."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, PAPER, RED = col("#1d2a44"), col("#f3efdf"), col("#d9482b")
STEEL, PALE, OCHRE, MINT = col("#9fb2bd"), col("#d5dfe0"), col("#e6b23c"), col("#8fbf9f")
CUTS = (-0.98, -0.32, 0.50)  # where the head comes apart, in radii
R, HEAD = 150, 285 + 520j


def motion(rng):
    s, k = Scene(g=5.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    chain = lambda x, ys: [s.node((x, y), 0.3, 0.7) for y in ys]
    s.head = chain(-2.55, (-2.6, -0.6, 0.6, 2.6))
    s.engine = chain(2.6, (-2.4, -0.9, 0.5, 1.9, 3.1))
    for line in (s.head, s.engine):
        s.drive[line[0]] = ((0, 0.02), (1, 1.0), (0, 0))
        for i, q in enumerate(line[1:]):
            _home(s, q, 3.0)
            s.vel[q] = (rng.uniform(-0.9, 0.9), rng.uniform(1.2, 2.2) * rng.choice((-1, 1)))
        for a, b in zip(line, line[1:]):
            s.edge(a, b, 9 * k, "part")
    for x in (-4.3, 0.05):
        top = s.node((x, 3.95), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.03, 0.4, 0.7)
        s.pendulum(top, 0.5, rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), (0.12, 0.28), 0)
    return s


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    for v in range(0, W, 27):
        for a, b in ((v, v + 1j * W), (1j * v, W + 1j * v)):
            sh.line([a, b], 1.0, col("#c9d3cf"), 0.75)
    sh.line([28 + 28j, 1052 + 28j, 1052 + 1052j, 28 + 1052j, 28 + 28j, 60 + 28j], 5, INK)
    sh.fill([28 + 975j, 1052 + 975j, 1052 + 1052j, 28 + 1052j], INK)
    sh.text("DU MODE D'EXISTENCE", 300 + 1000j, 36, PAPER, 1, 0, "poster")
    sh.text("PLANCHE 1958", 890 + 1000j, 30, OCHRE, 1, 0, "poster")
    rows = (
        "1 idée",
        "2 regard",
        "3 parole",
        "4 pull-over",
        "5 bougie",
        "6 cylindre",
        "7 piston",
        "8 bielle",
    )
    for k, words in enumerate(rows):
        sh.text(words, 145 + 250 * (k % 4) + 1j * (88 - 40 * (k // 4)), 25, INK)
    return sh.image


def _apart(t):
    """1: in pieces, 0: assembled; the last part goes in with a click."""
    u = np.clip((t - 1.5) / 7.0, 0, 1)
    late = max(0.0, t - 8.5)
    return float(1 - u * u * (3 - 2 * u)) + 0.05 * np.exp(-3 * late) * np.sin(20 * late)


def _label(sh, n, q, to):
    sh.line([q, to], 2.5, INK)
    sh.dot(to, 5, INK)
    sh.dot(q, 23, SNOW, 1, 1, 0, INK, 3.5)
    sh.text(str(n), q - 10j, 28, INK, 1, 0, "poster")


def _gear(sh, q, r, turn, c, n=11, sq=0.42):
    a = 2 * np.pi * np.arange(4 * n) / (4 * n) + turn
    rad = r * np.where((np.arange(4 * n) // 2) % 2, 1.0, 0.78)
    sh.fill(q + rad * (np.cos(a) + 1j * sq * np.sin(a)), c, 1, INK, 3)
    sh.dot(q, 0.28 * r, PAPER, 1, sq, 0, INK, 3)


def _head(sh, st, f, t, e, at):
    plate = Sheet(0)
    plate.im[..., 1] = 255
    _sit(plate, st, HEAD, R, 0, t, 0.75 * np.exp(1.1j * np.sin(1.1 * t)), True, None, 1.0)
    raw = plate.im[..., :3].astype(np.float32) / 255
    body = np.clip(
        1 - 1.5 * np.clip(raw[..., 1] - np.maximum(raw[..., 0], raw[..., 2]), 0, 1), 0, 1
    )
    raw[..., 1] = np.minimum(raw[..., 1], np.maximum(raw[..., 0], raw[..., 2]) + 0.06)
    x, y = _COLS - HEAD.real, W - _ROWS - HEAD.imag
    wide = (1.05, 0.72, 0.86)
    edge = [R * c - 24 * np.sqrt(np.clip(1 - (x / (R * w)) ** 2, 0, 1)) for c, w in zip(CUTS, wide)]
    # collar and shoulders stay with the pullover
    edge[0] = np.where(
        abs(x) > 0.72 * R, -0.40 * R, np.where(abs(x) > 0.44 * R, -0.74 * R, edge[0])
    )
    for i in range(4):
        cover = body.copy()
        if i:
            cover = cover * np.clip(y - edge[i - 1] + 0.5, 0, 1)
        if i < 3:
            cover = cover * np.clip(edge[i] - y + 1.7, 0, 1)
        dx, dy = int(round(at[i].real)), int(round(at[i].imag))
        a = np.roll(cover, (-dy, dx), (0, 1))[..., None]
        c = np.roll(raw, (-dy, dx), (0, 1))
        im = sh.im[..., :3].astype(np.float32) / 255
        sh.im[..., :3] = _byte(im + (c - im) * a)
        if i < 3 and abs(at[i + 1] - at[i]) > 17:  # the works inside
            q = HEAD + at[i] + 1j * R * CUTS[i]
            w = R * (0.42, 0.62, 0.84)[i]
            sh.dot(
                q,
                w,
                (col("#c98d6c"), col("#f0b99a"), OCHRE)[i],
                1,
                0.2 if i < 1 else 0.23,
                0,
                INK,
                4,
            )
            _gear(sh, q - 0.30 * w, 0.38 * w, 2.1 * t, STEEL)
            _gear(sh, q + 0.32 * w, 0.40 * w, -2.1 * t + 0.2, RED if i else MINT)


def _engine(sh, t, e, at):
    q0 = 795 + 265j
    run = np.clip((t - 8.7) / 1.0, 0, 1)
    turn = 13 * max(0.0, t - 8.7) * run
    shake = 4 * run * (np.sin(31 * t) + 1j * np.sin(37 * t))
    q = [q0 + a + shake for a in at]
    crank, rod, piston, tube, plug = q
    stroke = 34 * np.cos(turn)
    # crankcase and flywheel
    sh.dot(crank - 6j, 118, PALE, 1, 0.86, 0, INK, 6)
    sh.dot(crank - 6j, 80, STEEL, 1, 1, 0, INK, 5)
    for k in range(5):
        sh.dot(crank - 6j + 52 * np.exp(1j * (turn + 1.2566 * k)), 13, PAPER, 1, 1, 0, INK, 4)
    pin = crank - 6j + 34j * np.exp(-1j * turn)
    top = piston - 205j + 1j * (120 + stroke) if e < 0.03 else piston - 60j
    top = 1j * top.imag + piston.real
    big = pin if e < 0.03 else rod + 10j
    small = top if e < 0.03 else rod + 135j
    n = 1j * (small - big) / abs(small - big)
    sh.fill([big + 24 * n, small + 14 * n, small - 14 * n, big - 24 * n], OCHRE, 1, INK, 5)
    for z, r in ((big, 32), (small, 21)):
        sh.dot(z, r, OCHRE, 1, 1, 0, INK, 5)
        sh.dot(z, 0.45 * r, PAPER, 1, 1, 0, INK, 4)
    p = top + 12j
    sh.fill([p - 62 - 36j, p + 62 - 36j, p + 62 + 42j, p - 62 + 42j], MINT, 1, INK, 5)
    for k in range(3):
        sh.line([p - 62 + 1j * (12 + 11 * k), p + 62 + 1j * (12 + 11 * k)], 4, INK)
    # the cylinder: its ribs both cool it and hold it
    glass = 0.55 if e < 0.03 else 1.0
    z = tube
    sh.fill(
        [z - 72 - 100j, z + 72 - 100j, z + 72 + 100j, z - 72 + 100j], PALE, glass * 0.75, INK, 5
    )
    for k in range(7):
        y = z + 1j * (-88 + 29 * k)
        for m in (-1, 1):
            w = 48 + 12 * np.sin(np.pi * k / 6)
            sh.fill(
                [y + 72 * m - 8j, y + (72 + w) * m - 8j, y + (72 + w) * m + 8j, y + 72 * m + 8j],
                RED if run and (k + int(8 * t)) % 7 == 0 else STEEL,
                1,
                INK,
                4,
            )
    sh.fill([z - 90 + 100j, z + 90 + 100j, z + 66 + 142j, z - 66 + 142j], STEEL, 1, INK, 5)
    z = plug
    sh.fill([z - 15 - 34j, z + 15 - 34j, z + 15 + 4j, z - 15 + 4j], STEEL, 1, INK, 4)
    sh.fill([z - 27 + 4j, z + 27 + 4j, z + 27 + 24j, z - 27 + 24j], OCHRE, 1, INK, 4)
    sh.fill([z - 14 + 24j, z + 14 + 24j, z + 9 + 72j, z - 9 + 72j], SNOW, 1, INK, 4)
    if run and np.cos(turn) > 0.55:  # it lives
        a = 2 * np.pi * np.arange(18) / 18
        sh.fill(tube + 74j + np.where(np.arange(18) % 2, 20, 46) * np.exp(1j * a), OCHRE, 1, RED, 5)
    for k in range(5):
        u = (0.55 * t + k / 5) % 1
        if run:
            c = tube + 148 + 40j + 95 * u + 1j * (120 * u + 14 * np.sin(5 * t + k))
            sh.ring(c, 10 + 30 * u, 5, INK, 1 - u)
    return q


def paint(sh, st, f, t):
    s, e = st.s, _apart(t)
    slack = 0.16 + 0.84 * np.clip(e, 0, 1)
    off = lambda line: [1.15 * slack * (st.Z(st.node[n, f]) - st.Z(st.node[n, 0])) for n in line]
    whole = np.clip(e / 0.25, 0, 1)  # once assembled, they move as one
    a = off(s.head)
    a[1] = 0.12 * a[1].real + 1j * abs(a[1].imag)  # the jaw only goes up and down
    a = [whole * z + (1 - whole) * 1.6 * a[2] for z in a]
    at = [a[0] - 34j * e * 0.9, a[1] - 8j * e, a[2] + 48j * e, a[3] + 112j * e]
    b = off(s.engine)
    lift = (0, 60, 235, 325, 500)
    more = (-40, 50, 60, 130, 160)
    b = [z * e if i in (1, 2) else z * max(e, 0.12) for i, z in enumerate(b)]
    bt = [z + 1j * (h * (1 - 0.18 * (1 - e)) + m * e * 0.55) for z, h, m in zip(b, lift, more)]
    axis = 795 + 200j
    for z in ([axis, axis + 730j], [HEAD - 320j, HEAD + 410j]):
        k = np.linspace(0, 1, 23)
        for i in range(0, 22, 2):
            sh.line([z[0] + (z[1] - z[0]) * k[i], z[0] + (z[1] - z[0]) * k[i + 1]], 2.5, RED)
    for lo, hi in ((0, 1), (1, 2), (2, 3)):  # springs hold what is not yet one
        y = 1j * R * CUTS[lo]
        for m in (-1, 1):
            x = (0.30, 0.46, 0.62)[lo] * R * m
            z = helix(HEAD + at[lo] + y + x - 14j, HEAD + at[hi] + y + x - 4j, 4, 11)
            sh.line(z, 7, INK)
            sh.line(z, 3, SNOW)
    base = 795 + 265j
    for i, d0, d1 in ((0, 80, 20), (2, 60, -100), (3, 140, -30)) if e > 0.12 else ():
        for m in (-1, 1):
            j = min(i + 1, 4)
            z = helix(
                base + bt[i] + 40 * m + 1j * d0,
                base + bt[j] + 40 * m * (0.5 if j == 4 else 1) + 1j * d1,
                5,
                11,
            )
            sh.line(z, 7, INK)
            sh.line(z, 3, SNOW)
    _head(sh, st, f, t, e, at)
    q = _engine(sh, t, e, bt)
    for n, i, y in ((1, 3, 0.95), (2, 2, 0.1), (3, 1, -0.62), (4, 0, -1.7)):
        to = HEAD + at[i] + R * (0.62 if i else 0.9) + 1j * R * y
        _label(sh, n, 508 + 1j * (to.imag + 10), to)
    for n, i, x in ((5, 4, 20), (6, 3, 118), (7, 2, 50), (8, 1, 14)):
        to = q[i] + x + (0 if i != 2 else -40j) + (60j if i == 1 else 0)
        _label(sh, n, 1008 + 1j * (to.imag + 12 - 34 * (n == 8)), to)
    if t > 8.7:  # and what was two is one
        jump = 1 + 0.35 * np.exp(-5 * (t - 8.7)) * np.cos(18 * (t - 8.7))
        sh.text("ÇA MARCHE !", 540 + 1j * 165, 54 * jump, RED, 1, 0.05, "poster")
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, INK)
        q = joints[-1]
        X = lambda x, y: q + 34 * up * (y - 1j * x)
        if k:  # a spanner
            sh.fill([X(-0.3, 1.2), X(0.3, 1.2), X(0.3, -0.7), X(-0.3, -0.7)], STEEL, 1, INK, 4)
            sh.fill(
                [
                    X(-0.85, -0.6),
                    X(0.85, -0.6),
                    X(0.95, -1.7),
                    X(0.42, -1.85),
                    X(0.42, -1.1),
                    X(-0.42, -1.1),
                    X(-0.42, -1.85),
                    X(-0.95, -1.7),
                ],
                STEEL,
                1,
                INK,
                4,
            )
        else:  # a nut
            sh.fill(
                [X(1.15 * np.cos(a), 1.15 * np.sin(a)) for a in np.arange(6) * np.pi / 3],
                OCHRE,
                1,
                INK,
                5,
            )
            sh.dot(q, 19, PAPER, 1, 1, 0, INK, 4)
