"""The lamps of a cathedral, timed by a pulse: they swing wide or narrow, and still keep
step. A page from a notebook, in brown ink, wash and a little red chalk."""

import numpy as np

from artists import (
    Flat,
    Sheet,
    bobs,
    helix,
    loop,
    noise,
    oval,
    springs,
    _COLS,
    _ROWS,
    _byte,
)
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _tilt

INK, PAPER, CHALK = col("#3c2413"), col("#ecdcb8"), col("#b0412a")
L = 4.15  # all three chains are equally long


def motion(rng):
    s = Scene(g=9.8, d=0.004, half=5.4)
    s.lamps, side = [], rng.choice((-1, 1))
    for x, a in ((-3.4, 0.17), (0.0, 0.50), (3.35, 0.30)):
        top = s.node((x, 5.15), 0.2)
        s.drive[top] = ((0, 0), (1, 1), (0, 0))
        a = side * a * rng.uniform(0.92, 1.08)
        q = s.node((x + L * np.sin(a), 5.15 - L * np.cos(a)), 0.4, 1.6)
        s.edge(top, q, 900, "chain")
        s.lamps.append((top, q))
    for _, q in s.lamps:
        s.bob(q, rng, 0.36, 2)
    s.hero = s.node((-2.35, -1.75), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(0.8, 1.3), 0)
    s.pulse = s.node((2.2, -2.2), 0.3, 0.8)  # the only clock at hand
    for m in (-1, 1):
        post = s.node((2.2 + 2.7 * m, -1.7), 0.1)
        s.drive[post] = ((0, 0.10), (1.2, 1.2), (0, 0))
        s.edge(post, s.pulse, 30, "coil")
    _home(s, s.pulse, 12)
    return s


def ground(st):
    im = PAPER * (1 + 0.025 * noise(7, 1.2, 40))[..., None]
    sh = Sheet(_byte(im))
    wash = lambda z, a: sh.fill(z, INK, a)
    V = 580 + 470j  # the nave, drawn towards one point
    for m in (-1, 1):
        for j in range(6):
            u, v = 0.80**j, 0.80 ** (j + 1)
            x0, x1 = V.real + m * 620 * u, V.real + m * 620 * v
            y = lambda h, k: V.imag + h * k
            for r in range(9):  # Pisa: stripes of dark and light marble
                h0, h1 = -330 + 108 * r, -330 + 108 * r + 54
                xm = x0 + (x1 - x0) * 0.28
                k = u + (v - u) * 0.28
                wash(
                    [
                        x0 + 1j * y(h0, u),
                        xm + 1j * y(h0, k),
                        xm + 1j * y(h1, k),
                        x0 + 1j * y(h1, u),
                    ],
                    0.20,
                )
            a = np.linspace(0, np.pi, 24)
            xm = x0 + (x1 - x0) * 0.64
            arch = (
                xm
                + (x1 - x0) * 0.36 * np.cos(a) * 1.0
                + 1j * (y(140, (u + v) / 2) + 190 * (u + v) / 2 * np.sin(a) * 0.8)
            )
            wash(
                np.concatenate(
                    [
                        arch,
                        [
                            arch[-1].real + 1j * y(-330, (u + v) / 2),
                            arch[0].real + 1j * y(-330, (u + v) / 2),
                        ],
                    ]
                ),
                0.16 + 0.04 * j,
            )
            sh.line(arch, 3, INK, 0.7)
            sh.line([x0 + 1j * y(-330, u), x0 + 1j * y(640, u)], 2.5, INK, 0.6)
    for x in np.linspace(-1500, 2700, 15):
        sh.line([V, x + 0j], 1.6, INK, 0.35)
    for j in range(7):
        y0 = V.imag - 330 * 0.80**j * 1.35
        sh.line([0 + 1j * y0, W + 1j * y0], 1.6, INK, 0.30)
    r = np.random.default_rng(2)
    for q, a, b in ((930 + 120j, 60, 46), (120 + 930j, 44, 40)):  # a glass stood here
        sh.line(oval(q, a, b, 0.2, True), 5, INK, 0.12)
    fine = st.node[[q for _, q in st.s.lamps]] - st.node[[a for a, _ in st.s.lamps]]
    st.angle = np.angle(1j * fine)  # 0 when a lamp hangs straight down
    return sh.image


def _hatch(sh, z, r, a, n, w=2.0, alpha=0.6):
    for k in np.linspace(-0.8, 0.8, n):
        h = r * np.sqrt(1 - k * k)
        e = np.exp(1j * a)
        sh.line([z + e * (1j * k * r - 0.6 * h), z + e * (1j * k * r + 0.6 * h)], w, INK, alpha)


def _lamp(sh, q, up, r, t, i):
    X = lambda x, y: q + r * up * (y - 1j * x)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    sh.glow(oval(X(0, 0.45), 1.7 * r, 1.4 * r), col("#fff6d8"), 0.45 * r, 0.8)
    for y, w in ((-0.1, 1.45), (-0.85, 1.0)):  # two crowns of candles
        rim = np.array(
            [X(w * np.cos(a), y + 0.2 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
        )
        sh.line(rim, 0.16 * r, INK)
        sh.line(rim, 0.07 * r, col("#c99a4e"))
        for a in np.arange(8) * np.pi / 4 + 0.2:
            p = X(w * np.cos(a), y + 0.2 * np.sin(a))
            sh.line([p, p + 0.42j * r], 0.11 * r, PAPER * 1.05)
            sh.line([p - 0.05 * r, p - 0.05 * r + 0.42j * r], 1.6, INK)
            g = p + 0.42j * r
            fl = 0.05 * np.sin(9 * t + 5 * a + i)
            sh.fill(
                loop(
                    [g, g + r * (0.10 + 0.16j), g + r * (fl + 0.40j), g + r * (-0.10 + 0.16j)], 16
                ),
                CHALK,
                0.85,
            )
    for m in (-1, 0, 1):
        sh.line(curve(P((0.0, 1.5), (0.8 * m, 0.8), (1.35 * m, -0.1)), 14), 0.07 * r, INK)
    sh.line(P((0, 1.5), (0, -1.0)), 0.13 * r, INK)
    sh.dot(X(0, -1.15), 0.2 * r, col("#c99a4e"), 1, 1, 0, INK, 3)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    for i, (a, b) in enumerate(s.lamps):  # what each has swept so far, in red chalk
        A, top = st.angle[i], z[a]
        lo, hi = A[: f + 1].min(), A[: f + 1].max()
        arc = np.linspace(lo, hi, 30)
        sh.line(top - 1j * (L * 100 + 128) * np.exp(1j * arc), 4, CHALK, 0.75)
        for e in (lo, hi):
            p = top - 1j * (L * 100 + 128) * np.exp(1j * e)
            sh.line([p - 16j * np.exp(1j * e), p + 16j * np.exp(1j * e)], 4, CHALK, 0.75)
            sh.line([top, p], 1.5, CHALK, 0.35)
    for (a, b), (joints, up, i) in zip(s.lamps, bobs(st, f)):
        d = (z[a] - z[b]) / abs(z[a] - z[b])
        n = int(abs(z[a] - z[b]) / 17)
        for k in range(n):  # a chain
            p = z[b] + d * (90 + 17 * k)
            if abs(p - z[b]) < abs(z[a] - z[b]):
                sh.line(oval(p, 9, 4.5 if k % 2 else 1.5, np.angle(d), True, 12), 2.6, INK)
        sh.line(joints, 3, INK)  # a tassel below, a pendulum on the pendulum
        sh.dot(joints[1], 6, CHALK)
        q = joints[-1]
        sh.fill(
            [q + 9j * up, q - 9j * up, q - 30 * up - 14j * up, q - 30 * up + 14j * up],
            CHALK,
            0.85,
            INK,
            2,
        )
        _lamp(sh, z[b], d, 62, t, i)
    w = z[s.pulse]
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 9, 12), 4, INK)
    beat = np.exp(-7 * ((1.2 * t) % 1))
    big = 78 * (1 + 0.16 * beat)
    H = lambda *v: np.array([w + big * complex(x, y) for x, y in v])
    sh.glow(oval(w, 130, 130), PAPER, 30, 0.8)
    for v, d in (
        (((-0.10, 0.5), (-0.15, 1.2), (0.25, 1.55), (0.62, 1.25), (0.65, 0.95)), 27),
        (((0.28, 0.45), (0.10, 1.0), (-0.35, 1.25), (-0.75, 1.1)), 20),
    ):
        sh.line(curve(H(*v), 24), d, INK)  # vessels
        sh.line(curve(H(*v), 24), d - 8, col("#d9b184"))
    body = loop(
        H(
            (0.0, 0.62),
            (0.55, 0.72),
            (0.95, 0.25),
            (0.70, -0.45),
            (0.12, -1.12),
            (-0.45, -0.70),
            (-0.85, 0.05),
            (-0.55, 0.66),
        ),
        80,
    )
    sh.fill(body, col("#c4684a"), 1, INK, 5)
    for v in (
        ((0.0, 0.60), (0.12, 0.0), (-0.02, -0.9)),
        ((0.10, 0.1), (0.45, -0.1), (0.6, -0.4)),
        ((0.06, -0.25), (-0.3, -0.3), (-0.5, -0.1)),
    ):
        sh.line(curve(H(*v), 16), 5, INK, 0.8)
    for k in range(10):
        a, b = H((-0.62 + 0.10 * k, 0.45 - 0.09 * k), (-0.40 + 0.09 * k, 0.10 - 0.10 * k))
        sh.line([a, b], 2.4, INK, 0.55)
    for k in range(3):
        for a in (0.1, np.pi - 0.1):
            sh.line(
                w
                + (112 + 24 * k + 20 * (1 - beat)) * np.exp(1j * (a + np.linspace(-0.4, 0.4, 10))),
                5,
                CHALK,
                beat,
            )
    c = z[s.hero]
    g = lambda v: INK + (PAPER * 1.04 - INK) * np.clip(
        1.15
        * np.dot(v, (0.34, 0.5, 0.16)) ** 0.75
        * min(1, 0.3 + 2.4 * np.dot(v, (0.34, 0.5, 0.16))),
        0,
        1,
    )
    sh.glow(oval(c + 40j, 190, 210), PAPER, 40, 0.75)
    portrait(
        Flat(sh, g, 0.9),
        c,
        146,
        _tilt(st, s.hero, f),
        0.08 + 0.06 * np.sin(3 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "galileo",
    )
    for j in range(9):  # a shadow laid in with the pen
        p = c + 146 * (0.35 + 0.05 * j) + 1j * 146 * (-0.95 + 0.16 * j) * 0.9
        sh.line([p, p + 26 + 40j], 2.4, INK, 0.5)
    # the page's margin keeps the score: a dot a heartbeat, a stroke a swing
    strip = [30 + 26j, W - 30 + 26j, W - 30 + 116j, 30 + 116j]
    sh.fill([0, W, W + 100j, 100j], PAPER)
    sh.fill(strip, PAPER * 1.03, 1, INK, 3)
    now, scale = 990, 118.0
    x = np.arange(max(0, f - 190), f + 1)
    for i, c0 in enumerate((INK, CHALK, INK * 1.8)):
        v = st.angle[i, x] / 0.62
        sh.line(now - scale * (f - x) / 24 + 1j * (72 + 34 * v), 3.5 if i == 1 else 2.5, c0)
    for k in range(int(1.2 * t) + 1):
        p = now - scale * (t - k / 1.2)
        if p > 45:
            sh.dot(p + 34j, 5, CHALK)


def finish():
    y, x = _ROWS / W - 0.5, _COLS / W - 0.5
    edge = np.clip(1.06 - 0.9 * (np.maximum(abs(x), abs(y)) * 2) ** 9 * 0.35, 0, 1)[..., None]
    old = np.array([1.0, 0.985, 0.95])
    return lambda im: _byte(im / 255.0 * edge * old)
