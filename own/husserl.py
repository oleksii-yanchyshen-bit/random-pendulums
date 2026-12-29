"""The world is put in brackets. Outside it stays the hazy one we believe in; between the brackets
only what appears is left, sharp and with all its sides. A ground glass that finds its focus."""

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from artists import K, Sheet, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, PAPER, RED = col("#1b2a3f"), col("#f7f4ea"), col("#d2492a")


def motion(rng):
    s = Scene(g=7.0, d=0.0025, half=5.4)
    s.pair = []
    for m in (-1, 1):  # the brackets
        q = s.node((2.75 * m, -0.1), 0.4, 1.5)
        for d in (1, -1):
            post = s.node((2.75 * m, -0.1 + 7 * d), 0.1)
            s.drive[post] = ((0, 0), (1, 1), (0, 0))
            s.edge(post, q, 40, "hide")
        side = s.node((7.5 * m, -0.1), 0.1)
        s.drive[side] = ((0, 0), (1, 1), (0, 0))
        s.edge(side, q, 3.0, "hide")
        s.vel[q] = (m * rng.uniform(2.0, 2.5), 0)
        s.pair.append(q)
    s.edge(*s.pair, 0.6, "coil")
    s.hero = s.node((0, -1.9), 0.4, 2.0)
    _home(s, s.hero, 22)
    s.vel[s.hero] = (rng.uniform(1.2, 1.7), 0)
    for x, l, a in ((-2.3, 0.8, 0.8), (0.1, 0.5, -0.9), (2.4, 0.8, 0.9)):
        top = s.node((x, 3.95), 0.1)
        s.drive[top] = _sway(rng, 0.25, 0.1, 0.25, 0.45)
        s.pendulum(top, l, a * rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), (0.17, 0.27), 0)
    return s


def ground(st):
    # the natural attitude: a garden room, taken for granted
    v = _ROWS / W
    im = np.stack(
        [
            np.interp(v, (0, 0.45, 0.55, 1), c)
            for c in ((0.42, 0.95, 0.75, 0.36), (0.62, 0.84, 0.66, 0.24), (0.78, 0.60, 0.36, 0.20))
        ],
        -1,
    )
    sh = Sheet(_byte(im))
    r = np.random.default_rng(3)
    for _ in range(150):
        q = complex(r.uniform(0, W), r.uniform(330, 760))
        sh.dot(
            q,
            r.uniform(15, 60),
            col(r.choice(["#5d8a3c", "#89a845", "#c9b24a", "#3f6a45", "#d9803a"])),
            0.6,
        )
    for _ in range(40):
        sh.dot(
            complex(r.uniform(0, W), r.uniform(560, 1060)),
            r.uniform(14, 34),
            col(r.choice(["#ffe9a8", "#ffd27a", "#fff6da"])),
            0.7,
        )
    sh.fill([0j, W, W + 300j, 300j], col("#8a4d2c"))
    for k in range(9):
        sh.line([540 + 130 * (k - 4) + 300j, 540 + 330 * (k - 4)], 7, col("#5a2f1c"))
    return sh.image


def _thing(sh, kind, X, r, line, a=1.0):
    """The same thing as a coloured body or as a bare appearance."""
    c = (lambda h: None) if line else col
    e, w = INK, 4 if line else 0
    if line is False:
        e = None
    P = lambda *v: [X(x, y) for x, y in v]
    if kind == 0:  # an apple
        sh.fill(
            loop(
                P(
                    (0, 0.75),
                    (0.6, 0.95),
                    (1.05, 0.2),
                    (0.55, -0.95),
                    (0, -0.8),
                    (-0.55, -0.95),
                    (-1.05, 0.2),
                    (-0.6, 0.95),
                ),
                60,
            ),
            c("#cf3f28"),
            a,
            e,
            w,
        )
        sh.line(P((0, 0.7), (0.12, 1.3)), 6, INK, a)
        sh.fill(
            loop(P((0.12, 1.1), (0.5, 1.5), (0.95, 1.3), (0.5, 1.05)), 24), c("#5d8a3c"), a, e, w
        )
    elif kind == 1:  # a die: never more than three faces at once
        sh.fill(P((-0.9, -0.7), (0.4, -0.9), (0.4, 0.4), (-0.9, 0.6)), c("#f2ead6"), a, e, w)
        sh.fill(P((0.4, -0.9), (1.0, -0.4), (1.0, 0.8), (0.4, 0.4)), c("#c8b48c"), a, e, w)
        sh.fill(P((-0.9, 0.6), (0.4, 0.4), (1.0, 0.8), (-0.25, 0.98)), c("#fffaf0"), a, e, w)
        for x, y in ((-0.6, 0.3), (-0.25, -0.15), (0.1, -0.6)):
            sh.dot(X(x, y), 0.11 * r, INK, a)
        sh.dot(X(0.7, -0.05), 0.10 * r, RED, a)
    else:  # a cup
        sh.line(
            X(0.95, 0.05) + 0.4 * r * np.exp(1j * np.linspace(0, 6.3, 30)),
            4 if line else 11,
            INK if line else col("#e9e2d2"),
            a,
        )
        sh.fill(P((-0.95, 0.75), (0.95, 0.75), (0.6, -0.85), (-0.6, -0.85)), c("#efe8d8"), a, e, w)
        sh.fill(
            oval(X(0, 0.75), 0.95 * r, 0.24 * r, np.angle(X(1, 0) - X(0, 0))), c("#6b3a1e"), a, e, w
        )


def _bracket(sh, q, m, t):
    h, w, d = 440, 66, 28
    z = [
        q + v
        for v in (
            1j * h,
            -m * w + 1j * h,
            -m * w + 1j * (h - 34),
            -m * d + 1j * (h - 34),
            -m * d - 1j * (h - 34),
            -m * w - 1j * (h - 34),
            -m * w - 1j * h,
            -1j * h,
        )
    ]
    sh.glow(np.array(z) + 8 - 10j, K, 9, 0.35)
    sh.fill(z, RED, 1, INK, 6)


def _world(sh, st, f, t, line):
    s = st.s
    c = st.Z(st.node[s.hero, f])
    if line:
        tone = (
            lambda v: INK
            + (PAPER - INK) * np.clip(1.18 * np.dot(v, (0.35, 0.5, 0.15)), 0, 1) ** 0.95
        )
    else:
        tone = None
    _sit(sh, st, c, 165, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), True, tone, 0.8)
    for joints, up, k in bobs(st, f):
        size = 62
        sh.line(joints, 3 if line else 9, INK)
        if line:
            for back in (18, 12, 6):  # it is given only by its sides, one after another
                g = max(0, f - back)
                z = st.Z(st.J[st.pend[k]][:, g])
                u = -st.unit(st.pend[k], g)
                _thing(
                    sh,
                    k,
                    lambda x, y: z[-1] + size * u * (y - 1j * x),
                    size,
                    True,
                    0.42 - 0.018 * back,
                )
            sh.dot(joints[1], 7, RED)
        X = lambda x, y: joints[-1] + size * up * (y - 1j * x)
        if line:
            _thing(sh, k, X, size, False, 0.16)
        _thing(sh, k, X, size, line)


def paint(sh, st, f, t):
    a, b = st.Z(st.node[st.s.pair, f])
    _world(sh, st, f, t, False)
    haze = sh.im[..., :3][::4, ::4].astype(np.float32)
    haze = np.stack([gaussian_filter(haze[..., i], 3.3) for i in range(3)], -1)
    wide = np.clip(zoom(haze, (4, 4, 1), order=1), 0, 255).astype(np.uint8)
    pure = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    mid = (a + b) / 2
    for r in np.arange(60, 900, 60):  # the horizon of what may still appear
        pure.ring(mid, r, 1.6, INK, 0.16)
    for w in np.arange(24) * np.pi / 12:
        pure.line([mid + 60 * np.exp(1j * w), mid + 900 * np.exp(1j * w)], 1.2, INK, 0.13)
    _world(pure, st, f, t, True)
    lo, hi = (int(np.clip(v.real, 0, W)) for v in (a, b))
    top, low = int(W - (a.imag + 440)), int(W - (a.imag - 440))
    sh.im[..., :3] = wide
    if hi > lo:
        y0, y1 = np.clip((top, low), 0, W)
        sh.im[y0:y1, lo:hi, :3] = pure.im[y0:y1, lo:hi, :3]
    for d in (413, -413):
        z = helix(a + 1j * d - 4, b + 1j * d + 4, 13, 17)
        sh.line(z, 9, INK)
        sh.line(z, 4, RED)
    _bracket(sh, a, -1, t)
    _bracket(sh, b, 1, t)


def finish():
    g = (0.022 * noise(7, 0.7) + 0.012 * noise(8, 1.6))[..., None].astype(np.float32)
    R = np.hypot(_COLS - 539.5, _ROWS - 539.5) / 763
    dark = (1 - 0.35 * np.clip(R - 0.45, 0, 1) ** 1.3)[..., None].astype(np.float32)
    return lambda im: _byte((im / 255.0 + g) * dark)
