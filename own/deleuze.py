"""The Fold: a baroque house whose upper floor has no windows, only drapery folding for
ever, and whose lower floor has five, one for each sense. The philosopher looks out."""

import numpy as np

from artists import (
    K,
    SNOW,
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
from scenes.techniques import _home, _sway
from thinkers import _tilt

GOLD, STONE = col("#d8a848"), col("#d9cbb4")


def motion(rng):
    s, k = Scene(g=2.6, d=0.010, half=5.4), rng.uniform(0.9, 1.15)
    n, m = 15, 6  # ribs of the cloth, and points on a rib
    s.cloth = []
    phase = rng.uniform(0, 6)
    for i, x in enumerate(np.linspace(-5.1, 5.1, n)):
        rib = []
        for j, y in enumerate(np.linspace(4.7, -1.25, m)):
            q = s.node((x, y), 0.1, 0.10)
            if j == 0:
                s.drive[q] = (
                    (0.24, 0.05),
                    (rng.uniform(0.35, 0.5), 0.5),
                    (phase + 0.8 * i, 0.6 * i),
                )
            else:
                s.vel[q] = (2.6 * np.sin(0.9 * i + 0.5 * j + phase), 0.6 * np.cos(i + phase))
                s.edge(rib[-1], q, 46 * k, "hide")
            rib.append(q)
        if s.cloth:
            for a, b in list(zip(s.cloth[-1], rib))[1:]:
                s.edge(a, b, 9 * k, "hide")
        s.cloth.append(rib)
    for rib in (s.cloth[0], s.cloth[-1]):
        for q in rib[1:]:
            _home(s, q, 2.5)
    s.hero = s.node((0.1, 1.45), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(1.0, 1.8), 0.5)
    s.senses = []
    for x in np.linspace(-4.1, 4.1, 5):  # everything outside comes in on a spring
        q = s.node((x, -2.35), 0.1, 0.35)
        top = s.node((x, -1.6), 0.1)
        s.drive[top] = _sway(rng, 0.05, 0.08, 0.5, 1.0)
        s.edge(top, q, 26, "coil")
        _home(s, q, 3)
        s.bob(q, rng, 0.56, 3.5)
        s.senses.append(q)
    return s


def ground(st):
    v = noise(12, 3, 40)
    vein = np.exp(-((np.sin(_COLS / 70 + 1.5 * noise(7, 60)) * 9) ** 2) * 2)
    im = STONE * (0.96 + 0.03 * v - 0.12 * vein)[..., None]
    im[: int(W * 0.63)] *= np.array([0.20, 0.13, 0.17])
    sh = Sheet(_byte(im))
    for y, h, c in ((388, 30, STONE * 1.05), (372, 14, STONE * 0.72), (358, 12, GOLD)):  # cornice
        sh.fill([1j * y, W + 1j * y, W + 1j * (y + h), 1j * (y + h)], c)
    for x in range(20, W, 40):
        sh.fill([x + 362j, x + 16 + 362j, x + 16 + 374j, x + 374j], STONE * 1.08)
    sh.fill([0, W, W + 34j, 34j], STONE * 0.6)
    for x in np.linspace(130, 950, 5):  # five windows
        arch = np.concatenate(
            [[x + 74 + 44j], x + 250j + 74 * np.exp(1j * np.linspace(0, np.pi, 30)), [x - 74 + 44j]]
        )
        sh.fill(x + 180j + (arch - x - 180j) * 1.15, STONE * 0.78, 1, STONE * 0.45, 4)
        sh.glow(arch, col("#0e0a12"), 7)
        sh.fill(arch, col("#1a1626"))
        sh.volume(
            loop([x + v for v in (-26 + 352j, 26 + 352j, 14 + 316j, -14 + 316j)], 24), GOLD, 0.8
        )
    for x in (32, 232, 437, 643, 848, 1048):
        sh.volume(
            [x - 15 + 44j, x + 15 + 44j, x + 13 + 346j, x - 13 + 346j],
            STONE * 1.02,
            0.7,
            STONE * 0.45,
        )
    return sh.image


def _drape(sh, st, f, t, lo, hi):
    """The cloth between two ribs; pinched it folds deeper, pulled it goes smooth."""
    G = st.Z(st.node[np.array(st.s.cloth), f])  # ribs x points
    n, m = G.shape
    rows = np.linspace(0, m - 1, 26)
    j = np.minimum(rows.astype(int), m - 2)
    w = rows - j
    w = w * w * (3 - 2 * w) * 0.35 + w * 0.65
    R = G[:, j] * (1 - w) + G[:, j + 1] * w
    R[:, 0] = G[:, 0] + 25j
    sub = 7
    red, dark, light = col("#a3213a"), col("#23060f"), col("#f2a08c")
    for i in range(lo, hi):
        a, b = R[i], R[i + 1]
        wide = np.abs((b - a).real) / 73.0
        depth = np.clip(1.25 - 0.75 * wide, 0.12, 1)
        for q in range(sub):
            u0, u1 = q / sub, (q + 1) / sub
            um = (u0 + u1) / 2
            lit = 0.5 - 0.5 * np.cos(2 * np.pi * um) + 0.30 * np.sin(2 * np.pi * um)
            for r in range(0, 25, 2):
                k = np.arange(r, min(26, r + 3))
                d = depth[k].mean()
                shade = 0.52 * (1 - d) + lit * d + 0.10 * np.sin(5 * um + 0.5 * r + i)
                c = (
                    dark + (red - dark) * min(1, shade * 1.7)
                    if shade < 0.59
                    else red + (light - red) * min(1, (shade - 0.59) * 1.5)
                )
                e0, e1 = a[k] * (1 - u0) + b[k] * u0, a[k] * (1 - u1) + b[k] * u1
                sh.fill(np.concatenate([e0 - 0.8, (e1 + 0.8)[::-1]]), c)
        hem = np.array(
            [a[-1] * (1 - u) + b[-1] * u - 7j * np.sin(np.pi * u) for u in np.linspace(0, 1, 9)]
        )
        sh.line(hem, 13, GOLD * 0.62)
        sh.line(hem + 2j, 7, GOLD * 1.1)
        for u in (0.25, 0.75):
            p = hem[int(8 * u)]
            sh.line([p, p - 24j], 6, GOLD)
    for i in range(lo, hi + 1):
        sh.ring(G[i, 0] + 18j, 13, 6, GOLD)


def _sense(sh, q, up, kind, t):
    X = lambda x, y: q + 33 * up * (y - 1j * x)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    skin, line = col("#eab894"), col("#5a2a24")
    if kind == 0:  # sight
        sh.fill(
            loop(P((-1.3, 0), (-0.5, 0.65), (0.5, 0.65), (1.3, 0), (0.5, -0.6), (-0.5, -0.6)), 50),
            SNOW,
            1,
            line,
            4,
        )
        sh.dot(X(0.25 * np.sin(1.3 * t), 0), 17, col("#3a7a9a"))
        sh.dot(X(0.25 * np.sin(1.3 * t), 0), 8, K)
    elif kind == 1:  # hearing
        sh.volume(
            loop(
                P(
                    (0.0, 1.1),
                    (0.75, 0.75),
                    (0.7, 0.0),
                    (0.25, -0.5),
                    (0.0, -1.05),
                    (-0.45, -0.8),
                    (-0.4, 0.4),
                ),
                60,
            ),
            skin,
            0.7,
            line,
        )
        sh.line(
            curve(
                P((-0.2, 0.3), (0.1, 0.75), (0.45, 0.45), (0.3, 0.0), (0.0, -0.2), (0.05, -0.55)),
                24,
            ),
            5,
            line,
        )
    elif kind == 2:  # smell
        sh.volume(
            loop(
                P(
                    (0.0, 1.1),
                    (0.25, 0.2),
                    (0.85, -0.45),
                    (0.45, -0.8),
                    (0, -0.7),
                    (-0.45, -0.8),
                    (-0.85, -0.45),
                    (-0.25, 0.2),
                ),
                60,
            ),
            skin,
            0.8,
            line,
        )
        for m in (-1, 1):
            sh.dot(X(0.33 * m, -0.6), 5, line, 1, 0.6)
    elif kind == 3:  # taste
        sh.fill(
            loop(P((-1.0, 0.45), (0, 0.65), (1.0, 0.45), (0.4, 0.1), (-0.4, 0.1)), 40),
            col("#c23a44"),
            1,
            line,
            3,
        )
        sh.volume(
            loop(
                P(
                    (-0.45, 0.3),
                    (0.45, 0.3),
                    (0.5, -0.7),
                    (0, -1.15 - 0.15 * np.sin(5 * t)),
                    (-0.5, -0.7),
                ),
                40,
            ),
            col("#ee7f86"),
            0.7,
            col("#8a2030"),
        )
    else:  # touch, with the nails he never cut
        sh.volume(
            loop(
                P((-0.5, 0.9), (0.5, 0.9), (0.62, 0.1), (0.3, -0.25), (-0.5, -0.2), (-0.6, 0.2)), 40
            ),
            skin,
            0.7,
            line,
        )
        for i, x in enumerate((-0.42, -0.14, 0.14, 0.42)):
            y = -0.85 - 0.12 * (i in (1, 2)) + 0.07 * np.sin(4 * t + i)
            sh.line(P((x, -0.1), (x, y)), 9, skin)
            sh.tape(
                P((x, y + 0.05), (x + 0.03, y - 0.25), (x + 0.12, y - 0.5)),
                np.array([7, 6, 1.0]),
                col("#f8ecd8"),
            )
        sh.line(P((0.5, 0.35), (0.95, -0.15)), 10, skin)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    c, r = z[s.hero], 150
    _drape(sh, st, f, t, 0, 14)
    low = sh.image
    sh.glow(oval(c + 8j, 1.15 * r, 1.45 * r), col("#14040a"), 24, 0.95)  # he parts the curtain
    rot = _tilt(st, s.hero, f)
    portrait(
        Flat(sh, lambda v: np.clip(v * np.array([1.05, 0.98, 0.90]), 0, 1)),
        c,
        r,
        rot,
        0.08 + 0.07 * np.sin(4 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "deleuze",
    )
    X = lambda x, y: c + r * (x + 1j * y) * np.exp(1j * rot)
    felt = col("#2e2a30")  # the hat
    sh.fill(
        loop(
            [
                X(x, y)
                for x, y in (
                    (-1.35, 0.78),
                    (-0.6, 0.98),
                    (0.6, 0.98),
                    (1.35, 0.78),
                    (0.7, 0.62),
                    (-0.7, 0.62),
                )
            ],
            60,
        ),
        felt * 0.8,
        1,
        K,
        5,
    )
    sh.fill(
        loop(
            [
                X(x, y)
                for x, y in (
                    (-0.78, 0.86),
                    (-0.7, 1.6),
                    (-0.2, 1.72),
                    (0, 1.6),
                    (0.2, 1.72),
                    (0.7, 1.6),
                    (0.78, 0.86),
                )
            ],
            60,
        ),
        felt,
        1,
        K,
        5,
    )
    sh.line([X(-0.77, 0.98), X(0.77, 0.98)], 17, col("#6a2030"))
    # folds in front: the cloth goes on over his shoulders
    edge = c.imag - 1.18 * r + 26 * np.sin(np.arange(W) / 95 + 1.2 * t)
    y = (W - np.arange(W))[:, None]
    side = np.abs(np.arange(W) - c.real) / (1.55 * r)
    keep = np.clip((edge[None, :] + 230 * np.clip(side - 0.45, 0, 2)[None, :] - y) / 5, 0, 1)[
        ..., None
    ]
    sh.im[..., :3] = (sh.im[..., :3] * (1 - keep) + low * keep).astype(np.uint8)
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 5, 9), 4.5, GOLD)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, GOLD)
        sh.dot(joints[1], 9, SNOW, 1, 1, 0, GOLD * 0.6, 3)
        _sense(sh, joints[-1], up, k, t)


def finish():
    y, x = _ROWS / W - 0.45, _COLS / W - 0.5
    edge = np.clip(1.13 - 0.9 * (x * x + y * y), 0, 1)[..., None] * (
        1 + 0.012 * noise(2, 1.0)[..., None]
    )
    return lambda im: _byte(im / 255.0 * edge)
