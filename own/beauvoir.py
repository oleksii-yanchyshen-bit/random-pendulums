"""One is not born, but rather becomes: a sheet of paper dolls whose ready-made roles
swing round Simone de Beauvoir on their springs, and a pair of scissors that is hers."""

import numpy as np

from artists import K, SNOW, Flat, Sheet, bobs, helix, loop, noise, springs, _byte, _COLS, _ROWS
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from portraits import portrait
from thinkers import _tilt


RED, BLUE, PINK, GOLD, MINT = (
    col(c) for c in ("#d8323a", "#2c5a9a", "#f29aa8", "#f0b83c", "#7cc4b0")
)


def _turban(sh, X, r):
    """The turban that she wore from the war on."""
    P = lambda *v: [X(x, y) for x, y in v]
    c, edge = col("#c23a44"), col("#5a141e")
    sh.fill(
        loop(
            P(
                (-0.74, 0.62),
                (-0.86, 1.05),
                (-0.55, 1.52),
                (0.0, 1.70),
                (0.55, 1.52),
                (0.86, 1.05),
                (0.74, 0.62),
                (0.35, 0.78),
                (0, 0.84),
                (-0.35, 0.78),
            ),
            80,
        ),
        c,
        1,
        edge,
        5,
    )
    for m in (-1, 1):
        for a, b in ((0.95, 1.20), (1.20, 1.42), (0.75, 0.98)):
            sh.line(curve(P((0.80 * m, a), (0.42 * m, b), (0.05 * m, 1.12)), 16), 4, edge)
    sh.fill(
        loop(P((0, 1.34), (0.17, 1.2), (0.17, 1.0), (0, 0.88), (-0.17, 1.0), (-0.17, 1.2)), 30),
        c * 1.12,
        1,
        edge,
        5,
    )


def motion(rng):
    s, k = Scene(g=5.0, d=0.012, half=5.4), rng.uniform(0.85, 1.2)
    s.hero = s.node((0, 0.6), 0.4, 2.2)
    _home(s, s.hero, 22)
    s.vel[s.hero] = (rng.uniform(1.0, 1.8), 0)
    s.roles = []
    for x, y in ((-3.75, 2.0), (3.75, 2.0), (-3.7, -2.2), (3.7, -2.2)):
        q = s.node((x, y), 0.4, 0.9)
        s.vel[q] = rng.normal(0, 2.8, 2)
        arms = []
        for m in (-1, 1):  # shoulders, so that a dress can turn
            a = s.node((x + 0.75 * m, y + 0.75), 0.1, 0.25)
            s.edge(q, a, 70, "hide")
            arms.append(a)
        s.edge(*arms, 70, "hide")
        for m, a in zip((-1, 1), arms):
            top = s.node((x + 0.9 * m, 4.95 if y > 0 else 0.3), 0.1)
            s.drive[top] = _sway(rng, 0.22, 0.16, 0.4, 0.8)
            s.edge(top, a, 17 * k, "coil")
        s.edge(arms[0] if x > 0 else arms[1], s.hero, 7 * k, "pull")
        s.bob(q, rng, 0.62, 3)
        _home(s, q, 3)
        s.roles.append((q, *arms))
    s.slack["pull"] = 0.8
    s.cut = s.node((0, 4.75), 0.2)
    s.drive[s.cut] = _sway(rng, 0.8, 0.12, 0.25, 0.4)
    s.pendulum(s.cut, 0.62, rng.uniform(-0.8, 0.8), (0.15, 0.24), rng.uniform(-1, 1))
    return s


def ground(st):
    n = noise(6, 1.2, 40)[..., None]
    im = np.ones((W, W, 3)) * col("#f3e6c8") + 0.012 * n
    dots = (_ROWS % 27 - 13) ** 2 + ((_COLS + 13 * (_ROWS // 27 % 2)) % 27 - 13) ** 2 < 14
    im[dots] = im[dots] * 0.72 + col("#8fc4b8") * 0.28
    sh = Sheet(_byte(im))
    for m in (0, 1):  # a frame with the stitches of a pattern
        q = 26 + 14 * m
        box = np.array(
            [q + 1j * q, W - q + 1j * q, W - q + 1j * (W - q), q + 1j * (W - q), q + 1j * q]
        )
        sh.line(box, 7 if m == 0 else 2.5, BLUE if m == 0 else RED)
    return sh.image


def _cut(sh, z, c, w=9):
    """A paper shape: shadow, white margin, colour and the dashed line of the scissors."""
    z = np.asarray(z, complex)
    sh.glow(z + 7 - 9j, K, 6, 0.35)
    sh.line(np.append(z, z[:2]), 2.6 * w, SNOW)
    sh.fill(z, c, 1, col("#2a2230"), 3)
    d = np.append(z, z[0])
    x = np.concatenate([[0], np.cumsum(abs(np.diff(d)))])
    e = d + 0
    n = np.gradient(e)
    out = e - 1j * n / (abs(n) + 1e-6) * -1.05 * w
    for a in np.arange(0, x[-1], 20):
        u = np.array([a, a + 10])
        sh.line(np.interp(u, x, out.real) + 1j * np.interp(u, x, out.imag), 1.6, col("#7a7280"))


def _tab(sh, a, d):
    n = 1j * d
    sh.fill(
        [a - 11 * n, a + 11 * n, a + 9 * n + 24 * d, a - 9 * n + 24 * d], SNOW, 1, col("#7a7280"), 2
    )


def _smooth(X, pts, n=70):
    return loop([X(x, y) for x, y in pts], n)


def _role(sh, q, a, b, kind, t):
    e = (b - a) / abs(b - a)
    X = lambda x, y: q + 100 * e * (x + 1j * y)
    for m in (-1, 1):
        _tab(sh, X(0.62 * m, 0.98), e * np.exp(1j * (np.pi / 2 - 0.3 * m)))
    if kind == 0:  # the housewife's apron
        _cut(
            sh,
            _smooth(
                X,
                (
                    (-0.42, 1.0),
                    (0.42, 1.0),
                    (0.55, 0.3),
                    (1.05, -0.4),
                    (0.85, -1.25),
                    (-0.85, -1.25),
                    (-1.05, -0.4),
                    (-0.55, 0.3),
                ),
            ),
            PINK,
        )
        for x in np.linspace(-0.8, 0.8, 7):
            sh.dot(X(x, -1.17), 11, SNOW, 1, 1, 0, RED, 2.5)
        sh.line([X(-0.62, 0.16), X(0.62, 0.16)], 16, RED)
        sh.fill([X(-0.36, -0.25), X(0.36, -0.25), X(0.28, -0.75), X(-0.28, -0.75)], SNOW, 1, RED, 3)
        for x, y in ((-0.6, -0.6), (0.62, -0.62), (0.0, 0.62), (-0.7, -0.98 + 0.05), (0.66, -0.95)):
            sh.dot(X(x, y), 6, RED)
    elif kind == 1:  # the bride
        _cut(
            sh,
            _smooth(
                X,
                (
                    (-0.4, 0.95),
                    (0, 0.72),
                    (0.4, 0.95),
                    (0.3, 0.2),
                    (0.85, -0.6),
                    (1.2, -1.35),
                    (-1.2, -1.35),
                    (-0.85, -0.6),
                    (-0.3, 0.2),
                ),
            ),
            col("#fdf6f4"),
        )
        for j in range(4):
            y = -0.35 - 0.27 * j
            x = np.linspace(-1, 1, 21) * (0.55 + 0.17 * j)
            sh.line(
                [X(u, y - 0.06 * abs(np.sin(9 * u / (0.55 + 0.17 * j)))) for u in x],
                3,
                col("#c4a8c8"),
            )
        sh.line([X(-0.3, 0.2), X(0.3, 0.2)], 10, PINK)
        for x in (-0.12, 0, 0.12):
            sh.dot(X(x, 0.26), 9, RED)
    elif kind == 2:  # the corset
        _cut(
            sh,
            _smooth(
                X,
                (
                    (-0.66, 0.92),
                    (-0.3, 1.0),
                    (0, 0.76),
                    (0.3, 1.0),
                    (0.66, 0.92),
                    (0.36, 0.05),
                    (0.72, -0.85),
                    (0, -1.12),
                    (-0.72, -0.85),
                    (-0.36, 0.05),
                ),
            ),
            RED,
        )
        for m in (-1, 1):
            sh.line(
                curve([X(0.42 * m, 0.85), X(0.24 * m, 0.05), X(0.42 * m, -0.9)], 20),
                5,
                col("#8a1a24"),
            )
        for j in range(7):
            y = 0.6 - 0.24 * j
            sh.line([X(-0.12, y), X(0.12, y - 0.2)], 4, SNOW)
            sh.line([X(0.12, y), X(-0.12, y - 0.2)], 4, SNOW)
    else:  # the muse: a gilded frame to be looked at in
        _cut(
            sh,
            _smooth(
                X,
                (
                    (-0.95, 0.95),
                    (0, 1.12),
                    (0.95, 0.95),
                    (1.08, 0),
                    (0.95, -1.15),
                    (0, -1.3),
                    (-0.95, -1.15),
                    (-1.08, 0),
                ),
            ),
            GOLD,
        )
        sh.fill(
            _smooth(
                X, ((0, 0.78), (0.66, 0.4), (0.7, -0.5), (0, -0.98), (-0.7, -0.5), (-0.66, 0.4))
            ),
            col("#cfe6ea"),
            1,
            col("#8a5a1a"),
            5,
        )
        for u in (-0.3, 0.05):  # an empty mirror
            sh.line([X(u - 0.2, -0.45), X(u + 0.35, 0.4)], 9, SNOW, 0.8)
        for a in np.arange(8) * np.pi / 4 + 0.4:
            sh.dot(
                X(0.9 * np.cos(a), -0.08 + 1.02 * np.sin(a)),
                9,
                col("#fff0b0"),
                1,
                1,
                0,
                col("#8a5a1a"),
                2,
            )


def _chore(sh, q, up, kind):
    X = lambda x, y: q + 34 * up * (y - 1j * x)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    if kind == 0:  # a frying pan
        sh.line(P((0, 0.9), (0, 0.2)), 11, K)
        _cut(sh, loop(P((0, 0.4), (0.9, -0.4), (0, -1.2), (-0.9, -0.4)), 40), col("#3a3a46"), 5)
        sh.dot(X(0.1, -0.4), 17, SNOW)
        sh.dot(X(0.15, -0.38), 8, GOLD)
    elif kind == 1:  # a ring
        sh.ring(X(0, -0.3), 25, 13, SNOW)
        sh.ring(X(0, -0.3), 25, 8, GOLD)
        _cut(
            sh,
            P((-0.4, 0.75), (0.4, 0.75), (0.6, 0.45), (0, 0.0), (-0.6, 0.45))[::-1],
            col("#a8dcf0"),
            4,
        )
    elif kind == 2:  # a high heel
        _cut(
            sh,
            loop(
                P(
                    (-0.9, 0.7),
                    (-0.4, 0.3),
                    (0.5, -0.4),
                    (1.2, -0.55),
                    (1.2, -0.85),
                    (0.2, -0.8),
                    (-0.6, -0.1),
                    (-0.75, -0.9),
                    (-0.95, -0.9),
                ),
                60,
            ),
            RED,
            5,
        )
    else:  # lipstick
        _cut(sh, P((-0.42, -1.0), (0.42, -1.0), (0.42, 0.1), (-0.42, 0.1)), K + 0.12, 5)
        sh.fill(P((-0.32, 0.1), (0.32, 0.1), (0.32, 0.45), (-0.32, 0.45)), GOLD, 1, K, 2)
        sh.fill(P((-0.25, 0.45), (0.25, 0.45), (0.25, 1.1), (-0.25, 0.8)), RED, 1, K, 2)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    for a, b, u in springs(st, f, "pull"):  # they would like to be worn
        sh.line(helix(a, b, 9, 11), 4.5, PINK * 0.92)
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 7, 13), 5.5, BLUE)
        sh.dot(a, 11, GOLD, 1, 1, 0, K, 2)
    # the stand of the doll is her book
    h = z[s.hero]
    base = 540 + 108j
    book = np.array([-215 - 42j, 215 - 42j, 215 + 42j, -215 + 42j]) + base
    c, r, rot = h, 158, _tilt(st, s.hero, f)
    lean = lambda x, y: c + r * (x + 1j * y) * np.exp(0.6j * rot * 1)
    paper = loop(
        [
            lean(x, y)
            for x, y in (
                (0, 1.62),
                (1.05, 1.1),
                (1.05, -0.7),
                (1.62, -1.35),
                (1.3, -1.75),
                (-1.3, -1.75),
                (-1.62, -1.35),
                (-1.05, -0.7),
                (-1.05, 1.1),
            )
        ],
        90,
    )
    sh.glow(paper + 9 - 12j, K, 9, 0.35)
    sh.fill(paper, SNOW)
    portrait(
        Flat(sh),
        c,
        r,
        rot,
        0.05 + 0.05 * np.sin(4 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "beauvoir",
    )
    _turban(sh, lambda x, y: c + r * (x + 1j * y) * np.exp(1j * rot), r)
    top = loop(
        [540 + v for v in (-330 + 262j, 0 + 300j, 330 + 262j, 330 + 226j, 0 + 196j, -330 + 226j)],
        80,
    )
    foot = np.array([-26 + 60j, 26 + 60j, 20 + 215j, -20 + 215j]) + 540
    _cut(sh, foot[::-1], K + 0.15, 7)
    _cut(sh, top[::-1], col("#dfe6e4"), 9)
    for x0 in (-210, -40, 150):
        sh.line(
            curve([540 + x0 + 226j, 540 + x0 + 40 + 246j, 540 + x0 + 110 + 252j], 12),
            3,
            col("#a8b8b8"),
        )
    cup = 330 + 262j  # coffee, at the Flore
    sh.dot(cup - 8j, 52, SNOW, 1, 0.28, 0, col("#2a2230"), 3)
    sh.ring(cup + 40 + 22j, 13, 6, BLUE)
    sh.fill(loop([cup + v for v in (-32 + 42j, 32 + 42j, 22 - 2j, -22 - 2j)], 40), SNOW, 1, BLUE, 5)
    sh.dot(cup + 40j, 28, col("#5a3420"), 1, 0.25)
    for j in range(2):
        y = np.linspace(0, 1, 14)
        sh.line(
            cup + 14 * j - 7 + 52j + 70j * y + 9 * np.sin(5 * y - 3 * t + j), 4, col("#8a7a74"), 0.5
        )
    sh.glow(book + 6 - 8j, K, 7, 0.4)
    sh.fill(book, col("#f8f2e2"), 1, col("#2a2230"), 4)
    sh.line([book[0] + 12 + 12j, book[1] - 12 + 12j], 3, RED)
    sh.line([book[3] + 12 - 12j, book[2] - 12 - 12j], 3, RED)
    sh.text("LE DEUXIÈME SEXE", base - 10j, 32, RED, 1, 0, "DejaVu Serif")
    links = list(bobs(st, f))
    for (joints, up, i), (q, a, b) in zip(links[:4], s.roles):
        joints = joints + 0
        sh.line(joints, 5, col("#2a2230"))
        sh.dot(joints[1], 9, GOLD, 1, 1, 0, K, 2)
        _role(sh, z[q], z[a], z[b], i, t)
        _chore(sh, joints[-1], up, i)
    joints, up, _ = links[4]  # the scissors: a double pendulum that snips
    sh.line(joints[:2], 5, col("#2a2230"))
    sh.dot(joints[0], 12, RED, 1, 1, 0, K, 2)
    p, d = joints[1], -up
    open_ = 0.16 + 0.15 * np.sin(6 * t)
    for m in (-1, 1):
        e = d * np.exp(1j * m * open_)
        n = 1j * e * m
        blade = [p + 14 * n, p + 118 * e, p - 5 * n]
        sh.fill(np.array(blade) + 4 - 5j, K, 0.3)
        sh.fill(blade, col("#c8d2da"), 1, col("#2a2230"), 3)
        sh.ring(p - 40 * e + 0 * n, 21, 11, RED)
    sh.dot(p, 8, GOLD, 1, 1, 0, K, 2)


def finish():
    """Cheap colour printing: the red plate has slipped, and a screen of dots shows."""
    screen = 0.5 + 0.25 * (np.sin((_COLS + _ROWS) * 0.9) + np.sin((_COLS - _ROWS) * 0.9))[..., None]

    def go(im):
        v = im.astype(np.float32) / 255
        v[..., 1:] = np.roll(v[..., 1:], (2, -2), (0, 1))
        dark = 1 - v
        v = v - 0.16 * dark * (1 - dark) * 4 * (screen - 0.5)
        return _byte(v * np.array([1, 0.985, 0.95]) + 0.012)

    return go
