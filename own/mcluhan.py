"""A know-all in the queue explains McLuhan, until McLuhan himself comes out from behind the poster: "You know
nothing of my work!" (He played that once in a film.) Then the screen goes to pieces, and every piece is another
medium: television, newspaper, neon, teletext, telegraph, a typewriter. Behind all of them stands the same man
who says the same sentence, and yet it is never the same. Somebody keeps changing the channel."""

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

from artists import Sheet, bobs, helix, loop, oval, _COLS, _ROWS, _blur, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

INK, WHITE = col("#0b0b10"), col("#ffffff")
FONT = FontProperties(family="DejaVu Sans", weight="bold")
LUMA = np.array((0.35, 0.5, 0.15), np.float32)
IN, SAY, BANG, OFF = 2.2, 2.7, 5.0, 14.35
MEDIA = ("tv", "news", "neon", "teletext", "radio", "typed", "heat", "print", "glasses", "xray")
LAST = (
    ("news", "heat", "xray"),
    ("radio", "tv", "typed"),
    ("print", "neon", "glasses"),
)  # the tidy wall
RIMS = [
    col(c)
    for c in (
        "#ff3b30",
        "#f5f0e0",
        "#19e3ff",
        "#ffe600",
        "#00c56b",
        "#d9cbb0",
        "#ff7a00",
        "#bfe3c0",
        "#ff2bd6",
        "#7db4ff",
    )
]


def motion(rng):
    s = Scene(g=3.5, d=0.004, half=5.4)
    s.hero = s.node((0, 0), 0.5, 3.0)
    _home(s, s.hero, 7)
    s.vel[s.hero] = (rng.uniform(1.4, 2.2) * rng.choice((-1, 1)), 1.6)
    s.pane = {}
    for i in range(3):
        for j in range(3):
            p = np.array((-3.5 + 3.5 * i, -3.5 + 3.5 * j))
            q = s.node(p, 0.3, 0.8)
            _home(s, q, 4.5)
            s.vel[q] = tuple(rng.normal(0, 3.6, 2))
            s.pane[i, j] = q
    for (i, j), q in s.pane.items():
        for d in ((1, 0), (0, 1)):
            b = s.pane.get((i + d[0], j + d[1]))
            if b is not None:
                s.edge(q, b, 12, "wire")
    for k, key in enumerate(((0, 1), (1, 1), (2, 1), (0, 2), (2, 2))):  # our extended senses
        s.pendulum(
            s.pane[key],
            1.05,
            rng.uniform(1.2, 2.6) * rng.choice((-1, 1)),
            (0.14, 0.26),
            rng.uniform(-4, 4),
        )
    return s


def ground(st):
    r = np.random.default_rng(6)
    st.static = r.uniform(0, 1, (W // 4, W // 4)).repeat(4, 0).repeat(4, 1).astype(np.float32)
    st.swaps = r.permutation(9)
    glyphs = []
    for ch in " .:-=+*oa#%@":  # the typewriter has only these
        g = Sheet(0)
        if ch.strip():
            p = TextPath(
                (0, 0), ch, size=24, prop=FontProperties(family="DejaVu Sans Mono", weight="bold")
            )
            g._draw(Path(p.vertices + (0, 6), p.codes), WHITE, None, 0, 1)
        glyphs.append(g.im[W - 24 : W, 0:15, 0].astype(np.float32) / 255)
    st.type = np.array(glyphs)
    return np.zeros((W, W, 3), np.uint8)


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _words(sh, words, q, size, c, edge=None, w=0.0, rot=0.0):
    p = TextPath((0, 0), words, size=size, prop=FONT)
    v = p.vertices[:, 0] + 1j * p.vertices[:, 1]
    v = q + (v - v.real.max() / 2) * np.exp(1j * rot)
    path = Path(np.column_stack([v.real, v.imag]), p.codes)
    if edge is not None:
        sh._draw(path, edge, edge, w, 1)
    sh._draw(path, c, None, 0, 1)


def _balloon(sh, q, lines, size, tail):
    wide = (
        max(TextPath((0, 0), s, size=size, prop=FONT).vertices[:, 0].max() for s in lines) / 2 + 40
    )
    high = 0.62 * size * len(lines) + 26
    box = loop(
        [
            q - wide,
            q - 0.8 * wide + 1j * high,
            q + 0.8 * wide + 1j * high,
            q + wide,
            q + 0.8 * wide - 1j * high,
            q - 0.8 * wide - 1j * high,
        ],
        60,
    )
    e = 28j * (tail - q) / abs(tail - q)
    sh.fill([q + e, tail, q - e], WHITE, 1, INK, 10)
    sh.fill(box, WHITE, 1, INK, 10)
    sh.fill([q + 0.8 * e, q + 0.9 * (tail - q), q - 0.8 * e], WHITE)
    for k, s in enumerate(lines):
        _words(sh, s, q + 1j * size * (1.18 * ((len(lines) - 1) / 2 - k) - 0.36), size, INK)


def _suit(sh, P, k, c, tie):
    z = curve(
        P(
            (-1.0, -3.4),
            (-1.75, -2.2),
            (-1.35, -1.5),
            (-0.4, -1.12),
            (0.4, -1.12),
            (1.35, -1.5),
            (1.75, -2.2),
            (1.0, -3.4),
        ),
        60,
    )
    sh.fill(z, c, 1, INK, 9 * k)
    sh.fill(P((-0.46, -1.1), (0.46, -1.1), (0.0, -2.3)), WHITE, 1, INK, 6 * k)
    sh.fill(
        P((-0.13, -1.25), (0.13, -1.25), (0.2, -2.1), (0, -2.35), (-0.2, -2.1)), tie, 1, INK, 5 * k
    )
    for m in (-1, 1):
        sh.fill(
            P((0.46 * m, -1.1), (0.88 * m, -1.45), (0.60 * m, -1.75), (0.04 * m, -2.5)),
            c * 0.75,
            1,
            INK,
            6 * k,
        )


def _mcluhan(sh, X, k, t, look, mouth):
    """A long face, a high forehead with the hair brushed back, a trim moustache, a dry grin."""
    P = lambda *v: [X(*p) for p in v]
    a0 = np.angle(X(1, 0) - X(0, 0))
    skin, shade, grey = col("#f0b48c"), col("#b8623f"), col("#8d8a88")
    _suit(sh, P, k, col("#2f4a6d"), col("#d8402c"))
    sh.fill(P((-0.38, -0.8), (0.38, -0.8), (0.42, -1.2), (0, -1.5), (-0.42, -1.2)), shade)
    for m in (-1, 1):
        sh.fill(oval(X(0.83 * m, -0.02), 17 * k, 32 * k, a0 - 0.12 * m), skin, 1, INK, 7 * k)
        sh.line(curve(P((0.86 * m, 0.14), (0.93 * m, 0.0), (0.84 * m, -0.14)), 10), 4 * k, shade)
    hair = loop(
        P(
            (-0.84, 0.10),
            (-0.92, 0.62),
            (-0.74, 1.16),
            (-0.28, 1.42),
            (0.28, 1.42),
            (0.74, 1.16),
            (0.92, 0.62),
            (0.84, 0.10),
            (0.4, 0.5),
            (-0.4, 0.5),
        ),
        80,
    )
    sh.fill(hair, grey, 1, INK, 8 * k)
    face = loop(
        P(
            (-0.76, 0.42),
            (-0.50, 1.00),
            (-0.18, 1.14),
            (0.0, 1.04),
            (0.18, 1.14),
            (0.50, 1.00),
            (0.76, 0.42),
            (0.78, -0.24),
            (0.60, -0.88),
            (0.24, -1.30),
            (-0.24, -1.30),
            (-0.60, -0.88),
            (-0.78, -0.24),
        ),
        100,
    )
    sh.fill(face, skin, 1, INK, 8 * k)
    for x in np.linspace(-0.62, 0.62, 9):  # combed
        z = curve(
            P(
                (0.86 * x, 1.02 - 0.3 * x * x),
                (1.02 * x, 1.24 - 0.2 * x * x),
                (1.10 * x, 1.34 - 0.36 * x * x),
            ),
            8,
        )
        sh.line(z, 5 * k, (WHITE, INK)[int(9 * abs(x)) % 2])
    # light from the left, so that all the media have something to chew on
    sh.glow(
        loop(
            P(
                (0.50, 0.80),
                (0.74, 0.30),
                (0.74, -0.30),
                (0.54, -0.90),
                (0.30, -1.16),
                (0.40, -0.40),
            ),
            40,
        ),
        shade,
        17 * k,
        0.75,
    )
    sh.glow(oval(X(-0.24, 0.74), 34 * k, 17 * k, a0), WHITE, 13 * k, 0.7)
    for m in (-1, 1):
        sh.glow(oval(X(0.46 * m, -0.34), 17 * k, 13 * k), col("#e8694a"), 9 * k, 0.7)
        sh.glow(oval(X(0.33 * m, 0.10), 24 * k, 14 * k), shade, 8 * k, 0.8)
        sh.line(curve(P((0.24 * m, -0.36), (0.44 * m, -0.52), (0.46 * m, -0.80)), 12), 5 * k, shade)
        q = X(0.32 * m, 0.09)
        shut = t % 3.3 < 0.11
        sh.dot(q, 15.5 * k, WHITE, 1, 0.1 if shut else 0.66, a0, INK, 5 * k)
        if not shut:
            sh.dot(q + 5 * k * look, 7.6 * k, col("#2f7f9e"))
            sh.dot(q + 5 * k * look, 4 * k, INK)
        sh.tape(
            curve(P((0.12 * m, 0.33), (0.34 * m, 0.42 + 0.06 * mouth), (0.58 * m, 0.27)), 14),
            12 * k * np.sin(np.linspace(0.6, 2.7, 14)),
            INK,
        )
    for y in (0.60, 0.72):
        sh.line(curve(P((-0.34, y), (0, y + 0.04), (0.34, y)), 12), 3.6 * k, shade)
    sh.glow(oval(X(0.10, -0.12), 9 * k, 26 * k, a0), shade, 7 * k, 0.7)
    sh.line(
        curve(P((-0.08, 0.16), (-0.06, -0.12), (-0.19, -0.34), (0.0, -0.44), (0.18, -0.34)), 22),
        7 * k,
        INK,
    )
    lips = np.concatenate(
        [
            curve(P((-0.32, -0.66), (0, -0.70), (0.34, -0.60)), 14),
            curve(P((0.34, -0.60), (0.04, -0.80 - 0.26 * mouth), (-0.32, -0.66)), 14),
        ]
    )
    sh.fill(lips, INK, 1, INK, 4 * k)
    sh.fill(curve(P((-0.24, -0.675), (0, -0.71), (0.27, -0.63), (0.0, -0.75)), 16), WHITE)
    z = np.concatenate(
        [
            curve(P((-0.38, -0.62), (-0.18, -0.48), (0, -0.52), (0.18, -0.48), (0.40, -0.57)), 20),
            curve(P((0.40, -0.57), (0.16, -0.63), (0, -0.65), (-0.16, -0.65), (-0.38, -0.62)), 20),
        ]
    )
    sh.fill(z, grey * 0.8, 1, INK, 4 * k)
    for x in np.linspace(-0.30, 0.30, 9):
        sh.line(P((x, -0.52 - 0.1 * abs(x)), (1.15 * x, -0.625)), 2.6 * k, WHITE)
    sh.line(P((0.0, -1.06), (0.02, -1.18)), 4 * k, shade)


def _bore(sh, X, k, t, sunk):
    """The gentleman who knows it all."""
    P = lambda *v: [X(*p) for p in v]
    skin = col("#f3c4a4")
    _suit(sh, P, k, col("#8a5a2a"), col("#3f7f4a"))
    sh.fill(
        loop(
            P(
                (-0.9, 0.1),
                (-1.02, 0.8),
                (-0.5, 1.28),
                (0.1, 1.2),
                (0.66, 1.26),
                (1.02, 0.7),
                (0.9, 0.1),
                (0, 0.4),
            ),
            60,
        ),
        col("#5a3416"),
        1,
        INK,
        8 * k,
    )
    sh.fill(
        loop(
            P(
                (-0.82, 0.3),
                (-0.5, 0.86),
                (0.5, 0.86),
                (0.82, 0.3),
                (0.86, -0.4),
                (0.5, -0.98),
                (0, -1.1),
                (-0.5, -0.98),
                (-0.86, -0.4),
            ),
            80,
        ),
        skin,
        1,
        INK,
        8 * k,
    )
    for m in (-1, 1):
        q = X(0.36 * m, 0.08)
        sh.dot(q, 29 * k, WHITE, 1, 1, 0, INK, 8 * k)
        sh.dot(
            q + (7 + 7j) * k * np.exp(1j * t * 2) * (1 - sunk) + 12 * k * sunk,
            (6 + 2 * sunk) * k,
            INK,
        )
        sh.line(P((0.16 * m, 0.52 + 0.1 * sunk), (0.6 * m, 0.56 - 0.1 * sunk)), 9 * k, INK)
    sh.fill(
        loop(P((-0.14, 0.1), (0.14, 0.1), (0.28, -0.26), (0, -0.36), (-0.28, -0.26)), 30),
        col("#ee9a80"),
        1,
        INK,
        7 * k,
    )
    talk = abs(np.sin(11 * t)) * (1 - sunk)
    sh.fill(oval(X(0, -0.68), (24 - 10 * sunk) * k, (5 + 17 * talk) * k), INK)


def _hand(sh, q, e, k, t):
    X = lambda x, y: q + 60 * k * e * complex(x, y)
    skin = col("#f0b48c")
    sh.fill(
        [X(-2.6, -0.5), X(-0.8, -0.45), X(-0.8, 0.5), X(-2.6, 0.55)], col("#2f4a6d"), 1, INK, 8 * k
    )
    sh.fill(
        loop([X(-0.9, -0.55), X(0.4, -0.6), X(0.62, 0.0), X(0.4, 0.5), X(-0.9, 0.5)], 40),
        skin,
        1,
        INK,
        8 * k,
    )
    sh.fill(
        loop([X(0.2, 0.1), X(1.6, 0.18), X(1.85, 0.36), X(1.6, 0.54), X(0.1, 0.56)], 40),
        skin,
        1,
        INK,
        8 * k,
    )
    for y in (-0.36, -0.08):
        sh.line(curve([X(0.1, y), X(0.5, y - 0.02), X(0.55, y + 0.18)], 10), 6 * k, INK)


def _picture(st, f, t):
    """What is on: one man, one sentence."""
    s = st.s
    sh = Sheet(_byte(np.ones((W, W, 3)) * col("#f2d13c")))
    move = st.Z(st.node[s.hero, f]) - st.Z(st.node[s.hero, 0])
    after = _ease((t - BANG + 0.2) / 0.5)
    q = 540 + 540j
    for k in range(18):
        a = 2 * np.pi * (k + 0.35 * t) / 18
        sh.fill([q, q + 900 * np.exp(1j * a), q + 900 * np.exp(1j * (a + 0.175))], col("#e8842c"))
    talk = abs(np.sin(8.5 * t) * np.sin(3.1 * t + 1))
    if after < 1:
        sunk = _ease((t - SAY) / 0.5)
        k = 1.75
        c = 330 + 440j - 1j * (110 * sunk + 700 * after) - 60 * sunk + 8j * np.sin(5 * t)
        _bore(
            sh,
            lambda x, y: c
            + 100 * k * np.exp(1j * (0.05 * np.sin(4 * t) + 0.12 * sunk)) * complex(x, y),
            k,
            t,
            sunk,
        )
    come = _ease((t - IN) / 0.35)
    k = 1.9 + 0.5 * after
    c = (
        (1500 - 720 * come)
        + (540 + move.real - 780) * after
        + 1j * (500 + 80 * after)
        + 1j * (0.6 + 0.4 * after) * move.imag
    )
    e = np.exp(1j * (0.10 * np.sin(2.3 * t) + 0.10 * (1 - come)))
    if after < 1 and come > 0:  # the poster he stood behind
        x = c.real - 250
        z = np.array([x, x + 700, x + 700 + 1080j, x + 1080j])
        sh.fill(z, col("#3a7fc0"), 1, INK, 12)
    if come > 0:
        look = -1.0 if after < 0.5 else np.exp(1j * (1.4 * np.sin(1.7 * t) - np.pi / 2))
        _mcluhan(
            sh, lambda x, y: c + 100 * k * e * complex(x, y), k, t, look, talk if t > SAY else 0.0
        )
        reach = (
            c
            + (-240 + 340 * after - 20 * np.sin(12 * t))
            + 1j * (-330 + 90 * np.sin(4.3 * t) * after)
        )
        _hand(
            sh,
            reach,
            (-1 if after < 0.5 else 1)
            * np.exp(1j * (0.2 * np.sin(6 * t) + (1.2 if after > 0.5 else 0))),
            1.25 + 0.3 * after,
            t,
        )
    if t < SAY:
        n = 1 + int(t / 0.42)
        _balloon(sh, 330 + 850j, ["McLUHAN MEANS", "BLAH " * min(3, n)], 44, 330 + 610j)
    elif t < BANG - 0.1:
        _balloon(
            sh,
            500 + 900j,
            ["YOU KNOW NOTHING", "OF MY WORK!"],
            58,
            c + 100 * k * complex(-0.5, 0.2) + 140j,
        )
    if after > 0.5:
        jig = 10 * np.sin(5 * t)
        _words(sh, "THE MEDIUM", 540 + 1j * (946 + jig), 142, WHITE, INK, 22, 0.02 * np.sin(2 * t))
        _words(
            sh,
            "IS THE MESSAGE",
            540 + 1j * (54 - 0.6 * jig),
            112,
            WHITE,
            INK,
            22,
            -0.02 * np.sin(2.4 * t),
        )
    return sh.image.astype(np.float32) / 255


def _scale(g, stops):
    x = [s[0] for s in stops]
    c = np.array([col(s[1]) for s in stops])
    return np.stack([np.interp(g, x, c[:, i]) for i in range(3)], -1)


def _tv(im, x, y, t, st):
    h, w = im.shape[:2]
    wob = (
        5 * np.sin(y[:, 0] / 37 + 6 * t) + 34 * np.exp(-(((y[:, 0] - (330 * t) % 1500) / 22) ** 2))
    ).astype(int)
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    out = np.stack(
        [
            im[rows, np.clip(cols + wob[:, None] + d, 0, w - 1), i]
            for i, d in ((0, 8), (1, 0), (2, -8))
        ],
        -1,
    )
    lamp = np.stack([1.25 - 0.75 * ((x // 3) % 3 != i) for i in range(3)], -1)
    return out * lamp * (0.72 + 0.5 * ((y // 3) % 2))[..., None] * 1.15


def _news(im, x, y, t, st):
    g = im @ LUMA
    u, v = (x + y) / 11.3, (x - y) / 11.3
    d = np.hypot(u - np.round(u), v - np.round(v)) / 0.707
    ink = np.clip((np.sqrt(np.clip(1.04 - g, 0, 1)) - d) * 5 + 0.5, 0, 1)[..., None]
    return col("#f1ead6") * (1 - ink) + col("#1b1a1c") * ink


def _neon(im, x, y, t, st):
    g = _blur(im @ LUMA, 1.6)
    gy, gx = np.gradient(g)
    e = np.clip(np.hypot(gx, gy) * 13 - 0.35, 0, 1)
    hum = 0.85 + 0.15 * np.sin(40 * t) * (np.sin(7 * t) > 0.6)
    glow = np.clip(e + 1.5 * _blur(e, 7), 0, 1.4)[..., None] * hum
    mix = (0.5 + 0.5 * np.sin(x / 130 + y / 90 + 2 * t))[..., None]
    return (
        col("#0a0620")
        + glow * (mix * col("#ff2d95") + (1 - mix) * col("#19e3ff"))
        + e[..., None] ** 2 * 0.6
    )


def _blocks(im, x, y, w, h):
    """Mean colour of blocks that are fixed to the screen."""
    bx, by = (x // w).astype(int), (y // h).astype(int)
    bx, by = bx - bx.min(), by - by.min()
    n = bx.max() + 1
    key = (by * n + bx).ravel()
    many = np.bincount(key)
    return [np.bincount(key, im[..., i].ravel()) / np.maximum(many, 1) for i in range(3)], (
        by * n + bx
    )


def _teletext(im, x, y, t, st):
    c, key = _blocks(im, x, y, 20, 30)
    c = np.stack(c, -1)
    c = np.clip((c - c.mean(-1, keepdims=True)) * 1.8 + (c - 0.5) * 1.3 + 0.5, 0, 1).round()
    return c[key] * (0.86 + 0.14 * ((x % 20 > 1) & (y % 30 > 1)))[..., None]


def _radio(im, x, y, t, st):
    g = _blur(im @ LUMA, 3)
    h, w = g.shape
    out = np.zeros_like(g)
    step = 17
    cols = np.arange(w)
    for k in range(int(y[0, 0] // step) - 1, int(y[-1, 0] // step) + 4):
        row = int(np.clip(k * step - y[0, 0], 0, h - 1))
        L = g[row]
        at = k * step - y[0, 0] - 44 * L - 5 * L * np.sin(cols / 3.1 + 30 * t + k)
        d = np.arange(h)[:, None] - at
        near = slice(max(0, row - 60), min(h, row + 20))
        out[near] = np.where(d[near] > 0, out[near] * np.clip(d[near] > 30, 0, 1), out[near])
        out[near] = np.maximum(out[near], np.clip(2.6 - abs(d[near]), 0, 1))
    return col("#08140c") + out[..., None] * col("#7dffa0")


def _typed(im, x, y, t, st):
    c, key = _blocks(im, x, y, 15, 24)
    g = np.clip(1.5 * sum(a * b for a, b in zip(c, LUMA)) - 0.22, 0, 1)
    ch = ((1 - g) ** 1.1 * (len(st.type) - 0.01)).astype(int)[key]
    ink = st.type[ch, (y % 24).astype(int), (x % 15).astype(int)][..., None]
    return col("#efe2c4") * (1 - ink) + col("#22306b") * ink


def _heat(im, x, y, t, st):
    g = _blur(im @ LUMA, 5) + 0.04 * np.sin(x / 40 + 3 * t)
    return _scale(
        np.clip(g, 0, 1),
        (
            (0, "#0b0540"),
            (0.25, "#5a0fa8"),
            (0.45, "#e0245e"),
            (0.65, "#ff8a00"),
            (0.85, "#ffe94a"),
            (1, "#ffffff"),
        ),
    )


def _print(im, x, y, t, st):
    g = _blur(im @ LUMA, 1.5)
    v = y + 9 * np.sin(x / 46) + 26 * g
    a = abs((v / 9) % 1 - 0.5) * 2
    b = abs(((x + 0.6 * y) / 11) % 1 - 0.5) * 2
    ink = np.maximum(
        np.clip((0.95 - g - a) * 5 + 0.5, 0, 1), np.clip((0.42 - g - b) * 5 + 0.5, 0, 1)
    )[..., None]
    return col("#dbe9cf") * (1 - ink) + col("#1d4a36") * ink


def _glasses(im, x, y, t, st):
    g = im @ LUMA
    d = int(17 + 7 * np.sin(3 * t))
    a, b = np.roll(g, d, 1), np.roll(g, -d, 1)
    return np.stack([a, b, b], -1) * 1.05


def _xray(im, x, y, t, st):
    g = 1 - _blur(im @ LUMA, 1.2)
    return _scale(np.clip(1.15 * g, 0, 1), ((0, "#020812"), (0.5, "#1f5f9e"), (1, "#e6f8ff")))


SHOW = dict(
    tv=_tv,
    news=_news,
    neon=_neon,
    teletext=_teletext,
    radio=_radio,
    typed=_typed,
    heat=_heat,
    print=_print,
    glasses=_glasses,
    xray=_xray,
)


def _through(sh, st, z, im, medium, t, snow):
    """The part of the picture ``im`` behind ``z``, as that medium would have it."""
    box, cover = sh._box(z, 1)
    if box is None:
        return
    x, y = _COLS[box].astype(np.float32), _ROWS[box].astype(np.float32)
    out = SHOW[medium](im[box], x, y, t, st)
    if snow > 0.02:
        s = np.roll(st.static, (int(977 * t) % W, int(1601 * t) % W), (0, 1))[box][..., None]
        out = out * (1 - snow) + s * snow
    sh._mix(box, cover, out)


def _sense(sh, q, up, kind, t):
    """The eye, the ear, the mouth and the hand have left the body long ago."""
    X = lambda x, y: q + 52 * up * (y - 1j * x)
    P = lambda *v: [X(*p) for p in v]
    skin = col("#f0b48c")
    if kind == 0:
        z = curve(
            P(
                (-1.3, 0),
                (-0.5, 0.75),
                (0.5, 0.75),
                (1.3, 0),
                (0.5, -0.75),
                (-0.5, -0.75),
                (-1.3, 0),
            ),
            50,
        )
        sh.fill(z, WHITE, 1, INK, 10)
        d = 12 * np.exp(3j * t)
        sh.dot(q + d, 27, col("#19a3c4"), edge=INK, w=6)
        sh.dot(q + d, 12, INK)
    elif kind == 1:
        z = loop(
            P(
                (-0.5, 0.3),
                (0.0, 1.2),
                (0.8, 0.9),
                (0.8, 0.1),
                (0.3, -0.5),
                (0.1, -1.1),
                (-0.4, -0.8),
            ),
            50,
        )
        sh.fill(z, skin, 1, INK, 10)
        sh.line(
            curve(P((-0.1, 0.4), (0.25, 0.8), (0.55, 0.4), (0.1, 0.1), (0.15, -0.5)), 24), 8, INK
        )
    elif kind == 2:
        g = 0.3 + 0.35 * abs(np.sin(10 * t))
        up_ = curve(P((-1.2, 0), (-0.4, 0.55), (0, 0.4), (0.4, 0.55), (1.2, 0)), 24)
        low = curve(P((1.2, 0), (0, -0.55 - g), (-1.2, 0)), 24)
        sh.fill(np.concatenate([up_, low]), col("#e0203a"), 1, INK, 10)
        sh.fill(
            np.concatenate(
                [
                    curve(P((-0.9, 0), (0, 0.12), (0.9, 0)), 14),
                    curve(P((0.9, 0), (0, -0.25 - g), (-0.9, 0)), 14),
                ]
            ),
            INK,
        )
        sh.fill(P((-0.55, 0.05), (0.55, 0.05), (0.45, -0.12), (-0.45, -0.12)), WHITE)
    else:
        z = loop(
            P((-0.55, -0.9), (-0.6, 0.1), (-0.3, 0.2), (0.3, 0.2), (0.6, 0.0), (0.5, -0.9)), 40
        )
        for j in range(4):
            a = X(-0.42 + 0.28 * j, 0.1)
            b = X(-0.62 + 0.42 * j, (0.95, 1.2, 1.15, 0.9)[j] + 0.18 * np.sin(12 * t + j))
            sh.line([a, b], 27, INK)
            sh.line([a, b], 16, skin)
        sh.fill(z, skin, 1, INK, 9)
        sh.line(P((0.5, -0.3), (1.05, 0.15)), 27, INK)
        sh.line(P((0.45, -0.32), (1.05, 0.15)), 16, skin)


def paint(sh, st, f, t):
    s = st.s
    im = _picture(st, f, t)
    gone = np.clip((t - OFF) / 0.35, 0, 1)
    if t < BANG:
        full = [0, W, W + 1j * W, 1j * W]
        jolt = np.exp(-6 * abs(t - SAY)) * 0.5
        _through(sh, st, full, im, "tv", t, max(jolt, _ease((t - BANG + 0.25) / 0.25)))
        return
    s0 = np.roll(st.static, (int(977 * t) % W, int(1601 * t) % W), (0, 1))[..., None]
    sh.im[..., :3] = _byte(0.10 + 0.16 * s0 * np.ones(3))
    u = t - BANG
    burst = 1 - np.exp(-4 * u) * np.cos(9 * u)
    tidy = _ease((t - 12.6) / 0.8)
    panes, keys = [], list(s.pane)
    for k, key in enumerate(keys):
        n = s.pane[key]
        z, rest = st.Z(st.node[n, f]), st.Z(st.node[n, 0])
        q = rest + 1.15 * (z - rest) * (1 - tidy)
        q = 540 + 540j + (q - 540 - 540j) * burst
        a, b = max(0, f - 2), min(st.T - 1, f + 2)
        turn = 0.045 * (st.node[n, b] - st.node[n, a]).real * 6 / max(1, b - a)
        rot = (np.clip(turn, -0.5, 0.5) + 0.16 * np.sin(1.3 * t + 2 * k)) * (1 - tidy)
        zoom = 1 + 0.13 * np.sin(1.9 * t + 1.7 * k) * (1 - tidy)
        wide, high = (182, 164, 176, 158, 186, 160, 172, 166, 180)[k] * zoom, (
            150,
            178,
            160,
            182,
            164,
            176,
            156,
            180,
            158,
        )[k] * zoom
        wide, high = wide + (180 - wide) * tidy, high + (180 - high) * tidy
        panes.append((q, np.exp(1j * rot), wide, high))
    # the channel changes, faster and faster, one pane after the other
    zaps = BANG + 0.9 + 6.6 * (1 - np.linspace(1, 0, 16) ** 1.5)
    order = [(3 * k + 1) % len(MEDIA) for k in range(9)]
    snow = np.full(9, np.exp(-5 * u))
    for j, when in enumerate(zaps):
        if t < when:
            break
        a = st.swaps[j % 9]
        order[a] = (order[a] + 3 + j) % len(MEDIA)
        if order.count(order[a]) > 1:
            order[a] = next(m for m in range(len(MEDIA)) if m not in order)
        snow[a] = max(snow[a], np.exp(-7 * (t - when)))
    if t > 12.6:  # for once they agree, and the sentence can be read
        rest = [st.Z(st.node[s.pane[key], 0]) for key in keys]
        for k, q in enumerate(rest):
            row = sum(v.imag > q.imag + 90 for v in rest) // 3
            line = sorted(v.real for v in rest if abs(v.imag - q.imag) < 90)
            order[k] = MEDIA.index(LAST[row][line.index(q.real)])
        snow = np.maximum(snow, np.exp(-7 * (t - 12.6)))
    for (a, b), look in zip(s.edges, s.look):
        if look == "wire":
            a, b = (
                panes[keys.index(next(k for k in keys if s.pane[k] == a))],
                panes[keys.index(next(k for k in keys if s.pane[k] == b))],
            )
            z = helix(a[0], b[0], 12, 26)
            sh.line(z, 15, INK)
            sh.line(z, 7, WHITE)
    front = sorted(range(9), key=lambda k: np.sin(0.7 * t + 2.4 * k))
    for k in front:
        q, e, wide, high = panes[k]
        X = lambda x, y: q + e * complex(x * wide, y * high)
        medium = order[k]
        rim = 15 * (1 - tidy) + 1
        out = [X(-1, -1), X(1, -1), X(1, 1), X(-1, 1)]
        if tidy < 0.9:
            if MEDIA[medium] in ("tv", "teletext"):  # sets have aerials
                for m in (-1, 1):
                    sh.line([X(0, 1), X(0.5 * m, 1.55)], 11, INK)
                    sh.dot(X(0.5 * m, 1.55), 11, RIMS[medium], edge=INK, w=6)
            sh.line([*out, out[0], out[1]], 2 * rim + 16, INK)
            sh.line([*out, out[0], out[1]], 2 * rim, RIMS[medium])
        _through(sh, st, out, im, MEDIA[medium], t, snow[k])
        sh.line([*out, out[0], out[1]], 6, INK)
    if tidy < 1:
        for joints, up, k in bobs(st, f):
            key = keys.index(((0, 1), (1, 1), (2, 1), (0, 2), (2, 2))[k])
            shift = panes[key][0] - st.Z(st.node[s.pane[keys[key]], f])
            z = joints + shift + np.array([0, 0, 0]) - 900j * tidy
            sh.line(z, 15, INK)
            sh.line(z, 6, WHITE)
            sh.dot(z[1], 13, col("#ffe600"), edge=INK, w=6)
            _sense(sh, z[2], up, k % 4, t)
    if gone > 0:  # click
        keep = sh.im[..., :3].copy()
        sh.fill([0, W, W + 1j * W, 1j * W], INK)
        h = max(3, int(W * (1 - gone) ** 3))
        rows = np.linspace(0, W - 1, h).astype(int)
        top = (W - h) // 2
        half = max(4, int(W / 2 * (1 if gone < 0.55 else (1 - gone) / 0.45)))
        strip = keep[rows][:, W // 2 - half : W // 2 + half].astype(np.float32)
        sh.im[top : top + h, W // 2 - half : W // 2 + half, :3] = np.clip(
            strip + 255 * gone, 0, 255
        )
        sh.glow(oval(540 + 540j, half + 20, h / 2 + 14), WHITE, 16, 0.8 * gone)
