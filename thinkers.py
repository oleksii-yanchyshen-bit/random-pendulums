"""Scenes made for one mathematician, physicist or philosopher each, every one in a
technique of its own: pixel art, stained glass, a psychedelic poster, a linocut,
pointillism, a comic strip and ballpoint doodles; the phosphor screen of the ninth is in
``phosphor.py``.

The interface is that of ``artists.ARTISTS``: scene -> (ground, painter, finish).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from artists import (
    K,
    SNOW,
    Flat,
    Sheet,
    _byte,
    bobs,
    helix,
    loop,
    noise,
    oval,
    springs,
    zigzag,
)
from painting import W, col
from phosphor import armageddon, armageddon_finish, armageddon_ground
from portraits import LOOKS, party_hat, portrait
from scenes.formulas import FORMULAS


@lru_cache(None)
def _width(text):
    return (
        TextPath((0, 0), text, size=100, prop=FontProperties(family="DejaVu Sans")).get_extents().x1
    )


def _formulas(sh, st, t, slots, colours, dark=None):
    """The person's formulas, printed in clean type; ``dark`` outlines them."""
    if st.person is None:
        return
    for k, (i, x, y, size) in enumerate(slots):
        text, z = FORMULAS[st.person][i], W * x + 1j * (W * y + 5 * np.sin(1.3 * t + k))
        room = 2 * min(z.real, W - z.real) - 40
        size = min(size, 100 * room / _width(text))
        if dark is not None:
            for a in np.arange(8) * np.pi / 4:
                sh.text(text, z + 3.2 * np.exp(1j * a), size, dark)
        sh.text(text, z, size, colours[k % len(colours)])


def _sit(sh, st, c, r, rot, t, look, body=True, tone=None, ink=0.8):
    """The portrait in flat colour; without a person, a plain smiling disc."""
    if st.person is None:
        sh.dot(c, r, (tone or (lambda x: x))(col("#f0c04a")), 1, 1, 0, K, 6)
        for m in (-1, 1):
            sh.dot(c + r * (0.35 * m + 0.2j), 0.12 * r, K)
        sh.line(c + 0.55 * r * np.exp(1j * np.linspace(3.6, 5.8, 12)), 6, K)
        return
    p = Flat(sh, tone, ink)
    portrait(p, c, r, rot, 0.13 + 0.09 * np.sin(4 * t), look, t, st.person, body)
    if st.hat:
        party_hat(p, c, r, rot, t, LOOKS.get(st.person, {}).get("top", 1.42) - 0.12)


def _tilt(st, n, f, k=0.05):
    """A head leans with its sideways motion."""
    a, b = max(0, f - 2), min(st.T - 1, f + 2)
    return float(np.clip(-k * (st.node[n, b] - st.node[n, a]).real * 6 / max(1, b - a), -0.3, 0.3))


def _lift(im, k):
    return np.repeat(np.repeat(im, k, 0), k, 1)


# --------------------------------------------------------------------------- #
# Conway: the Game of Life on an elastic cloth, in the pixels of an old console #
# --------------------------------------------------------------------------- #

PIXEL = 5
_NES = np.array(
    [
        [int(h[i : i + 2], 16) for i in (0, 2, 4)]
        for h in (
            "0b0d24 181c44 2a2f6e 000000 fcfcfc bcbcbc 7c7c7c 3c3c3c f8b890 e08c60 a85c38 "
            "6c3418 f8d878 f8b800 e45c10 a81000 f83800 f878f8 d800cc 6844fc 3cbcfc 0078f8 "
            "58f898 00b800 007800 b8f818 00a8a8 fcd8b8 d8a888 885030"
        ).split()
    ],
    float,
)


def life_steps(board, n):
    """``n`` generations of Conway's Life on a torus, as ages of the living cells."""
    age, out = board.astype(int), []
    for _ in range(n):
        out.append(age)
        a = (age > 0).astype(int)
        near = sum(np.roll(a, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) - a
        age = np.where((near == 3) | ((a == 1) & (near == 2)), age + 1, 0)
    return out


def life_ground(st):
    st.gens = life_steps(st.s.board, st.T // 3 + 2)
    sh, r = Sheet(np.full((W, W, 3), (11, 13, 36), np.uint8)), np.random.default_rng(2)
    for x, y, v in zip(r.uniform(0, W, 70), r.uniform(150, W, 70), r.uniform(0, 1, 70)):
        sh.dot(x + 1j * y, 3 + 3 * v, col("#fcfcfc") * (0.4 + 0.6 * v))
    for k, x in enumerate(range(0, W, 60)):  # a floor of bricks
        for j in range(2):
            z = x - 30 * j + 1j * (4 + 40 * j)
            sh.fill(
                [z, z + 54, z + 54 + 34j, z + 34j], col("#a81000" if (k + j) % 3 else "#e45c10")
            )
    return sh.image


def _cloth(st, f):
    """The bilinear map from (0..1, 0..1) to pixels of the hanging cloth."""
    G = st.Z(st.node[np.array(st.s.grid), f])
    n, m = G.shape

    def at(u, v):
        x, y = np.clip(u, 0, 1) * (m - 1), np.clip(v, 0, 1) * (n - 1)
        i, j = np.minimum(y.astype(int), n - 2), np.minimum(x.astype(int), m - 2)
        a, b = y - i, x - j
        top = G[i, j] * (1 - b) + G[i, j + 1] * b
        return top * (1 - a) + (G[i + 1, j] * (1 - b) + G[i + 1, j + 1] * b) * a

    return at


def life(sh, st, f, t):
    at, age = _cloth(st, f), st.gens[f // 3]
    n, m = age.shape
    for a, b, u in springs(st, f, "rope"):
        sh.line(zigzag(a, b, 6, 15), 6, col("#bcbcbc"))
    edge = np.linspace(0, 1, 30)
    rim = np.concatenate(
        [
            at(edge, 0 * edge),
            at(0 * edge + 1, edge),
            at(edge[::-1], 0 * edge + 1),
            at(0 * edge, edge[::-1]),
        ]
    )
    sh.fill(rim, col("#181c44"), 1, col("#3cbcfc"), 10)
    i, j = np.nonzero(age)
    pad = 0.08
    corner = [
        at((j + x) / m, (i + y) / n)
        for x, y in ((pad, pad), (1 - pad, pad), (1 - pad, 1 - pad), (pad, 1 - pad))
    ]
    shades = [
        col(c)
        for c in ("#fcfcfc", "#b8f818", "#58f898", "#00b800", "#00a8a8", "#0078f8", "#6844fc")
    ]
    for z, a in zip(np.array(corner).T, age[i, j]):
        sh.fill(z, shades[min(6, int(np.log2(a) * 1.5))])
    for joints, up, k in bobs(st, f):  # gliders and blinkers on the pendulums
        sh.line(joints, 6, col("#fcfcfc"))
        shape = [((0, 1), (1, 0), (-1, -1), (0, -1), (1, -1)), ((-1, 0), (0, 0), (1, 0))][k % 2]
        for x, y in shape:
            q = joints[-1] + 20 * (x + 1j * y) * np.exp(1j * (np.angle(up) - np.pi / 2))
            sh.fill(
                q + 9 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]),
                col(("#f8b800", "#f878f8", "#f83800")[k % 3]),
            )
        sh.dot(joints[1], 9, col("#f83800"))
    c = st.Z(st.node[st.s.hero, f])
    _sit(sh, st, c, 158, _tilt(st, st.s.hero, f), t, st.look(st.node[st.s.hero, f], f), ink=1.1)
    _formulas(
        sh,
        st,
        t,
        ((0, 0.17, 0.27, 46), (2, 0.17, 0.17, 40), (3, 0.83, 0.27, 40), (1, 0.83, 0.17, 46)),
        [col("#f8b800"), col("#3cbcfc")],
    )


def life_finish():
    q = np.arange(32) * 8 + 4.0
    cube = np.stack(np.meshgrid(q, q, q, indexing="ij"), -1).reshape(-1, 3)
    lut = _NES[cKDTree(_NES).query(cube)[1]].astype(np.uint8).reshape(32, 32, 32, 3)

    def finish(im):
        small = np.asarray(Image.fromarray(im).resize((W // PIXEL,) * 2, Image.BOX)) >> 3
        big = _lift(lut[small[..., 0], small[..., 1], small[..., 2]], PIXEL).copy()
        big[::PIXEL] = big[::PIXEL] * 0.86  # the lines of an old screen
        return big

    return finish


# --------------------------------------------------------------------------- #
# Voronyi: stained glass whose panes are the cells of moving masses             #
# --------------------------------------------------------------------------- #

GLASS = [
    col(c)
    for c in (
        "#c81e2c",
        "#1c4fb8",
        "#e8a818",
        "#157a4a",
        "#6a2a9a",
        "#e06a1c",
        "#1a94b4",
        "#b81e6a",
        "#8ab82a",
    )
]


def voronoi_ground(st):
    st.streaks = 1 + 0.10 * noise(9, 3, 22)[..., None].astype(np.float32)[::2, ::2]
    y, x = np.mgrid[0 : W // 2, 0 : W // 2] * 2 + 1
    st.grid = np.column_stack([x.ravel(), W - y.ravel()]).astype(np.float32)
    tree = np.random.default_rng(5)
    st.panes = tree.permutation(np.arange(len(st.s.cells)) % len(GLASS))
    return np.zeros((W, W, 3), np.uint8)


def voronoi(sh, st, f, t):
    z = st.Z(st.node[np.array(st.s.cells), f])
    P = np.column_stack([z.real, z.imag])
    d, i = cKDTree(P).query(st.grid, k=2)
    gap = np.hypot(*(P[i[:, 0]] - P[i[:, 1]]).T) + 1e-6
    wall = ((d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * gap)).astype(np.float32)  # to the border
    colour = np.array(GLASS, np.float32)[st.panes][i[:, 0]]
    sun = W * (0.5 + 0.32 * np.cos(0.4 * t)) + 1j * W * (0.62 + 0.2 * np.sin(0.4 * t))
    far = np.hypot(st.grid[:, 0] - sun.real, st.grid[:, 1] - sun.imag)
    light = 0.55 + 0.95 * np.exp(-((far / 430) ** 2)) + 0.18 * np.exp(-d[:, 0] / 45)
    im = colour * light[:, None] + 0.20 * np.exp(-((far / 300) ** 2))[:, None]
    lead = np.clip((wall - 4.5) / 2.5, 0, 1)[:, None]
    rim = np.exp(-(((wall - 2) / 1.6) ** 2))[:, None] * 0.18
    im = (im * lead + rim).reshape(W // 2, W // 2, 3) * st.streaks
    big = Image.fromarray(_byte(im)).resize((W, W), Image.BICUBIC)
    sh.im[..., :3] = np.asarray(big)
    dark = col("#17161c")
    for a, b, u in springs(st, f, "came"):  # strips of lead, bent into springs
        q = zigzag(a, b, 6, 8)
        sh.line(q, 8, dark)
        sh.line(q, 3.2, col("#f4dc8c") if u > 0 else col("#9ad4f4"))
    for k, q in enumerate(z):
        sh.dot(q, 10, dark)
        sh.dot(q - 2 + 2j, 5, col("#f4e4b0"))
    for joints, up, k in bobs(st, f):
        sh.line(joints, 8, dark)
        sh.dot(joints[1], 11, dark)
        drop = loop(
            [
                joints[-1] + 34 * v * up / 1j
                for v in (1.35j, 0.8 + 0.1j, 0.6 - 0.75j, -0.6 - 0.75j, -0.8 + 0.1j)
            ],
            40,
        )
        sh.fill(drop, GLASS[(2 * k) % 9] * 1.15, 0.95, dark, 8)
        sh.dot(joints[-1] - 9 + 8j, 7, SNOW, 0.75)
    c = st.Z(st.node[st.s.hero, f])
    n = 16
    for k in range(n):  # a rose window around the head
        a = np.linspace(2 * np.pi * k / n, 2 * np.pi * (k + 1) / n, 6) + 0.15 * t
        ring = np.concatenate([c + 292 * np.exp(1j * a), c + 214 * np.exp(1j * a[::-1])])
        sh.fill(ring, GLASS[(k * 2) % 4] * (1.05 + 0.25 * np.sin(2 * t + k)), 1, dark, 9)
    sh.dot(c, 216, col("#f0d890"), 1, 1, 0, dark, 11)
    tone = lambda v: np.clip(v * np.array([1.08, 1.02, 0.94]) + 0.03, 0, 1)
    look = st.look(st.node[st.s.hero, f], f)
    _sit(sh, st, c + 12j, 138, _tilt(st, st.s.hero, f), t, look, st.person is None, tone, 1.5)
    _formulas(
        sh,
        st,
        t,
        ((0, 0.5, 0.93, 50), (1, 0.13, 0.055, 50), (2, 0.5, 0.055, 50), (3, 0.86, 0.055, 50)),
        [col("#fff2c0")],
        dark,
    )


# --------------------------------------------------------------------------- #
# Mandelbrot: a psychedelic poster of the Julia set that a double pendulum picks #
# --------------------------------------------------------------------------- #

ACID = np.array(
    [
        col(c)
        for c in (
            "#ff2e88",
            "#ff7a1a",
            "#ffd21a",
            "#f6f0d8",
            "#18c8a8",
            "#1a6ae0",
            "#5a1ea8",
            "#d81e5a",
        )
    ]
)
ZOOM, SEED_C = 0.13, -0.45 - 0.47j  # world units to the complex plane, and the pivot there


def _escape(z, c, n):
    """The number of steps before |z| exceeds 4; ``n`` if it never does."""
    z = np.array(z, np.complex64)
    out = np.full(z.shape, n, np.int16)
    c = np.broadcast_to(np.asarray(c, np.complex64), z.shape)
    alive = np.arange(z.size)
    v, k = z.ravel(), c.ravel()
    flat = out.ravel()
    for i in range(n):
        v = v * v + k
        gone = v.real**2 + v.imag**2 > 16
        if gone.any():
            flat[alive[gone]] = i
            keep = ~gone
            alive, v, k = alive[keep], v[keep], k[keep]
    return flat.reshape(z.shape)


def fractal_ground(st):
    st.disc, R = st.Z(st.node[st.s.map, 0]), 205
    g = np.arange(-R, R + 1)
    c = SEED_C + (g[None] + 1j * g[::-1, None]) / st.px * ZOOM
    n = _escape(np.zeros_like(c), c, 60)
    st.chart = np.where((n == 60)[..., None], K, ACID[(n // 2) % 8] * 0.55 + 0.45)
    return np.zeros((W, W, 3), np.uint8)


def fractal(sh, st, f, t):
    tip = st.J[st.s.map][-1, f]
    c = SEED_C + (tip - st.node[st.s.map, f]) * ZOOM
    m = 2 * W // 3
    x, y = np.meshgrid(np.linspace(-1.55, 1.55, m), np.linspace(1.55, 0, m // 2))
    n = _escape((x + 1j * y) * np.exp(0.06j * t), c, 48)
    n = np.concatenate([n, n[::-1, ::-1]])  # the set is symmetric about the origin
    im = ACID[(n + int(1.4 * t)) % 8]
    im = np.where((n == 48)[..., None], col("#1c0a34"), im)
    sh.im[..., :3] = np.asarray(Image.fromarray(_byte(im)).resize((W, W), Image.LANCZOS))
    ink, pale = col("#1c0a34"), col("#fff4d8")
    for a, b, u in springs(st, f, "coil"):
        q = zigzag(a, b, 7, 17)
        sh.line(q, 15, ink)
        sh.line(q, 7, pale if u > 0 else ACID[2])
    for joints, up, k in list(bobs(st, f))[1:]:
        sh.line(joints, 9, ink)
        q = joints[-1]
        for j, r in enumerate((40, 30, 20, 10)):
            sh.dot(q, r, ACID[(j + k + int(3 * t)) % 8], 1, 1, 0, ink, 4 if j == 0 else 0)
        sh.dot(joints[1], 13, ACID[k % 8], 1, 1, 0, ink, 4)
    # The chart: a piece of the Mandelbrot set. The pendulum over it chooses c.
    z, R = st.disc, 200
    sh.dot(z, R + 16, ink)
    y0, x0 = int(W - z.imag) - 205, int(z.real) - 205
    pic = np.zeros((W, W, 3), np.float32)
    s = np.s_[max(0, y0) : min(W, y0 + 411), max(0, x0) : min(W, x0 + 411)]
    pic[s] = st.chart[
        max(0, -y0) : max(0, -y0) + s[0].stop - s[0].start,
        max(0, -x0) : max(0, -x0) + s[1].stop - s[1].start,
    ]
    sh.texture(oval(z, R, R, n=120), pic)
    path = st.Z(st.J[st.s.map][-1, max(0, f - 70) : f + 1])
    if len(path) > 1:
        sh.line(path, 4, pale, 0.9)
    joints = st.Z(st.J[st.s.map][:, f])
    sh.line(joints, 12, ink)
    sh.line(joints, 5, pale)
    for q, r in zip(joints, (9, 14, 19)):
        sh.dot(q, r, ACID[0], 1, 1, 0, ink, 5)
    h = st.Z(st.node[st.s.hero, f])
    for j in range(6, 0, -1):  # waves of colour around the head
        a = np.linspace(0, 2 * np.pi, 120)
        r = 172 + 24 * j + 9 * np.sin(9 * a + 2.2 * t + 0.6 * j)
        sh.fill(h + 1j * 14 + r * np.exp(1j * a), ACID[(j + int(2 * t)) % 8] if j > 1 else pale)
    steps = np.array([col(v) for v in ("#1c0a34", "#7a1e78", "#ff5a3a", "#ffb84a", "#fff4d8")])
    tone = lambda v: steps[int(np.clip(5.3 * (0.3 * v[0] + 0.59 * v[1] + 0.11 * v[2]) - 0.1, 0, 4))]
    _sit(
        sh,
        st,
        h,
        158,
        _tilt(st, st.s.hero, f),
        t,
        st.look(st.node[st.s.hero, f], f),
        True,
        tone,
        1.3,
    )
    _formulas(sh, st, t, ((0, 0.24, 0.92, 74), (1, 0.79, 0.91, 60)), [pale], ink)


# --------------------------------------------------------------------------- #
# Haraway: string figures between two hands, cut in lino                        #
# --------------------------------------------------------------------------- #

LINO, PAPER, RUST, TEAL = col("#1a1a1e"), col("#f3ead6"), col("#e0552b"), col("#2a8c86")


def string_figure_ground(st):
    sh, r = Sheet(_byte(np.broadcast_to(PAPER, (W, W, 3)))), np.random.default_rng(3)
    sh.fill([26 + 26j, W - 26 + 26j, W - 26 + 1j * (W - 26), 26 + 1j * (W - 26)], LINO)
    centre = W * (0.5 + 0.60j)
    for k in range(150):  # rays left by the gouge
        a, u = 2 * np.pi * k / 150 + r.normal(0, 0.008), r.uniform(0, 60)
        e = np.exp(1j * a)
        ray = np.linspace(330 + u, 860, 14)
        z = centre + e * ray * (1 + r.normal(0, 0.002, 14))
        keep = (np.abs(z.real - W / 2) < W / 2 - 40) & (np.abs(z.imag - W / 2) < W / 2 - 40)
        if keep.sum() > 2:
            sh.tape(z[keep], np.linspace(2, 9, keep.sum()), PAPER)
    sh.dot(centre, 318, RUST)
    return sh.image


def _critter(sh, q, k, t, up):
    """Companion species: a dog, a bird, an octopus and a fish, all from one block."""
    X = lambda *v: [q + 40 * complex(a, b) for a, b in v]
    kind, c = k % 4, (TEAL, PAPER, RUST)[k % 3]
    if kind == 0:
        w = 0.3 * np.sin(9 * t)
        body = X(
            (-0.9, 0.2),
            (0.5, 0.25),
            (0.6, 0.8),
            (0.85, 1.05),
            (0.95, 0.75),
            (1.35, 0.55),
            (0.9, 0.3),
            (0.75, -0.9),
            (0.5, -0.9),
            (0.4, -0.35),
            (-0.5, -0.35),
            (-0.6, -0.9),
            (-0.85, -0.9),
        )
        sh.line(X((-0.85, 0.1), (-1.2, 0.5 + w), (-1.15, 0.9 + w)), 9, PAPER)
    elif kind == 1:
        w = 0.7 * np.sin(8 * t + k)
        body = X(
            (-1.2, 0.1),
            (-0.5, 0.0),
            (0.0, 0.35),
            (0.5, 0.65),
            (0.85, 0.5),
            (1.2, 0.35),
            (0.8, 0.2),
            (0.45, -0.45),
            (-0.4, -0.45),
        )
        sh.fill(X((-0.3, 0.1), (0.3, 0.2), (-0.35, 0.5 + w)), PAPER, 1, LINO, 4)
    elif kind == 2:
        for j in range(6):
            x = 0.32 * (j - 2.5)
            u = np.linspace(0, 1, 9)
            sh.line(q + 40 * (x * (1 + u) + 0.16 * np.sin(6 * u + 5 * t + j) - 1.3j * u), 8, PAPER)
        body = list(q + 40 * (oval(0, 0.85, 0.75) + 0.2j))
    else:
        body = list(q + 40 * oval(0, 1.0, 0.5))
        sh.fill(
            X((-0.8, 0), (-1.5, 0.5 + 0.2 * np.sin(9 * t)), (-1.5, -0.5 + 0.2 * np.sin(9 * t))),
            PAPER,
            1,
            LINO,
            4,
        )
    sh.fill(body, c, 1, PAPER if c is not PAPER else LINO, 5)
    e = X(
        (0.65, 0.6)
        if kind == 0
        else (0.7, 0.4) if kind == 1 else (0.3, 0.35) if kind == 2 else (0.5, 0.12)
    )[0]
    sh.dot(e, 6, LINO)
    for j in range(3):  # cuts of the gouge
        sh.line(X((-0.35 + 0.28 * j, 0.12), (-0.25 + 0.28 * j, -0.16)), 3.5, LINO)


def string_figure(sh, st, f, t):
    s = st.s
    tips = [st.Z(st.node[np.array(h), f]) for h in s.hands]
    for side, z in zip((-1, 1), tips):
        wrist = W / 2 + side * 560 + 1j * W * 0.30
        palm = z.mean() + side * 105 - 175j
        n = 1j * (palm - wrist) / abs(palm - wrist)
        arm = [wrist + 78 * n, palm + 95 * n, palm - 95 * n, wrist - 78 * n]
        sh.fill(arm, PAPER, 1, LINO, 7)
        for j in range(9):  # the sleeve
            q = wrist + (palm - wrist) * (0.08 + 0.06 * j)
            sh.line([q + 74 * n, q - 74 * n], 7 if j % 2 else 3, TEAL)
        shape = loop(
            [
                palm + 104 * np.exp(1j * a) * (1 + 0.12 * np.cos(2 * a))
                for a in np.linspace(0, 2 * np.pi, 9)[:-1]
            ],
            50,
        )
        for q in z:
            u = np.linspace(0, 1, 16)
            root = palm + 78 * (q - palm) / abs(q - palm)
            bow = 0.10 * side * 1j * (q - root)
            path = root + (q - root) * u + bow * np.sin(np.pi * u)
            sh.line(path, 58, LINO)
        sh.fill(shape, PAPER, 1, LINO, 7)
        for j, q in enumerate(z):
            u = np.linspace(0, 1, 16)
            root = palm + 60 * (q - palm) / abs(q - palm)
            bow = 0.10 * side * 1j * (q - root)
            path = root + (q - root) * u + bow * np.sin(np.pi * u)
            sh.line(path, 45, PAPER)
            for v in (0.42, 0.47, 0.72):  # knuckles
                a = path[int(15 * v)]
                d = (path[-1] - path[0]) / abs(path[-1] - path[0]) * 1j
                sh.line([a - 13 * d, a + 13 * d], 3, LINO)
        for j in range(4):
            a = palm + side * (30 - 22 * j) - 1j * (30 + 9 * j)
            sh.line([a, a + 40j - side * 16], 3.5, LINO)
    for pas, (w, c) in enumerate(((13, LINO), (6.5, PAPER))):
        for k, chain in enumerate(s.lines):
            z = st.Z(st.node[np.array(chain), f])
            sh.line(z, w, TEAL if pas and k % 3 == 1 else c)
    for a, b, u in springs(st, f, "coil"):
        sh.line(zigzag(a, b, 7, 13), 12, LINO)
        sh.line(zigzag(a, b, 7, 13), 5.5, PAPER)
    for z in tips:
        for q in z:
            sh.ring(q - 4j, 17, 7, LINO)
            sh.ring(q - 4j, 17, 3, RUST)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 11, LINO)
        sh.line(joints, 5, PAPER)
        sh.dot(joints[1], 9, RUST, 1, 1, 0, LINO, 4)
        _critter(sh, joints[-1], k, t, up)
    c = st.Z(st.node[s.hero, f])

    def tone(v):
        light = 0.3 * v[0] + 0.59 * v[1] + 0.11 * v[2]
        if v[2] > v[1] * 1.35:  # the sweater
            return TEAL
        if light > 0.5 and v.max() - v.min() < 0.13 and v.max() < 0.93:  # grey hair
            return TEAL if light < 0.74 else PAPER
        return LINO if light < 0.42 else RUST if light < 0.60 and v[0] > 1.4 * v[2] else PAPER

    _sit(sh, st, c, 152, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), True, tone, 1.5)
    _formulas(
        sh, st, t, ((0, 0.16, 0.12, 50), (1, 0.84, 0.12, 54), (2, 0.5, 0.945, 50)), [PAPER], LINO
    )


def string_figure_finish():
    grain = noise(12, 0.7, 2.2)
    bare = np.clip((grain - 1.75) * 2.2, 0, 0.75)[..., None].astype(np.float32)  # thin ink
    paper = (PAPER * 255).astype(np.float32)
    return lambda im: (im + (paper - im) * bare).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Viazovska: closely packed spheres, in the dots of the pointillists            #
# --------------------------------------------------------------------------- #

BALLS = [
    col(c) for c in ("#2a5fb8", "#f2c21c", "#e2603a", "#3a9a6a", "#8a5ab8", "#e88ab0", "#38a8c8")
]


def spheres_ground(st):
    y = 1 - np.mgrid[0:W, 0:W][0] / W
    sky, field = np.array([0.62, 0.76, 0.90]), np.array([0.96, 0.84, 0.50])
    mix = np.clip((y - 0.18) / 0.55, 0, 1)[..., None]
    return _byte(field + (sky - field) * mix)


def _ball(sh, z, r, c):
    sh.dot(z, r, c * 0.62)
    for a, b, k in ((0.10, 0.90, 0.85), (0.20, 0.72, 1.0), (0.30, 0.50, 1.25)):
        sh.dot(z + r * a * (-1 + 1j), r * b, np.clip(c * k + 0.06 * (k > 1), 0, 1))
    sh.dot(z + r * 0.42 * (-1 + 1j), r * 0.2, SNOW, 0.9)


def spheres(sh, st, f, t):
    s = st.s
    for k, q in enumerate(s.balls):  # shadows on the ground first
        z = st.Z(st.node[q, f])
        sh.dot(z + 12 - 14j, 1.0 * s.R * st.px, col("#4a5a9a"), 0.35)
    for a, b, u in springs(st, f, "coil"):
        sh.line(zigzag(a, b, 4, 13), 8, col("#7a2a4a") if u > 0 else col("#1f3a7a"))
    for k, q in enumerate(s.balls):
        _ball(sh, st.Z(st.node[q, f]), 0.97 * s.R * st.px, BALLS[s.colour[k]])
    for joints, up, k in bobs(st, f):
        sh.line(joints, 9, col("#5a2a4a"))
        sh.dot(joints[1], 12, col("#5a2a4a"))
        _ball(sh, joints[-1], 31, BALLS[(3 * k + 1) % 7])
    c, R = st.Z(st.node[s.hero, f]), s.big * st.px
    sh.dot(c, R + 9, col("#5a3a6a"))
    sh.dot(c, R, col("#fbe6a8"))
    sh.dot(c + 0.06 * R * (-1 + 1j), 0.86 * R, col("#fdf2cc"))
    look = st.look(st.node[s.hero, f], f)
    _sit(sh, st, c + 2j, 0.60 * R, _tilt(st, s.hero, f), t, look, True, None, 0.9)


def spheres_finish():
    """Every dot takes the colour of the picture beneath it, a little too pure."""
    r, layers = np.random.default_rng(6), []
    y, x = np.mgrid[0:W, 0:W]
    pixels = np.column_stack([x.ravel(), y.ravel()]).astype(np.float32)
    for step, radius, spread in ((8.4, 5.6, 0.05), (6.0, 2.7, 0.13)):
        g = np.arange(step / 2, W, step)
        u, v = np.meshgrid(g, g)
        u = u + (np.arange(len(g)) % 2)[:, None] * step / 2
        q = np.column_stack([u.ravel(), v.ravel()]) + r.normal(0, 0.16 * step, (u.size, 2))
        q = np.clip(q, 0, W - 1)
        d, i = cKDTree(q).query(pixels, workers=-1)
        size = radius * r.uniform(0.8, 1.12, len(q))
        cover = np.clip(size[i] - d + 0.5, 0, 1).reshape(W, W, 1).astype(np.float32)
        hue = r.normal(0, spread, (len(q), 3)) + r.normal(0, 0.03, (len(q), 1))
        layers.append((q.astype(int), i.reshape(W, W), cover, hue.astype(np.float32)))
    canvas = np.broadcast_to(col("#f6eedc"), (W, W, 3)).astype(np.float32)

    def finish(im):
        out = canvas
        for q, i, cover, hue in layers:
            c = im[q[:, 1], q[:, 0]].astype(np.float32) / 255
            grey = c.mean(1, keepdims=True)
            c = np.clip(grey + (c - grey) * 1.22 + hue, 0, 1)
            out = out + (c[i] - out) * cover
        return _byte(out)

    return finish


# --------------------------------------------------------------------------- #
# Pauli: two of him, one chair. A comic strip with printed dots                 #
# --------------------------------------------------------------------------- #

POP = dict(red=col("#e8202a"), yellow=col("#ffd820"), blue=col("#1a78d0"), pale=col("#fdf6e4"))


def exclusion_ground(st):
    sh = Sheet(_byte(np.broadcast_to(POP["yellow"], (W, W, 3))))
    c = W * (0.5 + 0.47j)
    for k in range(18):
        a = 2 * np.pi * (k + np.array([0, 0.5])) / 18
        sh.fill([c, *(c + 1500 * np.exp(1j * a))], col("#ffb01a"))
    y, x = np.mgrid[0:W, 0:W]
    im, far = sh.image.astype(np.float32), np.hypot(x - c.real, W - y - c.imag)
    u, v = (x + y) / 15.0, (x - y) / 15.0  # dots that grow towards the corners
    d = np.hypot(u - np.round(u), v - np.round(v))
    dots = np.clip((np.clip((far - 330) / 900, 0, 0.42) - d) * 14, 0, 1)[..., None]
    sh = Sheet((im + (POP["red"] * 255 - im) * dots).astype(np.uint8))
    sh.fill([0, W, W + 330j, 330j], POP["blue"], 1, K, 9)
    for y in (330, 215, 95):
        sh.line([60 + 1j * (y - 62), W - 60 + 1j * (y - 62)], 12, K)
        sh.line([60 + 1j * (y - 62), W - 60 + 1j * (y - 62)], 5, POP["pale"])
    return sh.image


def _arrow(sh, z, size, up, c=K):
    e = 1j if up else -1j
    sh.line([z - size * e, z + 0.5 * size * e], 0.34 * size, c)
    sh.fill(
        [z + 1.25 * size * e, z + 0.35 * size * e - 0.62 * size, z + 0.35 * size * e + 0.62 * size],
        c,
    )


def _burst(sh, z, r, t, c, n=14):
    a = np.arange(2 * n) * np.pi / n + 0.05 * np.sin(9 * t)
    sh.fill(z + r * np.where(np.arange(2 * n) % 2, 0.62, 1.0) * np.exp(1j * a), c, 1, K, 9)


def _chair(sh, z):
    X = lambda x, y: z + 118 * complex(x, y)
    for x in (-0.82, 0.82):
        for u in (0.0, 0.32):
            sh.line([X(x * (1 - u), -0.1 + 0.2 * u), X(x * (1.12 - u), -1.45 + 0.3 * u)], 24, K)
            sh.line(
                [X(x * (1 - u), -0.1 + 0.2 * u), X(x * (1.12 - u), -1.45 + 0.3 * u)], 11, POP["red"]
            )
    sh.fill([X(-0.95, 0.10), X(0.95, 0.10), X(1.08, -0.24), X(-1.08, -0.24)], POP["red"], 1, K, 9)
    sh.fill([X(-0.8, 0.02), X(0.8, 0.02), X(0.84, -0.06), X(-0.84, -0.06)], POP["pale"])


def exclusion(sh, st, f, t):
    s = st.s
    seat = st.Z(st.node[s.seat, f])
    P = st.Z(st.node[np.array(s.twins), f])
    gap = abs(P[0] - P[1])
    near = np.clip((430 - gap) / 130, 0, 1)
    if near > 0.05:  # they collide: a star, and lines of force
        _burst(sh, P.mean() + 40j, 330 * near**0.5 + 40, t, POP["pale"])
        _burst(sh, P.mean() + 40j, 235 * near**0.5 + 20, t + 1, POP["red"])
    # The chair back stands behind the two, the seat before them.
    X = lambda x, y: seat + 118 * complex(x, y)
    for w, c in ((26, K), (12, POP["red"])):
        sh.line([X(-0.82, 0), X(-0.72, 1.85), X(0.72, 1.85), X(0.82, 0)], w, c)
        for y in (0.6, 1.2):
            sh.line([X(-0.77, y), X(0.77, y)], w * 0.8, c)
    for a, b, u in springs(st, f, "coil"):
        q = zigzag(a, b, 7, 18)
        sh.line(q, 15, K)
        sh.line(q, 7, POP["pale"] if u > 0 else POP["red"])

    for joints, up, k in bobs(st, f):
        sh.line(joints, 10, K)
        sh.dot(joints[1], 11, POP["pale"], 1, 1, 0, K, 5)
        q = joints[-1]
        for a in (0, np.pi / 3, 2 * np.pi / 3):  # an atom
            sh.line(oval(q, 46, 16, a + 0.4 * t, True), 9, K)
            sh.line(oval(q, 46, 16, a + 0.4 * t, True), 3.5, POP["pale"])
        sh.dot(q, 13, (POP["red"], POP["blue"], POP["yellow"])[k % 3], 1, 1, 0, K, 5)

    def tone(v):  # few flat colours, stronger than life
        grey = v.mean()
        v = np.clip(grey + (v - grey) * 1.45, 0, 1)
        return np.round(v * 4) / 4

    for i, q in enumerate(P):
        n = s.twins[i]
        _sit(
            sh,
            st,
            q,
            122,
            _tilt(st, n, f) + (0.12 if i else -0.12) * near,
            t + 0.0 * i,
            st.look(st.node[n, f], f),
            True,
            tone,
            1.6,
        )
        z = q - 205j + 78 * (1 if i else -1)
        sh.dot(z, 33, POP["yellow"], 1, 1, 0, K, 6)
        _arrow(sh, z - 2j, 17, True)  # the same spin, hence the trouble
    _chair(sh, seat)
    for k, n in enumerate(s.pairs):  # below, opposite spins share a level in peace
        q, u = st.Z(st.node[n, f]), k % 2
        c = (POP["red"], POP["yellow"])[u]
        sh.dot(q, 40, c, 1, 1, 0, K, 7)
        sh.dot(q - 13 + 13j, 9, SNOW)
        for m in (-1, 1):
            sh.dot(q + 14 * m + 7j, 5.5, K)
        sh.line(q - 6j + 13 * np.exp(1j * np.linspace(3.5, 5.9, 9)), 4.5, K)
        _arrow(sh, q + 62 * (1 if u else -1) + 2j, 21, u == 0, POP["pale"])
    _formulas(
        sh,
        st,
        t,
        ((3, 0.5, 0.925, 62), (0, 0.15, 0.045, 46), (2, 0.85, 0.045, 46)),
        [POP["pale"]],
        K,
    )


# --------------------------------------------------------------------------- #
# Guattari: a rhizome of desiring machines, doodled in an exercise book with    #
# a four-colour ballpoint pen; not a word and not a formula on the page         #
# --------------------------------------------------------------------------- #

BALLPOINT = [col(c) for c in ("#1f3fae", "#c8232c", "#17181f", "#1c8a4a")]
PAGE = col("#fbfaf3")


def rhizome_ground(st):
    sh = Sheet(_byte(np.broadcast_to(PAGE, (W, W, 3))))
    for k in range(0, W, 18):  # the ruling of French exercise books
        sh.line([1j * k, W + 1j * k], 2.2 if k % 72 == 0 else 1.0, col("#b9b4dc"), 0.8)
        if k % 72 == 0:
            sh.line([k + 0j, k + 1j * W], 1.6, col("#c9c4e4"), 0.8)
    sh.line([112 + 0j, 112 + 1j * W], 3, col("#e88a9a"))
    for y in (170, 540, 910):
        sh.dot(48 + 1j * y, 21, col("#c4c0b8"))
        sh.dot(50 + 1j * (y - 2), 19, col("#8f8a84"))
    return sh.image


def _pen(sh, z, c, w=3.0, r=None, shake=1.3):
    """A line gone over twice by an unsteady hand."""
    z = np.asarray(z, complex)
    for k in range(2):
        d = 0 if r is None else r.normal(0, shake, 2) @ (1, 1j)
        sh.line(z + d, w * (1 - 0.3 * k), c, 0.9 - 0.25 * k)


def _shade(sh, q, a, b, c, angle, gap=8, part=0.55, w=2.0):
    """Hatching on the lower right of an oval with half axes ``a`` and ``b``."""
    e = np.exp(1j * angle)
    m = min(a, b)
    for x in np.arange(-m * 0.95, m * part, gap):
        h = np.sqrt(max(0, m * m - x * x))
        p = np.array([x * 1j - h * 0.9, x * 1j + h * 0.9]) * e
        sh.line(q + p.real * a / m + 1j * p.imag * b / m, w, c, 0.75)


def _pen_portrait(sh, st, c, r, rot, t, look):
    """The portrait turned into three layers of hatching that travel with the head."""
    key = np.array([255, 0, 255], np.uint8)
    pad = Sheet(np.full((W, W, 3), key))
    _sit(pad, st, c, r, rot, t, look, True, None, 0.7)
    im = pad.image.astype(np.float32) / 255
    solid = np.abs(pad.image.astype(int) - key).sum(-1) > 60
    solid = binary_erosion(solid, iterations=2)
    lum = im @ np.array([0.3, 0.59, 0.11], np.float32)
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    e = np.exp(-1j * rot)
    u = (x - c.real) * e.real - (W - y - c.imag) * e.imag
    v = (x - c.real) * e.imag + (W - y - c.imag) * e.real
    ink = np.clip((0.26 - lum) / 0.1, 0, 1) * 0.92
    for angle, limit in ((0.75, 0.80), (-0.65, 0.60), (1.55, 0.42)):
        d = u * np.sin(angle) + v * np.cos(angle) + 2.2 * np.sin(0.035 * (u - v))
        away = np.abs((d + 4) % 8 - 4)
        half = np.clip((limit - lum) / 0.30, 0, 1) * 2.6
        ink = np.maximum(ink, np.clip(half - away + 0.5, 0, 1) * (half > 0.15) * 0.85)
    wine = (im[..., 0] - im[..., 1] > 0.14) & (im[..., 0] < 0.66)
    pen = np.where(wine[..., None], BALLPOINT[1], BALLPOINT[0])
    pen = np.where((lum < 0.17)[..., None], BALLPOINT[2], pen)
    drawn = PAGE + (pen - PAGE) * ink[..., None]
    sh.im[..., :3][solid] = _byte(drawn)[solid]


def _organ(sh, kind, q, up, c, t, r):
    """Machines that plug into other machines."""
    X = lambda *v: np.array([q + 40 * up * (b - 1j * a) for a, b in v])
    page, red = PAGE, BALLPOINT[1]
    if kind == 0:  # the wasp of the wasp and the orchid
        for m in (-1, 1):
            flap = 0.35 * np.sin(23 * t)
            wing = loop(
                X((0.15 * m, 0.3), (1.0 * m, 1.0 + flap), (1.5 * m, 0.55 + flap), (0.7 * m, 0.1)),
                30,
            )
            sh.fill(wing, page, 0.85)
            _pen(sh, np.append(wing, wing[0]), BALLPOINT[0], 2.5, r)
        for y, a, b in ((0.75, 0.33, 0.3), (0.25, 0.36, 0.34), (-0.65, 0.45, 0.72)):
            body = oval(X((0, y))[0], 40 * a, 40 * b, np.angle(up) - np.pi / 2, True)
            sh.fill(body, page)
            _pen(sh, body, BALLPOINT[2], 3, r)
        for y in (-0.25, -0.5, -0.75, -1.0):
            sh.line(X((-0.38, y), (0, y - 0.09), (0.38, y)), 6, BALLPOINT[2])
        sh.line(X((0, -1.35), (0, -1.75)), 3, red)
        for m in (-1, 1):
            sh.line(X((0.1 * m, 1.0), (0.4 * m, 1.35)), 2.5, BALLPOINT[2])
    elif kind == 1:  # a mouth that eats
        g = 0.32 + 0.24 * np.sin(5 * t)
        lips = loop(
            X((-1.1, 0), (-0.4, 0.42 + g), (0, 0.32 + g), (0.4, 0.42 + g), (1.1, 0), (0, -0.5 - g)),
            50,
        )
        sh.fill(lips, page)
        _pen(sh, np.append(lips, lips[0]), red, 4, r)
        inner = oval(q, 40 * 0.75, 40 * (0.08 + g), np.angle(up) - np.pi / 2, True)
        sh.fill(inner, BALLPOINT[2])
        for x in np.linspace(-0.45, 0.45, 5):
            sh.fill(X((x - 0.1, g), (x + 0.1, g), (x + 0.07, 0.35 * g), (x - 0.07, 0.35 * g)), page)
    elif kind == 2:  # an eye
        shape = oval(q, 46, 30, 0, True)
        sh.fill(shape, page)
        _pen(sh, shape, c, 3.5, r)
        g = q + 12 * np.exp(1.7j * t)
        sh.ring(g, 15, 3, BALLPOINT[3])
        sh.dot(g, 7, BALLPOINT[2])
        for a in np.linspace(0.5, 2.6, 6):
            sh.line(
                [q + 46 * np.cos(a) + 30j * np.sin(a), q + 60 * np.cos(a) + 47j * np.sin(a)], 2.5, c
            )
    elif kind == 3:  # a cogwheel
        a = np.linspace(0, 2 * np.pi, 97)
        rim = q + 40 * (1 + 0.13 * np.sign(np.sin(12 * a))) * np.exp(1j * (a + 1.3 * t))
        sh.fill(rim, page)
        _shade(sh, q, 36, 36, c, 0.8)
        _pen(sh, rim, c, 3, r)
        sh.dot(q, 11, page, 1, 1, 0, c, 3)
    else:  # a bulb
        glass = loop(X((-0.25, 0.4), (-0.7, -0.35), (0, -1.05), (0.7, -0.35), (0.25, 0.4)), 40)
        for a in np.arange(9) * 2 * np.pi / 9:
            z = X((0, -0.35))[0]
            sh.line(
                [z + 48 * np.exp(1j * a), z + (60 + 9 * np.sin(6 * t + a)) * np.exp(1j * a)],
                2.5,
                red,
            )
        sh.fill(glass, page)
        _pen(sh, np.append(glass, glass[0]), c, 3, r)
        sh.line(X((-0.12, 0.3), (-0.25, -0.4), (0, -0.2), (0.25, -0.4), (0.12, 0.3)), 2.5, red)
        for y in (0.45, 0.58, 0.71):
            sh.line(X((-0.25, y), (0.25, y + 0.05)), 4, BALLPOINT[2])


def _orchid(sh, q, t, r):
    for k in range(5):
        a = np.pi / 2 + 2 * np.pi * k / 5 + 0.08 * np.sin(2 * t + k)
        e = np.exp(1j * a)
        petal = loop([q, q + e * (45 + 32j), q + e * 92, q + e * (45 - 32j)], 30)
        sh.fill(petal, PAGE)
        _pen(sh, np.append(petal, petal[0]), BALLPOINT[1], 3, r)
        for d in (-0.22, 0, 0.22):
            sh.line([q + 18 * e, q + 70 * e * np.exp(1j * d)], 1.8, BALLPOINT[1], 0.8)
    lip = loop([q - 22, q - 34 - 34j, q - 52j, q + 34 - 34j, q + 22], 30)
    sh.fill(lip, PAGE)
    _pen(sh, np.append(lip, lip[0]), BALLPOINT[2], 3, r)
    for k in range(7):
        sh.dot(q - 18 + 6 * k - 1j * (18 + 9 * (k % 3)), 3.5, BALLPOINT[1])


def rhizome(sh, st, f, t):
    s, still = st.s, np.random.default_rng(17)
    shaky = np.random.default_rng(100 + f // 5)  # the drawing is redone a few times a second
    z = {q: st.Z(st.node[q, f]) for q in (*s.tubers, *s.ends, s.hero)}
    kinds = [st.s.look[k] for k in range(len(s.edges))]
    for q in s.tubers + s.ends:  # rootlets feel their way out in every direction
        for _ in range(7):
            a, long, c = still.uniform(0, 2 * np.pi), still.uniform(70, 150), still.integers(4)
            grow = 0.55 + 0.45 * np.sin(0.8 * t + still.uniform(0, 6))
            u = np.linspace(0, 1, 14) * grow
            bend = still.uniform(-1.3, 1.3) + 0.25 * np.sin(1.7 * t + a)
            hair = z[q] + long * u * np.exp(1j * (a + bend * u + 0.25 * np.sin(9 * u)))
            sh.line(hair, 2.4, BALLPOINT[c], 0.8)
            if grow > 0.45:
                sh.line(
                    [hair[7], hair[7] + 0.28 * long * grow * np.exp(1j * (a - 0.7))],
                    1.8,
                    BALLPOINT[c],
                    0.8,
                )
    for k, (a, b) in enumerate(s.edges):
        if kinds[k] == "hide":
            continue
        p, q, c = st.Z(st.node[a, f]), st.Z(st.node[b, f]), BALLPOINT[k % 4]
        if kinds[k] == "wire":
            coil = helix(p, q, 9, 15)
            sh.line(coil, 6.5, PAGE)
            _pen(sh, coil, c, 3, shaky, 0.8)
        else:  # a pipe; something always flows in it
            n = 1j * (q - p) / (abs(q - p) + 1e-6)
            u = np.linspace(0, 1, 24)
            path = (
                p + (q - p) * u + n * 26 * np.sin(2 * np.pi * u + 1.4 * t + k) * np.sin(np.pi * u)
            )
            sh.line(path, 26, c)
            sh.line(path, 20, PAGE)
            for j in range(5):
                x = (0.28 * t * (1 if k % 2 else -1) + j / 5) % 1
                i = min(22, int(23 * x))
                drop = path[i] + (path[i + 1] - path[i]) * (23 * x - i)
                sh.dot(drop, 6.5, BALLPOINT[(k + 1) % 4])
    for i, q in enumerate(s.tubers):
        if i == s.orchid:
            _orchid(sh, z[q], t, shaky)
            continue
        c, big = BALLPOINT[i % 4], 34 + 5 * (i % 4)
        a = np.linspace(0, 2 * np.pi, 9)[:-1]
        skin = loop(z[q] + big * (1 + 0.16 * np.sin(3 * a + i + 0.9 * t)) * np.exp(1j * a), 50)
        sh.fill(skin, PAGE)
        _shade(sh, z[q], 0.9 * big, 0.9 * big, c, 0.6 + 0.5 * i, 7, 0.25)
        _pen(sh, np.append(skin, skin[0]), c, 3.5, shaky)
        sh.ring(z[q] + 8 + 8j, 7, 2.5, c)
    for joints, up, k in bobs(st, f):
        c = BALLPOINT[(k + 1) % 4]
        for a, b in zip(joints, joints[1:]):
            _pen(sh, [a, b], BALLPOINT[2], 3.5, shaky, 0.8)
        sh.dot(joints[1], 9, PAGE, 1, 1, 0, c, 3)
        _organ(sh, k % 5, joints[-1], up, c, t, shaky)
    look = st.look(st.node[s.hero, f], f)
    _pen_portrait(sh, st, z[s.hero], 146, _tilt(st, s.hero, f), t, look)


THINKERS = {
    "life": (life_ground, life, life_finish),
    "voronoi": (voronoi_ground, voronoi, None),
    "fractal": (fractal_ground, fractal, None),
    "string_figure": (string_figure_ground, string_figure, string_figure_finish),
    "spheres": (spheres_ground, spheres, spheres_finish),
    "exclusion": (exclusion_ground, exclusion, None),
    "armageddon": (armageddon_ground, armageddon, armageddon_finish),
    "rhizome": (rhizome_ground, rhizome, None),
}
