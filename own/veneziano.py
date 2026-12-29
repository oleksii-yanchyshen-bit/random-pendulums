"""An old formula fits a new world: looking for a law of the strong force he found it ready-made, two
hundred years old, by Euler. So he rows through Venice, and it is Euler who looks up from the
water. A mosaic of gold glass, like those of San Marco."""

import numpy as np
from scipy.spatial import cKDTree

from artists import Sheet, helix, oval, springs, _COLS, _ROWS, _byte
from oscillators import FPS, hang, network, swarm
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import Flat, _sit, _tilt

GOLD, SEA, DEEP, RED = col("#e2ab35"), col("#2f8fa3"), col("#14506e"), col("#b8322c")
WHITE, NIGHT = col("#f3ead2"), col("#17181f")
SHORE = 420  # where the water begins
GLASS = [col(c) for c in ("#d8323a", "#2f7fd0", "#38a869", "#e9782e", "#8d4bb8", "#f2ead0")]
LAMPS = 13


def motion(rng):
    s, k = Scene(g=5.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.boat = [s.node((x, -1.35), 0.3, 1.6) for x in (-2.9, 2.9)]
    s.edge(*s.boat, 200, "hide")
    for q, m in zip(s.boat, (-1, 1)):
        post = s.node((4.55 * m, -0.55), 0.1)
        s.drive[post] = ((0, 0), (1, 1), (0, 0))
        s.edge(post, q, 26 * k, "coil")
        _home(s, q, 7)
        s.vel[q] = (rng.uniform(1.4, 1.9), rng.uniform(2.4, 3.1) * m)
    s.seed = int(rng.integers(1_000_000))
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    n = LAMPS + 2
    ropes = []
    x = np.linspace(-10, W + 10, n)
    z = x + 1j * (1055 - 60 * np.sin(np.pi * np.arange(n) / 4.67) ** 2)
    kick = r.uniform(0, 6.28, n)

    def wind(t, z, v):
        return 900 * np.sin(2.3 * t + kick) + 1400j * np.sin(3.1 * t + 1.7 * kick)

    ropes = network(
        st.T,
        z,
        [(i, i + 1) for i in range(n - 1)],
        260.0,
        None,
        1.0,
        0,
        0,
        0.5,
        (0, n - 1),
        wind,
        16,
    )
    st.rope = [ropes]
    st.hook = ropes[:, 1:-1]
    acc = (
        np.gradient(np.gradient(st.hook, axis=0), axis=0) * FPS**2 / 100
        if st.T > 2
        else 0 * st.hook
    )
    st.long = r.uniform(0.75, 1.25, LAMPS) * np.where(abs(st.hook[0].real - 540) < 190, 0.55, 1.15)
    a = r.uniform(0.9, 2.6, (2, LAMPS)) * r.choice((-1, 1), LAMPS)
    ang = swarm(st.T, a, r.uniform(-3, 3, (2, LAMPS)), (0.8, 0.8), 9.0, 0.01, 0.9, 0.5 * acc)
    st.one, st.two = hang(st.hook, ang, 72 * st.long, 72 * st.long)
    y = W - _ROWS
    im = np.ones((W, W, 3)) * GOLD
    im[y < SHORE] = SEA
    sh = Sheet(_byte(im))
    for x, w, h, c in (
        (0, 150, 250, RED),
        (930, 150, 290, col("#d98f5a")),
        (150, 110, 170, col("#c9b48a")),
        (820, 110, 150, col("#a9584a")),
    ):
        sh.fill(
            [x + 1j * SHORE, x + w + 1j * SHORE, x + w + 1j * (SHORE + h), x + 1j * (SHORE + h)],
            c,
            1,
            NIGHT,
            7,
        )
        for j in range(int(h // 100)):  # pointed windows
            for i in range(int(w // 70)):
                q = x + 38 + 68 * i + 1j * (SHORE + 34 + 92 * j)
                sh.fill([q - 17, q + 17, q + 17 + 32j, q + 58j, q - 17 + 32j], NIGHT, 1, WHITE, 7)
    r = np.random.default_rng(3)
    step = 8.6
    n = int(W / step) + 3
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    p = np.stack([(i + 0.5 * (j % 2)) * step - 8, j * step - 8], -1).reshape(-1, 2) + r.normal(
        0, 0.95, (n * n, 2)
    )
    q = np.column_stack([_COLS.ravel(), _ROWS.ravel()]).astype(np.float32)
    d, at = cKDTree(p).query(q, k=2, workers=-1)
    st.tile = at[:, 0].reshape(W, W)
    st.joint = np.clip((d[:, 1] - d[:, 0]) / 2.1, 0, 1).reshape(W, W, 1).astype(np.float32)
    c = np.clip(p.round().astype(int), 0, W - 1)
    st.mid = c[:, 1], c[:, 0]
    st.hue = r.normal(1, 0.075, len(p)).astype(np.float32)
    st.phase = (r.uniform(0, 2 * np.pi, len(p)) * 0.55 + p[:, 0] / 130 + p[:, 1] / 210).astype(
        np.float32
    )
    return sh.image


def _euler(st, f, t, c):
    """The one in the water: upside down, blue and wobbling."""
    glass = Sheet(_byte(np.ones((W, W, 3)) * SEA))
    portrait(
        Flat(glass, lambda v: SEA * 0.35 + 0.65 * v, 1.0),
        540 + 560j,
        150,
        0.0,
        0.16 + 0.10 * np.sin(4 * t),
        0.4 - 0.8j,
        t,
        "euler",
        True,
    )
    im = glass.image[::-1]
    y = np.arange(W)
    move = (7 * np.sin(y / 17.0 + 3.2 * t) + 4 * np.sin(y / 7.0 - 5 * t)).astype(int) + int(
        540 - c.real
    )
    down = np.clip(y - int(W - c.imag) + 560, 0, W - 1)
    return im[down[:, None], np.clip(np.arange(W)[None] + move[:, None], 0, W - 1)]


def paint(sh, st, f, t):
    s = st.s
    a, b = st.Z(st.node[s.boat, f])
    e = (b - a) / abs(b - a)
    m = (a + b) / 2
    X = lambda x, y: m + 100 * e * (x + 1j * y)
    water = np.s_[W - SHORE :]
    twin = _euler(st, f, t, m.real + 1j * 222)
    sh.im[water][..., :3] = twin[water]
    for k in range(9):  # the waves are strings
        y = 22 + 46 * k
        x = np.linspace(0, W, 90)
        z = x + 1j * (y + 9 * np.sin(x / 45.0 + 2.4 * t + k) * np.cos(1.3 * t + 0.8 * k))
        near = np.exp(-(((x - m.real) / 175) ** 2)) if 40 < y < 400 else 0 * x
        for p, q, u in zip(z, z[1:], near):
            if u < 0.35:
                sh.line([p, q], 9, WHITE if k % 3 == 0 else DEEP)
    for m_, x in ((-1, 85), (1, 995)):  # striped mooring posts
        for k in range(24):
            q = x + 1j * (120 + 32 * k)
            sh.fill(
                [q - 20, q + 20, q + 20 + 33j, q - 20 + 33j], RED if (k + (m_ > 0)) % 2 else WHITE
            )
        sh.dot(x + 895j, 30, GOLD, 1, 1, 0, NIGHT, 8)
    # lamps of Murano glass, every one a double pendulum, on ropes that swing as well
    for line in st.rope:
        sh.line(curve(line[f], 60), 10, NIGHT)
    for k in range(LAMPS):
        a_, b_, c_ = st.hook[f, k], st.one[f, k], st.two[f, k]
        tail = st.two[max(0, f - 16) : f + 1, k]
        glass = GLASS[k % len(GLASS)]
        if len(tail) > 2:
            sh.tape(tail, np.linspace(0, 15, len(tail)), 0.55 * glass + 0.45 * GOLD)
        sh.line([a_, b_, c_], 9, NIGHT)
        sh.dot(b_, 17, WHITE, 1, 1, 0, NIGHT, 6)
        sh.dot(c_, 34, glass, 1, 1, 0, NIGHT, 7)
        sh.dot(c_ + 9j - 8, 12, WHITE)
    for a_, b_, _ in springs(st, f, "coil"):
        z = helix(a_, b_, 5, 21)
        sh.line(z, 15, NIGHT)
        sh.line(z, 7, WHITE)
    c = X(0, 2.35)
    for k in range(28):  # a halo, as is proper on a gold ground
        u = np.exp(2j * np.pi * k / 28 + 0.15j * t)
        sh.line([c + 235 * u, c + (268 + 12 * (k % 2)) * u], 11, RED if k % 2 else WHITE)
    sh.line(oval(c, 230, 230, 0, True), 12, DEEP)
    sh.dot(c, 222, col("#f0c65a"))
    row = 0.35 * np.sin(2.2 * t)
    hand = X(1.75 + 0.25 * np.cos(2.2 * t), 1.15 + 0.2 * row)
    _sit(
        sh,
        st,
        c,
        150,
        np.angle(e) + _tilt(st, s.boat[0], f),
        t,
        (d := st.two[f][abs(st.two[f] - c).argmin()] - c) / (abs(d) + 40),
        True,
    )
    hull = curve(
        [
            X(-3.9, 1.35),
            X(-3.35, 0.15),
            X(-2.0, -0.35),
            X(0, -0.45),
            X(2.0, -0.35),
            X(3.2, 0.2),
            X(3.75, 1.75),
        ],
        50,
    )
    deck = curve(
        [
            X(3.75, 1.75),
            X(3.0, 0.75),
            X(1.8, 0.35),
            X(0, 0.22),
            X(-1.8, 0.32),
            X(-3.1, 0.6),
            X(-3.9, 1.35),
        ],
        50,
    )
    sh.fill(np.concatenate([hull, deck]), NIGHT, 1, WHITE, 7)
    sh.line(deck, 13, RED)
    for k in range(6):  # the iron comb of the prow
        sh.line(
            [X(3.62 + 0.02 * k, 0.75 + 0.17 * k), X(4.02 + 0.02 * k, 0.78 + 0.17 * k)], 9, WHITE
        )
    sh.line([X(1.15, 1.35), hand], 40, NIGHT)
    oar = np.exp(1j * (-1.05 + 0.22 * np.cos(2.2 * t)))
    sh.line([hand - 170 * oar, hand + 400 * oar], 17, col("#8a4a22"))
    sh.line([hand + 330 * oar, hand + 400 * oar], 36, col("#8a4a22"))
    sh.dot(hand, 25, col("#d9966e"), 1, 1, 0, NIGHT, 6)
    under = sh.im[..., :3].astype(np.float32) / 255
    c = under[st.mid]
    gold = np.clip(1 - 3.2 * abs(c - GOLD.astype(np.float32)).max(-1), 0, 1)
    shine = 1 + gold * (
        0.30 * np.sin(st.phase + 1.9 * t) + 0.22 * (np.sin(st.phase * 7 + 2.6 * t) > 0.86)
    )
    c = c * (st.hue * shine)[:, None]
    out = np.take(c, st.tile, 0)
    grout = col("#3a2f26").astype(np.float32)
    sh.im[..., :3] = _byte(grout + (out - grout) * st.joint)
