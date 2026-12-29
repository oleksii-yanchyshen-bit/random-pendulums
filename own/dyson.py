"""Summer 1948: he has been on a Greyhound bus for some forty-eight hours and cannot sleep. He has the
pictures of Feynman in his head and the formulas of Schwinger, and they do not go together. Somewhere
in Kansas, in the middle of the night, they do. Here they swing from the straps on double pendulums,
pictures on the left, formulas on the right, and every bump of the road shakes them; at the last one
they turn over, and on the other side of each are both. The wires along the road have known it all the
time: poles are electrons, wires are photons. After the Tōkaidō prints of Hiroshige."""

import numpy as np

from artists import helix, noise, _COLS, _ROWS, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

INK, PAPER = col("#1b2233"), col("#f1e6cc")
NAVY, BLUE, PALE = col("#1d3a63"), col("#3f6f9c"), col("#a9cbd6")
PINE, STRAW, EARTH = col("#2f6350"), col("#d9b04f"), col("#8a5a3c")
RED, LAMP, PINK = col("#c1452f"), col("#f8d98a"), col("#efa3a5")
BUMPS = np.array([0.9, 2.5, 3.7, 5.2, 6.6, 7.8, 9.0, 10.6, 12.9])
SIZE = np.array([0.6, 0.9, 0.7, 1.0, 0.8, 1.0, 0.8, 1.9, 0.7])
AHA = 10.6
SPEED = 330  # the road, pixels a second
# the sky: when, above, below
SKY = (
    (0.0, "#4d8cba", "#e9e3c6"),
    (3.6, "#4a6fa0", "#f0b27a"),
    (6.2, "#22355f", "#7d6d92"),
    (8.0, "#14264a", "#35588a"),
    (11.5, "#1c3a68", "#5d86ac"),
    (15.0, "#5a90b8", "#f3b7a0"),
)
STRAPS = np.array([-372, -318, -264, -210, -156, 156, 210, 264, 318, 372])


def motion(rng):
    s = Scene(g=9.0, d=0.0, half=5.4)
    s.hero = s.node((0, -0.75), 0.5, 1.4)
    _home(s, s.hero, 19)
    s.vel[s.hero] = (rng.uniform(0.5, 0.9) * rng.choice((-1, 1)), rng.uniform(0.3, 0.6))
    s.seed = int(rng.integers(1 << 30))
    return s


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _ring(t, slow, fast, late=0.0):
    u = np.clip(np.asarray(t, float)[..., None] - BUMPS - late, 0, None)
    return (SIZE * np.exp(-slow * u) * np.sin(fast * u)).sum(-1)


def _bus(t):
    """Where the bus is and how it leans: it stands on four springs."""
    t = np.asarray(t, float)
    c = 528 + 6 * np.sin(0.9 * t) + 1j * (470 + 3 * np.sin(17 * t) + 34 * _ring(t, 1.9, 7.5))
    return c, 0.92 * np.exp(1j * (0.008 * np.sin(2.1 * t) + 0.045 * _ring(t, 1.7, 5.6, 0.1)))


def ground(st):
    r = np.random.default_rng(st.s.seed)
    t = np.arange(st.T) / 24
    c, e = _bus(t)
    n = len(STRAPS)
    hooks = c[:, None] + e[:, None] * (STRAPS + 176j)
    jolt = sum(k * np.exp(-(((t - q - 0.05) / 0.07) ** 2)) for q, k in zip(BUMPS, SIZE))
    side = r.uniform(-1, 1, n) + 0.6 * np.sign(r.uniform(-1, 1, n))
    extra = -23 * jolt[:, None] * (0.8 * side + 1j)
    a, w = r.uniform(-1.3, 1.3, (2, n)), r.uniform(-4, 4, (2, n))
    st.straps = dangle(hooks, a, (50, 56), w, 13.0, 0.08, 1.1, extra=extra)
    st.flip = np.sort(r.uniform(0.0, 0.9, n))[np.argsort(abs(STRAPS), kind="stable").argsort()]
    st.rain = r.uniform(0, 1, (3, 90))
    x = np.arange(0, 2161, 60)
    st.far = 560 + 60 * np.sin(x * 2 * np.pi / 2160 * 3) + r.uniform(-1, 1, len(x)) * 62
    st.far[-1] = st.far[0]
    st.x = x
    st.star = r.uniform(0, 1, (3, 70))
    return _byte(np.ones((W, W, 3)) * PAPER)


def _land(sh, st, t, dark):
    ink = lambda c: c * (1 - 0.55 * dark) + NAVY * 0.35 * dark
    # mountains go slowly, hills faster, the wires fastest
    x = st.x - (26 * t) % 2160
    z = np.concatenate([x + 1j * st.far, x[1:] + 2160 + 1j * st.far[1:]])
    sh.fill([z[0].real + 0j, *z, z[-1].real + 0j], ink(BLUE), 1, INK, 4)
    for k in range(1, len(z) - 1):  # snow
        if z[k].imag > max(z[k - 1].imag, z[k + 1].imag) and -60 < z[k].real < 1140:
            a, b = z[k] + 0.4 * (z[k - 1] - z[k]), z[k] + 0.4 * (z[k + 1] - z[k])
            sh.fill([z[k], b, 0.5 * (a + b) + 9j, a], ink(PAPER), 1)
    u = np.linspace(-20, W + 20, 70)
    for v, y, h, w, tone in ((70, 455, 26, 170, PINE), (140, 372, 22, 120, STRAW)):
        z = u + 1j * (y + h * np.sin((u + v * t) / w) + 0.4 * h * np.sin((u + v * t) / w * 2.3))
        sh.fill([-20 + 0j, *z, W + 20 + 0j], ink(tone), 1, INK, 4)
    for k in range(-1, 15):  # stooks of corn
        q = 90 * k - (140 * t) % 90
        n = int((140 * t) // 90) + k
        y = 330 + 10 * np.sin(n * 2.1)
        for m in (-1, 0, 1):
            sh.fill(
                [q + 11 * m - 9 + 1j * y, q + 5 * m + 1j * (y + 46), q + 11 * m + 9 + 1j * y],
                ink(STRAW) * 0.82,
                1,
                INK,
                2.5,
            )


def _wires(sh, t, dark, hit, shine):
    gap, shift = 300, 235 * t
    first = int(shift // gap) - 1
    foot, top = 240, 905
    vertex = []
    for k in range(first, first + 7):
        x = gap * k - shift + 60
        bend = 17 * (-1) ** k
        z = np.array([x - bend + 1j * foot, x + bend + 1j * (top - 62), x - bend + 1j * (top + 74)])
        vertex.append(z[1])
        sh.line(z, 17, INK)
        sh.line(z, 9, EARTH * (1 - 0.35 * dark))
        for a, b in (
            (z[0] * 0.25 + z[1] * 0.75, z[1] - z[0]),
            (0.45 * z[1] + 0.55 * z[2], z[2] - z[1]),
        ):
            e = 19 * b / abs(b)  # the arrow of an electron
            sh.fill([a + e, a + e * np.exp(2.4j), a + e * np.exp(-2.4j)], INK)
    for k, (a, b) in enumerate(zip(vertex, vertex[1:])):  # photons, and they are springs
        u = np.linspace(0, 1, 90)
        n = 1j * (b - a) / abs(b - a)
        sag = -46 * np.sin(np.pi * u) * (
            1 + 0.25 * np.sin(2.6 * t + first + k)
        ) + 30 * hit * np.sin(2 * np.pi * u)
        size = 13 * (1 + 0.5 * np.sin(3.1 * t + 1.7 * (first + k)))
        z = (
            a
            + (b - a) * u
            + n * sag
            + n * size * np.sin(2 * np.pi * 9 * u - 11 * t) * np.sin(np.pi * u) ** 0.3
        )
        sh.line(z, 11, INK)
        sh.line(z, 4.5 + 3 * shine, LAMP if dark > 0.5 else PAPER)
        if shine > 0:
            sh.line(z, 26, LAMP, 0.35 * shine)
    for z in vertex:
        sh.dot(z, 13, RED, 1, 1, 0, INK, 4)


def _picture(sh, X, k, s=1.0):
    """What Feynman would have drawn."""
    ink = lambda *z: sh.line([X(s * x, s * y) for x, y in z], 5, INK)

    def wave(a, b, n=3):
        u = np.linspace(0, 1, 40)
        a, b = complex(*a), complex(*b)
        z = a + (b - a) * u + 5 * 1j * (b - a) / abs(b - a) * np.sin(2 * np.pi * n * u)
        sh.line([X(s * v.real, s * v.imag) for v in z], 4, RED)

    if k % 5 == 0:
        ink((-19, -26), (-9, 0), (-19, 26))
        ink((19, -26), (9, 0), (19, 26))
        wave((-9, 0), (9, 0), 2)
    elif k % 5 == 1:
        ink((-6, -28), (-6, 28))
        a = np.linspace(-1.45, 1.45, 12)
        z = [(-6 + 25 * np.cos(v), 18 * np.sin(v)) for v in a]
        for p, q in zip(z[::1], z[1:]):
            sh.line([X(s * p[0], s * p[1]), X(s * q[0], s * q[1])], 5, RED)
    elif k % 5 == 2:
        wave((-24, 0), (-10, 0), 1.5)
        a = np.linspace(0, 2 * np.pi, 20)
        sh.line([X(s * 11 * np.cos(v), s * 13 * np.sin(v)) for v in a], 5, INK)
        wave((10, 0), (24, 0), 1.5)
    elif k % 5 == 3:
        ink((-20, -26), (0, 6), (20, -26))
        wave((0, 6), (0, 28), 2)
        wave((-11, -12), (11, -12), 2)
    else:
        ink((-15, -26), (-15, 26))
        ink((15, -26), (15, 26))
        wave((-15, 12), (15, 12), 2.5)
        wave((-15, -12), (15, -12), 2.5)


def _card(sh, joints, k, turn):
    """A card on its strap; ``turn`` runs from the one side to the other."""
    h, one, two = joints
    up = (one - two) / (abs(one - two) + 1e-6)
    sh.line([h, one, two], 9, INK)
    sh.line([h, one, two], 3, STRAW)
    sh.dot(one, 8, RED, 1, 1, 0, INK, 3)
    wide = np.cos(np.pi * turn)
    thin = max(abs(wide), 0.06)
    X = lambda x, y: two + up * ((y - 30) - 1j * x * thin)
    both = turn > 0.5
    sh.fill([X(-33, 40), X(33, 40), X(33, -40), X(-33, -40)], LAMP if both else PAPER, 1, INK, 5)
    sh.dot(X(0, 34), 4, INK)
    if thin < 0.25:
        return
    sign = "ψ∫AγΣ"[k % 5]
    tilt = np.angle(up) - np.pi / 2
    if both:
        _picture(sh, lambda x, y: X(x, y + 15), k, 0.62)
        sh.line([X(-25, -8), X(25, -8)], 2.5, INK)
        sh.text(sign, X(0, -34), 34, INK, 1, tilt, "DejaVu Serif")
    elif k < 5:
        _picture(sh, lambda x, y: X(x, y - 3), k)
    else:
        sh.text(sign, X(0, -22), 60, NAVY, 1, tilt, "DejaVu Serif")


def paint(sh, st, f, t):
    y = (W - 1.0 - _ROWS)[..., None]
    when = [k[0] for k in SKY]
    j = min(int(np.searchsorted(when, t, "right")) - 1, len(SKY) - 2)
    u = _ease((t - when[j]) / (when[j + 1] - when[j]))
    high, low = (col(SKY[j][m]) * (1 - u) + col(SKY[j + 1][m]) * u for m in (1, 2))
    v = np.clip((y - 480) / 520, 0, 1) ** 0.85  # the printer wipes the block
    sh.im[..., :3] = _byte((low + (high - low) * v) * np.ones((1, W, 1)))
    dark = float(_ease((t - 3.6) / 3.4) * (1 - 0.75 * _ease((t - 11.8) / 3)))
    c, e = _bus(t)
    X = lambda x, y: c + e * (x + 1j * y)
    a, b, k = st.star
    for p, q, m in zip(a, b, k):
        sh.dot(
            60 + 960 * p + 1j * (640 + 380 * q),
            1.6 + 3 * m,
            PAPER,
            dark * (0.6 + 0.4 * np.sin(5 * t + 40 * m)),
        )
    if t < 5.5:  # the sun goes down, the moon comes up
        sh.dot(800 + 1j * (900 - 80 * t), 74, RED)
    if t > 5:
        sh.dot(170 + 26 * (t - 5) + 1j * (560 + 330 * _ease((t - 5) / 5)), 66, PAPER)
    _land(sh, st, t, dark)
    shine = float(_ease((t - AHA - 0.2) / 0.5))  # now he sees it
    hit = float(_ring(t, 2.0, 9.0))
    _wires(sh, t, dark, hit, shine)
    # the road
    sh.fill(
        [-10 + 0j, W + 10 + 0j, W + 10 + 262j, -10 + 262j],
        (EARTH * 0.95 + 0.05) * (1 - 0.5 * dark),
        1,
        INK,
        5,
    )
    for k in range(-1, 9):
        x = 160 * k - (SPEED * t) % 160
        sh.fill([x + 118j, x + 84 + 118j, x + 76 + 104j, x - 8 + 104j], STRAW * (1 - 0.35 * dark))
    for q in BUMPS:  # stones, one for every bump
        x = 800 - SPEED * (t - q)
        if -40 < x < W + 40:
            sh.dot(x + 214j, 27, PALE * (0.8 - 0.3 * dark), 1, 0.6, 0, INK, 5)
    sh.dot(c.real + 186j, 455, INK, 0.35, 0.05)
    # luggage on the roof, each piece on springs of its own
    for x, w, h, ink, late in (
        (-300, 130, 74, EARTH, 0.05),
        (-150, 100, 96, RED, 0.12),
        (-20, 120, 60, PINE, 0.18),
        (120, 92, 84, STRAW, 0.24),
    ):
        hop = 30 + 34 * float(_ring(t, 1.5, 9.5, late)) + 3 * np.sin(13 * t + x)
        lean = np.exp(1j * (0.02 * np.sin(5 * t + x) + 0.16 * float(_ring(t, 1.6, 7.0, late))))
        foot = X(x, 232)
        q = foot + e * 1j * max(hop, 8)
        for m in (-0.33, 0.33):
            coil = helix(foot + e * m * w, q + e * lean * m * w, 4, 11)
            sh.line(coil, 9, INK)
            sh.line(coil, 4, PAPER)
        Y = lambda u, v: q + e * lean * (u + 1j * v)
        sh.line([Y(-14, h), Y(-14, h + 14), Y(14, h + 14), Y(14, h)], 7, INK)
        sh.fill([Y(-w / 2, 0), Y(w / 2, 0), Y(w / 2, h), Y(-w / 2, h)], ink, 1, INK, 6)
        for m in (-0.27, 0.27):
            sh.line([Y(m * w, 3), Y(m * w, h - 3)], 8, INK, 0.55)
    if 0 < t - AHA < 1.6:  # the night, for a moment, all rays
        u = t - AHA
        for m in range(26):
            ray = np.exp(1j * np.pi * (m + 0.5) / 26)
            z = c + ray * (430 + 520 * _ease(u / 0.5) * np.array([0.25, 1.0]))
            sh.line(z, 9 if m % 2 else 5, LAMP, 1 - _ease((u - 0.7) / 0.9))
    # the inside, with the light on
    a = np.linspace(0, np.pi / 2, 9)
    glow = LAMP * (1 - 0.10 * dark) + 0.0
    sh.fill([X(-440, -90), X(440, -90), X(440, 190), X(-440, 190)], glow, 1, INK, 5)
    for x in range(-400, 401, 100):  # seats
        if abs(x) > 130:
            sh.fill(
                [X(x - 36, -120), X(x + 36, -120), X(x + 32, -36), X(x - 32, -36)], PINE, 1, INK, 4
            )
    drift = st.Z(st.node[st.s.hero, f]) - (540 + 465j)
    aha = t > AHA
    look = np.exp(1j * (1.9 + 1.3 * np.sin(1.3 * t))) if not aha else 0.02 + 0.1j
    nod = 0.07 * np.sin(1.1 * t) - 0.05 * float(_ring(t, 2.0, 7.0, 0.1))
    street = sh.im.copy()
    _sit(sh, st, X(0, 62) + 0.5 * drift, 104, float(np.angle(e)) + nod, t, look, True)
    sh.line([X(-440, 178), X(440, 178)], 12, INK)
    sh.line([X(-440, 178), X(440, 178)], 5, PALE)
    order = np.argsort(st.straps[2, f].imag)
    for k in order:
        turn = float(_ease((t - AHA - 0.12 - st.flip[k]) / 0.42))
        _card(sh, st.straps[:, f, k], int(k), turn)
    # what is inside stays inside
    floor, roof = X(0, -150).imag, X(0, 205).imag
    out = ((y < floor) | (y > roof))[..., 0]
    out = out | (_COLS < X(-450, 50).real) | (_COLS > X(458, 50).real)
    sh.im[out] = street[out]
    # the side of the bus with one long window in it
    white = PAPER * (1 - 0.16 * dark)
    blue = BLUE * (1 - 0.25 * dark)
    roof = [
        X(-462, 186),
        X(470, 186),
        *(X(408 + 62 * np.cos(v), 186 + 50 * np.sin(v)) for v in a),
        *(X(-420 - 42 * np.sin(v), 186 + 50 * np.cos(v)) for v in a),
    ]
    sh.fill(roof, blue, 1, INK, 7)
    side = [X(-462, -86), X(478, -86), X(490, -150), X(484, -236), X(-466, -236), X(-472, -150)]
    sh.fill(side, white, 1, INK, 7)
    sh.fill([X(-470, -132), X(488, -132), X(490, -166), X(-472, -166)], blue, 1, INK, 4)
    for x0 in (-462, 446):
        sh.fill([X(x0, -88), X(x0 + 24, -88), X(x0 + 24, 188), X(x0, 188)], blue, 1, INK, 6)
    for x in (-108, 108):
        sh.line([X(x, -88), X(x, 186)], 15, INK)
        sh.line([X(x, -88), X(x, 186)], 6, blue)
    sh.dot(X(484, -194), 17, LAMP, 1, 1, 0, INK, 5)
    if dark > 0.05:  # headlight
        sh.fill([X(492, -186), X(760, -110), X(760, -290), X(492, -202)], LAMP, 0.4 * dark)
    for x in (-300, 290):  # wheels follow the road, the springs do the rest
        bump = sum(
            26 * np.exp(-(((800 - SPEED * (t - q) - 528 - 0.92 * x) / 34) ** 2)) for q in BUMPS
        )
        w = c.real + 0.92 * x + 1j * (218 + bump)
        sh.dot(X(x, -232), 76, INK)
        sh.dot(w, 62, INK)
        sh.dot(w, 34, PALE, 1, 1, 0, INK, 5)
        for m in range(5):
            sh.line([w, w + 30 * np.exp(1j * (2 * np.pi * m / 5 - SPEED * t / 62))], 5, INK)
    wet = float(_ease((t - 4.0) / 0.8) * (1 - _ease((t - 7.2) / 0.9)))
    if wet > 0:  # Hiroshige never went without
        for p, q, m in st.rain.T:
            u = (q + t * (1.5 + 0.6 * m)) % 1
            z = 40 + 1100 * p - 90 * u + 1j * (1060 - 1040 * u)
            sh.line([z, z + (20 + 26 * m) * (0.17 + 2j)], 2.2, INK if m > 0.5 else PAPER, 0.6 * wet)


def finish():
    x, y = _COLS, W - 1.0 - _ROWS
    frame = (x > 44) & (x < 1036) & (y > 44) & (y < 1036)
    line = frame & ~((x > 50) & (x < 1030) & (y > 50) & (y < 1030))
    knot = np.hypot(x - 820, 3.2 * (y - 700)) / 60
    wood = np.sin(y / 4.6 + 2.2 * noise(5, 60) + 5 * np.exp(-knot))  # the grain of the block
    press = 1 + 0.030 * wood + 0.035 * noise(6, 1.0) + 0.03 * noise(7, 22)
    edge = PAPER * (1 + 0.03 * noise(8, 1.4) + 0.03 * noise(9, 30))[..., None]

    def go(im):
        v = im.astype(np.float32) / 255
        v = v * press[..., None] * 0.95 + PAPER * 0.05
        v = np.where(frame[..., None], v, edge)
        return _byte(np.where(line[..., None], INK, v))

    return go
