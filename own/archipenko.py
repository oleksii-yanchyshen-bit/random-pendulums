"""In 1924 Archipenko built the Archipentura: a picture on narrow strips that turn, so that one painting becomes another before one's eyes.
Here every strip is a heavy bar on one elastic wire, so a twist does not stay in place but runs through the
picture and turns it over, there and back; his dancers have holes where others have a head, and what hangs from
them are double pendulums. In the colours of his sculpto-paintings."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CREAM, OCHRE, RUST, BLUE = col("#f0e2c4"), col("#d99a3c"), col("#b8452c"), col("#2d4f7a")
TEAL, DARK, ROSE, GREY = col("#5a9a94"), col("#1d1a22"), col("#dc9a86"), col("#9a9384")
SKIN, SKIN2 = col("#e2a67c"), col("#a8613e")
N = 54


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    a = np.zeros(N) + 0.02 * dice.normal(size=N)
    v = np.zeros(N)
    st.a = np.zeros((T, N))
    turns = ((1.5, 1), (5.6, 2), (8.8, 3), (12.0, 4))  # when he turns the crank, and which end
    sub, h = 40, 1 / 960
    for f in range(T):
        st.a[f] = a
        for i in range(sub):
            t = f / 24 + i * h
            k = sum(t >= w for w, _ in turns)
            goal = np.pi * k
            p = np.pad(a, 1, mode="edge")
            # every bar would lie flat with one side or the other outwards
            acc = (
                380 * (p[2:] - 2 * a + p[:-2])
                - 22 * np.sin(2 * a)
                - 1.1 * v
                + 9 * np.sin((goal - a) / 2)
            )
            if k:
                u = min((t - turns[k - 1][0]) / 0.7, 1)
                crank = goal - np.pi * (1 - u * u * (3 - 2 * u))
                ends = [0] if k == 1 else [-1] if k == 2 else [0, -1] if k == 3 else [N // 2]
                acc[ends] += 1500 * (crank - a[ends]) - 30 * v[ends]
            v = v + h * acc
            a = a + h * v
    t = np.arange(T)[:, None] / 24
    kick = 5 * np.sin(3.3 * t + np.arange(14)) + 5 * np.sin(1.3 * t)
    hook = np.array([-150, -90, -30, 30, 90, 150, 60]) + 0j
    st.skirt = dangle(
        np.zeros((T, 14), complex) + np.r_[hook, hook],
        dice.uniform(-0.8, 0.8, (2, 14)),
        (74, 66),
        0.0,
        g=9.0,
        drag=0.03,
        px=80,
        extra=kick,
    )
    st.arm = dangle(
        np.zeros((T, 4), complex),
        dice.uniform(-3, 3, (2, 4)),
        (150, 130),
        dice.uniform(-4, 4, (2, 4)),
        g=8.0,
        drag=0.0,
        px=130,
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * DARK))
    st.paper = (noise(4, 1.2)[..., None] * 0.03 + noise(6, 40)[..., None] * 0.03).astype(np.float32)
    return sh.image


def _cone(sh, a, b, w0, w1, c, c2):
    """A tapered limb with one side in shadow, like his turned wood."""
    d = (b - a) / max(abs(b - a), 1e-6) * 1j
    sh.fill([a + w0 * d, b + w1 * d, b - w1 * d, a - w0 * d], c), sh.fill(
        [a - 0.15 * w0 * d, b - 0.15 * w1 * d, b - w1 * d, a - w0 * d], c2
    )


def _dancer(sh, st, f, t):
    """The first picture: Medrano's juggler, of cones and discs, with a hole for a head."""
    sh.fill([0, W, W + 1080j, 1080j], CREAM)
    sh.fill([0, 430, 250 + 1080j, 1080j], TEAL), sh.fill([700, W, W + 1080j, 930 + 1080j], OCHRE)
    sh.fill([0, W, W + 150j, 230j], RUST), sh.dot(850 + 800j, 150, CREAM), sh.dot(
        850 + 800j, 96, RUST
    ), sh.dot(850 + 800j, 44, DARK)
    sway = 26 * np.sin(1.7 * t)
    c = 500 + sway + 560j
    for s, k in ((-1, 0), (1, 1)):
        knee = c + s * (70 + 20 * np.sin(2.6 * t + s)) - 230j
        foot = 500 + 150 * s + 96j + 60j * max(0, np.sin(2.6 * t + 1.6 * s))
        _cone(sh, c + 34 * s - 60j, knee, 52, 30, BLUE, DARK), _cone(
            sh, knee, foot, 34, 14, ROSE, RUST
        ), sh.dot(knee, 32, OCHRE, 1, 1, 0, DARK, 5)
        sh.fill([foot - 20, foot + 58 * s, foot + 20 + 22j, foot - 12 + 26j], DARK)
    for k in range(7):  # a skirt of metal strips
        z = c - 40j + st.skirt[:, f, k]
        _cone(sh, z[0], z[1], 27, 24, GREY if k % 2 else CREAM, BLUE), _cone(
            sh, z[1], z[2], 24, 9, RUST if k % 2 else OCHRE, DARK
        ), sh.dot(z[1], 8, DARK)
    sh.fill(
        loop([c - 160 - 40j, c - 70 + 40j, c + 70 + 40j, c + 160 - 40j, c - 80j], 40), OCHRE
    ), sh.fill(loop([c + 10 - 78j, c + 160 - 40j, c + 70 + 40j, c + 20 + 30j], 30), RUST)
    _cone(sh, c + 20j, c + 210j, 44, 104, RUST, DARK)
    n = c + 200j
    for k, s in ((0, -1), (1, 1)):
        z = n + 88 * s - 8j + st.arm[:, f, k]
        _cone(sh, z[0], z[1], 32, 22, ROSE, RUST), _cone(
            sh, z[1], z[2], 23, 11, CREAM, GREY
        ), sh.dot(z[1], 22, BLUE, 1, 1, 0, DARK, 4), sh.dot(z[0], 26, OCHRE, 1, 1, 0, DARK, 4)
        sh.dot(z[2], 30, (TEAL, RUST)[k], 1, 1, 0, DARK, 5)
    _cone(sh, n - 10j, n + 60j, 26, 20, ROSE, RUST)
    h = n + 140j
    sh.fill(
        loop([h - 82, h - 60 + 72j, h + 92j, h + 60 + 72j, h + 82, h + 40 - 82j, h - 40 - 82j], 60),
        BLUE,
    ), sh.fill(loop([h + 10 + 92j, h + 60 + 72j, h + 82, h + 40 - 82j, h + 6 - 60j], 40), DARK)
    sh.fill(oval(h + 8j, 34, 52), CREAM), sh.fill(oval(h + 8j, 34, 52)[:12], TEAL)


def _portrait(sh, st, f, t):
    """The second one: he himself, from the photographs in his studio; short dark hair, a trimmed moustache, a smock."""
    sh.fill([0, W, W + 1080j, 1080j], BLUE)
    sh.fill([0, 520, 300 + 1080j, 1080j], DARK), sh.fill(
        [760, W, W + 1080j, 980 + 1080j], TEAL
    ), sh.dot(230 + 820j, 160, OCHRE), sh.dot(230 + 820j, 104, BLUE), sh.fill(
        [620, W, W + 210j], RUST
    )
    q = 560 + 610j + 5j * np.sin(1.5 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    for k in range(7, 14):  # tools hang on the wall
        z = 90 + 150 * (k - 7) + 1060j + 0.8 * st.skirt[:, f, k]
        sh.line(z, 5, GREY), sh.fill(oval(z[2], 14, 26), CREAM if k % 2 else ROSE)
    sh.fill(
        loop(
            P((-420, -640), (-340, -300), (-140, -210), (140, -210), (340, -300), (420, -640)), 60
        ),
        GREY,
    ), sh.fill(P((20, -214), (150, -212), (340, -300), (420, -640), (60, -640)), BLUE * 0.8)
    for s in (-1, 1):
        sh.fill(
            P((12 * s, -260), (66 * s, -168), (168 * s, -226), (110 * s, -380)),
            CREAM if s < 0 else GREY,
        ), sh.line(P((12 * s, -260), (110 * s, -380), (168 * s, -226)), 5, DARK)
    for i in range(3):
        sh.dot(P((0, -330 - 80 * i))[0], 10, DARK)
    _cone(sh, q - 100j, q - 262j, 72, 60, SKIN, SKIN2)
    for s in (-1, 1):
        sh.fill(
            loop(P((146 * s, 34), (176 * s, 46), (172 * s, -26), (146 * s, -50)), 26),
            SKIN if s < 0 else SKIN2,
        )
    face = loop(
        P(
            (-150, 90),
            (-150, -30),
            (-120, -126),
            (-62, -180),
            (62, -180),
            (120, -126),
            (150, -30),
            (150, 90),
            (100, 190),
            (-100, 190),
        ),
        80,
    )
    sh.fill(face, SKIN)
    sh.fill(
        loop(
            P(
                (16, 196),
                (100, 190),
                (150, 90),
                (150, -30),
                (120, -126),
                (62, -180),
                (14, -180),
                (44, -110),
                (20, -56),
                (50, -34),
                (22, 40),
            ),
            80,
        ),
        SKIN2,
    )
    sh.fill(
        loop(
            P(
                (-158, 66),
                (-166, 150),
                (-112, 226),
                (0, 250),
                (112, 222),
                (166, 150),
                (158, 66),
                (128, 130),
                (60, 168),
                (-30, 160),
                (-118, 142),
            ),
            70,
        ),
        DARK,
    )
    for i in range(7):
        sh.line(
            curve(P((-108 + 34 * i, 160), (-84 + 32 * i, 204), (-50 + 26 * i, 232)), 8), 4, GREY
        )
    look = 12 * np.sin(1.1 * t)
    for s in (-1, 1):
        e = q + 62 * s + 40j
        sh.fill(
            loop([e - 40, e - 14 + 17j, e + 16 + 16j, e + 40 - 2j, e + 10 - 17j, e - 16 - 16j], 34),
            CREAM,
        ), sh.dot(e + look, 13, DARK), sh.dot(e + look + 4 + 5j, 4, CREAM)
        sh.line(curve([e - 41, e - 14 + 19j, e + 16 + 18j, e + 41 - 2j], 14), 6, DARK)
        sh.tape(
            curve([e - 48 + 33j, e + 47j, e + 48 + 33j], 14),
            19 * np.sin(np.linspace(0.6, 2.7, 14)),
            DARK,
        )
        sh.line(
            curve(P((52 * s, -50), (84 * s, -84), (80 * s, -120)), 10), 6, SKIN2 if s < 0 else DARK
        )
    sh.fill(
        P((-16, 62), (10, 62), (44, -40), (22, -62), (-26, -60), (-38, -44)), SKIN * 1.08
    ), sh.fill(P((6, 62), (22, 58), (48, -42), (24, -62), (8, -58)), DARK * 0.4 + SKIN2 * 0.6)
    for s in (-1, 1):
        sh.fill(
            loop(P((2 * s, -70), (50 * s, -82), (72 * s, -104), (30 * s, -98), (2 * s, -94)), 24),
            DARK,
        )
    sh.fill(loop(P((-36, -112), (0, -106), (36, -112), (0, -132)), 24), RUST)


def paint(sh, st, f, t):
    out = np.zeros((W, W, 3), np.float32)
    out[:] = DARK
    pair = []
    for draw in (_dancer, _portrait):
        draw(sh, st, f, t)
        pair.append(sh.image.astype(np.float32) / 255)
    h = W // N
    for k in range(N):
        a = st.a[f, k]
        c = np.cos(a)
        side = pair[0] if c > 0 else pair[1]
        n = max(int(round(h * abs(c))), 1)
        y0 = k * h
        src = side[y0 : y0 + h]
        rows = np.clip(((np.arange(n) + 0.5) * h / n).astype(int), 0, h - 1)
        top = y0 + (h - n) // 2
        light = 1 + 0.42 * np.sin(2 * a) * (1 if c > 0 else -1)
        push = int(round(26 * np.sin(a)))  # what has turned edge-on sticks out
        strip = np.roll(src[rows], push, axis=1) * light
        out[top : top + n] = strip
        if n > 6:
            out[top] *= 0.55
            out[top + n - 1] *= 0.45
    out = np.clip(out + st.paper, 0, 1)
    sh.im[..., :3] = (255 * out + 0.5).astype(np.uint8)
    # the frame, with the axles of the strips
    for x in (9, W - 9):
        sh.line([x + 0j, x + 1080j], 22, DARK), sh.line([x + 0j, x + 1080j], 12, OCHRE)
        for k in range(N):
            d = 6 * np.exp(1j * st.a[f, k])
            sh.line([x + 1j * (W - (k + 0.5) * h) - d, x + 1j * (W - (k + 0.5) * h) + d], 3, DARK)
