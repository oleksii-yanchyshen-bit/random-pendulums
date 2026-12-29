"""Shannon rides his unicycle and juggles, all of it typed: eight thousand characters on lined paper. Then noise comes into the line, every
sign may turn into any other, and he drowns in it; the check goes over the page and puts them right. Below, the mice of
his maze run after him, on top swing sixty cords from the exchange of the Bell company, double pendulums,
as the clubs are. The one-wheeled cycle is a pendulum standing on its head."""

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from artists import curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W
from scenes.base import Scene
from scenes.techniques import _sway

CW, CH = 9, 15
NC, NR = W // CW, W // CH
RAMP = " .:-~=+ox*XO0#%&@"
OTHER = "abcdefghijklmnopqrstuvwxyz0123456789?!/$<>()"
g = lambda v, bad=0.0: np.array([v, v, bad], float)
CORDS, CLUBS, MICE = 60, 7, 9
STORMS = ((3.4, 6.9), (9.0, 12.2))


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
    t = np.arange(T) / 24
    st.t = t
    x = np.linspace(14, 1066, CORDS)
    top = np.repeat((x + 1080j)[None], T, 0)
    long = dice.uniform(0.75, 1.3, CORDS)
    b = np.stack([dice.uniform(-2.4, 2.4, CORDS), dice.uniform(-2.8, 2.8, CORDS)])
    push = 7 * np.sin(2.2 * t[:, None] + x / 130)
    st.cord = np.zeros((3, T, CORDS), complex)
    for k, s in enumerate((0.8, 1.0, 1.25)):
        w = np.arange(k, CORDS, 3)
        st.cord[:, :, w] = dangle(
            top[:, w],
            b[:, w],
            (46 * s, 40 * s),
            dice.uniform(-3, 3, (2, len(w))),
            g=9.0,
            drag=0.03,
            px=100,
            extra=push[:, w],
        )
    del long
    # he goes to and fro, balancing
    st.x = 540 + 130 * np.sin(0.83 * t) + 30 * np.sin(2.1 * t + 1)
    acc = np.gradient(np.gradient(st.x)) * 576
    th, w, st.lean = 0.1, 0.0, np.zeros(T)
    for f in range(T):  # an inverted pendulum, with a rider who corrects it
        st.lean[f] = th
        for _ in range(10):
            w += (
                14 * np.sin(th) - acc[f] / 420 - 40 * th - 2.2 * w + 2.4 * np.sin(5.1 * t[f])
            ) / 240
            th += w / 240
    st.roll = (st.x - 540) / 92
    # a cascade
    beat, air = 0.27, 1.45
    st.club = np.zeros((T, CLUBS), complex)
    for i in range(CLUBS):
        s = (t - i * beat) / (CLUBS * beat)
        n = np.floor(s)
        u = (s - n) * CLUBS * beat
        side = np.where((n * CLUBS + i) % 2 == 0, -1, 1)
        fly = np.clip(u / air, 0, 1)
        z = side * (170 - 380 * fly) + 1j * (4 * 430 * fly * (1 - fly))
        hold = np.clip((u - air) / (CLUBS * beat - air), 0, 1)
        z = np.where(u > air, -side * (210 - 40 * hold) - 40j * np.sin(np.pi * hold), z)
        st.club[:, i] = z
    a = np.stack([dice.uniform(-3, 3, CLUBS), dice.uniform(-3, 3, CLUBS)])
    st.head = st.x + 1j * 92 + 560j * np.exp(-1j * st.lean)
    hold = st.head[:, None] - 150j + st.club
    st.stick = dangle(
        hold,
        a,
        (34, 34),
        dice.choice((-1, 1), CLUBS) * dice.uniform(6, 9, (2, CLUBS)),
        g=1.0,
        drag=0.0,
        px=300,
    )
    m = np.arange(MICE)
    st.mouse = (
        dice.uniform(0, 1, MICE) * 1240 + (120 + 26 * (m % 4)) * t[:, None] * np.where(m % 2, 1, -1)
    ) % 1240 - 80
    st.way = np.where(m % 2, 1, -1)
    st.tail = dangle(
        st.mouse + 0 * 1j,
        np.stack([-1.4 * st.way, -1.8 * st.way]),
        (32, 30),
        0.0,
        g=5.0,
        drag=0.08,
        px=60,
        extra=9 * np.sin(9 * t[:, None] + m),
    )
    return _byte(np.zeros((W, W, 3)))


def paint(sh, st, f, t):
    """Only brightness is drawn here, in the red and green; the blue says how much noise there is."""
    e = np.exp(-1j * st.lean[f])
    for k in range(CORDS):
        z = curve(st.cord[:, f, k], 14)
        sh.line(z, 7, g(0.42))
        d = z[-1] - z[-3]
        d = d / max(abs(d), 1e-6)
        sh.line([z[-1], z[-1] + 26 * d], 17, g(0.9)), sh.line(
            [z[-1] + 26 * d, z[-1] + 42 * d], 8, g(0.7)
        )
    # a maze under the wheel
    for i in range(19):
        x = 30 + 60 * i
        sh.line([x + 8j, x + 1j * (46 if i % 3 else 80)], 8, g(0.5))
    sh.line([0 + 88j, W + 88j], 9, g(0.75)), sh.line([0 + 7j, W + 7j], 9, g(0.75))
    for k in range(MICE):
        q, d = st.mouse[f, k] + 34j + 5j * abs(np.sin(14 * t + k)), st.way[k]
        sh.line(curve(st.tail[:, f, k] + 34j - 26 * d, 10), 6, g(0.6))
        sh.fill(
            loop(
                [
                    q - 32 * d,
                    q - 14 * d + 21j,
                    q + 14 * d + 14j,
                    q + 40 * d - 6j,
                    q + 10 * d - 15j,
                    q - 20 * d - 15j,
                ],
                24,
            ),
            g(0.95),
        )
        sh.dot(q + 12 * d + 18j, 10, g(0.7)), sh.dot(q + 25 * d + 2j, 4, g(0.0))
    hub = st.x[f] + 1j * 184
    sh.dot(hub, 92, g(0.85)), sh.dot(hub, 74, g(0.0))
    for i in range(6):
        s = np.exp(-1j * st.roll[f] + 1j * np.pi * i / 3)
        sh.line([hub, hub + 80 * s], 6, g(0.45))
    ride = lambda x, y: hub + e * (x + 1j * y)
    sh.line([hub, ride(0, 172)], 16, g(0.8)), sh.fill(
        [ride(-44, 176), ride(44, 188), ride(34, 164), ride(-36, 158)], g(1.0)
    )
    for m in (0, 1):  # legs on the pedals
        p = hub + 34 * np.exp(-1j * (st.roll[f] + np.pi * m))
        hip = ride(8, 188)
        knee = 0.5 * (p + hip) + 58 * e + 10j
        sh.line([hip, knee, p], 40, g(0.12)), sh.line(
            [hip, knee, p], 31, g(0.62 + 0.16 * m)
        ), sh.line([p - 10, p + 30], 17, g(1.0))
    P = lambda *v: [ride(x, y) for x, y in v]
    sh.fill(
        loop(P((-62, 180), (-76, 300), (-50, 352), (50, 352), (76, 300), (62, 180)), 50), g(0.70)
    )
    for i in range(-3, 4):  # tweed
        sh.line(P((17 * i, 190), (18 * i, 344)), 4, g(0.45))
    sh.fill(P((-24, 352), (24, 352), (0, 250)), g(0.06)), sh.fill(
        P((-8, 346), (8, 346), (12, 262), (0, 246), (-12, 262)), g(1.0)
    )
    c = st.head[f] - 150j
    for m in (-1, 1):
        i = int(np.argmin(abs(st.club[f] - (190 * m - 12j))))
        z = st.club[f, i]
        hand = c + (z if abs(z - (190 * m - 12j)) < 80 else 190 * m - 20j)
        arm = curve([ride(62 * m, 326), ride(170 * m, 262), hand], 14)
        sh.line(arm, 44, g(0.0)), sh.line(arm, 33, g(0.66)), sh.dot(hand, 19, g(0.32))
    # a long lean face, dark hair parted at the side, strong brows
    h = ride(0, 470)
    H = lambda *v: [h + e * (1.42 * (x + 1j * y)) for x, y in v]
    for m in (-1, 1):
        sh.fill(oval(H((66 * m, -2))[0], 12, 24), g(0.34))
    sh.fill(
        loop(
            H(
                (-62, 50),
                (-63, -10),
                (-46, -66),
                (0, -100),
                (46, -66),
                (63, -10),
                (62, 50),
                (0, 90),
            ),
            60,
        ),
        g(0.0),
    )
    sh.fill(
        loop(
            H((-60, 50), (-61, -10), (-44, -64), (0, -97), (44, -64), (61, -10), (60, 50), (0, 88)),
            60,
        ),
        g(0.16),
    )
    sh.fill(loop(H((61, 30), (60, -14), (43, -64), (0, -97), (30, -52), (42, 0)), 40), g(0.30))
    sh.fill(
        loop(
            H(
                (-67, 30),
                (-70, 78),
                (-30, 114),
                (30, 112),
                (72, 80),
                (67, 26),
                (54, 62),
                (10, 70),
                (-28, 84),
                (-50, 56),
            ),
            70,
        ),
        g(1.0),
    )
    sh.line(curve(H((-30, 108), (-26, 90), (-28, 76)), 8), 5, g(0.3))
    for m in (-1, 1):
        sh.line(curve(H((10 * m, 32), (30 * m, 40), (52 * m, 30)), 10), 13, g(0.95))
        z = H((29 * m, 12))[0]
        sh.fill(oval(z, 19, 11), g(0.0)), sh.dot(z + 5 * np.sin(3 * t) + 4j, 9, g(1.0))
        sh.line(curve(H((26 * m, -32), (36 * m, -46), (32 * m, -60)), 8), 5, g(0.42))
    sh.line(curve(H((2, 18), (12, -20), (-6, -26)), 12), 8, g(0.6))
    sh.line(curve(H((-26, -56), (0, -62), (26, -54)), 12), 9, g(0.85))
    for i in range(CLUBS):
        z = st.stick[:, f, i]
        sh.line(z[:2], 12, g(0.6)), sh.line(z[1:], 25, g(0.95)), sh.dot(z[2], 14, g(0.95)), sh.dot(
            z[0], 9, g(0.95)
        )
    # the noise, and the check which runs down the page
    bad = np.zeros(W)
    for a, b in STORMS:
        if a < t < b + 1.3:
            level = 0.62 * np.clip((t - a) / 2.2, 0, 1) ** 1.6
            line = W * (t - b) / 1.2
            bad = np.where(np.arange(W) > line, level, 0) if t > b else bad + level
            if t > b:
                y = int(np.clip(line, 0, W - CH))
                sh.im[y : y + CH, :, :2] = 235
    sh.im[..., 2] = (255 * bad).astype(np.uint8)[:, None]


def _type():
    path = font_manager.findfont("DejaVu Sans Mono:bold")
    font = ImageFont.truetype(path, 14)
    out = []
    for s in RAMP + OTHER:
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((0, -1), s, 255, font)
        out.append(np.asarray(im, np.float32) / 255)
    return np.array(out)


def finish():
    type_ = _type()
    y = np.arange(W)
    paper = np.where((y // (3 * CH)) % 2 == 0, 1.0, 0.0)[:, None, None] * (
        np.array([0.80, 0.90, 0.80]) - np.array([0.965, 0.96, 0.92])
    ) + np.array([0.965, 0.96, 0.92])
    paper = np.repeat(paper, W, 1)
    for k in range(27):  # the holes at both edges
        for x in (13, W - 13):
            yy, xx = np.ogrid[0:W, 0:W]
            paper[(xx - x) ** 2 + (yy - 20 - 40 * k) ** 2 < 49] = (0.35, 0.36, 0.38)
    paper = (paper * (1 + 0.02 * noise(8, 0.9))[..., None]).astype(np.float32)
    ink, red = np.array([0.10, 0.12, 0.26], np.float32), np.array([0.80, 0.12, 0.12], np.float32)

    def print_(im):
        a = im.reshape(NR, CH, NC, CW, 3).astype(np.float32).mean((1, 3)) / 255
        dice = np.random.default_rng(int(im[::7, ::7].astype(np.int64).sum()))
        k = np.clip((a[..., 0] ** 0.85 * len(RAMP)).astype(int), 0, len(RAMP) - 1)
        wrong = dice.random((NR, NC)) < a[..., 2]
        k = np.where(wrong, dice.integers(1, len(type_), (NR, NC)), k)
        k[:, [0, 1, 2, -3, -2, -1]] = 0
        m = type_[k].transpose(0, 2, 1, 3).reshape(W, W)[..., None]
        tone = np.repeat(np.repeat(a[..., 0], CH, 0), CW, 1)[..., None]
        m = np.clip(1.5 * m, 0, 1) * 0.97 + (1 - np.clip(1.5 * m, 0, 1)) * 0.62 * tone**1.3
        c = np.where(np.repeat(np.repeat(wrong, CH, 0), CW, 1)[..., None], red, ink)
        return _byte(paper * (1 - m) + c * m)

    return print_
