"""In 1962 Ligeti wrote a piece for a hundred metronomes: all are wound up, set going at once, and one after another they run down, until a
single one is left ticking. The hundred here are real oscillators with an escapement, on shelves that rock under
them, so they push each other; the weights on the shelves' edges are double pendulums. In the manner of Victor Vasarely,
who left Hungary for Paris as Ligeti left it for Vienna."""

import numpy as np

from artists import curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

BLACK, WHITE, RED, BLUE = col("#101014"), col("#f6f3ea"), col("#e2432e"), col("#2453c4")
VIOLET, LIME, GREY = col("#7a3fae"), col("#8fc93a"), col("#8c8c92")
HUES = [RED, BLUE, VIOLET, LIME, col("#f0b429")]
N = 10
CELL = 108.0
HEAD = 540 + 432j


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
    j, i = np.mgrid[0:N, 0:N]
    st.at = ((i + 0.5) * CELL + 1j * (j * CELL + 14)).ravel()
    far = abs((st.at - HEAD + 40j).real / 215 + 1j * (st.at - HEAD + 40j).imag / 300)
    st.on = far > 1
    w = 2 * np.pi * dice.uniform(0.75, 2.2, N * N)
    end = dice.uniform(4.0, 11.6, N * N)
    end[~st.on] = 0
    last = np.where(st.on & (st.at.real > 700) & (abs(st.at.imag - 580) < 170))[0]
    st.last = int(dice.choice(last))
    end[st.last], w[st.last] = 99.0, 2 * np.pi * 1.0
    a, v = dice.uniform(-0.7, 0.7, N * N), dice.normal(0, 2, N * N)
    s, sv = np.zeros(N), np.zeros(N)  # the shelves
    st.a, st.s, st.alive = np.zeros((T, N * N)), np.zeros((T, N)), np.zeros((T, N * N))
    row = j.ravel()
    sub, h = 20, 1 / 480
    stop = np.full(N * N, 99.0)
    for f in range(T):
        t = f / 24
        st.a[f], st.s[f], st.alive[f] = a, s, t < end
        for _ in range(sub):
            go = t < end
            acc = (
                -w * w * np.sin(a)
                + go * 2.4 * w * (1 - (a / 0.55) ** 2) * v / np.maximum(1, abs(v) / 6)
                - ~go * 2.2 * v
            )
            back = np.bincount(row, acc, N)
            sa = -120 * s - 1.6 * sv - 0.20 * back
            acc = acc - 0.35 * sa[row] * np.cos(a)
            v = np.clip(v + h * acc, -14, 14)
            a = a + h * v
            sv = sv + h * sa
            s = s + h * sv
        stop = np.minimum(stop, np.where(t >= end, t, 99.0))
    st.w = w
    st.hue = dice.integers(0, 5, N * N)
    t = np.arange(T)[:, None] / 24
    busy = st.alive.mean(1)[:, None]
    root = (
        HEAD
        + np.linspace(-98, 98, 22)
        + 1j * (84 + 62 * np.sqrt(1 - np.linspace(-0.98, 0.98, 22) ** 2))
    )
    b = np.where(np.arange(22) < 11, -1, 1) * np.interp(
        abs(np.arange(22) - 10.5), [0, 10.5], [2.9, 1.2]
    ) + dice.normal(0, 0.25, (2, 22))
    shake = 16 * (0.1 + busy) * np.sin(7 * t + np.arange(22))
    st.hair = dangle(
        np.repeat(root[None], T, 0), b, (92, 80), 0.0, g=1.6, drag=0.25, px=90, extra=shake
    )
    st.root = root
    st.mean = busy[:, 0]
    return _byte(np.ones((W, W, 3)) * WHITE)


def _metronome(sh, st, f, k):
    q = st.at[k] + 13 * np.clip(st.s[f, k // N], -1.5, 1.5)
    dark = (k // N + k % N) % 2
    a, b = (WHITE, BLACK) if dark else (BLACK, WHITE)
    live = st.alive[f, k]
    sh.fill([q - 37, q + 37, q + 19 + 82j, q - 19 + 82j], HUES[st.hue[k]] if live else a, 1, a, 3)
    sh.fill([q - 28 + 12j, q + 28 + 12j, q + 15 + 74j, q - 15 + 74j], b if live else a)
    if live:
        for i in range(1, 5):
            y = 14 + 13 * i
            sh.line([q - 5 + 1j * y, q + 5 + 1j * y], 2, a)
    d = 1j * np.exp(-1j * st.a[f, k])
    p = q + 12j
    for m in range(1, 4) if live else ():  # the eye keeps some of the earlier positions
        e = 1j * np.exp(-1j * st.a[max(f - m, 0), k])
        sh.line([p, p + 84 * e], 4, HUES[st.hue[k]], 0.45 - 0.11 * m)
    c = a if live else GREY
    sh.line([p, p + 86 * d], 5, c)
    r = 26 + 40 * (2.2 - st.w[k] / 2 / np.pi) / 1.45
    sh.fill(
        [
            p + r * d + 11j * d,
            p + (r + 15) * d + 8j * d,
            p + (r + 15) * d - 8j * d,
            p + r * d - 11j * d,
        ],
        HUES[(st.hue[k] + 1) % 5] if live else GREY,
        1,
        c,
        2.5,
    )
    sh.fill([q - 37, q + 37, q + 34 + 14j, q - 34 + 14j], a)


def _ligeti(sh, st, f, t):
    """White hair that flies to all sides, heavy glasses, a wide soft face, a jersey over an open collar; op-art shading in stripes."""
    left = st.mean[f]
    one = left <= 0.0101
    lean = np.clip((t - 11.4) / 1.2, 0, 1)
    q = HEAD + 34 * lean + 7 * left * np.sin(11 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    move = q - HEAD
    sh.fill(
        loop(
            [
                q - 330 - 460j,
                q - 262 - 240j,
                q - 110 - 158j,
                q + 110 - 158j,
                q + 262 - 240j,
                q + 330 - 460j,
            ],
            60,
        ),
        BLUE,
        1,
        BLACK,
        8,
    )
    for i in range(12):  # the jersey: stripes that swell
        y = -190 - 24 * i
        w = 170 + 14 * i
        x = np.linspace(-w, w, 60)
        sh.line(
            q + x + 1j * (y + 20 * np.cos(np.pi * x / w) + 5 * np.sin(x / 22 + 3 * t)),
            3 + 0.8 * i,
            WHITE,
        )
    for s in (-1, 1):
        sh.fill(P((0, -190), (60 * s, -116), (128 * s, -168), (92 * s, -262)), WHITE, 1, BLACK, 6)
    sh.fill(
        P((-46, -108), (46, -108), (24, -186), (0, -206), (-24, -186)), col("#efb58f"), 1, BLACK, 5
    )
    for k in range(22):
        z = curve(st.hair[:, f, k] + move, 16)
        sh.tape(z, np.linspace(44, 9, 16) + 8, BLACK), sh.tape(z, np.linspace(44, 9, 16), WHITE)
    skin, shade = col("#f7c7a2"), col("#e08f6c")
    for s in (-1, 1):
        cup = 1 + 0.5 * lean * (s > 0)
        sh.fill(
            loop(
                [
                    q + s * (104 + 1j * 22),
                    q + s * (104 + 30 * cup) + 34j * cup,
                    q + s * (104 + 26 * cup) - 26j * cup,
                    q + 104 * s - 34j,
                ],
                26,
            ),
            skin,
            1,
            BLACK,
            6,
        )
    sh.fill(
        loop(
            P(
                (-108, 70),
                (-112, -12),
                (-96, -84),
                (-48, -142),
                (48, -142),
                (96, -84),
                (112, -12),
                (108, 70),
                (62, 142),
                (-62, 142),
            ),
            80,
        ),
        skin,
        1,
        BLACK,
        7,
    )
    for i in range(9):
        y = 92 - 25 * i
        w = 104 * np.sqrt(max(1 - (y / 150) ** 2, 0))
        sh.line(curve(P((w, y), (w - 20, y - 5), (w - 44 + 2 * i, y - 1)), 8), 6, shade)
    for k in range(6, 16, 2):
        z = curve(
            st.hair[:, f, k] * np.array([1, 0.45, 0.2])
            + st.hair[0, f, k] * np.array([0, 0.55, 0.8])
            + move,
            14,
        )
        sh.tape(z, np.linspace(34, 5, 14) + 6, BLACK), sh.tape(z, np.linspace(34, 5, 14), WHITE)
    aim = st.at[st.last] + 60j if left < 0.25 else st.at[int(t * 2.2) * 37 % 100] + 40j
    d = (aim - q) / abs(aim - q)
    for s in (-1, 1):
        e = q + 49 * s + 26j
        sh.fill(
            loop([e - 41 + 25j, e + 41 + 25j, e + 38 - 27j, e - 38 - 27j], 40), WHITE, 1, BLACK, 9
        )
        o = 9 + 9 * left + 4 * lean
        sh.fill(oval(e, 24, o), WHITE, 1, BLACK, 4), sh.dot(e + 11 * d.real + 5j * d.imag, 9, BLACK)
        sh.line(curve([e - 27 - 22j, e - 28j, e + 27 - 22j], 8), 3, shade)
        up = 38 + 12 * lean + 6 * left * np.sin(9 * t + s)
        sh.tape(
            curve([e - 34 + 1j * (up - 3), e + 1j * (up + 9), e + 34 + 1j * (up - 3)], 12),
            14 * np.sin(np.linspace(0.6, 2.6, 12)),
            GREY,
        )
    sh.line(P((-9, 30), (9, 30)), 8, BLACK)
    sh.fill(loop(P((-12, 16), (-27, -26), (0, -40), (27, -26), (12, 16)), 30), skin), sh.line(
        curve(P((-24, -20), (-20, -34), (0, -39), (20, -34), (24, -20)), 16), 5, BLACK
    )
    for s in (-1, 1):
        sh.line(curve(P((34 * s, -34), (62 * s, -62), (60 * s, -92)), 10), 5, shade)
    if one:  # listening to the last of them
        sh.line(curve(P((-20, -84), (4, -80), (26, -86)), 10), 7, BLACK)
        h = q + 176 - 40j
        sh.line(curve([q + 270 - 260j, q + 262 - 130j, h], 12), 62, BLACK), sh.line(
            curve([q + 270 - 260j, q + 262 - 130j, h], 12), 50, BLUE
        )
        for i in range(4):
            sh.line([h + (10 * i - 8) * 1j, h - 34 + (17 * i - 6) * 1j], 17, BLACK), sh.line(
                [h + (10 * i - 8) * 1j, h - 34 + (17 * i - 6) * 1j], 10, skin
            )
        sh.dot(h + 6j, 24, skin, 1, 1, 0, BLACK, 5)
    else:
        m = 9 + 15 * left * abs(np.sin(6 * t))
        sh.fill(
            loop(P((-40, -78), (0, -72), (40, -78), (26, -84 - m), (-26, -84 - m)), 30), BLACK
        ), sh.fill(P((-30, -78), (30, -78), (26, -85), (-26, -85)), WHITE)


def paint(sh, st, f, t):
    for k in range(N * N):  # a board that bulges, black and white
        j, i = divmod(k, N)
        q = i * CELL + 1j * j * CELL
        if (i + j) % 2:
            sh.fill([q, q + CELL, q + CELL * (1 + 1j), q + 1j * CELL], BLACK)
    for k in range(N * N):
        if st.on[k] and k != st.last:
            _metronome(sh, st, f, k)
    _ligeti(sh, st, f, t)
    _metronome(sh, st, f, st.last)


def finish():
    n = (1 + 0.015 * noise(8, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
