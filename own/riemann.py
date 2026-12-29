"""Space need not be flat, and it need not be the same everywhere. A sheet of coloured cells has his face
woven into it; heavy balls swing behind it as double pendulums and stretch whatever they come near.
Ants walk straight ahead along lines that began parallel, and learn geometry. After Vasarely."""

import numpy as np

from artists import _COLS, _ROWS, _byte
from oscillators import hang, membrane, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

from artists import Sheet

INK = col("#120c2c")
CELL = 11.5
BALLS = 7
WARM = np.array(
    [
        col(c)
        for c in (
            "#2a0f45",
            "#6d1450",
            "#b81d4e",
            "#e8452f",
            "#f57f22",
            "#fbb52b",
            "#ffe27a",
            "#fffbe6",
        )
    ],
    np.float32,
)
COOL = np.array(
    [col(c) for c in ("#0d1550", "#14318f", "#1660c4", "#1595d3", "#23c3c7", "#4fdc9f")], np.float32
)


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, -0.2), 0.4, 1.6)
    _home(s, s.hero, 9)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), 0.7)
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    side = r.choice((-1, 1), BALLS)
    ang = swarm(
        st.T,
        r.uniform(1.3, 2.9, (2, BALLS)) * side,
        r.uniform(-2, 2, (2, BALLS)),
        (2.6, 2.4),
        9.0,
        0.0,
        1.0,
    )
    st.top = np.linspace(90, 990, BALLS) + 1j * (640 + 260 * (np.arange(BALLS) % 2))
    size = r.uniform(0.85, 1.15, BALLS)
    st.one, st.two = hang(st.top, ang, 190 * size, 180 * size)
    st.wide = np.r_[r.uniform(95, 125, BALLS), r.uniform(150, 205, BALLS)]
    st.deep = np.r_[np.full(BALLS, 0.42), np.full(BALLS, 0.66)]
    p = r.uniform(0, 6.28, 4)

    def pull(t, x, y):  # the sheet itself shivers
        a = np.sin(2.6 * t + 6 * y + p[0]) * np.sin(5 * x + p[1])
        return 420 * a + 420j * np.sin(3.3 * t + 7 * x + p[2]) * np.sin(5 * y + p[3])

    st.shiver = membrane(st.T, 14, pull)
    st.ants = r.uniform(0, 1, 60)
    return _byte(np.ones((W, W, 3)) * INK)


def _stretch(st, f, x, y):
    """Where on the unstretched sheet the point x + iy of the picture lies, and how much it was stretched."""
    q = np.concatenate([st.one[f], st.two[f]])
    u, v = x.astype(np.float32), y.astype(np.float32)
    big = np.zeros_like(u)
    for c, R, m in zip(q, st.wide, st.deep):
        dx, dy = u - np.float32(c.real), v - np.float32(c.imag)
        near = np.clip(1 - (dx * dx + dy * dy) / np.float32(R * R), 0, 1)
        k = np.float32(m) * near * near
        u, v = u - dx * k, v - dy * k
        big += k
    s = st.shiver[f]
    n = len(s) - 1
    gx, gy = np.clip(x / W * n, 0, n - 1e-3), np.clip(y / W * n, 0, n - 1e-3)
    i, j = gx.astype(int), gy.astype(int)
    a, b = (gx - i).astype(np.float32), (gy - j).astype(np.float32)
    d = (s[j, i] * (1 - a) + s[j, i + 1] * a) * (1 - b) + (
        s[j + 1, i] * (1 - a) + s[j + 1, i + 1] * a
    ) * b
    return u - d.real.astype(np.float32), v - d.imag.astype(np.float32), big


def _place(st, f, z):
    """The other way round: where the point z of the sheet has gone, by following a picture of the map."""
    p = np.array(z, complex)
    for _ in range(30):
        u, v, _b = _stretch(st, f, np.clip(p.real, 0, W - 1), np.clip(p.imag, 0, W - 1))
        p = p + 0.55 * (z - (u + 1j * v))
    return p


def _ant(sh, q, d, t, k, c):
    d = d / (abs(d) + 1e-9)
    n = 1j * d
    for i in (-1, 0, 1):
        for m in (-1, 1):
            step = 5 * np.sin(17 * t + k + 2.1 * i + (m > 0) * np.pi)
            sh.line(
                [
                    q + 5 * i * d,
                    q + (8 * i + 0.6 * step) * d + 9 * m * n,
                    q + (11 * i + step) * d + 17 * m * n,
                ],
                3,
                INK,
            )
    for x, r in ((-13, 9.5), (0, 6), (11, 7.5)):
        sh.dot(q + x * d, r, c, 1, 0.8, np.angle(d), INK, 3)
    for m in (-1, 1):
        sh.line([q + 16 * d + 3 * m * n, q + 26 * d + 9 * m * n], 2.4, INK)


def paint(sh, st, f, t):
    u, v, big = _stretch(st, f, _COLS, W - 1 - _ROWS)
    # his portrait, one colour for every cell of the unstretched sheet
    plate = Sheet(0)
    plate.im[..., 0], plate.im[..., 1], plate.im[..., 2] = 0, 255, 0
    c = st.Z(st.node[st.s.hero, f]) + 25j
    near = st.two[f][abs(st.two[f] - c).argmin()] - c
    _sit(plate, st, c, 268, 0.05 * np.sin(1.3 * t), t, near / (abs(near) + 60), True, None, 2.2)
    p = plate.im[..., :3].astype(np.float32) / 255
    body = np.clip((p[..., 1] - np.maximum(p[..., 0], p[..., 2])) * 3, 0, 1) < 0.5
    light = p @ np.array([0.42, 0.45, 0.13], np.float32)
    i, j = np.floor(u / CELL), np.floor(v / CELL)
    a, b = u / CELL - i - 0.5, v / CELL - j - 0.5
    at = lambda m, dx=0.0, dy=0.0: m[
        np.clip(W - 1 - ((j + 0.5 + dy) * CELL), 0, W - 1).astype(int),
        np.clip((i + 0.5 + dx) * CELL, 0, W - 1).astype(int),
    ]
    man, tone = at(body), at(light)
    odd = (i + j) % 2
    level = np.clip(tone * 1.12, 0, 0.999) * 7
    low = np.floor(level).astype(int)
    up = np.clip(low + 1, 0, 7)
    # the dot of a cell is lighter than its square; how large it is says what lies between two paints
    r2 = a * a + b * b
    size = 0.30 + 0.20 * (level - low)
    ring = np.clip((size - np.sqrt(r2)) * CELL * (1 + 1.3 * big) + 0.5, 0, 1)[..., None]
    face = WARM[low] + (WARM[up] - WARM[low]) * ring
    wave = 2.5 + 2.4 * np.sin(0.012 * CELL * i + 0.7 * t) * np.cos(0.010 * CELL * j - 0.5 * t)
    k = np.clip(wave + 0.9 * odd, 0, 5).astype(int)
    square = np.clip((0.36 - np.maximum(abs(a), abs(b))) * CELL * (1 + 1.3 * big) + 0.5, 0, 1)
    disc = np.clip((0.40 - np.sqrt(r2)) * CELL * (1 + 1.3 * big) + 0.5, 0, 1)
    inner = np.where(odd > 0, square, disc)[..., None]
    back = COOL[k] * 0.55 + (COOL[np.clip(k + 1, 0, 5)] - COOL[k] * 0.55) * inner
    im = np.where(man[..., None], face, back)
    line = np.minimum(0.5 - abs(a), 0.5 - abs(b)) * CELL * (1 + 1.3 * big)
    im = INK + (im - INK) * np.clip(line * 1.1, 0.0, 1)[..., None]
    im = im * (0.86 + 0.42 * np.clip(big, 0, 0.8))[..., None]
    sh.im[..., :3] = _byte(im)
    for k in range(BALLS):  # what the balls hang on
        z = [st.top[k], st.one[f, k], st.two[f, k]]
        sh.line(z, 9, INK)
        sh.line(z, 3.5, WARM[6])
        for q, r in zip(z, (10, 13, 17)):
            sh.dot(q, r, WARM[6 if r > 10 else 3], 1, 1, 0, INK, 5)
    # lines that are straight for whoever walks on them
    for m, (x0, slope) in enumerate(((-30, 0.42), (-30, 0.42), (-30, 0.42), (-30, 0.42))):
        s = np.linspace(0, 1140, 70)
        z = x0 + s + 1j * (150 + 62 * m + 0.42 * (s - 200))
        p = _place(st, f, z)
        sh.line(p, 9, INK)
        sh.line(p, 4, WARM[7])
        n = 5
        for k in range(n):
            w = ((0.052 + 0.004 * m) * t + (k + 0.25 * m) / n) % 1 * 66
            i_ = int(w)
            q = p[i_] + (w - i_) * (p[i_ + 1] - p[i_])
            _ant(sh, q, p[i_ + 2] - p[i_], t, 3 * m + k, (WARM[3], WARM[5], COOL[4], WARM[7])[m])
