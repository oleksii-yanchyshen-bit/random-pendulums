"""Two black holes go round each other on a rug, and the whole of it trembles: every knot is a mass on
springs, and the waves are what the springs make of it. They fall together with a chirp, the rug
rings and is still. The fringe, all double pendulums, dances on. A kilim, shaken by Kip Thorne."""

import numpy as np

from artists import Sheet, _byte, _COLS, _ROWS
from oscillators import FPS, hang, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

NIGHT, CREAM, RED, ORANGE = col("#1b2550"), col("#f4e6c6"), col("#c92a24"), col("#ee8b22")
TEAL, BLACK, PINK, GOLD = col("#1f8a86"), col("#120e14"), col("#f2a7a0"), col("#f3bf35")
N, SHOW, C = 97, 44, 0.62  # masses a side, knots a side, speed of the waves
MERGE = 0.62  # of the film
TASSELS = 34


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.spin, s.way = rng.uniform(0, 6.28), rng.choice((-1, 1))
    s.hero = s.node((0, 3.35), 0.4, 1.6)
    _home(s, s.hero, 13)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), 0.7)
    return s


def _orbit(st, t):
    """Distance and angle of the pair; it speeds up as it shrinks."""
    left = np.maximum(1 - t / st.end, 0)
    r = 0.47 * left**0.3 + 0.0
    return r, st.phase(t)


def ground(st):
    s = st.s
    r = np.random.default_rng(s.seed)
    long = (st.T - 1) / FPS
    st.end = MERGE * max(long, 1.0)
    ts = np.linspace(0, max(long, 1.0) + 0.1, 4000)
    left = np.maximum(1 - ts / st.end, 0.004)
    speed = np.minimum(1.9 * left**-0.52, 17.0)
    turn = s.spin + s.way * np.concatenate([[0], np.cumsum(speed[1:] * np.diff(ts))])
    st.phase = lambda t: np.interp(t, ts, turn)
    # the rug: one height for each mass, springs to its four neighbours
    ax = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(ax, ax)
    edge = np.maximum(abs(X), abs(Y))
    drag = 0.25 + 5.0 * np.clip((edge - 0.86) / 0.14, 0, 1) ** 2
    h = ax[1] - ax[0]
    sub = 4
    dt = 1 / FPS / sub
    u = np.zeros((N, N))
    v = np.zeros((N, N))
    st.high = np.zeros((st.T, N, N), np.float32)
    st.flow = np.zeros((st.T, N, N), np.float32)  # how fast it moves: there the waves show best

    def step(u, v, t, dt):
        d, a = _orbit(st, t)
        e = 0.5 * d * np.exp(1j * a)
        w2 = 2 * 0.072**2
        src = np.exp(-((X - e.real) ** 2 + (Y - e.imag) ** 2) / w2) + np.exp(
            -((X + e.real) ** 2 + (Y + e.imag) ** 2) / w2
        )
        q = np.pad(u, 1, mode="edge")
        lap = (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4 * u) / h**2
        v = (v + dt * (C * C * lap - 0.6 * u - 62.0 * src)) / (1 + dt * drag)
        return u + dt * v, v

    for i in range(130):  # the pair has been at it for a long time
        u, v = step(u, v, 0.0, 1 / 90)
    for f in range(st.T):
        st.high[f], st.flow[f] = u, v
        for i in range(sub):
            u, v = step(u, v, (f + i / sub) / FPS, dt)
    # the fringe hangs from the near edge and is shaken by it
    st.at = np.linspace(-0.985, 0.985, TASSELS)
    row = st.high[:, 1].astype(float)
    lift = np.stack([np.interp(st.at, ax, x) for x in row])
    st.top = _place(st.at[None] + 0j - 1j, lift)
    acc = (
        np.gradient(np.gradient(st.top, axis=0), axis=0) * FPS**2 / 100 if st.T > 2 else st.top * 0
    )
    kick = r.uniform(-0.5, 0.5, (2, TASSELS))
    ang = swarm(st.T, kick, 0.0, (0.52, 0.52), 9.0, 0.45, 1.0, 0.8 * acc)
    st.one, st.two = hang(st.top, ang, 52, 52)
    st.chirp = st.high[:, N // 2 + 30, N - 14].astype(float)
    st.chirp = (st.chirp - st.chirp.mean()) / (abs(st.chirp - st.chirp.mean()).max() + 1e-9)
    st.knots = [[_border(i, j) for j in range(SHOW)] for i in range(SHOW)]
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT))
    for i in range(12):  # woven stars
        for j in range(6):
            q = 45 + 90 * i + 45 * (j % 2) + 1j * (1050 - 74 * j)
            for k in (0, 1):
                e = np.exp(0.5j * np.pi * k)
                sh.line([q - 13 * e, q + 13 * e], 6, (GOLD, CREAM)[(i + j) % 2])
    return sh.image


def _place(p, z):
    """A point of the rug and its height, on the canvas, seen from the front."""
    d = (p.imag + 1) / 2
    k = 1 / (1 + 0.62 * d)
    return 540 + 512 * p.real * k + 1j * (286 + 600 * d * k + 150 * k * z)


def _border(i, j):
    """The colour of a knot in the border, or None inside."""
    rim = min(i, j, SHOW - 1 - i, SHOW - 1 - j)
    return {0: 5, 1: 1, 2: (1, 5)[(i + j) // 2 % 2], 3: 1, 4: 0}.get(rim)


def _between(z, n):
    """The field of the masses at n places a side."""
    i = np.linspace(0, N - 1, n)
    lo = np.minimum(i.astype(int), N - 2)
    w = i - lo
    z = z[lo] * (1 - w)[:, None] + z[lo + 1] * w[:, None]
    return z[:, lo] * (1 - w) + z[:, lo + 1] * w


def paint(sh, st, f, t):
    s = st.s
    u = st.high[f].astype(float)
    z = np.tanh(0.62 * u) / 0.62
    c = st.Z(st.node[s.hero, f])
    yarn = np.stack([BLACK, col("#7c1c22"), RED, ORANGE, PINK, CREAM])
    tone = lambda q: (
        TEAL
        if q[2] > q[0] + 0.08
        else yarn[int(np.clip(np.dot(np.clip(q, 0, 1), (0.35, 0.5, 0.15)) * 6.2, 0, 5))]
    )
    boom = np.exp(-((t - st.end - 0.25) ** 2) / 0.5)
    fly = 0.035 * boom * np.sin(40 * t)
    _sit(
        sh,
        st,
        c + 260 * fly,
        150,
        _tilt(st, s.hero, f) + fly,
        t,
        -1j + 0.5 * np.cos(st.phase(t)),
        True,
        tone,
        1.8,
    )
    # the rug, from the far edge to the near one
    k = np.linspace(-1, 1, SHOW + 1)
    H = _between(z, SHOW + 1)
    KX, KY = np.meshgrid(k, k)
    Q = _place(KX + 1j * KY, H)
    colours = np.stack([BLACK, RED, TEAL, GOLD, ORANGE, CREAM])
    # the waves weave the pattern: every knot takes the yarn that goes with its speed
    m = _between(st.flow[f].astype(float), SHOW + 1)
    m = (m[1:, 1:] + m[1:, :-1] + m[:-1, 1:] + m[:-1, :-1]) / 4
    far = np.hypot(*np.meshgrid(*[(k[1:] + k[:-1]) / 2] * 2))
    m = np.tanh(1.5 * m * np.sqrt(far + 0.1))
    waves = np.stack([col("#14305f"), TEAL, col("#8fc3a8"), CREAM, GOLD, ORANGE, RED])
    level = np.clip((m * 0.5 + 0.5) * 7, 0, 6.99).astype(int)
    d, a = _orbit(st, t)
    e = 0.5 * d * np.exp(1j * a)
    holes = [e, -e] if t < st.end else [0j]
    size = 0.085 if t < st.end else 0.125
    under = Q[0] - 11j
    sh.fill(np.concatenate([Q[0], under[::-1]]), col("#5d1218"))
    for row in range(SHOW - 1, -1, -1):
        slope = H[row + 1] - H[row]
        for j in range(SHOW):
            v = float(
                np.clip(
                    1 - 1.1 * (0.5 * (slope[j] + slope[j + 1]) + 0.4 * (H[row, j + 1] - H[row, j])),
                    0.42,
                    1.28,
                )
            )
            v = round(v * 7) / 7
            sh.fill(
                [Q[row, j], Q[row, j + 1], Q[row + 1, j + 1], Q[row + 1, j]],
                (waves[level[row, j]] if st.knots[row][j] is None else colours[st.knots[row][j]])
                * v,
                1,
                BLACK,
                0.9,
            )
    for q in sorted(holes, key=lambda q: -q.imag):  # the two who shake it
        y, x = (np.clip((v + 1) / 2 * (N - 1), 0, N - 1) for v in (q.imag, q.real))
        o = _place(q, z[int(y), int(x)] + 0.12)
        r = size * 512 / (1 + 0.31 * (q.imag + 1))
        for m, cc in ((1.62, RED), (1.46, GOLD), (1.24, CREAM)):
            sh.dot(o, r * m * (1 + 0.05 * np.sin(9 * t + 9 * m)), cc, 1, 0.62)
        sh.dot(o + 0.12j * r, r, BLACK, 1, 0.88)
        for m in (-1, 1):  # they do not take their eyes off each other
            g = (-q if len(holes) > 1 else 0.3 * np.exp(5j * t)) + 0j
            g = g / (abs(g) + 1e-6)
            p = o + (0.34 * m + 0.25j) * r
            sh.dot(p, 0.25 * r, CREAM)
            sh.dot(p + 0.11 * r * complex(g.real, 0.7 * g.imag), 0.13 * r, BLACK)
    for m in (-1, 1):  # his hands on the far edge
        p = Q[-1, 6 if m < 0 else -7]
        sh.line(curve([c + 130 * m - 150j, c + 255 * m - 165j, p + 6 * m + 14j], 14), 62, BLACK)
        sh.line(curve([c + 130 * m - 150j, c + 255 * m - 165j, p + 6 * m + 14j], 14), 48, TEAL)
        for j in range(4):
            q = p + (17 * j - 26) + 1j * (6 - 2 * abs(j - 1.5))
            sh.line([q, q - 26j], 17, BLACK)
            sh.line([q, q - 26j], 10, PINK)
    # what the detector hears
    b = np.arange(0, f + 1)
    y = 40 + 24 * st.chirp[b]
    sh.fill([0, W, W + 80j, 80j], BLACK)
    if f > 1:
        sh.line(60 + 960 * b / max(st.T - 1, 1) + 1j * y, 7, GOLD)
    sh.dot(60 + 960 * f / max(st.T - 1, 1) + 1j * y[-1], 12, RED)
    for j in range(TASSELS):
        p, q, w = st.top[f, j] - 8j, st.one[f, j] - 8j, st.two[f, j] - 8j
        cc = (CREAM, GOLD, RED, TEAL)[j % 4]
        way = curve([p, q, w], 10)
        sh.line(way, 17, BLACK)
        sh.line(way, 10, cc)
        e = (w - q) / (abs(w - q) + 1e-9)
        for m in (-1, 0, 1):
            sh.line([w, w + 25 * e * np.exp(0.42j * m)], 6, cc)
        sh.dot(w, 10, BLACK)
        sh.dot(w, 6, (RED, TEAL, GOLD, CREAM)[j % 4])


def finish():
    x, y = _COLS.astype(int), _ROWS.astype(int)
    over = (x // 5 + y // 4) % 2  # wool over warp and under it
    wool = 0.93 + 0.10 * over - 0.10 * (y % 4 == 0) - 0.05 * (x % 5 == 0)
    wool = wool.astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * wool)
