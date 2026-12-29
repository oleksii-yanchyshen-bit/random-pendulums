"""Forty matchsticks swing on their wires, alike to within a hair, like one corps de ballet; a pale shadow
shows each how the dance should go. The hair grows, twofold and twofold again; he who strays from his
shadow gets hot, catches fire and burns down. Lyapunov, Kharkiv, 1892. A matchbox label."""

import numpy as np

from artists import Sheet, oval, _byte, _COLS, _ROWS
from oscillators import FPS, hang, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

PAPER, RED, BLUE, YELLOW = col("#f2e2b6"), col("#c92a1e"), col("#1d3f73"), col("#eeb12c")
BLACK, WOOD = col("#1b1512"), col("#f0cf8f")
SHADE, COAL, SMOKE = col("#4a74ad"), col("#2a1f1c"), col("#8fa3bd")
ROWS, COLUMNS, REACH = 4, 10, 45
BURN = 4.2  # seconds from the head to the boots
LEVEL = 612  # where the paper ends and the night begins


def motion(rng):
    s = Scene(g=9.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.start = rng.uniform(1.9, 2.3), rng.uniform(1.6, 2.6), rng.choice((-1, 1))
    s.hero = s.node((0, 2.45), 0.3, 1.6)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(0.5, 0.8) * rng.choice((-1, 1)), 0.5)
    return s


def ground(st):
    s = st.s
    r = np.random.default_rng(s.seed)
    x = np.tile(np.linspace(135, 945, COLUMNS), ROWS)
    y = np.repeat(LEVEL - 66 - 113 * np.arange(ROWS), COLUMNS)
    st.top = x + 1j * y
    n = len(x)
    # the first to leave stands somewhere in the crowd, his neighbours follow
    seed = st.top[r.integers(n)]
    rank = np.argsort(np.argsort(abs(st.top - seed) + r.uniform(0, 60, n)))
    a, b, side = s.start
    start = np.array([[side * a] * n, [side * b] * n])
    start[0] += 10.0 ** (-1.6 - 6.6 * rank / (n - 1)) * r.choice((-1, 1), n)
    ang = swarm(st.T, start, 0.0, (0.5, 0.5), 7.0, 0.0, 1.0, steps=24)
    twin = swarm(st.T, np.array([[side * a], [side * b]]), 0.0, (0.5, 0.5), 7.0, 0.0, 1.0, steps=24)
    st.hip, st.foot = hang(st.top, ang, REACH, REACH)
    h, g = hang(np.zeros(1), twin, REACH, REACH)
    away = np.maximum(abs(st.hip - st.top - h), abs(st.foot - st.top - g)) / REACH
    st.away = np.maximum.accumulate(away, axis=0)
    st.ghost = h, g
    # to be out of step makes one hot, and whoever is hot enough catches fire
    st.heat = np.cumsum(np.clip(away - 0.10, 0, 0.8), axis=0) * 2.1 / FPS
    late = st.heat >= 1
    st.lit = np.where(late.any(0), late.argmax(0), 10**6)
    grown = np.clip(np.log(np.maximum(st.away, 1e-11) / 1e-10) / np.log(1e10), 0, 1)
    st.fuse = grown.mean(1)
    u, v = _COLS - W / 2, _ROWS - W / 2
    im = np.ones((W, W, 3)) * PAPER
    fan = np.arctan2(v + 245, u)
    ray = np.clip(8 * np.sin(14 * fan) + 0.5, 0, 1)[..., None]
    im = im + (YELLOW - im) * ray
    im = np.where((_ROWS > W - LEVEL)[..., None], BLUE, im)
    sh = Sheet(_byte(im))
    for k in range(70):
        sh.dot(complex(r.uniform(80, 1000), r.uniform(80, LEVEL - 20)), 2.6, PAPER, 0.8)
    for k in range(ROWS):  # the wires
        h = y[k * COLUMNS]
        sh.line([74 + 1j * h, 1006 + 1j * h], 7, YELLOW, 1, "butt")
    sh.line([75 + 1j * LEVEL, 1005 + 1j * LEVEL], 14, PAPER, 1, "butt")
    for w, c in ((74, RED), (22, PAPER), (8, BLUE)):
        sh.line([0, W, W + 1j * W, 1j * W, 0], w * 2, c)
    return sh.image


def finish():
    r = np.random.default_rng(8)
    grain = 1 - 0.10 * (r.random((W, W, 1)) > 0.94) - 0.05 * r.random((W, W, 1))
    grain = grain.astype(np.float32)

    def fin(im):  # the red is printed a little off, as on every matchbox
        z = im.astype(np.float32) / 255
        z[..., 0] = np.roll(z[..., 0], (2, -4), (0, 1))
        return _byte(0.03 + 0.97 * z * grain)

    return fin


def _fire(sh, q, size, t):
    """The flame of a match: a drop that closes round the head and leans with the draught."""
    if size < 0.03:
        return
    u = np.linspace(0, 1, 26)
    draught = 13 * np.sin(2.1 * t + 0.006 * q.real) + 5 * np.sin(
        5.3 * t + 0.02 * q.real + 0.01 * q.imag
    )
    tall = 84 * (1 + 0.07 * np.sin(8.7 * t + 0.05 * q.real) + 0.05 * np.sin(13 * t + 0.03 * q.imag))
    drop = np.sin(np.pi * u**0.52) ** 0.9
    for m, c in ((1.0, RED), (0.72, YELLOW), (0.42, PAPER)):
        z = q + size * (1j * m * (-27 + (27 + tall) * u) + draught * m * u**2)
        sh.tape(z, 60 * size * m * drop + 0.5, c)


def _acrobat(sh, st, k, f, t):
    top, hip, foot = st.top[k], st.hip[f, k], st.foot[f, k]
    e, g = (hip - top) / REACH, (foot - hip) / REACH
    since = (f - st.lit[k]) / FPS
    char = float(np.clip(since / BURN, 0, 1))
    lost = float(np.clip((st.away[f, k] - 0.05) / 0.2, 0, 1) * np.clip(1 - since / 1.5, 0, 1))
    if lost > 0:  # the shadow shows how the dance should go
        h, q = top + st.ghost[0][f, 0], top + st.ghost[1][f, 0]
        sh.line([top, h, q], 9, SHADE, lost)
        sh.dot(q, 8, SHADE, lost)
    wood = WOOD + (COAL - WOOD) * char
    for m in (-1, 1):
        sh.line([top + 13 * m, top + 25 * e + 3j * m * e], 6, wood)
        sh.line([hip, hip + 25 * g * np.exp(0.5j * m), foot + 8j * m * g], 8.5, wood)
        boot = RED + (COAL - RED) * char
        sh.fill(oval(foot + 8j * m * g + 4 * g, 12, 7, np.angle(1j * m * g)), boot)
    sh.line([top + 17 * e, hip], 15, wood)
    h = top + 5 * e
    if since > 0:  # catches slowly, burns quietly, goes out
        rise = 1 - np.exp(-since / 0.28)
        _fire(sh, h, rise * np.clip((BURN + 0.6 - since) / 1.4, 0, 1) ** 0.6, t)
        out = np.clip((since - BURN - 0.2) / 0.6, 0, 1) * np.clip((BURN + 4 - since) / 1.5, 0, 1)
        if out > 0:  # and a thread of smoke is left
            u = np.linspace(0, 1, 18)
            z = h + 16j + 62j * u * out + 10 * u * np.sin(7 * u - 3.4 * t + k)
            sh.line(z, 4, SMOKE, 0.7 * out)
    ash = 0.62 * PAPER
    sh.dot(h, 18 - 2 * char, RED + (ash - RED) * char**2, 1, 1.12)
    for m in (-6.5, 6.5):
        if char < 1:
            sh.dot(h + m + 3j, 4.8, PAPER)
            sh.dot(h + m + 3j + 1.8 * g, 2.5, BLACK)
        else:  # burnt out, he sleeps
            sh.line([h + m - 4 + 3j, h + m + 1j, h + m + 4 + 3j], 2.6, BLACK)
    if char < 1:
        sh.dot(h - 8j, 2.6 + 2.6 * float(since > 0), BLACK, 1, 0.8)


def paint(sh, st, f, t):
    s = st.s
    c = st.Z(st.node[s.hero, f])
    sh.dot(c, 158, PAPER, 1, 1, 0, RED, 12)
    first = int(np.argmin(st.lit))
    eyes = st.foot[f, first] - c
    _sit(sh, st, c - 4j, 104, _tilt(st, s.hero, f), t, 0.9 * eyes / abs(eyes), False, None, 1.6)
    for k in range(len(st.top)):  # what their boots have drawn
        if f > st.lit[k] + 6:
            continue  # it has other things to think of
        burnt = st.away[f, k] > 0.2
        tail = st.foot[max(0, f - 11) : f + 1, k]
        if len(tail) > 1:
            sh.line(tail, 4.5, RED if burnt else YELLOW, 0.85)
    for k in range(len(st.top)):
        _acrobat(sh, st, k, f, t)
    x0, x1, y = 190, 890, 98
    q = x0 + st.fuse[f] * (x1 - x0)
    sh.line([x0 + 1j * y, x1 + 1j * y], 20, PAPER)
    sh.line([x0 + 1j * y, q + 1j * y], 12, RED)
    _fire(sh, q + 1j * (y + 6), 0.5, t)
    sh.text("SAFETY MATCHES", 540 + 952j, 66, RED)
    sh.text("KHARKIV", 226 + 690j, 46, RED)
    sh.text("1892", 854 + 690j, 46, RED)
