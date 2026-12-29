"""A banknote of seventeen, for he drew the regular 17-gon with ruler and compasses. Its bell curve
is alive: coins fall through a net of springs, and chance piles them up into the curve he foretold.
One coin will not obey and lands on his cap. Steel engraving and guilloche."""

from math import comb

import numpy as np

from artists import Sheet, bobs, noise, oval, _COLS, _ROWS, _blur, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

CREAM, INK, GREEN, ROSE = col("#f3ecd9"), col("#29285c"), col("#2c6a5b"), col("#b8456f")
GOLD, ROWS, WIDE, MID = col("#c9952b"), 9, 56, 756
COINS, THICK, HOP = 170, 8.6, 0.13


def motion(rng):
    s, k = Scene(g=5.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.seed = int(rng.integers(1_000_000))
    s.pegs = []
    for r in range(ROWS):
        s.pegs.append(
            [s.node((2.16 + 0.56 * (i - r / 2), 3.45 - 0.37 * r), 0.1, 0.2) for i in range(r + 1)]
        )
    for r, row in enumerate(s.pegs):
        for i, q in enumerate(row):
            if i in (0, r) or r == ROWS - 1:
                s.drive[q] = _sway(rng, 0.02, 0.02, 0.4, 0.8)
            else:
                s.vel[q] = tuple(rng.normal(0, 0.9, 2))
            if i:
                s.edge(row[i - 1], q, 30 * k, "net")
            if r + 1 < ROWS:
                s.edge(q, s.pegs[r + 1][i], 30 * k, "net")
                s.edge(q, s.pegs[r + 1][i + 1], 30 * k, "net")
    s.hero = s.node((-2.95, 1.1), 0.4, 1.6)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(1.0, 1.5) * rng.choice((-1, 1)), 0.8)
    top = s.node((-0.62, 4.55), 0.1)  # his compasses
    s.drive[top] = _sway(rng, 0.08, 0.04, 0.4, 0.7)
    s.pendulum(top, 0.55, rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), (0.1, 0.2), 0)
    return s


def _rosette(sh, c, r, turn, n=17):
    th = np.linspace(0, 2 * np.pi, 1200)
    for k in range(9):
        a = 0.10 + 0.05 * k
        rad = r * (
            0.72 - 0.045 * k + a * np.cos(n * th + 0.7 * k + turn) * np.cos(2 * th * (k % 3))
        )
        sh.line(
            c + rad * np.exp(1j * (th + turn * (-1) ** k / n)), 1.8, (INK, GREEN, ROSE)[k % 3], 0.75
        )
    corner = c + r * np.exp(1j * (np.pi / 2 + turn / n + 2 * np.pi * np.arange(n + 1) / n))
    sh.line(corner, 6, INK)
    for q in corner[:-1]:
        sh.dot(q, 6, CREAM, 1, 1, 0, INK, 3)


def _paths(st):
    """When and where every coin touches a peg, and the pile it ends up on."""
    r = np.random.default_rng(st.s.seed)
    start = np.linspace(-1.5, 12.4, COINS)
    side = r.integers(0, 2, (COINS, ROWS))
    at = np.concatenate(
        [np.zeros((COINS, 1), int), np.cumsum(side, 1)], 1
    )  # peg in each row, then bin
    level = np.zeros(COINS, int)
    piles = np.zeros(ROWS + 1, int)
    odd = int(np.searchsorted(start, 4.6))
    for k in range(COINS):
        if k != odd:
            level[k] = piles[at[k, -1]]
            piles[at[k, -1]] += 1
    at[odd, :4] = 0
    return start, at, level, odd


def ground(st):
    x, y = _COLS, W - _ROWS
    wave = y + 13 * np.sin(x / 70.0) + 8 * np.sin(x / 31.0 + y / 90.0)
    line = np.clip(1.4 * np.sin(wave * 2 * np.pi / 9.0) - 0.2, 0, 1)[..., None]
    mesh = np.clip(1.4 * np.sin((x + 16 * np.sin(y / 55.0)) * 2 * np.pi / 11.0) - 0.5, 0, 1)[
        ..., None
    ]
    u = (x / W)[..., None]
    iris = (
        np.clip(1 - 2 * u, 0, 1) * col("#7f9fc9")
        + np.clip(1 - abs(2 * u - 1), 0, 1) * col("#e2a0a8")
        + np.clip(2 * u - 1, 0, 1) * col("#8fbf9a")
    )
    im = CREAM * (1 - 0.18 * (1 - iris))
    im = im + (iris - im) * (0.42 * line + 0.22 * mesh)
    sh = Sheet(_byte(im))
    s = np.linspace(26, W - 26, 700)
    for k in range(12):  # the woven border
        v = 14 * np.sin(s / 17.0 + k * np.pi / 6) * np.cos(s / 91.0 + k * 0.3)
        for z in (s + 1j * (26 + v), s + 1j * (W - 26 + v), 26 + v + 1j * s, W - 26 + v + 1j * s):
            sh.line(z, 1.5, INK if k % 2 else GREEN, 0.8)
    for m in (10, 44):
        sh.line(
            [m + 1j * m, W - m + 1j * m, W - m + 1j * (W - m), m + 1j * (W - m), m + 1j * m], 3, INK
        )
    for q, h in ((140 + 930j, 104), (985 + 945j, 72)):
        for d, c in ((5 - 5j, ROSE), (0j, INK)):
            sh.text("17", q + d, h, c, 1, 0, "DejaVu Serif")
    sh.text("SIEBZEHN", 245 + 296j, 34, INK, 1, 0, "DejaVu Serif")
    sh.dot(245 + 630j, 205, CREAM, 1, 1.32)
    for i in range(ROWS + 2):  # the bins
        q = MID + WIDE * (i - (ROWS + 1) / 2)
        sh.line([q + 72j, q + 470j], 3, INK, 0.8)
    sh.line([MID - WIDE * 5 + 72j, MID + WIDE * 5 + 72j], 6, INK)
    st.paths = _paths(st)
    return sh.image


def _engrave(sh, st, c, turn, f, t):
    """The portrait as swelling lines cut in steel."""
    plate = Sheet(178)
    _sit(plate, st, c, 124, turn, t, st.look(st.node[st.s.hero, f], f), True)
    box = np.s_[W - 905 : W - 355, 35:455]
    g = plate.im[box][..., :3].astype(np.float32) @ np.array([0.30, 0.55, 0.15], np.float32) / 255
    x, y = _COLS[box].astype(np.float32), _ROWS[box].astype(np.float32)
    form = _blur(g, 7)
    dark = np.clip(1.12 - 1.12 * g, 0, 1) + 0.10
    ink = np.zeros_like(g)
    for v, need in (
        (y + 24 * form + 7 * np.sin(x / 45), 0.0),
        (0.8 * x + 0.6 * y - 20 * form, 0.42),
    ):
        saw = abs((v / 6.4) % 1 * 2 - 1)
        ink = np.maximum(
            ink,
            np.clip((np.clip(1.15 * dark - need, 0, 1) * (1 + need) - saw) * 3.2 + 0.4, 0, 1)
            * (dark > need),
        )
    ink = np.maximum(ink, np.clip((dark - 0.86) * 7, 0, 1))
    inside = np.clip((1 - np.hypot((x - 245) / 203, (y - W + 630) / 268)) * 120, 0, 1)
    under = sh.im[box][..., :3].astype(np.float32)
    a = (ink * inside)[..., None]
    sh.im[box[0], box[1], :3] = (under + (INK * 255 - under) * a).astype(np.uint8)


def _coin(sh, q, spin, r=15):
    sh.dot(q, r, GOLD, 1, max(0.22, abs(np.cos(spin))), 0.5 * np.sin(spin), INK, 3)


def paint(sh, st, f, t):
    s = st.s
    start, at, level, odd = st.paths
    peg = np.zeros((ROWS, ROWS), complex)
    for r, row in enumerate(s.pegs):
        peg[r, : r + 1] = st.Z(st.node[row, f])
    for r in range(ROWS):  # every hit rings its peg
        d = t - (start + 0.25 + HOP * r)
        on = (d > 0) & (d < 1)
        kick = (
            9 * np.exp(-6 * d[on]) * np.sin(28 * d[on]) * np.where(at[on, r + 1] > at[on, r], -1, 1)
        )
        np.add.at(peg[r], at[on, r], kick - 0.7j * abs(kick))
    _rosette(sh, 245 + 172j, 98, 0.5 * t)
    for r in range(ROWS):
        for i in range(r + 1):
            for a, b in (((r, i + 1),) if i < r else ()) + (
                ((r + 1, i), (r + 1, i + 1)) if r + 1 < ROWS else ()
            ):
                z = np.linspace(peg[r, i], peg[a, b], 40)
                e = peg[a, b] - peg[r, i]
                sh.line(
                    z + 5 * np.sin(np.linspace(0, 12 * np.pi, 40)) * 1j * e / (abs(e) + 1e-6),
                    2,
                    GREEN,
                    0.85,
                )
    sh.line([MID - 80 + 1030j, MID - 20 + 965j, MID - 20 + 935j], 6, INK)
    sh.line([MID + 80 + 1030j, MID + 20 + 965j, MID + 20 + 935j], 6, INK)
    c = st.Z(st.node[s.hero, f]) - 25j
    turn = _tilt(st, s.hero, f)
    land = start[odd] + 0.25 + 3 * HOP + 0.8
    hit = t - land
    if hit > 0:
        c -= 1j * 16 * np.exp(-3 * hit) * np.sin(14 * hit)
    _engrave(sh, st, c, turn, f, t)
    for k in range(3):
        sh.line(
            oval(245 + 630j, 207 + 7 * k, 272 + 7 * k, 0, True), (6, 2, 3)[k], (INK, ROSE, GREEN)[k]
        )
    down = 0
    for k in range(COINS):
        d = t - start[k] - 0.25
        if d < -0.25:
            break
        if d < 0:
            _coin(sh, MID + 1j * (1010 - 60 * (1 + 4 * d) ** 2), 5 * t)
            continue
        if k == odd and d > 3 * HOP:  # the one that knows better
            a, b, u = peg[3, 0] + 16j, c + 124 * 1.84j * np.exp(1j * turn), (d - 3 * HOP) / 0.8
            if u < 1:
                _coin(sh, a + (b - a) * u + 1j * 620 * u * (1 - u), 9 * t)
            else:
                q = b + 1j * 40 * abs(np.sin(9 * hit)) * np.exp(-2 * hit)
                sh.dot(
                    q,
                    27,
                    GOLD,
                    1,
                    0.34,
                    turn + 0.25 * np.sin(20 * hit) * np.exp(-1.5 * hit),
                    INK,
                    4,
                )
            continue
        r = int(d / HOP)
        if r < ROWS:
            u = d / HOP - r
            a = peg[r, at[k, r]] + 16j
            b = (
                peg[r + 1, at[k, r + 1]] + 16j
                if r + 1 < ROWS
                else MID + WIDE * (at[k, -1] - ROWS / 2) + 500j
            )
            _coin(sh, a + (b - a) * u + 1j * 58 * u * (1 - u), 8 * t + k)
            continue
        x = MID + WIDE * (at[k, -1] - ROWS / 2)
        rest = 80 + THICK * level[k]
        u = (d - HOP * ROWS) / 0.36
        if u < 1:
            _coin(sh, x + 1j * (500 + (rest - 500) * u * u), 8 * t + k)
        else:
            down += 1
            sh.fill(
                [
                    x - 21 + 1j * (rest - 3),
                    x + 21 + 1j * (rest - 3),
                    x + 21 + 1j * (rest + 4),
                    x - 21 + 1j * (rest + 4),
                ],
                GOLD,
                1,
                INK,
                1.6,
            )
    top = down * THICK * comb(ROWS, 4) / 2**ROWS
    u = np.linspace(-1, 1, 900)
    ring = 5 * np.sin(7 * t) * np.cos(2.5 * np.pi * u)
    z = MID + 5 * WIDE * u + 1j * (92 + 1.04 * top * np.exp(-((5 * u) ** 2) * 2 / ROWS) + ring)
    e = np.gradient(z)
    sh.line(z + 9 * np.exp(1j * np.linspace(0, 110 * np.pi, 900)) * e / abs(e), 3.4, ROSE)
    for joints, up, _ in bobs(st, f):
        hinge = joints[0]
        sh.line(joints, 3, INK)
        for m in (-1, 1):
            leg = joints[1] - up * np.exp(1j * m * (0.28 + 0.1 * np.sin(2 * t))) * 105
            sh.line([joints[1], leg], 9, INK)
            sh.line([joints[1], leg], 4, GOLD)
        sh.dot(joints[1], 11, GOLD, 1, 1, 0, INK, 3)
        sh.dot(hinge, 6, INK)


def finish():
    fibre = (1 + 0.022 * noise(4, 0.8) + 0.02 * noise(5, 3)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * fibre)
