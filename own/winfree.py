"""Winfree showed how clocks that only hear their neighbours fall into step, and why a wave of them may roll up into a spiral, in a dish of
chemicals or in a heart. Here the clocks are frogs in a swamp at night: every frog croaks a little earlier when its
neighbours do, and the croak goes round in spirals, with him in the middle. Reeds and tongues are double
pendulums. After the silk-screened posters of the American national parks."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

NIGHT, DEEP, TEAL, MOSS = col("#12263a"), col("#1b3c4f"), col("#2f6b6b"), col("#6f9a4a")
LIME, SUN, ORANGE, CREAM = col("#c3d65b"), col("#f6d667"), col("#e8803a"), col("#f7ecd0")
SKIN, SKIN2, HAIR = col("#e9a873"), col("#b9683f"), col("#2a1a18")
NX, NY = 72, 84
COLS, ROWS = 13, 13
BOAT = 540 + 470j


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
    # the swamp as a sheet of clocks: a finer grid than there are frogs
    y, x = np.mgrid[0:NY, 0:NX].astype(float)
    cx, cy = NX * 0.5 + dice.uniform(-3, 3), NY * 0.44
    r = np.hypot(x - cx, y - cy)
    a = np.arctan2(y - cy, x - cx) - 0.17 * r
    phase = a + 1.1 * dice.normal(size=(NY, NX))
    speed = 3.3 + 0.25 * dice.normal(size=(NY, NX))
    out = np.zeros((T, NY, NX))
    z = np.exp(1j * phase)
    for f in range(T):
        out[f] = np.angle(z)
        for _ in range(4):
            p = np.pad(z, 1, mode="edge")
            near = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            lag = np.angle(near * np.conj(z) * np.exp(-0.55j))
            z = z * np.exp(1j * (speed + 5.5 * abs(near) / 4 * np.sin(lag)) / 96)
    j, i = np.mgrid[0:ROWS, 0:COLS]
    q = (
        (i + 0.5 * (j % 2)) * 87
        + 1j * (38 + 74 * j)
        + dice.normal(0, 7, (ROWS, COLS))
        + 1j * dice.normal(0, 6, (ROWS, COLS))
    )
    q = q.ravel()
    q = q[(abs((q - BOAT).real / 235 + 1j * (q - BOAT + 10j).imag / 130) > 1) & (q.imag < 960)]
    st.q = q[np.argsort(-q.imag)]
    n = len(st.q)
    iy = np.clip((st.q.imag / W * NY).astype(int), 0, NY - 1)
    ix = np.clip((st.q.real / W * NX).astype(int), 0, NX - 1)
    st.ph = out[:, iy, ix]
    st.puff = np.exp(4.0 * (np.cos(st.ph) - 1))
    st.sheet = out
    st.size = 0.62 + 0.5 * (1080 - st.q.imag) / 1080
    t = np.arange(T)[:, None] / 24
    # fireflies on threads of their own, and reeds that stand upside down
    top = dice.uniform(0, W, 26) + 1j * dice.uniform(900, 1150, 26)
    st.fly = dangle(
        np.repeat(top[None], T, 0),
        dice.uniform(-2.5, 2.5, (2, 26)),
        (70, 60),
        dice.uniform(-3, 3, (2, 26)),
        g=6.0,
        drag=0.0,
        px=80,
    )
    root = np.r_[dice.uniform(-10, 210, 17), dice.uniform(870, 1090, 17)] - 20j
    st.reed = dangle(
        np.repeat(root[None], T, 0),
        np.pi + dice.normal(0, 0.12, (2, 34)),
        (120, 105),
        0.0,
        g=-9.0,
        drag=0.3,
        px=110,
        extra=3.4 * np.sin(1.7 * t + root.real / 90) + 1.6 * np.sin(4.1 * t + root.real / 30),
    )
    st.tongue = dangle(
        st.q[None] - 4j * st.size + 0 * t,
        dice.uniform(-1, 1, (2, n)),
        (20, 18),
        0.0,
        g=8.0,
        drag=0.1,
        px=60,
        extra=20 * st.puff * np.sin(23 * t + np.arange(n)),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT))
    sh.fill([0, W, W + 1000j, 1000j], DEEP)
    sh.dot(840 + 1000j, 58, SUN)
    sh.fill(
        np.r_[
            curve([0 + 1000j, 200 + 1034j, 430 + 1010j, 700 + 1040j, 1080 + 1006j], 60),
            [W + 930j, 930j],
        ],
        NIGHT,
    )
    for k in range(34):
        q = 32 * k + dice.uniform(-8, 8) + 965j
        s = dice.uniform(0.7, 1.4)
        for m in range(4):  # firs
            sh.fill(
                [
                    q + s * (-20 + 4 * m) + s * 13j * m,
                    q + s * (20 - 4 * m) + s * 13j * m,
                    q + s * (26 + 13 * m) * 1j,
                ],
                NIGHT,
            )
    return sh.image


def _frog(sh, st, f, k):
    q, s, p = st.q[k], st.size[k], st.puff[f, k]
    u = lambda *v: np.array([q + s * (x + 1j * y) for x, y in v])
    sh.fill(oval(q - 15j * s, 43 * s, 13 * s), TEAL), sh.fill(
        [q + s * (8 - 16j), q + s * (46 - 26j), q + s * (46 - 14j)], DEEP
    )
    c = MOSS * (1 - p) + LIME * p
    y = 9 * p
    if p > 0.7 and k % 7 == 0:
        z = curve(st.tongue[:, f, k], 8)
        sh.line(z, 6 * s, ORANGE), sh.dot(z[-1], 5 * s, ORANGE)
    for m in (-1, 1):
        sh.fill(loop(u((8 * m, -14), (33 * m, -15), (31 * m, 3), (14 * m, 4)), 16), c * 0.78)
    r = 9 + 22 * p  # the bubble of its throat
    sh.dot(q + s * (-6 + y - 0.3 * r) * 1j, r * s, CREAM if p > 0.3 else c, 1, 0.92)
    if p > 0.3:
        sh.dot(q + s * (-0.35 * r + (-2 + y) * 1j), 0.2 * r * s, SUN)
    sh.fill(
        loop(
            u((-25, 0 + y), (-20, 15 + y), (0, 19 + y), (20, 15 + y), (25, 0 + y), (0, -5 + y)), 26
        ),
        c,
    )
    for m in (-1, 1):
        e = q + s * (13 * m + (19 + y) * 1j)
        sh.dot(e, 8.5 * s, c), sh.dot(e, 5.6 * s, SUN if p < 0.5 else CREAM), sh.line(
            [e - 4 * s, e + 4 * s], 3 * s if p < 0.5 else 5 * s, NIGHT
        )
    sh.line(curve(u((-17, 4 + y), (0, 0 + y), (17, 4 + y)), 8), 2.4 * s, NIGHT)


def _winfree(sh, st, f, t):
    """High bald forehead with tufts at the sides, a deep frown against the sun, a full dark beard, an embroidered shirt."""
    bob = 5j * np.sin(1.3 * t)
    q = BOAT + 95j + bob
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    # his canoe
    b = BOAT + bob
    sh.fill(loop([b - 222 - 34j, b - 120 - 62j, b + 120 - 62j, b + 222 - 34j, b - 72j], 40), NIGHT)
    sh.fill(
        loop(P((-92, -132), (-98, -72), (-58, -46), (58, -46), (98, -72), (92, -132)), 40), CREAM
    ), sh.fill(P((26, -48), (62, -48), (98, -76), (92, -132), (40, -132)), SUN * 0.86)
    for i in range(-4, 5):  # the pattern across the chest
        z = P((20 * i - 10, -104), (20 * i, -94), (20 * i + 10, -104), (20 * i, -114))
        if abs(i) < 5:
            sh.fill(z, HAIR)
    sh.line(P((-90, -90), (90, -90)), 4, HAIR), sh.line(P((-90, -118), (90, -118)), 4, HAIR)
    for s in (-1, 1):
        sh.fill(P((6 * s, -48), (46 * s, -40), (34 * s, -72)), CREAM), sh.line(
            P((6 * s, -50), (34 * s, -72), (48 * s, -42)), 3, ORANGE
        )
    # paddle, swung slowly
    a = 0.5 + 0.25 * np.sin(1.3 * t)
    h = q + 112 - 92j
    d = np.exp(1j * (np.pi / 2 - a))
    sh.line([h - 92 * d, h + 120 * d], 9, ORANGE), sh.fill(
        loop([h - 86 * d, h - 100 * d + 17j * d, h - 156 * d, h - 100 * d - 17j * d], 24), ORANGE
    )
    sh.line(curve(P((78, -76), (104, -112), (112, -92)), 8), 28, CREAM), sh.dot(h, 14, SKIN)
    hull = loop(
        [b - 236 + 2j, b - 150 - 34j, b + 150 - 34j, b + 236 + 2j, b + 176 - 88j, b - 176 - 88j], 60
    )
    sh.fill(hull, ORANGE), sh.fill(
        loop([b - 200 - 52j, b + 200 - 52j, b + 170 - 90j, b - 170 - 90j], 40), SKIN2
    )
    for i in range(-5, 6):
        sh.line([b + 34 * i - 40j, b + 31 * i - 84j], 3, SKIN2)
    for s in (-1, 1):
        sh.fill(
            loop(P((60 * s, 26), (76 * s, 30), (74 * s, -6), (60 * s, -14)), 20),
            SKIN if s < 0 else SKIN2,
        )
        sh.fill(
            loop(P((50 * s, 60), (72 * s, 66), (78 * s, 32), (64 * s, 18), (56 * s, 38)), 24), HAIR
        )
    sh.fill(
        loop(
            P(
                (-62, 34),
                (-60, -20),
                (-34, -58),
                (34, -58),
                (60, -20),
                (62, 34),
                (44, 92),
                (0, 108),
                (-44, 92),
            ),
            60,
        ),
        SKIN,
    )
    sh.fill(
        loop(P((62, 34), (60, -20), (34, -58), (6, -58), (30, -10), (14, 30), (34, 92)), 40),
        SKIN2,
        0.75,
    )
    for i in range(5):  # a few hairs on top
        sh.line(
            curve(
                P(
                    (-20 + 10 * i, 98),
                    (-14 + 10 * i, 116),
                    (-2 + 10 * i, 118 + 5 * np.sin(3 * t + i)),
                ),
                6,
            ),
            3.5,
            HAIR,
        )
    g = np.random.default_rng(3)
    a = np.linspace(np.pi - 0.1, 2 * np.pi + 0.1, 40)
    sh.fill(
        np.r_[
            q - 8j + (1 + 0.06 * g.random(40)) * (66 * np.cos(a) + 78j * np.sin(a)),
            P((52, -6), (34, -22), (0, -16), (-34, -22), (-52, -6)),
        ],
        HAIR,
    )
    sh.fill(loop(P((-34, -24), (0, -14), (34, -24), (16, -30), (0, -26), (-16, -30)), 24), HAIR)
    i = np.clip(int((BOAT.imag + 100) / W * NY), 0, NY - 1)
    m = np.exp(3 * (np.cos(st.sheet[f, i, NX // 2]) - 1))  # he croaks with them
    sh.fill(oval(q - 37j, 13, 3 + 9 * m), SKIN2 if m < 0.3 else ORANGE)
    sh.fill(loop(P((-7, 26), (-16, -6), (0, -14), (16, -6), (7, 26)), 24), SKIN), sh.line(
        curve(P((-15, -5), (0, -13), (15, -5)), 10), 3.5, SKIN2
    )
    look = 5 * np.sin(0.9 * t)
    for s in (-1, 1):
        e = q + 26 * s + 26j
        sh.fill(oval(e, 12, 6), CREAM), sh.dot(e + look, 5, HAIR), sh.line(
            [e - 13 + 5j, e + 13 + 5j], 4, HAIR
        )
        sh.tape(
            curve([e - 17 * s + 9j, e + 4 * s + 17j, e + 19 * s + 13j], 10),
            np.linspace(11, 5, 10),
            HAIR,
        )
        sh.line(P((5 * s, 34), (7 * s, 48)), 3, SKIN2)
    for y in (66, 77):
        sh.line(curve(P((-28, y), (0, y - 4), (28, y)), 8), 3, SKIN2)


def paint(sh, st, f, t):
    # the wave itself, as rings of light on the water
    p = np.exp(2.2 * (np.cos(st.sheet[f]) - 1))
    y, x = np.mgrid[0:NY, 0:NX]
    for lo, c, a in ((0.45, TEAL, 0.5), (0.80, MOSS, 0.45)):
        for j, i in np.argwhere(p[: int(NY * 0.86) : 2, ::2] > lo) * 2:
            sh.line(
                [
                    (i - 1.0) * 15 + 1j * (j + 0.5) * W / NY,
                    (i + 1.0) * 15 + 1j * (j + 0.5) * W / NY,
                ],
                5,
                c,
                a,
            )
    done = False
    for k in range(len(st.q)):
        if not done and st.q[k].imag < BOAT.imag:
            _winfree(sh, st, f, t)
            done = True
        _frog(sh, st, f, k)
    for k in range(st.reed.shape[2]):
        z = curve(st.reed[:, f, k], 14)
        sh.tape(z, np.linspace(13, 5, 14), NIGHT if k % 3 else TEAL)
        d = z[-1] - z[-3]
        d = d / max(abs(d), 1e-6)
        sh.line([z[-1] - 12 * d, z[-1] + 26 * d], 15, SKIN2 if k % 3 else ORANGE)
    for k in range(st.fly.shape[2]):
        z = st.fly[2, f, k]
        a = 0.5 + 0.5 * np.cos(st.ph[f, (7 * k) % len(st.q)])
        sh.dot(z, 9 + 9 * a, SUN, 0.25), sh.dot(z, 4 + 2 * a, SUN)


def finish():
    n = (1 + 0.03 * noise(8, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
