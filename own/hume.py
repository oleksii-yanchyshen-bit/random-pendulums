"""Hume looked into himself for the self and found only "a bundle of perceptions". Here he is a bead curtain:
sixty strings, each a pendulum of many links, that make a face as long as they happen to hang together. Billiard
balls, whose impacts he could see and whose causes he could not, swing through him; behind the curtain
there is nobody, only his armchair and a dog that has been waiting for somebody to come home."""

import numpy as np

from artists import Sheet, curve, loop, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

COLS, LINKS, PER = 60, 15, 4  # strings, joints of each, beads to a joint
STEP, TOP = 18.0, 1092.0
LEN = 72.0
FACE, SHADE, ROSE = col("#e9b48f"), col("#cf8e6c"), col("#de8d77")
WIG, GREY, COAT, DEEP = col("#efe9da"), col("#b9b3a6"), col("#c3202c"), col("#7e1220")
GOLD, LACE, DARK, INK = col("#e8b23a"), col("#fbf6e8"), col("#1f5a5c"), col("#2a1a1c")


def motion(rng):
    s = Scene(g=9.0, d=0.01, half=5.4)
    top = s.node((0, 5.6), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.5, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _portrait():
    """What the beads are painted after: Ramsay's picture of 1766, in flat colour."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * DARK))
    for k in range(30):  # a tartan-green room
        sh.dot(36 * k + 18j * (k % 2) + 540j, 0.1, DARK)
    P = lambda *v: [540 + 1.42 * x + 1j * (600 + 1.42 * y) for x, y in v]
    c = lambda *v: loop(P(*v), 90)
    sh.fill(
        c(
            (-330, -430),
            (-300, -270),
            (-170, -205),
            (0, -190),
            (170, -205),
            (300, -270),
            (330, -430),
        ),
        COAT,
    )
    for m in (-1, 1):  # gold lace down the coat
        sh.fill(
            c(
                (70 * m, -200),
                (120 * m, -212),
                (150 * m, -330),
                (170 * m, -440),
                (90 * m, -440),
                (62 * m, -300),
            ),
            GOLD,
        )
        for k in range(6):
            sh.dot(P((104 * m + 7 * m * k, -240 - 34 * k))[0], 15, DEEP)
        sh.fill(
            c((190 * m, -240), (215 * m, -330), (250 * m, -440), (232 * m, -440), (196 * m, -340)),
            DEEP,
        )
    sh.fill(c((-62, -165), (62, -165), (74, -250), (40, -340), (-40, -340), (-74, -250)), LACE)
    for k in range(4):
        sh.line(
            P((-46 + 9 * k, -200 - 34 * k), (0, -222 - 34 * k), (46 - 9 * k, -200 - 34 * k)),
            11,
            GREY,
        )
    # the wig: a smooth crown and two rolls on each side
    sh.fill(
        c(
            (-158, 60),
            (-140, 170),
            (-60, 228),
            (0, 236),
            (60, 228),
            (140, 170),
            (158, 60),
            (140, -20),
            (-140, -20),
        ),
        WIG,
    )
    for m in (-1, 1):
        for y in (48, 2, -44):
            z = P((158 * m, y))[0]
            sh.dot(z, 40, WIG)
            sh.dot(z, 22, GREY)
            sh.dot(z, 10, WIG)
    # a broad, good-natured face
    sh.fill(
        c(
            (-128, 60),
            (-118, 140),
            (-60, 178),
            (0, 184),
            (60, 178),
            (118, 140),
            (128, 60),
            (134, -30),
            (112, -110),
            (60, -158),
            (0, -170),
            (-60, -158),
            (-112, -110),
            (-134, -30),
        ),
        FACE,
    )
    sh.fill(
        c(
            (70, 160),
            (118, 130),
            (130, 40),
            (134, -40),
            (108, -112),
            (60, -156),
            (84, -90),
            (100, 0),
            (96, 90),
        ),
        SHADE,
    )
    sh.line(curve(P((-70, -128), (0, -148), (70, -128)), 20), 13, SHADE)  # the second chin
    for m in (-1, 1):
        sh.dot(P((78 * m, -34))[0], 44, ROSE)
        sh.line(curve(P((28 * m, 90), (58 * m, 94), (92 * m, 72)), 14), 17, col("#a8876a"))
        sh.fill(c((26 * m, 42), (56 * m, 60), (88 * m, 40), (56 * m, 26)), LACE)
        sh.dot(P((56 * m + 3, 42))[0], 19, col("#3b6d86"))
        sh.dot(P((56 * m + 3, 42))[0], 10, INK)
        sh.line(curve(P((22 * m, 46), (56 * m, 64), (92 * m, 34)), 14), 11, INK)
    sh.line(curve(P((14, 60), (20, 6), (34, -22), (10, -34), (-22, -28)), 26), 15, SHADE)
    sh.fill(c((-44, -76), (-16, -66), (0, -70), (18, -66), (46, -76), (0, -96)), col("#b84f4f"))
    sh.line(curve(P((-50, -76), (0, -80), (52, -74)), 14), 9, DEEP)
    return sh.image


def _room(st):
    """What is behind it: a chair without anybody in it."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * col("#f3d9a4")))
    for k in range(14):
        x = 40 + 80 * k
        sh.line([x + 260j, x + 1080j], 16, col("#ebca8b"))
    sh.fill([0, W, W + 230j, 230j], col("#9c5a3c"))
    sh.line([230j, W + 230j], 14, INK)
    sh.fill(
        loop(
            [360 + 180j, 330 + 560j, 420 + 800j, 540 + 840j, 660 + 800j, 750 + 560j, 720 + 180j], 80
        ),
        GOLD,
        1,
        INK,
        12,
    )
    for a, b in ((250, 360), (720, 830)):
        sh.fill(
            loop([a + 150j, a - 14 + 400j, (a + b) / 2 + 470j, b + 14 + 400j, b + 150j], 50),
            col("#d4972a"),
            1,
            INK,
            12,
        )
    sh.fill(
        loop([350 + 150j, 340 + 350j, 540 + 390j, 740 + 350j, 730 + 150j], 60),
        col("#f2c65a"),
        1,
        INK,
        12,
    )
    for x, y in ((450, 700), (540, 720), (630, 700), (495, 590), (585, 590)):
        sh.dot(x + 1j * y, 11, INK)
    # the dog
    q = 540 + 372j
    sh.fill(
        loop([q - 95 - 16j, q - 78 + 66j, q + 20 + 74j, q + 92 + 40j, q + 100 - 16j], 60),
        LACE,
        1,
        INK,
        10,
    )
    sh.fill(
        loop(
            [q - 58 + 40j, q - 62 + 128j, q - 8 + 160j, q + 46 + 126j, q + 38 + 44j, q - 8 + 22j],
            60,
        ),
        LACE,
        1,
        INK,
        10,
    )
    for m in (-1, 1):
        sh.fill(
            loop(
                [
                    q - 8 + 52 * m + 140j,
                    q - 8 + 86 * m + 110j,
                    q - 8 + 70 * m + 56j,
                    q - 8 + 46 * m + 96j,
                ],
                30,
            ),
            col("#8d5230"),
            1,
            INK,
            8,
        )
        sh.dot(q - 8 + 21 * m + 104j, 8, INK)
    sh.fill(oval(q - 8 + 74j, 15, 11), INK)
    return sh.image


def _strings(T, dice, balls, r):
    """Sixty chains under gravity, pushed aside by whatever swings through them."""
    n = LINKS + 1
    x0 = 9 + STEP * np.arange(COLS)
    z = x0[:, None] + 1j * (TOP - LEN * np.arange(n))[None] + 0j
    old = z - (dice.normal(0, 0.05, (COLS, 1)) + 0.02) * np.linspace(0, 1, n)[None]
    out = np.zeros((T, COLS, n), complex)
    sub = 8
    h = 1 / 24 / sub
    phase = dice.uniform(0, 6)
    for f in range(T):
        out[f] = z
        for i in range(sub):
            t = f / 24 + i * h
            u = i / sub
            wind = 120 * np.sin(1.7 * t + phase + 0.004 * z.real) * np.sin(0.63 * t)
            new = z + 0.9968 * (z - old) + h * h * (wind - 2600j)
            old, z = z, new
            b = balls[:, f] + u * (balls[:, min(f + 1, T - 1)] - balls[:, f])
            go = (balls[:, min(f + 1, T - 1)] - balls[:, f]) / sub
            for q, w, rad in zip(b, go, r):  # they are swept along, and slip off again
                hit = abs(z - q) < rad
                old = np.where(hit, old - 0.16 * (w - (z - old)), old)
            z[:, 0] = x0 + 1j * TOP
            for _ in range(7):
                for odd in (0, 1):
                    a, b2 = z[:, odd:-1:2], z[:, odd + 1 :: 2]
                    m = min(a.shape[1], b2.shape[1])
                    a, b2 = a[:, :m], b2[:, :m]
                    d = b2 - a
                    e = d * (1 - LEN / np.maximum(abs(d), 1))
                    wa = np.where((np.arange(m) * 2 + odd) == 0, 0.0, 0.5)
                    z[:, odd : odd + 2 * m : 2] += wa * e
                    z[:, odd + 1 : odd + 1 + 2 * m : 2] -= (1 - wa) * e
    return out


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    x = np.array([110, 330, 560, 760, 980.0])
    top = np.repeat((x + 1330j)[None], T, 0)
    side = np.where(np.arange(5) % 2, 1, -1)
    a = np.stack([side * dice.uniform(1.4, 1.7, 5), side * dice.uniform(1.8, 2.5, 5)])
    still = 44 + 13 * np.arange(5)  # they are let go one after another
    joints = np.array(dangle(top, a, (430, 330), g=9.8, drag=0.10, px=160))
    for k, wait in enumerate(still):
        wait = min(wait, T)
        joints[:, wait:, k] = joints[:, : T - wait, k]
        joints[:, :wait, k] = joints[:, :1, k]
    st.balls = joints
    r = np.array([84, 74, 84, 74, 84.0])
    st.radius = r
    push = np.concatenate([joints[1].T, joints[2].T])
    line = _strings(T, dice, push, np.concatenate([0.62 * r, r + 14]))
    u = np.arange(LINKS * PER) / PER
    i = np.minimum(u.astype(int), LINKS - 1)
    st.beads = line[..., i] + (u - i) * (line[..., i + 1] - line[..., i])
    picture = _portrait() / 255.0
    rest = 9 + STEP * np.arange(COLS)[:, None] + 1j * (TOP - 18.0 * np.arange(LINKS * PER))[None]
    px = np.clip(rest.real, 0, W - 1).astype(int)
    py = np.clip(W - rest.imag, 0, W - 1).astype(int)
    st.paint = picture[py, px]
    st.paint = st.paint * (1 + dice.normal(0, 0.045, (*st.paint.shape[:2], 1)))
    y, x = np.mgrid[-10:11, -10:11]
    d = np.hypot(x, y)
    st.off = np.stack([y, x], -1).reshape(-1, 2)
    st.cover = np.clip(9.6 - d, 0, 1).reshape(-1)
    st.gleam = np.where(d > 7.6, 0.52, np.where(np.hypot(x + 3, y + 3) < 2.2, 1.45, 1.0)).reshape(
        -1
    )
    return _room(st)


def paint(sh, st, f, t):
    for joints, c in zip(st.beads[f], range(COLS)):
        z = joints[::4]
        sh.line(z, 15, DARK * 0.55)
    im = sh.im[..., :3].astype(np.float32) / 255
    z = st.beads[f].reshape(-1)
    c = st.paint.reshape(-1, 3).astype(np.float32)
    px, py = np.round(z.real).astype(int), np.round(W - z.imag).astype(int)
    for (dy, dx), a, g in zip(st.off, st.cover, st.gleam):
        if a <= 0:
            continue
        x, y = px + dx, py + dy
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < W)
        old = im[y[ok], x[ok]]
        im[y[ok], x[ok]] = old + a * (np.clip(c[ok] * g, 0, 1) - old)
    sh.im[..., :3] = _byte(im)
    for k in range(5):  # billiard balls on double pendulums
        q = st.balls[:, f, k]
        sh.line(q, 7, INK)
        for z, r, c in (
            (q[1], 0.62 * st.radius[k], LACE),
            (q[2], st.radius[k], (COAT, GOLD, LACE, col("#2c7a4b"), INK)[k]),
        ):
            sh.dot(z, r, c, 1, 1, 0, INK, 9)
            spin = np.exp(1j * (np.angle(z - q[0]) * 3))
            sh.dot(z + 0.42 * r * spin, 0.30 * r, WIG if c is not LACE else COAT)
