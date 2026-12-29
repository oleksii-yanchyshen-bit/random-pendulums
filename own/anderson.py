"""Anderson plays go with a cat. The board is three hundred springs, and while all of them are alike a wave from a dropped stone runs
to the edges and throws off the frogs. Then the cat puts stones anywhere, every spring gets its own stiffness, and the next wave
goes nowhere: it stays and shivers in the place where it was made. It is the wave equation, with nothing
added but the disorder. Brush and ink on an old scroll, after the frogs and hares of Kozan-ji."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, INK, GREY, WASH = col("#dcc79c"), col("#2a2119"), col("#7a6a52"), col("#a8946c")
WHITE, MOSS, RUST = col("#f3e8cc"), col("#8d9a62"), col("#b5643c")
NX, NY = 21, 15
HITS = (0.8, 3.6, 8.2, 11.6)
MESS = 6.3
FROGS = 9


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
    u, v = np.zeros((NY, NX)), np.zeros((NY, NX))
    own = np.zeros((NY, NX))
    lots = np.where(dice.random((NY, NX)) < 0.55, dice.uniform(0.3, 1.0, (NY, NX)), 0)
    st.when = np.where(lots > 0, MESS + dice.random((NY, NX)) * 1.3, 99)
    st.dark = dice.random((NY, NX)) < 0.5
    y, x = np.mgrid[0:NY, 0:NX]
    spots = [(7, 10), (8, 6), (7, 11), (7, 11)]
    st.u = np.zeros((T, NY, NX))
    sub, h = 24, 1 / 24 / 24
    edge = np.minimum(np.minimum(x, NX - 1 - x), np.minimum(y, NY - 1 - y))
    for f in range(T):
        t = f / 24
        st.u[f] = u
        for i, a in enumerate(HITS):
            if abs(t - a) < 1 / 48:
                r2 = (x - spots[i][1]) ** 2 + (y - spots[i][0]) ** 2
                v = v - (2300 if i < 2 else 3400) * np.exp(-r2 / 1.6)
        own = np.where(t > st.when, 1500 * lots, 0)
        damp = np.where(edge < 2, 5.0, 0.25 if t < MESS else 0.10)
        for _ in range(sub):
            p = np.pad(u, 1, mode="edge")
            lap = p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * u
            v = v + h * (190 * lap - (6 + own) * u - damp * v)
            u = u + h * v
    st.u *= 1.0
    st.spots = spots
    # frogs sit on the board: thrown up by the wave
    fx, fy = dice.permutation([2, 4, 6, 8, 12, 14, 16, 18, 19])[:FROGS], dice.integers(
        2, NY - 2, FROGS
    )
    st.fx, st.fy = fx, fy
    high, up = np.zeros(FROGS), np.zeros(FROGS)
    st.jump = np.zeros((T, FROGS))
    for f in range(T):
        base = st.u[f, fy, fx]
        speed = (base - st.u[max(f - 1, 0), fy, fx]) * 24
        land = high <= base + 0.5
        up = np.where(land, np.maximum(speed * 2.0, 0) * (speed > 60), up - 900 / 24)
        high = np.maximum(high + up / 24, base)
        st.jump[f] = high
    seat = _board(fx.astype(float), fy.astype(float)) + 1j * st.jump
    st.seat = seat
    hook = np.concatenate([seat + r for r in (-15 + 24j, 15 + 24j, -13 + 6j, 13 + 6j)], 1)
    b = np.stack([dice.uniform(-1.6, 1.6, 4 * FROGS), dice.uniform(-2, 2, 4 * FROGS)])
    st.limb = dangle(hook, b, (20, 20), dice.uniform(-3, 3, b.shape), g=9.0, drag=0.05, px=40)
    t = np.arange(T)[:, None] / 24
    root = np.array([905 + 905j, 925 + 905j])[None] + 6 * np.sin(1.3 * t)
    st.tail = dangle(
        root,
        np.array([[2.0, -2.0], [2.6, -2.5]]),
        (66, 62),
        0.0,
        g=7.0,
        drag=0.03,
        px=100,
        extra=12 * np.sin(2.4 * t),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    for k in range(3):  # hills, a dry brush
        x = np.linspace(-20, 1100, 80)
        y0 = 800 + 60 * k + 40 * np.sin(x / (120 + 30 * k) + 2 * k) + 16 * np.sin(x / 41 + k)
        sh.fill(np.concatenate([x + 1j * y0, [1100 + 500j, -20 + 500j]]), WASH, 0.22)
    # grass, as in the scroll
    for x in np.linspace(20, 1060, 34):
        for i in range(4):
            a = dice.uniform(-0.5, 0.5)
            q = x + 9 * i + 705j
            sh.tape(
                curve([q, q + 40j + 14 * a, q + (74 + 20 * a) * 1j + 60 * a], 10),
                np.linspace(5, 0.6, 10),
                INK,
                0.55,
            )
    c = _board(
        np.array([-0.8, NX - 0.2, NX - 0.2, -0.8]), np.array([-0.8, -0.8, NY - 0.2, NY - 0.2])
    )
    sh.fill([c[0], c[1], c[1] - 62j, c[0] - 62j], WASH, 1, INK, 6)
    sh.fill(c, col("#e6cf95"), 1, INK, 6)
    return sh.image


def _board(x, y):
    """The board lies away from us: the far rows are shorter."""
    d = y / (NY - 1)
    wide = 47.5 - 9.5 * d
    return 540 + (x - (NX - 1) / 2) * wide + 1j * (178 + 520 * d - 50 * d * d)


def _brush(sh, z, w, c=INK, a=1.0, n=26):
    p = curve(np.asarray(z, complex), n)
    sh.tape(p, w * (0.35 + 0.65 * np.sin(np.linspace(0.25, np.pi - 0.12, n)) ** 0.7), c, a)


def _frog(sh, st, f, t, k):
    q, j = st.seat[f, k], st.limb[:, f]
    air = st.jump[f, k] - st.u[f, st.fy[k], st.fx[k]] > 6
    for i in range(4):
        z = curve(j[:, i * FROGS + k], 10)
        sh.line(z, 10 if i > 1 else 7, INK), sh.line(z, 5 if i > 1 else 3, MOSS)
        for a in (-0.6, 0, 0.6):
            d = np.exp(1j * (np.angle(z[-1] - z[-2]) + a))
            sh.line([z[-1], z[-1] + 9 * d], 2.6, INK)
    sh.fill(
        loop([q - 20 + 2j, q - 17 + 28j, q + 36j, q + 17 + 28j, q + 20 + 2j, q - 4j], 28),
        MOSS,
        1,
        INK,
        3.5,
    )
    sh.fill(loop([q - 11 + 2j, q - 9 + 22j, q + 9 + 22j, q + 11 + 2j, q - 1j], 20), WHITE)
    h = q + 42j
    sh.fill(
        loop([h - 24, h - 15 + 15j, h + 15 + 15j, h + 24, h + 10 - 11j, h - 10 - 11j], 28),
        MOSS,
        1,
        INK,
        3.5,
    )
    for m in (-1, 1):
        sh.dot(h + 12 * m + 14j, 7, WHITE, 1, 1, 0, INK, 3), sh.dot(h + 12 * m + 14j, 3, INK)
    if air:
        sh.fill(loop([h - 14, h + 14, h - 9j], 14), RUST, 1, INK, 2.5)
    else:
        _brush(sh, [h - 16 + 1j, h - 4j, h + 16 + 1j], 3.5)


def _anderson(sh, t, look):
    """Tousled grey hair, big round glasses, a dark shirt, and all the time in the world."""
    q = 285 + 800j + 3j * np.sin(1.4 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    sh.fill(
        loop(
            P((-190, -130), (-150, -10), (-70, 34), (70, 34), (150, -10), (190, -130), (0, -150)),
            60,
        ),
        INK * 1.35,
    )
    _brush(sh, P((-150, -10), (-120, -70), (-128, -130)), 9, WASH, 0.7), _brush(
        sh, P((120, 0), (96, -60), (110, -120)), 9, WASH, 0.7
    )
    sh.fill(P((-36, 36), (36, 36), (0, -34)), WHITE, 1, INK, 4)
    h = q + 116j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    for m in (-1, 1):
        sh.fill(oval(h + 74 * m - 4j, 13, 23), WHITE, 1, INK, 4)
    sh.fill(
        loop(
            H((-72, 30), (-72, -24), (-50, -72), (0, -92), (50, -72), (72, -24), (72, 30), (0, 80)),
            60,
        ),
        WHITE,
        1,
        INK,
        5,
    )
    g = np.random.default_rng(4)
    for i in range(58):  # hair by the brush
        a = np.pi * (0.0 + 1.0 * i / 57)
        z = h + 14j + 66 * np.cos(a) + 58j * np.sin(a) ** 0.8
        d = np.exp(1j * (a + 0.9 + g.uniform(-0.35, 0.35) + 0.08 * np.sin(2 * t + i)))
        _brush(
            sh,
            [
                z - 9 * d,
                z + 18 * d,
                z + (25 + g.uniform(0, 12)) * d + 9 * g.uniform(-1, 1) * 1j * d,
            ],
            9,
            (INK, GREY, WASH, WHITE)[i % 4],
            0.9,
            12,
        )
    for m in (-1, 1):
        z = h + 30 * m + 2j
        sh.ring(z, 25, 5, INK), sh.dot(z + 9 * look, 6, INK)
        _brush(sh, [z - 13 + 3j, z + 10j, z + 14 + 3j], 4)
        _brush(sh, [z - 20 + 33j, z + 40j, z + 21 + 31j], 9)
        _brush(sh, H((20 * m, -28), (42 * m, -46), (38 * m, -68)), 5)
    sh.line(H((-6, 6), (6, 6)), 5, INK)
    _brush(sh, H((-3, -6), (-14, -28), (0, -36), (14, -28)), 6)
    _brush(sh, H((-32, -54), (0, -64), (34, -50)), 7)
    return q


def _cat(sh, st, f, t, look):
    q = 800 + 805j + 3j * np.sin(1.7 * t + 1)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    for k in (0,):
        z = curve(np.concatenate([[q + 80 - 60j, q + 118 - 10j], st.tail[:, f, k]]), 26)
        sh.tape(z, np.linspace(34, 17, 26), INK), sh.tape(z, np.linspace(25, 9, 26), WHITE)
        for i in range(12, 25, 4):
            sh.line(z[i : i + 2], 17, INK)
    sh.fill(
        loop(P((-104, -130), (-86, -20), (-40, 40), (40, 40), (86, -20), (104, -130)), 50),
        WHITE,
        1,
        INK,
        5,
    )
    for x, y in ((-70, -30), (60, 6), (74, -60)):
        sh.fill(loop(P((x - 24, y), (x, y + 24), (x + 24, y), (x, y - 26)), 18), INK, 0.88)
    h = q + 92j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    for m in (-1, 1):
        sh.fill(H((68 * m, 28), (60 * m, 102), (14 * m, 58)), WHITE if m > 0 else INK, 1, INK, 5)
        sh.fill(H((56 * m, 44), (54 * m, 82), (28 * m, 58)), RUST)
    sh.fill(
        loop(
            H((-76, 6), (-50, 56), (0, 64), (50, 56), (76, 6), (52, -46), (0, -58), (-52, -46)), 60
        ),
        WHITE,
        1,
        INK,
        5,
    )
    sh.fill(loop(H((-74, 8), (-50, 54), (-8, 62), (-16, 24), (-44, 2)), 30), INK, 0.9)
    for m in (-1, 1):
        z = h + 31 * m + 4j
        sh.fill(oval(z, 17, 17), col("#e4c65a"), 1, INK, 4), sh.dot(z + 6 * look, 9, INK, 1, 1.5)
        for i in (-1, 0, 1):
            _brush(sh, H((26 * m, -24 + 5 * i), (64 * m, -20 + 13 * i), (104 * m, -26 + 20 * i)), 3)
    sh.fill(H((-8, -14), (8, -14), (0, -23)), RUST, 1, INK, 2)
    _brush(sh, H((-20, -30), (-8, -36), (0, -24)), 5), _brush(
        sh, H((20, -30), (8, -36), (0, -24)), 5
    )


def paint(sh, st, f, t):
    y, x = np.mgrid[0:NY, 0:NX].astype(float)
    u = st.u[f]
    z = _board(x, y) + 1j * u
    big = np.unravel_index(np.argmax(abs(u)), u.shape)
    look = z[big] - (540 + 850j)
    look = look / abs(look)
    who = np.argmin([abs(t - a) for a in HITS])
    _anderson(sh, t, look), _cat(sh, st, f, t, look)
    c = _board(
        np.array([-0.8, NX - 0.2, NX - 0.2, -0.8]), np.array([-0.8, -0.8, NY - 0.2, NY - 0.2])
    )
    sh.fill(c, col("#e6cf95"), 1, INK, 6)
    for i in range(NX):
        sh.line(curve(z[:, i], 40), 2.6, INK, 0.75)
    for r in range(NY - 1, -1, -1):
        sh.line(curve(z[r], 80), 2.8, INK, 0.85)
        s = 1 - 0.2 * r / (NY - 1)
        for i in range(NX):
            q = z[r, i]
            if t > st.when[r, i]:
                fall = max(0.0, 1 - (t - st.when[r, i]) / 0.22)
                q = q + 500j * fall**2
                sh.fill(oval(q + 5j, 19 * s, 13 * s), INK if st.dark[r, i] else WHITE, 1, INK, 3.5)
                if st.dark[r, i]:
                    _brush(sh, [q - 9 + 9j, q - 1 + 13j, q + 7 + 11j], 3, GREY, 1, 6)
            else:
                sh.dot(q, 4.6 * s, INK, 1, 0.75)
        for k in np.where(st.fy == r)[0]:
            _frog(sh, st, f, t, int(k))
    # the stone that makes the wave, out of his hand or the paw
    for i, a in enumerate(HITS):
        if -0.45 < t - a < 0.75:
            p = _board(float(st.spots[i][1]), float(st.spots[i][0]))
            s = t - a
            hand = 285 + 160 + 700j if i % 2 == 0 else 800 - 130 + 700j
            q = (
                p
                + (hand - p) * max(-s / 0.45, 0)
                + 1j
                * (130 * np.sin(np.pi * np.clip(1 + s / 0.45, 0, 1)) if s < 0 else u[st.spots[i]])
            )
            sh.fill(oval(q + 8j, 25, 17), WHITE if i % 2 else INK, 1, INK, 4)
    for i, a in enumerate(HITS):
        s = np.clip(1 - abs(t - a + 0.35) / 0.6, 0, 1)
        s = s * s * (3 - 2 * s)
        him = i % 2 == 0
        if s > 0:
            root = 285 + 130 + 740j if him else 800 - 80 + 740j
            hand = root + (120 - 80j if him else -110 - 70j) * s
            zz = curve([root, root + 0.5 * (hand - root) + 18j, hand], 14)
            sh.line(zz, 54, INK), sh.line(zz, 44, INK * 1.35 if him else WHITE)
            sh.dot(hand, 27, WHITE, 1, 0.9, 0, INK, 5)
    del who


def finish():
    y, x = np.mgrid[0:W, 0:W]
    n = 1 + 0.05 * noise(8, 1.0) + 0.09 * noise(9, 40) + 0.03 * noise(3, 3)
    n = n * (1 - 0.18 * np.clip(np.hypot(x - 540, y - 540) / 760, 0, 1) ** 3)
    for a in (268, 806):  # the joints of the scroll
        n = n * (1 - 0.13 * np.exp(-(((x - a) / 2.0) ** 2)))
    n = n.astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
