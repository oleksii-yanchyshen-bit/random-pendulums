"""In Luxembourg Ising earned his living as a shepherd, and years before that he had proved that a line can never agree.
Here are his sheep, in one file on one thread; each is a pendulum that stands or hangs, and it goes by its two neighbours.
He puts them right one after another, down to the last; then a single one turns over, and the wave runs along
the whole line and turns him over as well. Wool on linen, after the Bayeux Tapestry."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

LINEN, INK, RUST, SAGE = col("#e6d9b8"), col("#2b2f3a"), col("#b4502f"), col("#6f8a5a")
BLUE, GOLD, WOOL, SKIN = col("#3f6a86"), col("#d0982f"), col("#f3ead2"), col("#e9bf98")
FLOCK = (WOOL, RUST, WOOL, BLUE, WOOL, GOLD, WOOL, SAGE)
STEP, UP = 63.0, 40.0
RIGHT, FALL = 6.0, 10.6  # when he begins to put them right, and when the first one turns
HIM = 205 + 262j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _path():
    """One thread from the upper left corner, three times round a bend, to his hand."""
    turn = np.linspace(np.pi / 2, -np.pi / 2, 40)
    parts = [np.linspace(60, 960, 90) + 868j]
    parts.append(960 + 783j + 85 * np.exp(1j * turn))
    parts.append(np.linspace(960, 120, 90) + 698j)
    parts.append(120 + 613j - 85 * np.exp(-1j * turn))
    parts.append(np.linspace(120, 930, 90) + 528j)
    parts.append(930 + 401j + 127 * np.exp(1j * turn))
    parts.append(np.linspace(930, 330, 90) + 274j)
    return np.concatenate(parts)


def _spins(T, n, dice):
    """Pendulums in a file, each coupled to two others; the last is the shepherd."""
    a = np.where(dice.random(n + 1) < 0.5, 0.0, np.pi) + dice.normal(0, 0.3, n + 1)
    a[-1] = 0
    w = dice.normal(0, 5, n + 1)
    w[-1] = 0
    out, sub = np.zeros((T, n + 1)), 16
    h = 1 / 24 / sub
    place = np.arange(n + 1)
    wave = dice.choice((-1, 1))
    for f in range(T):
        out[f] = a
        t = f / 24
        heat = np.interp(t, (0, 2.5, 6, 10, 10.6, 13, 15), (150, 110, 26, 3, 3, 10, 16))
        front = n + 1 - (t - RIGHT) / 3.7 * (n + 2)  # his order comes from the end of the line
        done = (place > front) & (t < FALL + 0.1)
        since = t - FALL - place / n * 2.0  # and the trouble from the beginning
        gone = (since > 0) & (since < 0.8)
        for _ in range(sub):
            d = np.sin(np.diff(a))
            F = np.concatenate([d, [0]]) * 55 - np.concatenate([[0], d]) * 55
            F = F - 24 * np.sin(2 * a) - 2.6 * w
            F = F - np.where(done, 85 * np.sin(a) + 5 * w, 0)
            F = F + np.where(gone, 60 * np.sin(a) + 70 * wave * (np.cos(a) > 0.2), 0)
            kick = np.sqrt(2 * 2.6 * heat * h) * dice.normal(size=n + 1)
            if t < FALL + 1.9:  # he stands firm, up to a point
                F[-1], kick[-1] = -200 * np.sin(a[-1]) - 12 * w[-1], 0
            else:  # the whole line hangs on him, and over he goes
                F[-1], kick[-1] = (
                    26 * np.sin(a[-1]) + 9 * wave * (np.cos(a[-1]) > 0) - 2.2 * w[-1],
                    0,
                )
            w = w + h * F + kick
            a = a + h * w
    return out


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    line = _path()
    s = np.concatenate([[0], np.cumsum(abs(np.diff(line)))])
    n = int(s[-1] // STEP)
    at = np.linspace(22, s[-1] - 40, n)
    st.home = np.interp(at, s, line.real) + 1j * np.interp(at, s, line.imag)
    step = np.interp(at + 4, s, line.real) - np.interp(at - 4, s, line.real)
    st.face = np.where(step >= 0, 1, -1)
    st.n, st.line = n, line
    st.a = _spins(T, n, dice)
    t = np.arange(T)[:, None] / 24
    # the thread sags and shakes under them
    move = np.abs(np.gradient(st.a, axis=0))[:, :n]
    st.dip = 9j * np.sin(3.1 * t + at / 95) * (0.4 + np.minimum(3 * move, 1.2))
    st.p = st.home + st.dip
    st.e = np.exp(1j * st.a[:, :n])
    # two feet hold the thread; the other two, the tail and the bell swing as they like
    st.q = st.p + 1j * UP * st.e
    roots = [
        st.q + st.e * (x * st.face + 1j * y) for x, y in ((-9, -14), (15, -14), (-29, 6), (24, -4))
    ]
    hook = np.concatenate(roots, 1)
    m = hook.shape[1]
    b = np.stack([dice.uniform(-1.5, 1.5, m), dice.uniform(-2, 2, m)])
    st.limb = dangle(hook, b, (14, 13), dice.uniform(-4, 4, b.shape), g=9.0, drag=0.05, px=38)
    st.colour = dice.permutation(np.arange(n) % 8)
    # his free arm, his scarf and the lantern on the crook
    e = np.exp(1j * st.a[:, n])
    st.me = e
    hook = np.stack([HIM + e * (62 + 28j), HIM + e * (-20 + 46j), HIM + e * (-148 + 131j)], 1)
    b = np.stack([dice.uniform(-1, 1, 3), dice.uniform(-1.4, 1.4, 3)])
    st.own = dangle(hook, b, (62, 56), dice.uniform(-2, 2, b.shape), g=9.0, drag=0.10, px=95)
    turned = np.where(np.cos(st.a[:, n]) < 0.3)[0]
    st.lost = int(turned[0]) if len(turned) else T + 99
    sh = Sheet(_byte(np.ones((W, W, 3)) * LINEN))
    for low, high in ((0, 62), (950, W)):  # borders with beasts, as there
        for y in (low, high):
            sh.line([1j * y, W + 1j * y], 9, RUST if y in (62, 950) else INK)
        mid = (low + high) / 2
        tall = 0.36 * (high - low)
        for k in range(12):
            x = 45 + 90 * k
            c = (BLUE, GOLD, SAGE, RUST)[k % 4]
            sh.line([x - 45 + 1j * low, x - 25 + 1j * high], 6, INK)
            f = 1 if k % 2 else -1
            if k % 3 == 2:  # a plant
                stem = curve(
                    [x + 1j * (mid - tall), x + 6 + 1j * mid, x - 4 + 1j * (mid + tall)], 12
                )
                sh.line(stem, 6, SAGE)
                for u in (-0.5, 0.1, 0.7):
                    for g in (-1, 1):
                        sh.dot(x + 13 * g + 1j * (mid + u * tall), 7, c)
            else:  # a bird that looks back
                sh.fill(oval(x + 1j * (mid - 4), 21, 0.52 * tall, 0.2 * f), c, 1, INK, 4)
                neck = curve(
                    [
                        x + 14 * f + 1j * mid,
                        x + 25 * f + 1j * (mid + 0.5 * tall),
                        x + 10 * f + 1j * (mid + 0.9 * tall),
                    ],
                    10,
                )
                sh.line(neck, 11, INK), sh.line(neck, 5, c)
                sh.line([neck[-1], neck[-1] - 13 * f - 2j], 5, INK)
                for g in (-7, 5):
                    sh.line(
                        [x + g + 1j * (mid - 0.5 * tall), x + g + 1j * (mid - 1.2 * tall)], 4, INK
                    )
                sh.line([x - 18 * f + 1j * mid, x - 34 * f + 1j * (mid + 0.5 * tall)], 8, INK)
    for k in range(5):  # hillocks to stand on
        sh.line(
            330
            + 160 * k
            + np.linspace(-80, 80, 20)
            + 1j * (92 + 20 * np.cos(np.linspace(-1.5, 1.5, 20))),
            8,
            (SAGE, BLUE)[k % 2],
        )
    return sh.image


def _sheep(sh, st, f, t, k):
    p, q, e, s = st.p[f, k], st.q[f, k], st.e[f, k], st.face[k]
    c = FLOCK[st.colour[k]]
    j = st.limb[:, f]
    P = lambda x, y: q + e * (s * x + 1j * y)
    for x in (-18, 6):
        foot = p + 0.9 * (s * x)
        sh.line([P(x, -8), foot], 9, INK)
    for i in (0, 1):
        sh.line(j[:, i * st.n + k], 8, INK)
    z = j[:, 2 * st.n + k]
    sh.line(curve(z, 8), 12, INK), sh.line(curve(z, 8), 6, c)
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    puff = 1 + 0.10 * abs(np.sin(4.5 * th + 0.4)) + 0.02 * np.sin(6 * t + k)
    sh.fill(q + e * puff * (28 * np.cos(th) + 19j * np.sin(th)), c, 1, INK, 5)
    for u in (-14, 0, 13):  # curls
        w = np.linspace(0, 4.6, 9)
        sh.line(
            P(0, 0)
            + e * (s * (u + (2 + 1.0 * w) * np.cos(w)) + 1j * ((2 + 1.0 * w) * np.sin(w) - 1)),
            3,
            INK,
            0.8,
        )
    h = P(33, 13)
    sh.fill(oval(h, 15, 10, np.angle(e * s) - 0.45 * s), INK)
    sh.fill([P(24, 20), P(13, 26), P(23, 13)], INK)
    sh.dot(P(33, 17), 4.6, WOOL), sh.dot(P(34, 17), 2, INK)
    z = j[:, 3 * st.n + k]
    sh.line(z[:2], 3, INK), sh.dot(z[1], 6, GOLD if c is not GOLD else RUST, 1, 1, 0, INK, 3)


def _him(sh, st, f, t):
    e = st.me[f]
    P = lambda *v: HIM + e * np.array([x + 1j * y for x, y in v])
    down = np.cos(st.a[f, st.n]) < 0.3
    arm, scarf, lamp = (st.own[:, f, i] for i in range(3))
    for x in (-26, 24):  # legs in bands
        sh.line(P((x, -86), (x - 2, -176)), 31, INK), sh.line(P((x, -86), (x - 2, -174)), 20, RUST)
        for y in (-120, -140, -160):
            sh.line(P((x - 12, y), (x + 10, y + 9)), 4, INK)
        sh.fill(P((x - 14, -170), (x + 14, -170), (x + 34, -190), (x - 14, -190)), INK)
    # the crook, and a lantern on it
    pole = P((-104, -180), (-104, 150))
    hook = np.concatenate(
        [
            pole,
            P(
                *[
                    (-128 - 24 * np.cos(a), 150 + 34 * np.sin(a))
                    for a in np.linspace(np.pi, -0.6, 14)
                ]
            ),
        ]
    )
    sh.line(hook, 14, INK), sh.line(hook, 7, GOLD)
    sh.line(lamp[:2], 4, INK), sh.dot(lamp[1], 15, GOLD, 1, 1, 0, INK, 5)
    coat = loop(
        P((-52, 62), (0, 74), (52, 62), (72, -20), (86, -104), (0, -118), (-86, -104), (-72, -20)),
        70,
    )
    sh.fill(coat, BLUE, 1, INK, 7)
    for x in (-46, -24, 24, 46):
        sh.line(curve(P((0.6 * x, 40), (x, -30), (1.35 * x, -100)), 14), 4, INK)
    sh.fill(P((-20, 72), (20, 72), (0, 8)), WOOL, 1, INK, 4)
    for y in (0, -30, -60):
        sh.dot(P((0, y))[0], 6, GOLD, 1, 1, 0, INK, 3)
    hold = curve(P((-50, 50), (-84, 14), (-104, 30)), 14)
    sh.line(hold, 33, INK), sh.line(hold, 22, BLUE), sh.dot(
        P((-104, 32))[0], 15, SKIN, 1, 1, 0, INK, 5
    )
    w = curve(arm, 14)
    sh.line(w, 33, INK), sh.line(w, 22, BLUE), sh.dot(arm[2], 15, SKIN, 1, 1, 0, INK, 5)
    w = curve(scarf, 12)
    sh.line(w, 25, INK), sh.line(w, 16, GOLD)
    sh.line(curve(P((-36, 70), (0, 56), (36, 70)), 12), 25, INK), sh.line(
        curve(P((-36, 70), (0, 56), (36, 70)), 12), 16, GOLD
    )
    # a long face, big ears, heavy spectacles and white hair brushed to one side
    for m in (-1, 1):
        sh.fill(
            P(*[(m * 55 + 11 * np.cos(a), 118 + 19 * np.sin(a)) for a in np.linspace(0, 6.2, 16)]),
            SKIN,
            1,
            INK,
            5,
        )
    sh.fill(
        loop(
            P((-50, 160), (-52, 116), (-40, 78), (0, 58), (40, 78), (52, 116), (50, 160), (0, 184)),
            60,
        ),
        SKIN,
        1,
        INK,
        6,
    )
    hair = loop(
        P(
            (-55, 132),
            (-60, 168),
            (-34, 196),
            (12, 202),
            (50, 188),
            (59, 160),
            (54, 132),
            (44, 158),
            (8, 168),
            (-30, 160),
            (-44, 152),
        ),
        80,
    )
    sh.fill(hair, WOOL, 1, INK, 5)
    for k in range(5):
        sh.line(
            curve(
                P((-40 + 7 * k, 162 + 2 * k), (-10 + 9 * k, 186 - k), (30 + 5 * k, 184 - 5 * k)), 10
            ),
            3,
            INK,
            0.7,
        )
    look = 0 if t < RIGHT else 3
    for m in (-1, 1):
        q = P((23 * m, 126))[0]
        sh.fill(
            P(*[(23 * m + x, 126 + y) for x, y in ((-18, 9), (18, 9), (15, -12), (-15, -12))]),
            WOOL,
            1,
            INK,
            4,
        )
        sh.line(P((23 * m - 19, 137), (23 * m + 19, 137)), 9, INK)
        if down:
            for a in (0.8, 2.36):
                sh.line([q - 8 * np.exp(1j * a), q + 8 * np.exp(1j * a)], 4, INK)
        else:
            sh.dot(q + e * (6 * np.cos(1.7 * t) + 1j * (look + 2)), 5.5, INK)
        lift = 4 * np.sin(2.3 * t) if t < RIGHT else 6
        sh.line(
            curve(P((23 * m - 15, 146 + lift), (23 * m, 151 + lift), (23 * m + 15, 146 + lift)), 8),
            5,
            INK,
        )
        sh.line(curve(P((13 * m, 104), (25 * m, 94), (27 * m, 82)), 8), 3, INK)
    sh.line(P((-5, 131), (5, 131)), 5, INK)
    sh.line(curve(P((-2, 126), (-11, 104), (-9, 98), (7, 97)), 12), 5, INK)
    glad = np.clip((t - 9.0) / 0.6, 0, 1) * (t < FALL + 0.6) + 0.25
    if FALL + 0.6 < t:
        sh.fill(oval(P((0, 78))[0], 9, 11), INK)
    else:
        sh.line(
            curve(P((-20, 82 + 5 * glad), (0, 82 - 7 * glad), (20, 82 + 5 * glad)), 12), 5, RUST
        )
    # the hat does not come along
    u = max(0, f - st.lost) / 24
    fall = -520j * u * u + 60 * u
    base = HIM + (
        e * 184j if f < st.lost else np.exp(1j * st.a[min(st.lost, st.T - 1), st.n]) * 184j + fall
    )
    turn = e if f < st.lost else np.exp(1j * (st.a[min(st.lost, st.T - 1), st.n] + 4 * u))
    base = base.real + 1j * max(base.imag, 96)
    H = lambda *v: base + turn * np.array([x + 1j * y for x, y in v])
    sh.fill(
        loop(H((-88, 2), (-40, 14), (40, 14), (88, 2), (40, -9), (-40, -9)), 40), SAGE, 1, INK, 5
    )
    sh.fill(loop(H((-42, 8), (-36, 48), (0, 58), (36, 48), (42, 8), (0, 2)), 40), SAGE, 1, INK, 5)
    sh.line(H((-42, 14), (42, 14)), 10, RUST)


def paint(sh, st, f, t):
    x = 870 + 9 * np.sin(0.7 * t)
    dip = np.interp(np.arange(len(st.line)), np.linspace(0, len(st.line) - 1, st.n), st.dip[f].imag)
    z = st.line + 1j * dip
    end = HIM + st.me[f] * (62 + 28j)
    z = np.concatenate([z, [0.5 * (z[-1] + end) - 14j, st.own[2, f, 0]]])
    sh.line(z, 13, INK), sh.line(z, 6, GOLD)
    del x
    for k in range(st.n):
        _sheep(sh, st, f, t, k)
    _him(sh, st, f, t)


def finish():
    """Linen where nothing is sewn; elsewhere laid wool, held down by a thread across."""
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    weave = (
        1
        + 0.045 * np.sin(x * np.pi / 2) * np.sign(np.sin(y * np.pi / 4))
        + 0.045 * np.sin(y * np.pi / 2)
    )
    weave = weave + 0.03 * noise(3, 1.0) + 0.02 * noise(4, 40)
    wob = 2.0 * noise(5, 26)
    laid = 1 + 0.13 * np.sin(2 * np.pi * (x + 0.25 * y + wob) / 4.6) + 0.05 * noise(6, 1.1)
    held = 0.12 * np.clip(np.cos(2 * np.pi * (y - 0.25 * x + wob) / 17), 0.86, 1) - 0.12 * 0.86
    laid = laid + 5 * held
    weave, laid = (v.astype(np.float32)[..., None] for v in (weave, laid))
    linen = LINEN.astype(np.float32)

    def sew(im):
        v = im.astype(np.float32) / 255
        far = np.clip(abs(v - linen).sum(-1, keepdims=True) * 9, 0, 1)
        lift = 1 - 0.20 * np.clip(np.roll(far, (4, 3), (0, 1)) - far, 0, 1)  # its shadow
        return _byte(np.clip(v * (weave + (laid - weave) * far) * lift, 0, 1))

    return sew
