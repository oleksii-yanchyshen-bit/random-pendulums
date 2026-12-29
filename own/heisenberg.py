"""Another man borrowed his name and a black hat; here he wears it at home, outside Munich, between the
Alps, the towers of the Frauenkirche and the Atom Egg of Garching. In the spring of 1945, in a rock
cellar in Haigerloch, his group hung 664 cubes of uranium on chains in heavy water, like a
chandelier, and it never went critical. Here it swings on a huge double pendulum and the chains are
small ones. Whenever it flies over him it takes his hat, but there is another one underneath, and
the last one is Bavarian. A playing card."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, _COLS, _ROWS, _byte
from oscillators import dangle
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, CREAM = col("#1c1a1e"), col("#fbeecb")
YELLOW, SKY, BLUE = col("#efc93c"), col("#8cc9e8"), col("#2f78bd")
RED, GREEN, TEAL = col("#c8402f"), col("#3f8a4f"), col("#2f8c8c")
ICE, ICE2, LEAD = col("#4fc3ea"), col("#bdeefb"), col("#8c8f96")
THINGS = "cubes mug cubes cubes pretzel cubes cubes cubes lederhosen cubes cubes".split()
HATS = ((2.6, 4.6), (6.0, 8.2), (9.8, 12.0))  # when it may take one
SMALL = 0.78  # the lid


def motion(rng):
    s = Scene(g=9.0, d=0.0, half=5.4)
    s.hero = s.node((-2.35, -2.2), 0.5, 1.8)
    _home(s, s.hero, 17)
    s.vel[s.hero] = (rng.uniform(0.3, 0.6) * rng.choice((-1, 1)), rng.uniform(0.3, 0.6))
    for x in (-4.4, 4.4):  # white sausages
        top = s.node((x, 4.7), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.05, 0.5, 0.9)
        s.pendulum(top, 0.75, rng.uniform(1.0, 2.2) * rng.choice((-1, 1)), (0.15, 0.24), 0)
    s.seed = int(rng.integers(1 << 30))
    return s


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def ground(st):
    r = np.random.default_rng(st.s.seed)
    t = np.arange(st.T) / 24
    side = r.choice((-1, 1))
    hook = 610 + 60 * np.sin(1.1 * t + r.uniform(0, 6)) + 1j * (1045 + 8 * np.sin(2.7 * t))
    a, w = [[0.8 * side], [1.1 * side]], [[0.7], [-1.2]]
    push = 1.9 * np.sin(1.9 * t + r.uniform(0, 6))[:, None]
    st.lid = dangle(hook[:, None], a, (205, 175), w, 8.0, 0.02, 0.8, extra=push)[:, :, 0]
    up = st.lid[1] - st.lid[2]
    st.lean = np.exp(0.75j * np.angle(up / 1j))
    X = lambda x, y: st.lid[2] + SMALL * st.lean * (x + 1j * (y - 112))
    # the chains, and three free hooks for the hats
    n = len(THINGS)
    x = np.linspace(-195, 200, n + 3)
    st.free = np.array([1, 6, 12])
    st.busy = np.setdiff1d(np.arange(n + 3), st.free)
    hooks = np.stack([X(q, -58) for q in x], 1)
    st.lab = dangle(
        hooks,
        r.uniform(-1.3, 1.3, (2, n + 3)),
        (92 + 38 * (np.arange(n + 3) % 3), 104),
        r.uniform(-6, 6, (2, n + 3)),
        18.0,
        0.10,
        1.2,
    )
    head = st.Z(st.node[st.s.hero]) + 215j
    st.taken = []
    for k, (lo, hi) in enumerate(HATS):
        far = np.abs(st.lab[2, :, st.free[k]] - head) + 1e4 * ((t < lo) | (t > hi))
        st.taken.append(np.argmin(far) / 24 if st.T > 24 * hi else lo)
    return _back(st)


def _back(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * SKY))
    c = 640 + 560j
    for k in range(24):
        a = np.pi * k / 12
        sh.fill([c, c + 1200 * np.exp(1j * a), c + 1200 * np.exp(1j * (a + 0.13))], CREAM, 0.42)
    # the Alps
    peaks = [(-20, 520), (90, 690), (170, 590), (290, 745), (400, 600), (500, 690), (590, 590)]
    peaks += [(720, 720), (810, 610), (930, 760), (1010, 640), (1100, 700)]
    z = [complex(*q) for q in peaks]
    sh.fill([-20 + 300j, *z, 1100 + 300j], BLUE * 0.8 + 0.12, 1, INK, 6)
    for k in range(1, len(z) - 1):
        if z[k].imag > z[k - 1].imag:  # snow
            a, b = z[k] + 0.42 * (z[k - 1] - z[k]), z[k] + 0.42 * (z[k + 1] - z[k])
            d = [b, a + 0.68 * (b - a) + 26j, a + 0.5 * (b - a) - 8j, a + 0.3 * (b - a) + 24j, a]
            sh.fill([z[k], *d], CREAM, 1, INK, 4)
    x = np.linspace(-10, W + 10, 60)
    hill = lambda y, a, w, p: list(x + 1j * (y + a * np.sin(x / w + p)))
    sh.fill([-10 + 0j, *hill(492, 20, 130, 1.0), W + 10 + 0j], GREEN * 0.72, 1, INK, 6)
    for k in range(34):  # a wood
        q = -5 + 33 * k + 1j * (486 + 20 * np.sin((33 * k) / 130 + 1))
        h = 34 + 12 * (k * 7 % 3)
        sh.fill([q - 15, q + 1j * h, q + 15], GREEN * 0.5, 1, INK, 3)
    # the town
    brick, roof, copper = col("#c9714a"), col("#b5432f"), col("#4fa08b")
    for k, (u, w, h) in enumerate(((470, 62, 62), (532, 54, 80), (742, 58, 70), (798, 50, 54))):
        q = u + 440j
        wall = (CREAM, col("#f0b9a0"), col("#f3d98a"), CREAM)[k]
        sh.fill([q, q + w, q + w + 1j * h, q + 1j * h], wall, 1, INK, 5)
        sh.fill([q - 6 + 1j * h, q + w + 6 + 1j * h, q + w / 2 + 1j * (h + 38)], roof, 1, INK, 5)
        for m in (0.3, 0.7):
            sh.fill(
                [
                    q + m * w + a + 1j * (h * 0.5 + b)
                    for a, b in ((-6, 0), (6, 0), (6, 17), (-6, 17))
                ],
                INK,
            )
    sh.fill([596 + 440j, 740 + 440j, 740 + 540j, 596 + 540j], brick, 1, INK, 5)
    sh.fill([590 + 540j, 746 + 540j, 728 + 606j, 608 + 606j], roof, 1, INK, 5)
    for u in (606, 690):  # two towers with their onions
        sh.fill([u + 440j, u + 48 + 440j, u + 48 + 668j, u + 668j], brick, 1, INK, 6)
        for y in (500, 560, 618):
            sh.fill(
                [u + 17 + 1j * y, u + 31 + 1j * y, u + 31 + 1j * (y + 32), u + 17 + 1j * (y + 32)],
                INK,
            )
        a = np.linspace(-0.3, np.pi + 0.3, 24)
        sh.fill(u + 24 + 31 * np.cos(a) + 1j * (688 + 34 * np.sin(a)), copper, 1, INK, 6)
        sh.line([u + 24 + 722j, u + 24 + 748j], 6, INK)
        sh.dot(u + 24 + 748j, 6, YELLOW, 1, 1, 0, INK, 3)
    # the Atom Egg of Garching
    a = np.linspace(0, np.pi, 40)
    egg = lambda w: list(908 + w * np.cos(a) + 1j * (440 + 158 * np.sin(a) ** 0.85))
    sh.fill(egg(76), LEAD * 1.35, 1, INK, 7)
    for w in (46, 15, -15, -46):
        sh.line(egg(w)[:20], 4, LEAD * 0.7)
    sh.fill([894 + 440j, 922 + 440j, 922 + 474j, 894 + 474j], INK)
    sh.fill([-10 + 0j, *hill(442, 12, 170, 2.2), W + 10 + 0j], col("#78b04a"), 1, INK, 6)
    sh.fill([-10 + 0j, *hill(300, 26, 210, 0.4), W + 10 + 0j], col("#5f9c40"), 1, INK, 5)
    # a maypole
    for k in range(20):
        y = 330 + 25 * k
        sh.fill(
            [986 + 1j * y, 1000 + 1j * (y + 9), 1000 + 1j * (y + 34), 986 + 1j * (y + 25)],
            (BLUE, CREAM)[k % 2],
        )
    sh.line([985 + 330j, 985 + 840j], 4, INK)
    sh.line([1001 + 330j, 1001 + 840j], 4, INK)
    for y, w in ((800, 24), (700, 34)):
        sh.dot(993 + 1j * y, w, GREEN * 0.8, 1, 0.42, 0, INK, 5)
    r = np.random.default_rng(4)
    for _ in range(80):
        q = complex(r.uniform(60, 1020), r.uniform(75, 420))
        sh.line([q - 5 + 9j, q, q + 5 + 10j], 3, INK, 0.45)
    for _ in range(46):  # flowers
        q = complex(r.uniform(70, 1010), r.uniform(80, 415))
        sh.dot(q, 7, (CREAM, YELLOW, RED)[int(r.integers(3))], 1, 1, 0, INK, 2.5)
    return sh.image


def _lid(sh, st, f, t):
    c, e = st.lid[2, f], SMALL * st.lean[f]
    X = lambda x, y: c + e * (x + 1j * (y - 112))
    for k in range(14, 0, -1):  # steam stays where it has been
        g = f - 4 * k
        if g >= 0:
            q, u = st.lid[2, g] - 20j * SMALL * st.lean[g], k / 14
            tone = (ICE2, CREAM)[(g // 4) % 2]
            sh.dot(q + 70j * u, 14 + 40 * u, tone, 0.85 * (1 - u), 1, 0, INK, 4)
    top = st.lid[:2, f]
    for a, b in ((top[0], top[1]), (top[1], c)):  # what it hangs on
        coil = helix(a, b, 9, 20)
        sh.line(coil, 17, INK)
        sh.line(coil, 8, CREAM)
    sh.dot(top[1], 25, RED, 1, 1, 0, INK, 7)
    a = np.linspace(0, np.pi, 30)
    x, y = 212 * np.cos(a), 34 * np.sin(a)
    side = [*(X(u, 20 + v) for u, v in zip(x, y)), *(X(-u, -44 - v) for u, v in zip(x, y))]
    sh.fill(side, LEAD, 1, INK, 8)
    sh.fill(
        [*(X(u, 20 + v) for u, v in zip(x, y)), *(X(-u, 20 - v) for u, v in zip(x, y))],
        CREAM,
        1,
        INK,
        6,
    )
    for u in (-150, -95, 95, 150):  # bolts
        v = 34 * (1 - (u / 212) ** 2) ** 0.5
        sh.dot(X(u, 2 - v), 7, INK)
        sh.dot(X(u, -30 - v), 7, INK)
    sh.fill([X(-34, 18), X(34, 18), X(34, 96), X(-34, 96)], TEAL, 1, INK, 7)  # the chimney
    sh.fill([X(-46, 90), X(46, 90), X(46, 114), X(-46, 114)], RED, 1, INK, 6)
    q, size = X(0, -36), abs(e) * 66  # the sign
    sh.dot(q, size, YELLOW, 1, 1, 0, INK, 6)
    for k in range(3):
        b = e / abs(e) * 1j * np.exp(1j * (2 * np.pi * k / 3 + np.linspace(-0.52, 0.52, 9)))
        sh.fill([*(q + 0.84 * size * b), *(q + 0.28 * size * b[::-1])], INK)
    sh.dot(q, 0.17 * size, INK)


def _cube(sh, q, up, r, glow):
    """Uranium, five centimetres; it only pretends to shine."""
    X = lambda x, y: q + r * up * (y - 1j * x)
    if glow > 0:
        sh.dot(q, r * (1.5 + 0.9 * glow), col("#a8e05a"), 0.55 * glow)
    face = LEAD * 0.62
    sh.fill([X(-1, 0.7), X(1, 0.7), X(1, -1), X(-1, -1)], face, 1, INK, 5)
    sh.fill([X(-1, 0.7), X(-0.5, 1.2), X(1.5, 1.2), X(1, 0.7)], LEAD * 1.15, 1, INK, 5)
    sh.fill([X(1, 0.7), X(1.5, 1.2), X(1.5, -0.5), X(1, -1)], face * 0.6, 1, INK, 5)


def _thing(sh, what, q, up, t):
    X = lambda x, y: q + up * (y - 1j * x)
    if what == "mug":
        slosh = 6 * np.sin(8 * t)
        sh.line(curve([X(28, 0), X(56, -4), X(54, -46), X(28, -50)], 14), 17, INK)
        sh.line(curve([X(28, 0), X(56, -4), X(54, -46), X(28, -50)], 14), 7, CREAM)
        sh.fill([X(-32, 14), X(32, 14), X(30, -66), X(-30, -66)], col("#e8a02c"), 1, INK, 7)
        for x in (-14, 6):
            sh.line([X(x, -8), X(x, -54)], 6, CREAM, 0.8)
        for x in (-28, -8, 12, 30):
            sh.dot(X(x, 14 + slosh * x / 30), 16, CREAM, 1, 1, 0, INK, 4)
        sh.fill([X(-28, 12), X(28, 12), X(28, 0), X(-28, 0)], CREAM)
    elif what == "pretzel":
        z = [
            (26, -66),
            (-10, -40),
            (-44, -8),
            (-30, 18),
            (0, -12),
            (30, 18),
            (44, -8),
            (10, -40),
            (-26, -66),
        ]
        z = curve([X(1.05 * x, y - 4) for x, y in z], 60)
        sh.line(z, 25, INK)
        sh.line(z, 14, col("#a85a24"))
        for k in range(4, 60, 7):
            sh.dot(z[k], 3, CREAM)
    else:  # lederhosen
        w, hide = 10 * np.sin(5 * t), col("#8a5a34")
        for m in (-1, 1):
            sh.line([X(0, 40), X(22 * m, -8)], 16, INK)
            sh.line([X(0, 40), X(22 * m, -8)], 8, GREEN)
        sh.line([X(-16, 12), X(16, 12)], 10, GREEN)
        legs = [X(-36, -6), X(36, -6), X(48 + w, -76), X(8 + w, -80), X(0, -46), X(-8 + w, -80)]
        sh.fill([*legs, X(-48 + w, -76)], hide, 1, INK, 6)
        sh.fill([X(-16, -10), X(16, -10), X(13, -34), X(-13, -34)], hide * 1.3, 1, INK, 4)
        for m in (-1, 1):
            sh.line([X(47 * m + w, -70), X(9 * m + w, -73)], 5, GREEN)


def _hat(sh, q, e, r, up=0.0, home=False):
    """The black pork pie, or what was under the last of them."""
    X = lambda x, y: q + e * r * (x + 1j * (y + up))
    if up > 0.02:  # it is on a spring as well
        sh.line(helix(q + e * r * 0.9j, X(0, 0.8), 5, 15), 10, INK)
        sh.line(helix(q + e * r * 0.9j, X(0, 0.8), 5, 15), 4, CREAM)
    felt, band = (GREEN * 0.8, YELLOW) if home else (INK, LEAD * 0.62)
    if home:  # a tuft of chamois
        for k in range(9):
            a = np.exp(1j * (0.9 + 0.12 * k))
            sh.line([X(0.62, 1.0), X(0.62 + 1.05 * a.real, 1.0 + 1.05 * a.imag)], 13, INK)
        for k in range(9):
            a = np.exp(1j * (0.9 + 0.12 * k))
            sh.line(
                [X(0.62, 1.0), X(0.62 + 1.03 * a.real, 1.0 + 1.03 * a.imag)],
                6,
                (CREAM, col("#b98a5a"))[k % 2],
            )
    brim = [
        X(-1.42, 0.86),
        X(-0.9, 0.72),
        X(0, 0.68),
        X(0.9, 0.72),
        X(1.42, 0.86),
        X(0.9, 0.93),
        X(-0.9, 0.93),
    ]
    crown = [
        X(-0.90, 0.86),
        X(-0.86, 1.64),
        X(-0.5, 1.72),
        X(0, 1.66),
        X(0.5, 1.72),
        X(0.86, 1.64),
        X(0.90, 0.86),
    ]
    sh.fill(crown, felt, 1, INK, 5)
    sh.fill([X(-0.89, 0.88), X(0.89, 0.88), X(0.87, 1.06), X(-0.87, 1.06)], band)
    sh.fill(loop(brim, 60), felt, 1, INK, 5)
    sh.line([X(-1.2, 0.86), X(-0.7, 0.79), X(0, 0.76), X(0.7, 0.79)], 4, LEAD)


def _boss(sh, st, f, t, slip, up, home):
    q = st.Z(st.node[st.s.hero, f]) + 14j * slip * np.sin(17 * t)
    look = (st.lid[2, f] - q) / (abs(st.lid[2, f] - q) + 1)
    lean = 0.035 * np.sin(1.5 * t) - 0.09 * look.real + 0.05 * slip * np.sin(14 * t)
    r, e = 138, np.exp(1j * lean)
    X = lambda x, y: q + e * r * (x + 1j * y)
    _sit(sh, st, q, r, lean, t, look, True)
    d = -0.24 * slip  # the glasses slide down when it takes his hat
    sh.line([X(-0.72, 0.17 + d), X(0.80, 0.17 + d)], 9, INK)
    for m in (-1, 1):
        lens = [
            X(0.05 + 0.33 * m + x, y + d)
            for x, y in ((-0.25, 0.19), (0.25, 0.19), (0.21, -0.09), (-0.21, -0.09))
        ]
        sh.fill(curve([*lens, lens[0]], 5), INK, 1, INK, 11)
        z = 0.05 + 0.33 * m
        sh.line([X(z - 0.14, 0.11 + d), X(z - 0.04, 0.11 + d)], 7, LEAD)
    _hat(sh, q, e, r, up, home)
    return q, e


def paint(sh, st, f, t):
    c = st.lid[2, f]
    wide = 0.7 + 0.3 * np.clip((1000 - c.imag) / 400, 0, 1)  # its shadow
    sh.dot(c.real + 300j, 190 * wide, INK, 0.28, 0.17)
    lab = st.lab[:, f]

    def rod(k):
        h, one, two = lab[:, k]
        sh.line(helix(h, one, 9, 7), 6, INK)
        sh.line([one, two], 6, INK)
        sh.dot(one, 10, RED, 1, 1, 0, INK, 4)
        return two, (one - two) / (abs(one - two) + 1e-6)

    for k, what in zip(st.busy, THINGS):
        if what != "cubes":
            continue
        h, one, two = lab[:, k]
        for a, b in ((h, one), (one, two)):  # a chain
            sh.line([a, b], 8, INK)
            for u in np.linspace(0.08, 0.92, 8):
                sh.dot(a + (b - a) * u, 6, CREAM, 1, 0.6, np.angle(b - a), INK, 3)
        glow = max(0.0, np.sin(3.1 * t + 2.4 * k)) ** 6
        for a, b, u in ((h, one, 0.5), (h, one, 1.0), (one, two, 0.5), (one, two, 1.0)):
            _cube(sh, a + (b - a) * u, (a - b) / (abs(a - b) + 1e-6), 15, glow)
    _lid(sh, st, f, t)
    for k, what in zip(st.busy, THINGS):
        if what != "cubes":
            _thing(sh, what, *rod(k), t)
    for joints, up, k in bobs(st, f):  # white sausages
        sh.line(joints, 6, INK)
        for z in joints[1:]:
            for m in (-1, 1):
                a = -up * np.exp(1j * m * (0.42 + 0.08 * np.sin(6 * t)))
                b = curve([z, z + 34 * a, z + 66 * a * np.exp(-0.22j * m)], 12)
                sh.line(b, 31, INK)
                sh.line(b, 21, col("#efe0cf"))
                sh.line(b[3:9] + 4, 4, col("#cdb7a2"))
            sh.dot(z, 9, RED, 1, 1, 0, INK, 4)
    ago = min([t - q for q in st.taken if t >= q], default=9.0)
    slip = float(_ease(ago / 0.12) * (1 - _ease((ago - 1.1) / 0.4))) if ago < 1.5 else 0.0
    # the next hat jumps up on its spring and settles
    up = 0.55 * np.exp(-2.6 * ago) * abs(np.sin(8 * ago)) if ago < 2 else 0.0
    for k, when in enumerate(st.taken):  # free hooks, and hats that are already on them
        if not 0 <= t - when < 0.3:
            end, way = rod(st.free[k])
            if t < when:
                sh.line(end + 13 * np.exp(1j * np.linspace(-3.6, 0.4, 12)) - 13j, 7, INK)
            else:
                _hat(sh, end - 1.66 * 74 * way, way / 1j, 74)
    q, e = _boss(sh, st, f, t, slip, float(up), t >= st.taken[-1])
    for k, when in enumerate(st.taken):  # the one that is just leaving
        v = _ease((t - when) / 0.3)
        if 0 <= t - when < 0.3:
            end, way = rod(st.free[k])
            turn = e * (1 - v) + way / 1j * v
            small = 138 - 64 * v
            at = q * (1 - v) + (end - 1.66 * small * way) * v
            _hat(sh, at, turn / (abs(turn) + 1e-6), small)


def finish():
    x, y = _COLS, W - 1.0 - _ROWS

    # the card round the picture: a cut-out frame
    card = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    for i in range(-6, 29):  # Bavarian lozenges round it, at a slant
        for j in range(-1, 16):
            q = 40 * i + 12 * j + 1j * (72 * j + 12)
            card.fill([q, q + 20 + 36j, q + 72j, q - 20 + 36j], BLUE)
    card.fill([58 + 58j, 1022 + 58j, 1022 + 1022j, 58 + 1022j], INK)
    page = card.image.astype(np.float32) / 255
    inside = (x > 68) & (x < 1012) & (y > 68) & (y < 1012)
    dots = np.sin((x + y) / 2.9) * np.sin((x - y) / 2.9)
    press = 1 + 0.05 * noise(6, 0.9) + 0.03 * noise(7, 18)
    worn = np.clip(noise(8, 1.3) + 0.6 * noise(9, 26) - 2.0, 0, 1)[..., None] * 0.7

    def go(im):
        v = im.astype(np.float32) / 255
        light = v.mean(-1)
        v = v * (1 - 0.13 * (dots > 0.35) * (light < 0.82) * (light > 0.2))[..., None]
        v = np.where(inside[..., None], v, page) * press[..., None]
        return _byte(v + (CREAM - v) * worn)

    return go
