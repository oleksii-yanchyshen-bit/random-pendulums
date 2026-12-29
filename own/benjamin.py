"""Benjamin owned Klee's "Angelus Novus" and saw in it the angel of history: he looks back at one heap of wreckage growing to the sky, would
like to stay and mend it, but a storm from Paradise is caught in his wings and drives him into the future, to which
his back is turned. Here the angel has Benjamin's own face. The quills are double pendulums in the wind, the heap is a
hundred and fifty bodies that knock against each other, toys and books above all, which he collected. After Klee's oil transfer drawings.
"""

import numpy as np
from scipy.spatial import cKDTree

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER = col("#3a2418"), col("#e3c48e")
GOLD, ROSE, LIGHT, TEAL = col("#d8963c"), col("#c4684a"), col("#f3e2b8"), col("#6f8f86")
N = 150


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
    n = N
    r = dice.uniform(17, 34, n)
    born = np.sort(np.r_[np.full(36, -9.0), 0.3 + 13.2 * dice.random(n - 36)])
    z = np.where(
        born < 0,
        dice.uniform(30, 1050, n) + 1j * dice.uniform(20, 170, n),
        -60 + 1j * dice.uniform(420, 1000, n),
    )
    v = np.where(born < 0, 0, dice.uniform(420, 820, n) + 1j * dice.uniform(-40, 240, n))
    a, w = dice.uniform(0, 6, n), dice.normal(0, 3, n)
    st.r, st.z, st.turn = r, np.full((T, n), -200 + 0j), np.zeros((T, n))
    sub = 6
    h = 1 / 24 / sub
    for f in range(T):
        t = f / 24
        on = born <= t
        st.z[f, on], st.turn[f] = z[on], a
        gust = 260 + 190 * np.sin(1.9 * t) + 110 * np.sin(4.7 * t)
        for _ in range(sub):
            pairs = cKDTree(np.c_[z.real, z.imag]).query_pairs(66, output_type="ndarray")
            F = -620j * on + gust * np.clip((z.imag - 120) / 500, 0, 1) - 0.25 * v
            if len(pairs):
                p, q = pairs.T
                ok = on[p] & on[q]
                p, q = p[ok], q[ok]
                e = z[p] - z[q]
                d = np.maximum(abs(e), 1e-3)
                over = np.maximum(0.92 * (r[p] + r[q]) - d, 0)
                rel = v[p] - v[q]
                k = (900 * over * e / d) - (over > 0) * 5 * rel
                np.add.at(F, p, k)
                np.add.at(F, q, -k)
                s = (over > 0) * (rel * np.conj(1j * e / d)).real / 30
                np.add.at(w, p, -0.06 * s)
                np.add.at(w, q, -0.06 * s)
            low = np.maximum(14 + 0.8 * r - z.imag, 0)
            F += 900j * low - (low > 0) * 4 * v
            F -= 700 * np.maximum(z.real + 0.8 * r - 1075, 0)
            v = np.where(on, v + h * F, v)
            z = np.where(on, z + h * v, z)
            w = w * (1 - 2.0 * h * (abs(v) < 60))
            a = a + h * w * on
    st.kind = dice.integers(0, 10, n)
    st.hue = dice.integers(0, 4, n)
    t = np.arange(T)[:, None] / 24
    # he is driven back, and up
    gust = 0.5 + 0.32 * np.sin(1.9 * t[:, 0]) + 0.18 * np.sin(4.7 * t[:, 0])
    st.gust = gust
    st.pos = 590 + 11 * t[:, 0] + 26 * gust + 1j * (560 + 7 * t[:, 0] + 14 * np.sin(1.3 * t[:, 0]))
    m = 15  # quills of each wing
    u = np.linspace(0, 1, m)
    left = -92 - 150 * u + 1j * (52 + 150 * np.sin(1.9 * u))
    right = 92 + 170 * u + 1j * (62 + 150 * np.sin(1.9 * u))
    st.bone = np.r_[left, right]
    hook = (
        st.pos[:, None]
        + st.bone[None]
        + 12j * np.sin(3.1 * t + 2 * abs(st.bone)[None] / 240) * abs(st.bone)[None] / 240
    )
    b = np.r_[-0.7 - 0.5 * u, 0.6 + 0.9 * u] + dice.normal(0, 0.2, (2, 2 * m))
    wind = -(9 * gust[:, None] + 5 * np.sin(6.3 * t + 0.6 * np.arange(2 * m)) * gust[:, None])
    long = 95 + 65 * np.r_[u, u]
    st.quill = dangle(hook, b, (long, 0.85 * long), 0.0, g=5.0, drag=0.35, px=170, extra=wind)
    root = np.linspace(-88, 88, 19) + 1j * (
        128 + 50 * np.sqrt(1 - np.linspace(-0.97, 0.97, 19) ** 2)
    )
    b = np.pi - np.linspace(-1.0, 1.0, 19) + dice.normal(0, 0.15, (2, 19))
    st.hair = dangle(
        st.pos[:, None] + root[None],
        b,
        (34, 30),
        0.0,
        g=-3.0,
        drag=0.3,
        px=60,
        extra=0.8 * wind[:, :19],
    )
    im = np.ones((W, W, 3)) * PAPER
    y, x = np.mgrid[0:W, 0:W] / W
    stain = noise(3, 130) + 0.7 * noise(4, 40)
    im = (
        im * (1 + 0.075 * stain[..., None])
        - 0.10 * np.clip(np.hypot(x - 0.5, y - 0.5) - 0.42, 0, 1)[..., None]
    )
    im += np.exp(-((x + 0.05) ** 2 + (y - 0.12) ** 2) / 0.10)[..., None] * np.array(
        [0.10, 0.08, 0.02]
    )
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    for _ in range(1400):  # the smudges of the black oil on the back of the sheet
        q = dice.uniform(0, W) + 1j * dice.uniform(0, W)
        sh.dot(q, dice.uniform(0.8, 3.2), INK, dice.uniform(0.05, 0.28))
    return sh.image


def _wire(sh, z, w=4.0, c=INK):
    """A line pressed through from the back: never quite even, with a blur of oil round it."""
    z = np.asarray(z, complex)
    sh.line(z, 2.6 * w, c, 0.10), sh.line(z, w, c, 0.92)


def _shut(z):
    return np.append(z, z[0])


def _wreck(sh, q, a, r, kind, c):
    d = np.exp(1j * a) * r / 20
    P = lambda *v: np.array([q + (x + 1j * y) * d for x, y in v])

    def body(z, tone=c):
        sh.fill(z, tone, 0.9), _wire(sh, _shut(z), 3.4)

    if kind == 0:  # a book
        body(P((-19, -13), (19, -13), (19, 13), (-19, 13))), _wire(sh, P((-13, -13), (-13, 13)), 3)
        for y in (-5, 1, 7):
            _wire(sh, P((-6, y), (13, y)), 2)
    elif kind == 1:  # a rocking horse
        body(
            loop(P((-14, -4), (-12, 7), (4, 6), (12, 17), (20, 11), (11, 2), (10, -5)), 26)
        ), _wire(sh, curve(P((-20, -13), (0, -19), (20, -13)), 12), 3.4)
        _wire(sh, P((-11, -5), (-13, -16)), 3), _wire(sh, P((8, -5), (11, -17)), 3), sh.dot(
            P((14, 12))[0], 2, INK
        )
    elif kind == 2:  # a wheel
        z = oval(q, r * 0.92, r * 0.92, 0, True)
        _wire(sh, z, 4)
        for i in range(3):
            _wire(sh, [q - 18 * d * np.exp(1.047j * i), q + 18 * d * np.exp(1.047j * i)], 2.6)
    elif kind == 3:  # a clock that somebody has shot at
        sh.dot(q, 0.92 * r, c, 0.9), _wire(sh, oval(q, 0.92 * r, 0.92 * r, 0, True), 3.6), _wire(
            sh, P((0, 0), (0, 12)), 3
        ), _wire(sh, P((0, 0), (8, -4)), 3)
        for i in range(12):
            _wire(sh, [q + 15 * d * np.exp(0.524j * i), q + 17 * d * np.exp(0.524j * i)], 2)
    elif kind == 4:  # half a column
        body(P((-9, -20), (9, -20), (9, 12), (3, 18), (-4, 11), (-9, 16)), LIGHT)
        for x in (-4, 1, 5):
            _wire(sh, P((x, -19), (x, 9)), 2)
    elif kind == 5:  # a chair
        for z in (
            P((-11, 20), (-11, -18)),
            P((-11, 0), (11, 0), (11, -18)),
            P((-11, 20), (-4, 20), (-4, 0)),
            P((-11, 11), (-4, 11)),
        ):
            _wire(sh, z, 3.6)
    elif kind == 6:  # a house
        body(P((-15, -16), (15, -16), (15, 5), (0, 19), (-15, 5))), _wire(
            sh, P((-15, 5), (15, 5)), 3
        ), _wire(sh, _shut(P((-4, -16), (5, -16), (5, -4), (-4, -4))), 2.6)
    elif kind == 7:  # a doll
        sh.dot(P((0, 12))[0], 0.38 * r, LIGHT), _wire(
            sh, oval(P((0, 12))[0], 0.38 * r, 0.38 * r, 0, True), 3
        ), body(P((-3, 4), (3, 4), (11, -15), (-11, -15)))
        _wire(sh, P((-13, 4), (13, -1)), 3), sh.dot(P((-3, 13))[0], 1.6, INK), sh.dot(
            P((3, 13))[0], 1.6, INK
        )
    elif kind == 8:  # a fish, for Klee
        body(loop(P((-18, 0), (-4, 9), (12, 0), (-4, -9)), 22)), _wire(
            sh, P((11, 0), (20, 8), (20, -8), (11, 0)), 3
        ), sh.dot(P((-10, 2))[0], 2.2, INK)
    else:  # an umbrella
        body(np.r_[P((-18, 2)), q + d * (2j + 18 * np.exp(1j * np.linspace(np.pi, 0, 14)))]), _wire(
            sh, P((0, 20), (0, -17), (6, -19)), 3
        )


def _angel(sh, st, f, t):
    q = st.pos[f]
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    m = len(st.bone) // 2
    for k in range(2 * m):  # his wings are no longer wings to fly with
        z = curve(st.quill[:, f, k], 14)
        c = (GOLD, LIGHT, ROSE)[k % 3]
        n = np.sin(np.linspace(0.15, np.pi - 0.1, 14))
        sh.tape(z, 26 * n + 2, c, 0.75)
        d = 1j * np.gradient(z) / np.maximum(np.abs(np.gradient(z)), 1e-6)
        _wire(sh, _shut(np.r_[z + 13 * n * d, (z - 13 * n * d)[::-1]]), 2.6), _wire(sh, z, 2.0)
    for s in (0, 1):
        _wire(sh, np.r_[q + (92 if s else -92) + 30j, st.quill[0, f, s * m : (s + 1) * m]], 6)
    flap = 22 * st.gust[f]
    robe = P(
        (-70, 10),
        (-96, -90),
        (-150 - flap, -196),
        (-60 - flap, -178),
        (-20, -212),
        (30 - 0.5 * flap, -180),
        (96 - flap, -206),
        (92, -90),
        (70, 10),
    )
    sh.fill(robe, LIGHT, 0.88), _wire(sh, _shut(robe), 4.5)
    for i in range(6):
        _wire(
            sh,
            curve(P((-46 + 18 * i, 2), (-58 + 22 * i, -90), (-90 + 30 * i - flap, -176)), 14),
            2.4,
        )
    for i in range(4):
        z = P((-64 + 2 * i, -20 - 34 * i), (66 - 2 * i, -20 - 34 * i))
        _wire(sh, z, 2.6)
        for j in range(5):
            sh.fill(
                P(
                    (-52 + 25 * j, -20 - 34 * i),
                    (-34 + 25 * j, -20 - 34 * i),
                    (-43 + 25 * j, -34 - 34 * i),
                ),
                (ROSE, GOLD, TEAL)[(i + j) % 3],
                0.8,
            )
    for s in (-1, 1):  # bird's feet
        a = q + 34 * s - 196j - flap * 0.6
        _wire(sh, [a, a - 46j], 4)
        for u in (-0.6, 0, 0.6):
            _wire(sh, [a - 46j, a - 46j - 22j * np.exp(1j * u)], 3.4)
    # his hands would like to put two pieces together again
    near = np.argsort(abs(st.z[f] - (q - 190 - 150j)))[:2]
    for s, k in zip((1, -1), near):
        h = q + 104 * s - 60j + (st.z[f, k] - q - 104 * s + 60j) * 0.10
        z = curve(P((70 * s, -6), (122 * s, -8 + 14 * np.sin(2 * t + s))), 4)
        _wire(sh, np.r_[z, h + 26 * s], 5)
        for u in np.linspace(-1.1, 1.1, 5):
            _wire(sh, [h + 26 * s, h + 26 * s + 27 * np.exp(1j * (u - np.pi / 2 + 0.5 * s))], 3.2)
    _wire(sh, _shut(P((-22, -4), (22, -4), (20, 20), (-20, 20))), 3)
    # the face: wavy hair standing up, round glasses, a thick moustache
    c = q + 96j
    H = lambda *v: np.array([c + x + 1j * y for x, y in v])
    for s in (-1, 1):
        z = loop(H((90 * s, 6), (112 * s, 14), (108 * s, -26), (86 * s, -32)), 20)
        sh.fill(z, LIGHT, 0.9), _wire(sh, _shut(z), 3.6)
    face = loop(
        H(
            (-92, 40),
            (-90, -24),
            (-62, -72),
            (0, -92),
            (62, -72),
            (90, -24),
            (92, 40),
            (54, 78),
            (-54, 78),
        ),
        70,
    )
    sh.fill(face, LIGHT, 0.95), _wire(sh, _shut(face), 5)
    sh.dot(c - 50 - 26j, 17, ROSE, 0.35), sh.dot(c + 50 - 26j, 17, ROSE, 0.35)
    for k in range(19):
        z = curve(st.hair[:, f, k], 14)
        n = 1j * np.gradient(z) / np.maximum(np.abs(np.gradient(z)), 1e-6)
        for o in (-9, 0, 9):
            _wire(
                sh,
                z + o * n * np.linspace(1, 0.4, 14) + 5 * n * np.sin(np.linspace(0, 9, 14) + o),
                5,
            )
    look = (st.z[f, near[0]] - c) / max(abs(st.z[f, near[0]] - c), 1)
    for s in (-1, 1):
        e = c + 39 * s + 14j
        sh.fill(oval(e, 31, 29), PAPER * 1.08, 0.9), _wire(sh, oval(e, 31, 29, 0, True), 5)
        sh.fill(oval(e, 17, 13), LIGHT), _wire(sh, oval(e, 17, 13, 0, True), 2.6), sh.dot(
            e + 7 * look.real + 5j * look.imag, 6.5, INK
        )
        _wire(sh, curve([e - 27 * s + 42j, e + 50j, e + 28 * s + 38j], 8), 6)
    _wire(sh, H((-9, 16), (9, 16)), 4), _wire(
        sh, curve(H((-7, 10), (-15, -20), (0, -27), (14, -20)), 14), 4
    )
    for i in range(-11, 12):
        a = c + 3.6 * i - 33j
        _wire(sh, [a, a + 1.1 * i - (17 - 0.6 * abs(i)) * 1j], 4)
    mouth = oval(c - 62j, 17, 6 + 5 * st.gust[f])
    sh.fill(mouth, INK), _wire(sh, _shut(mouth), 3)
    for i in (-1, 0, 1):
        sh.fill(c + 9 * i - 57j + np.array([-3, 3, 3 - 5j, -3 - 5j]), LIGHT)


def paint(sh, st, f, t):
    for i in range(34):  # the storm
        y = 60 + 30 * i
        x = ((t * (310 + 23 * (i % 7)) + 197 * i) % 1500) - 260
        u = np.linspace(0, 1, 16)
        _wire(sh, x + 200 * u + 1j * (y + 9 * np.sin(6 * u + 4 * t + i)), 1.8, ROSE)
    _angel(sh, st, f, t)
    for k in np.argsort(-st.z[f].imag):
        if st.z[f, k].real > -100:
            _wreck(
                sh,
                st.z[f, k],
                st.turn[f, k],
                st.r[k],
                int(st.kind[k]),
                (GOLD, ROSE, TEAL, LIGHT)[st.hue[k]],
            )


def finish():
    n = (1 + 0.05 * noise(8, 0.9) + 0.03 * noise(9, 7)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
