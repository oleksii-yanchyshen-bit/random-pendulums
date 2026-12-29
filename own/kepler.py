"""His mother Katharina was tried as a witch, and for six years he defended her himself; in the end
she went free. If she did fly, then surely by his laws: the Sun in the focus, equal areas swept in
equal times, with a broom. Faster near the Sun, so that the cat and the cauldron, on their
double pendulums, go wild, and the wig of the judge nearly goes with her. A Halloween postcard of 1910.
"""

import numpy as np

from artists import Sheet, bobs, helix, noise, oval, _COLS, _ROWS, _byte
from oscillators import dangle
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, CREAM = col("#1d1622"), col("#fbeed0")
ORANGE, YELLOW, RED = col("#f08a24"), col("#fbc84a"), col("#c93a2b")
PURPLE, GREEN, NIGHT = col("#5b3a7e"), col("#7fa83e"), col("#2b2250")
SUN = 715 + 640j
# the others go round the same Sun: long half axis, eccentricity, turn, which animal
ORBITS = (
    (352, 0.60, 0.10, "witch"),
    (205, 0.30, 0.9, "bat"),
    (270, 0.45, -0.7, "ghost"),
    (330, 0.52, 0.45, "pumpkin"),
    (450, 0.60, -0.28, "bat"),
    (480, 0.55, 0.34, "ghost"),
)
YEAR = 5.0  # of the witch; the others follow from the third law
SLICES = 10
START = 0.30  # where she is on the first picture


def motion(rng):
    s = Scene(g=8.0, d=0.0, half=5.4)
    s.hero = s.node((3.35, -3.1), 0.5, 1.6)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), rng.uniform(0.6, 1.0))
    s.judge = s.node((-3.75, -3.3), 0.4, 1.2)
    _home(s, s.judge, 22)
    s.vel[s.judge] = (rng.uniform(0.6, 1.0), rng.uniform(1.4, 2.0))
    for x in (-4.7, -3.3, 1.0, 2.8, 4.7):  # lanterns
        top = s.node((x, 5.3), 0.1)
        s.drive[top] = _sway(rng, 0.2, 0.08, 0.5, 0.9)
        s.pendulum(top, 0.55, rng.uniform(1.2, 2.5) * rng.choice((-1, 1)), (0.14, 0.24), 0)
    s.phase = tuple(rng.uniform(0, 1, len(ORBITS)))
    s.seed = int(rng.integers(1 << 30))
    return s


def _orbit(k, phase):
    """Where the body number ``k`` is, ``phase`` years after it was farthest from the Sun."""
    a, e, turn, _ = ORBITS[k]
    M = 2 * np.pi * np.asarray(phase, float) + np.pi
    E = M + e * np.sin(M)
    for _ in range(12):  # his equation, M = E - e sin E
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    z = a * (np.cos(E) - e) + 1j * a * np.sqrt(1 - e * e) * np.sin(E)
    return SUN + z * np.exp(1j * turn)


def ground(st):
    s, r = st.s, np.random.default_rng(st.s.seed)
    t = np.arange(st.T) / 24
    st.path, st.age = [], []
    for k, (a, *_) in enumerate(ORBITS):
        year = YEAR * (a / ORBITS[0][0]) ** 1.5
        age = t / year + (s.phase[k] if k else START)
        st.age.append(age)
        st.path.append(_orbit(k, age))
    h = 1e-3  # the broom points where it flies
    st.way = np.unwrap(np.angle(_orbit(0, st.age[0] + h) - st.path[0]))
    e = np.exp(1j * st.way)
    broom = [st.path[0] + e * d for d in (-88, -20, 46)]
    hook = np.stack([*broom, *(p - 26j for p in st.path[1:])], 1)
    n = hook.shape[1]
    l = np.array([50, 62, 46] + [46] * (n - 3), float)
    st.hang = dangle(
        hook, r.uniform(-0.8, 0.8, (2, n)), (l, 0.95 * l), r.uniform(-2, 2, (2, n)), 9.0, 0.12
    )
    x, y = _COLS, W - _ROWS
    v = np.clip(y / W, 0, 1)[..., None]
    im = np.where(
        v < 0.45, RED + (ORANGE - RED) * v / 0.45, ORANGE + (YELLOW - ORANGE) * (v - 0.45) / 0.75
    )
    d = np.hypot(x - SUN.real, y - SUN.imag)
    im = im + (CREAM - im) * (0.75 * np.exp(-((d / 330) ** 2)))[..., None]
    sh = Sheet(_byte(im))
    for k, (a, e, turn, _) in enumerate(ORBITS):
        if k:
            z = _orbit(k, np.linspace(0, 1, 120))
            for j in range(0, 120, 4):
                sh.line(z[j : j + 3], 3, INK, 0.35)
    # the hill, the town and a bare tree
    hill = [0j, 1080 + 0j, 1080 + 175j, 900 + 215j, 700 + 160j, 480 + 130j, 260 + 185j, 0 + 150j]
    sh.fill(hill, NIGHT, 1, INK, 7)
    for x0, w, hh in ((395, 62, 120), (462, 50, 165), (520, 70, 105), (598, 48, 140)):
        b = x0 + 120j
        sh.fill([b, b + w, b + w + 1j * hh * 0.6, b + w / 2 + 1j * hh, b + 1j * hh * 0.6], INK)
        for i in range(2):
            q = b + w * (0.2 + 0.36 * i) + 28j
            sh.fill([q, q + 11, q + 11 + 17j, q + 17j], YELLOW)
    sh.tape([60 + 130j, 72 + 300j, 58 + 470j, 86 + 640j], np.array([52, 38, 28, 14]), INK)
    g = np.random.default_rng(5)
    for y0, side in ((330, 1), (400, -1), (450, 1), (520, 1), (560, -1), (600, 1)):
        q = 64 + 1j * y0
        z = [q, q + 60 * side + 45j, q + 105 * side + 60j + 40j * g.random()]
        sh.tape(curve(z, 16), np.linspace(17, 3, 16), INK)
        sh.tape(curve([z[1], z[1] + 20 * side + 60j], 8), np.linspace(9, 2, 8), INK)
    return sh.image


def _sun(sh, t):
    """The Sun is a pumpkin with a candle inside."""
    for k in range(18):
        e = np.exp(1j * (2 * np.pi * k / 18 + 0.25 * t))
        n = 128 + 24 * (k % 2) + 9 * np.sin(8 * t + 2 * k)
        sh.fill(
            [SUN + 88 * e * np.exp(0.13j), SUN + n * e, SUN + 88 * e * np.exp(-0.13j)],
            YELLOW,
            1,
            INK,
            4,
        )
    for d in (-52, 52, -28, 28, 0):
        sh.fill(oval(SUN + d, 44, 80), ORANGE, 1, INK, 5)
    sh.line(curve([SUN + 76j, SUN + 6 + 98j, SUN + 26 + 108j], 10), 17, INK)
    sh.line(curve([SUN + 76j, SUN + 6 + 98j, SUN + 26 + 108j], 10), 9, GREEN)
    glow = YELLOW + (CREAM - YELLOW) * (0.5 + 0.5 * np.sin(13 * t))
    for m in (-1, 1):
        q = SUN + 34 * m + 18j
        sh.fill([q - 19 - 8j, q + 19 - 8j, q + 4 * m + 22j], glow, 1, INK, 5)
    sh.fill([SUN - 7 - 8j, SUN + 7 - 8j, SUN + 6j], INK)
    x = np.array([-58, -40, -26, -12, 0, 12, 26, 40, 58, 38, 14, -14, -38])
    y = np.array([-16, -26, -20, -32, -24, -32, -20, -26, -16, -44, -53, -53, -44])
    sh.fill(SUN + x + 1j * y, glow, 1, INK, 5)


def _witch(sh, q, way, t):
    """Mother Kepler, with a bun and an apron, sweeping."""
    e = np.exp(1j * way)
    m = 1 if np.cos(way) >= 0 else -1  # never upside down for long
    X = lambda x, y: q + e * (x + 1j * m * y)
    sh.line([X(-120, 0), X(125, 0)], 17, INK)
    sh.line([X(-120, 0), X(125, 0)], 9, col("#a86a32"))
    for k in range(9):
        w = 7 * np.sin(15 * t + k)
        sh.line([X(-105, 0), X(-190 - 3 * (k % 3), 8 * (k - 4) + w)], 9, INK)
        sh.line([X(-105, 0), X(-188 - 3 * (k % 3), 8 * (k - 4) + w)], 4, YELLOW)
    sh.line([X(-112, -12), X(-112, 12)], 11, RED)
    dress = [X(-62, -34), X(-46, 10), X(-20, 66), X(14, 66), X(30, 8), X(20, -38), X(-20, -22)]
    sh.fill(dress, PURPLE, 1, INK, 6)
    sh.fill([X(-10, 56), X(12, 56), X(27, 4), X(-4, 2)], CREAM, 1, INK, 4)
    sh.line([X(0, 50), X(46, 24), X(66, 4)], 19, INK)
    sh.line([X(0, 50), X(46, 24), X(66, 4)], 10, PURPLE)
    sh.dot(X(66, 4), 9, col("#f0c09a"), 1, 1, 0, INK, 3)
    sh.dot(X(6, 92), 30, col("#f0c09a"), 1, 1, 0, INK, 5)
    sh.fill([X(30, 98), X(56, 84), X(32, 82)], col("#f0c09a"), 1, INK, 4)
    sh.dot(X(18, 98), 5, INK)
    sh.line(X(0, 0) + e * (18 + 78j * m + 11 * np.exp(1j * m * np.linspace(3.6, 6.0, 8))), 5, INK)
    for k in range(4):
        sh.dot(X(-20 - 3 * k, 104 - 13 * k), 12, CREAM * 0.85, 1, 1, 0, INK, 3)
    hat = [X(-48, 108), X(46, 120), X(14, 126), X(-22 + 6 * np.sin(6 * t), 188), X(-20, 120)]
    sh.fill(hat, INK, 1, INK, 6)
    sh.line([X(-18, 124), X(13, 129)], 9, ORANGE)


def _cat(sh, two, up, t):
    X = lambda x, y: two + up * (y - 1j * x)
    sh.dot(X(0, -34), 22, INK, 1, 1.6, np.angle(up) - np.pi / 2)
    for m in (-1, 1):
        for y in (-16, -58):
            sh.line([X(10 * m, y), X(36 * m, y + 12 * np.sin(13 * t + y + m))], 10, INK)
        sh.fill([X(3 * m, 18), X(21 * m, 32), X(23 * m, 4)], INK)
    sh.line(curve([X(0, -64), X(18, -82), X(6 + 13 * np.sin(7 * t), -108)], 12), 9, INK)
    sh.dot(two, 25, INK)
    for m in (-1, 1):
        sh.dot(X(10 * m, 3), 9, YELLOW)
        sh.dot(X(10 * m, 3), 5, INK, 1, 0.4, np.angle(up))
    sh.fill(oval(X(0, -12), 5, 7), RED)


def _cauldron(sh, two, up, t, r=30):
    X = lambda x, y: two + r / 30 * up * (y - 1j * x)
    sh.line(X(0, 0) + r * 1.0 * up * np.exp(1j * np.linspace(-1.4, 1.4, 14)), 5, INK)
    sh.fill([X(-34, 8), X(34, 8), X(30, -26), X(14, -44), X(-14, -44), X(-30, -26)], INK, 1, INK, 6)
    sh.dot(X(0, 8), 33 * r / 30, GREEN, 1, 0.3, np.angle(up) - np.pi / 2, INK, 5)
    for j in range(5):
        u = (1.4 * t + 0.2 * j) % 1
        d = X((-1) ** j * 13, 10) + 60 * np.sin(4 * j) * u + 1j * (130 * u - 260 * u * u)
        sh.dot(d, 9 * (1 - 0.6 * u), GREEN, 1, 1, 0, INK, 3)


def _bat(sh, q, t, k, r=1.0):
    w = 26 * np.sin(15 * t + k)
    for m in (-1, 1):
        z = [q, q + m * 34 + (24 + w) * 1j, q + m * 78 + (10 + 1.4 * w) * 1j]
        z += [q + m * 60 + (-8 + w) * 1j, q + m * 40 + (-6 + 0.6 * w) * 1j, q + m * 20 - 16j]
        sh.fill(q + r * (np.array(z) - q), INK)
        sh.fill([q + 5 * m + 10j, q + 14 * m + 32j, q + 18 * m + 8j], INK)
    sh.dot(q, 20 * r, INK)
    for m in (-1, 1):
        sh.dot(q + 7 * m + 4j, 5, YELLOW)


def _ghost(sh, q, t, k):
    a = np.linspace(0, np.pi, 14)
    top = q + 12j + 29 * np.cos(a) + 33j * np.sin(a)
    x = np.linspace(-29, 29, 13)
    hem = q + x - 1j * (34 + 8 * np.sin(0.45 * x + 9 * t + k))
    sh.fill([*top, *hem], CREAM, 1, INK, 5)
    for m in (-1, 1):
        sh.dot(q + 10 * m + 16j, 5, INK, 1, 1.4)
    sh.dot(q - 1j, 7, INK, 1, 1.3)


def _pumpkin(sh, q, r, t):
    for d in (-0.55, 0.55, 0):
        sh.fill(oval(q + d * r, 0.6 * r, 0.85 * r), ORANGE, 1, INK, 4)
    sh.line([q + 0.8j * r, q + 0.15 * r + 1.15j * r], 7, GREEN)
    for m in (-1, 1):
        sh.fill(
            [q + r * (0.35 * m - 0.2), q + r * (0.35 * m + 0.2), q + r * (0.35 * m + 0.35j)], INK
        )
    sh.fill([q - 0.5 * r - 0.2j * r, q + 0.5 * r - 0.2j * r, q - 0.55j * r], INK)


def _judge(sh, q, t, wind):
    skin = col("#eeb28c")
    arm = q + 118 + 1j * (60 + 24 * np.sin(11 * t))
    sh.fill(
        [q - 105 - 230j, q - 88 - 40j, q - 40 - 5j, q + 40 - 5j, q + 88 - 40j, q + 105 - 230j],
        RED,
        1,
        INK,
        7,
    )
    sh.line([q + 66 - 50j, arm], 40, INK)
    sh.line([q + 66 - 50j, arm], 28, RED)
    sh.dot(arm, 18, skin, 1, 1, 0, INK, 5)
    sh.line([arm, arm + 40 + 34j], 13, INK)
    sh.fill(
        [arm + 22 + 58j, arm + 60 + 14j, arm + 84 + 34j, arm + 46 + 78j], col("#a86a32"), 1, INK, 5
    )
    wig = wind * (14 * np.sin(19 * t) + 125j)
    for m in (-1, 1):  # his wig
        for k in range(5):
            sh.dot(q + wig + m * (60 + 3 * k) + 1j * (88 - 27 * k), 21, CREAM, 1, 1, 0, INK, 4)
    sh.dot(q + 52j, 58, skin, 1, 1.05, 0, INK, 6)
    for k in range(5):
        sh.dot(
            q + wig - 46 + 23 * k + 1j * (103 + 9 * np.sin(np.pi * k / 4)),
            21,
            CREAM,
            1,
            1,
            0,
            INK,
            4,
        )
    for m in (-1, 1):
        sh.dot(q + 21 * m + 60j, 12, CREAM, 1, 1, 0, INK, 3)
        sh.dot(q + 21 * m + 4 + 63j, 5, INK)
        sh.line([q + 36 * m + 84j, q + 9 * m + 72j], 8, INK)
    sh.dot(q + 44j, 11, col("#dd8a72"), 1, 0.9, 0, INK, 3)
    sh.dot(q + 21j, 16, INK, 1, 0.55 + 0.4 * abs(np.sin(11 * t)) + 0.5 * wind)


def paint(sh, st, f, t):
    s = st.s
    done = (st.age[0][f] - START) * SLICES
    for k in range(max(0, int(done) - SLICES + 1), int(done) + 1):  # equal areas in equal times
        z = _orbit(0, START + np.linspace(k, min(k + 1, done), 16) / SLICES)
        sh.fill([SUN, *z], (PURPLE, CREAM)[k % 2], 0.62, INK, 4)
    _sun(sh, t)
    for joints, up, k in bobs(st, f):  # lanterns
        sh.line(joints, 5, INK)
        _pumpkin(sh, joints[1], 21, t)
        _pumpkin(sh, joints[2], 33, t)
    hang = st.hang[:, f]
    for k in range(3, hang.shape[1]):
        h, one, two = hang[:, k]
        sh.line(helix(h, one, 4, 8), 5, INK)
        sh.line([one, two], 5, INK)
        up = (one - two) / abs(one - two)
        what, q = ORBITS[k - 2][3], st.path[k - 2][f]
        (_cauldron(sh, two, up, t + k, 21) if k % 2 else _pumpkin(sh, two, 24, t))
        sh.dot(one, 9, YELLOW, 1, 1, 0, INK, 3)
        if what == "bat":
            _bat(sh, q, t, k)
        elif what == "ghost":
            _ghost(sh, q, t, k)
        else:
            _pumpkin(sh, q, 36, t)
    q = st.path[0][f]
    for k in range(14):  # dust of what is swept
        g = max(0, f - 2 - 2 * k)
        d = st.path[0][g] - 150 * np.exp(1j * st.way[g]) + 30 * np.sin(3 * k) + 22j * np.cos(5 * k)
        sh.dot(d, 5 + 0.9 * k, CREAM, 0.75 * (1 - k / 14), 1, 0, INK, 2)
    for k in range(3):
        h, one, two = hang[:, k]
        sh.line(helix(h, one, 5, 9), 6, INK)
        sh.line([one, two], 6, INK)
        sh.dot(one, 10, YELLOW, 1, 1, 0, INK, 3)
        up = (one - two) / abs(one - two)
        if k == 1:
            _cauldron(sh, two, up, t)
        elif k == 0:
            _cat(sh, two, up, t)
        else:
            _pumpkin(sh, two, 31, t)
    _witch(sh, q, st.way[f], t)
    judge, hero = st.Z(st.node[s.judge, f]), st.Z(st.node[s.hero, f])
    d = abs(st.path[0][max(0, f - 5) : f + 1] - judge - 60j).min()
    _judge(sh, judge, t, float(np.exp(-((d / 260) ** 2))))  # she takes his wig along, nearly
    look = (q - hero) / abs(q - hero)
    _sit(sh, st, hero, 108, 0.07 * np.sin(2.1 * t), t, look, True)


def finish():
    x, y = _COLS, _ROWS
    edge = np.minimum(np.minimum(x, W - 1 - x), np.minimum(y, W - 1 - y))
    grain = 1 + 0.03 * noise(6, 0.9) + 0.02 * noise(7, 14)
    paper = np.clip((edge < 20) + 0.8 * np.clip(noise(8, 1.2) - 2.1, 0, 1), 0, 1)[..., None]
    line = ((edge >= 26) & (edge < 31))[..., None]

    def go(im):
        v = im.astype(np.float32) / 255 * grain[..., None]
        v = v + (CREAM - v) * paper
        return _byte(np.where(line, INK, v))

    return go
