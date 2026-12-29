"""Black holes have no hair, said the theorem. Then Hawking, Perry and he found that they do have some, very
soft. A bald hole sits down in his salon; one drop of tonic too many, and springs shoot out of the horizon
and carry off the lamp, the comb, the other customers and the barber. In the end everybody has a new
hairdo, he too. A Polish poster: flat gouache, blunt scissors, every outline drawn twice."""

import numpy as np

from artists import Sheet, bobs, helix, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

BLACK, PAPER, RED, ROSE, OCHRE, SEA, NIGHT = (
    col(c) for c in ("#141216", "#f3e8d2", "#e0382c", "#f29a96", "#f2a81d", "#1d7f86", "#1b2360")
)
TONIC, BURST, WIND, DONE = 1.9, 2.7, 9.6, 12.0
LOCKS, R = 15, 1.62
HAIR = (OCHRE, PAPER, ROSE, RED)
CARRY = {1: "comb", 4: "lamp", 6: "bald", 9: "scissors", 12: "dryer", 13: "bald"}  # lock -> loot


def motion(rng):
    s = Scene(g=3.0, d=0.006, half=5.4)
    s.hole = s.node((0.35, -0.55), 0.6, 5.0)
    _home(s, s.hole, 24)
    s.vel[s.hole] = (rng.uniform(1.6, 2.2) * rng.choice((-1, 1)), 1.6)
    s.locks = []
    for k, a in enumerate(np.linspace(-0.35, np.pi + 0.35, LOCKS)):
        u = np.array((np.cos(a), np.sin(a)))
        row, last = [], s.hole
        far = 3.2 if k % 2 else 2.5
        for j in range(1, 4):  # a lock is a chain of three springs, and cracks like a whip
            q = s.node(np.array(s.pts[s.hole]) + (R + far * j / 3) * u, 0.12, 0.12)
            s.edge(last, q, (9, 6, 5)[j - 1], "lock")
            _home(s, q, 0.55)
            s.vel[q] = tuple(rng.uniform(-1.6, 1.6, 2) * j)
            row.append(q)
            last = q
        s.locks.append(row)
    for a, b in zip(s.locks[::3], s.locks[2::3]):  # tangled, of course
        s.edge(a[1], b[2], 2.5, "hide")
    s.barber = s.node((-3.6, 1.7), 0.3, 0.7)  # what the barber hangs on, once he hangs
    s.edge(s.locks[-3][2], s.barber, 6, "hide")
    _home(s, s.barber, 1.6)
    s.vel[s.barber] = (rng.uniform(1.5, 2.5), rng.uniform(-2, 2))
    s.pendulum(s.barber, 0.72, rng.uniform(1.0, 1.8) * rng.choice((-1, 1)), (0.2, 0.34), 3)
    top = s.node((4.6, 5.5), 0.1)
    s.drive[top] = _sway(rng, 0.12, 0.05, 0.5, 0.9)
    s.pendulum(top, 0.7, rng.uniform(1.2, 2.2) * rng.choice((-1, 1)), (0.12, 0.24), 3)
    return s


def ground(st):
    r = np.random.default_rng(7)
    sh = Sheet(_byte(SEA * np.ones((W, W, 3))))
    for k in range(7):  # painted by hand, and in a hurry
        z = np.linspace(90 + 165 * k + 240j, 60 + 165 * k + 1100j, 40) + r.normal(0, 3, 40)
        sh.tape(z, 46 + 7 * np.sin(np.arange(40) * 0.7 + k), col("#17707a"))
    for i in range(13):  # tiles, black and cream, laid by the barber himself
        for j in range(3):
            q = 98 * i - 40 + 1j * (178 - 92 * j) + (12 * j + 9j * np.sin(i))
            box = [q, q + 98, q + 98 + 92j, q + 92j]
            sh.fill(_rough(box, i + 9 * j, 2), BLACK if (i + j) % 2 else PAPER)
    x = np.linspace(-10, W + 10, 40)
    sh.line(x + 1j * (274 + r.normal(0, 3, 40)), 15, OCHRE)
    sh.line(x + 1j * (264 + r.normal(0, 2, 40)), 7, BLACK)
    im = sh.image.astype(np.float32) / 255
    dry = 0.6 * np.repeat(noise(11, 1.1)[:, :1], W, 1) + 0.4 * noise(12, 1.2)
    return _byte(im * (1 + 0.03 * dry)[..., None])


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _rough(z, seed, a=3.0):
    """The edge of a brush, or of blunt scissors."""
    z = np.asarray(z, complex)
    r = np.random.default_rng(seed)
    n = len(z)
    k = np.arange(n) / n * 2 * np.pi
    w = sum(
        r.normal() * np.exp(1j * r.uniform(0, 6)) * np.sin(j * k + r.uniform(0, 6))
        for j in (5, 9, 14)
    )
    return z + a * w


def _hand(sh, words, q, size, c, seed, rot=0.0, step=0):
    """Capitals from a loaded brush."""
    r = np.random.default_rng(seed)
    x = 0.0
    wide = {"I": 0.35, " ": 0.55, "!": 0.35, "M": 1.12, "W": 1.15}
    total = sum(wide.get(ch, 0.92) for ch in words) - 0.2
    e = size * np.exp(1j * rot)
    for ch in words:
        for part in _GLYPH.get(ch, "").split("|"):
            if not part:
                continue
            p = np.array([complex(*map(float, v.split(","))) for v in part.split()])
            p = p + 0.035 * (r.normal(size=len(p)) + 1j * r.normal(size=len(p)))
            z = q + e * (x - total / 2 + p.real + 1j * p.imag)
            z = (
                np.concatenate([np.linspace(a, b, 9) for a, b in zip(z, z[1:])])
                if len(z) > 1
                else z
            )
            sh.tape(
                z, 0.19 * size * (1 + 0.25 * np.sin(np.linspace(0, 5, len(z)) + r.uniform(0, 6))), c
            )
            for g in (z[0], z[-1]):
                sh.dot(g, 0.085 * size, c)
        x += wide.get(ch, 0.92)


_GLYPH = {
    "N": "0,0 0,1 .65,0 .65,1",
    "O": ".35,1 .05,.75 .05,.25 .35,0 .65,.25 .65,.75 .35,1",
    "H": "0,0 0,1|.65,0 .65,1|0,.5 .65,.5",
    "A": "0,0 .35,1 .7,0|.15,.35 .55,.35",
    "I": ".08,0 .08,1",
    "R": "0,0 0,1 .55,.95 .6,.65 .5,.5 0,.48|.25,.48 .65,0",
    "S": ".62,.85 .35,1 .05,.8 .15,.58 .55,.42 .62,.2 .35,0 .02,.15",
    "F": "0,0 0,1 .62,1|0,.52 .5,.52",
    "T": "0,1 .7,1|.35,1 .35,0",
    "E": ".6,1 0,1 0,0 .62,0|0,.52 .48,.52",
    "X": "0,0 .65,1|0,1 .65,0",
    "!": ".1,1 .1,.35|.1,.08 .1,.0",
    "L": "0,1 0,0 .6,0",
    "U": "0,1 0,.2 .3,0 .6,.2 .6,1",
    "M": "0,0 .05,1 .42,.35 .8,1 .85,0",
}


def _twice(sh, z, c, k=1.0, second=OCHRE, w=11):
    """A flat shape with two contours, neither of them careful."""
    z = np.asarray(z, complex)
    sh.line(np.append(z, z[0]) + (4 - 4j) * k, (w + 15) * k, second)
    sh.fill(z, c, 1, BLACK, w * k)


def _bald(sh, q, r, t, seed, grown, gaze):
    """A smaller customer."""
    for i in range(11):
        if grown > 0.02:
            a = np.pi * (0.02 + 0.096 * i) + 0.14 * np.sin(5 * t + i)
            d = np.exp(1j * a)
            z = helix(q + 0.9 * r * d, q + r * d * (1 + 1.1 * grown), 5, 0.17 * r)
            sh.line(z, 0.24 * r, BLACK)
            sh.line(z, 0.12 * r, HAIR[(i + seed) % 4])
    _twice(sh, _rough(oval(q, r, r, n=50), seed, 1.6), NIGHT, r / 70, OCHRE)
    sh.dot(q + 0.05j * r, 0.46 * r, PAPER)
    sh.dot(q + 0.05j * r + 0.2 * r * gaze, 0.23 * r, BLACK)


def _scissors(sh, z, up, t, k=1.0):
    snap = 0.34 + 0.30 * np.sin(13 * t)
    for m in (-1, 1):
        X = lambda x, y: z + 74 * k * up * np.exp(1j * m * snap) * (y - 1j * x)
        sh.line([X(0.1 * m, 0.1), X(0.45 * m, 0.7)], 24 * k, BLACK)
        _twice(sh, [X(-0.18 * m, 0.2), X(0.24 * m, 0.0), X(0.04 * m, -2.0)], PAPER, 0.8 * k, RED)
        sh.ring(X(0.45 * m, 1.0), 25 * k, 20 * k, BLACK)
        sh.ring(X(0.45 * m, 1.0), 25 * k, 9 * k, RED)
    sh.dot(z, 9 * k, OCHRE, edge=BLACK, w=5 * k)


def _loot(sh, what, q, e, t, k, wind):
    X = lambda x, y: q + 56 * e * complex(x, y)
    if what == "comb":
        for j in range(7):
            sh.line([X(-1.2 + 0.4 * j, 0), X(-1.2 + 0.4 * j, -0.95)], 12, BLACK)
        _twice(
            sh,
            _rough([X(-1.5, 0.45), X(1.5, 0.45), X(1.5, -0.1), X(-1.5, -0.1)], 51, 1),
            RED,
            0.9,
            PAPER,
        )
    elif what == "lamp":
        _twice(sh, oval(X(0, -0.6), 40, 40), PAPER, 0.8, RED)
        _twice(
            sh,
            curve(
                [
                    X(-1.4, -0.7),
                    X(-0.7, 0.5),
                    X(0, 0.8),
                    X(0.7, 0.5),
                    X(1.4, -0.7),
                    X(0, -0.45),
                    X(-1.4, -0.7),
                ],
                40,
            ),
            OCHRE,
            0.9,
            RED,
        )
    elif what == "dryer":
        _twice(
            sh,
            _rough([X(-0.3, -0.2), X(0.35, -0.2), X(0.2, -1.6), X(-0.25, -1.6)], 3, 1),
            BLACK,
            0.8,
            OCHRE,
        )
        body = curve(
            [
                X(-0.9, 0.2),
                X(-0.5, 0.9),
                X(0.4, 0.8),
                X(1.7, 0.6),
                X(1.7, -0.05),
                X(0.4, -0.3),
                X(-0.5, -0.4),
                X(-0.9, 0.2),
            ],
            40,
        )
        _twice(sh, body, ROSE, 0.9, PAPER)
        sh.dot(X(-0.2, 0.25), 15, RED, edge=BLACK, w=6)
        for j in range(4):
            u = (2.3 * t + j / 4) % 1
            y = np.linspace(-0.5, 0.5, 12) * (0.6 + u)
            z = np.array([X(2.0 + 1.6 * u + 0.12 * np.sin(9 * v + 9 * t), 0.28 + v) for v in y])
            sh.line(z, 8, PAPER, 1 - u)
    elif what == "scissors":
        _scissors(sh, q, 1j * e, t, 0.8)
    else:
        _bald(sh, q, 46, t, k, wind, np.exp(1j * (4 * t + k)))


def _barber(sh, X, k, t, look, wow, soft, arms, hat):
    """Square chin, dark mop, thick eyebrows, half a smile: cut out like everything else here."""
    P = lambda *v: [X(*p) for p in v]
    B = lambda pts, seed, n=60, a=1.6: _rough(curve([X(*p) for p in pts], n), seed, a * k)
    for end, way in arms:  # arms made of one stroke
        a = X(1.05 * way, -1.75)
        mid = (a + end) / 2 + 60j * k * np.sin(3 * t + way) - 30j * k
        z = curve([a, mid, end], 24)
        sh.line(z, 62 * k, OCHRE)
        sh.line(z, 48 * k, BLACK)
        sh.dot(end, 27 * k, PAPER, edge=BLACK, w=9 * k)
    coat = [
        (-1.25, -3.1),
        (-1.35, -1.9),
        (-0.8, -1.35),
        (0, -1.2),
        (0.8, -1.35),
        (1.35, -1.9),
        (1.25, -3.1),
    ]
    _twice(sh, np.append(B(coat, 5), X(0, -3.2)), RED, k, OCHRE)
    _twice(sh, P((-0.45, -1.2), (0.45, -1.2), (0.0, -2.0)), PAPER, 0.7 * k, BLACK)
    for y in (-2.2, -2.7):
        sh.dot(X(0.05, y), 9 * k, BLACK)
    for m in (-1, 1):
        _twice(sh, oval(X(0.93 * m, -0.05), 20 * k, 30 * k), PAPER, 0.8 * k, OCHRE)
    face = [
        (-0.86, 0.55),
        (-0.92, -0.10),
        (-0.86, -0.66),
        (-0.52, -1.12),
        (0, -1.22),
        (0.52, -1.12),
        (0.86, -0.66),
        (0.92, -0.10),
        (0.86, 0.55),
        (0.3, 0.98),
        (-0.3, 0.98),
        (-0.86, 0.55),
    ]
    _twice(sh, B(face, 6), PAPER, k, OCHRE)
    for m in (-1, 1):
        sh.fill(
            B(
                [
                    (0.36 * m, -0.38),
                    (0.62 * m, -0.24),
                    (0.80 * m, -0.44),
                    (0.62 * m, -0.72),
                    (0.36 * m, -0.38),
                ],
                8 + m,
                24,
            ),
            ROSE,
        )
    if soft < 0.98:
        mop = [
            (-0.98, 0.10),
            (-1.12, 0.70),
            (-0.96, 1.16),
            (-0.62, 1.52),
            (-0.40, 1.36),
            (-0.10, 1.72),
            (0.12, 1.42),
            (0.50, 1.60),
            (0.70, 1.26),
            (1.08, 1.12),
            (1.06, 0.62),
            (0.98, 0.10),
            (0.78, 0.46),
            (0.60, 0.72),
            (0.30, 0.58),
            (0.05, 0.82),
            (-0.28, 0.60),
            (-0.52, 0.80),
            (-0.78, 0.44),
            (-0.98, 0.10),
        ]
        z = B(mop, 9, 120, 1.0)
        sh.line(z + (4 - 4j) * k, 18 * k, OCHRE)
        sh.fill(z, BLACK)
        for x in (-0.55, -0.05, 0.45):
            sh.tape(
                curve(P((x, 0.92), (x + 0.10, 1.22), (x + 0.34, 1.36)), 12),
                9 * k * np.sin(np.linspace(0.2, 2.9, 12)),
                RED,
            )
    if soft > 0.02:  # what he sells he now wears himself
        for i in range(13):
            a = np.pi * (-0.02 + 0.087 * i)
            d = np.exp(1j * (a + 0.10 * np.sin(6 * t + 2 * i)))
            z = helix(
                X(0.86 * d.real, 0.25 + 0.72 * d.imag),
                X((1.0 + 1.0 * soft) * d.real, 0.25 + (0.9 + 1.25 * soft) * d.imag),
                6,
                13 * k,
            )
            sh.line(z, 18 * k, BLACK)
            sh.line(z, 9 * k, HAIR[i % 4])
    for m in (-1, 1):
        q = X(0.38 * m, 0.06)
        big = 1 + 0.45 * wow
        sh.dot(q, 21 * k * big, PAPER, 1, 0.85, 0, BLACK, 7 * k)
        sh.dot(q + 8 * k * look, 9 * k, BLACK)
        lift = 0.18 * wow
        sh.fill(
            B(
                [
                    (0.12 * m, 0.34 + lift),
                    (0.44 * m, 0.52 + lift),
                    (0.76 * m, 0.34 + lift),
                    (0.44 * m, 0.38 + lift),
                    (0.12 * m, 0.34 + lift),
                ],
                12 + m,
                24,
                1.0,
            ),
            BLACK,
        )
    sh.line(curve(P((0.06, 0.18), (0.16, -0.26), (0.02, -0.34), (-0.12, -0.26)), 18), 9 * k, BLACK)
    if wow > 0.3:
        _twice(sh, oval(X(0.02, -0.74), 25 * k, (12 + 17 * wow) * k), BLACK, 0.5 * k, RED)
        sh.fill(P((-0.13, -0.60), (0.17, -0.60), (0.15, -0.68), (-0.11, -0.68)), PAPER)
    else:  # half a smile
        sh.tape(
            curve(P((-0.34, -0.72), (0.05, -0.80), (0.42, -0.58)), 16),
            14 * k * np.sin(np.linspace(0.6, 2.9, 16)),
            RED,
        )
        sh.line(curve(P((-0.34, -0.70), (0.05, -0.77), (0.44, -0.55)), 14), 6 * k, BLACK)
    if hat:
        _twice(sh, P((-0.34, 1.45), (0.42, 1.40), (0.12, 2.35)), OCHRE, 0.8 * k, RED)
        sh.dot(X(0.12, 2.38), 14 * k, PAPER, edge=BLACK, w=7 * k)


def paint(sh, st, f, t):
    s = st.s
    boil = (f // 4) % 3  # the paint is alive, but not nervous
    c = st.Z(st.node[s.hole, f])
    r = 100 * R
    since = max(0.0, t - BURST)
    grow = 0.0 if t < BURST else 1 - np.exp(-3.2 * since) * np.cos(8 * since)
    swell = 1 - 0.45 * _ease((t - DONE) / 0.5)
    wind = _ease((t - WIND) / 0.5) * (1 - _ease((t - DONE) / 0.35))
    neat = _ease((t - DONE) / 0.45) * (
        1 + 0.25 * np.exp(-3 * max(0, t - DONE)) * np.sin(14 * (t - DONE))
    )
    up = _ease((t - BURST - 0.7) / 0.5) * (1 - _ease((t - DONE) / 0.5))  # the barber is in the air
    shake = 9 * np.exp(-1.2 * since) * (t > BURST) * (np.sin(47 * t) + 1j * np.sin(39 * t))
    c = c + shake
    # two barber's poles
    for x in (58, 1022):
        sh.fill(_rough([x - 40 + 250j, x + 40 + 250j, x + 40 + 850j, x - 40 + 850j], 3, 2), PAPER)
        for j in range(-1, 9):
            y = 250 + 84 * j + (150 + 260 * wind) * t % 84
            z = np.array(
                [
                    x - 40 + 1j * y,
                    x + 40 + 1j * (y + 50),
                    x + 40 + 1j * (y + 82),
                    x - 40 + 1j * (y + 32),
                ]
            )
            z = z.real + 1j * np.clip(z.imag, 250, 850)
            sh.fill(z, (RED, NIGHT)[j % 2])
        z = [x - 40 + 250j, x + 40 + 250j, x + 40 + 850j, x - 40 + 850j]
        sh.line([*z, z[0]], 11, BLACK)
        for y in (250, 850):
            _twice(sh, oval(x + 1j * y, 50, 22), OCHRE, 1, RED)
    # the chair on its spring
    base = c.real + 60j
    coil = helix(c - 200j, base + 20j, 5, 40)
    sh.line(coil, 32, BLACK)
    sh.line(coil, 14, OCHRE)
    _twice(
        sh,
        _rough([base - 150 - 14j, base - 100 + 36j, base + 100 + 36j, base + 150 - 14j], 41, 2),
        RED,
        1,
    )
    seat = curve(
        [
            c - 185 - 70j,
            c - 200 - 190j,
            c - 60 - 232j,
            c + 60 - 232j,
            c + 200 - 190j,
            c + 185 - 70j,
        ],
        50,
    )
    _twice(sh, _rough(seat, 40, 3), RED, 1.1)
    # hair
    for k, row in enumerate(s.locks):
        if grow < 0.02:
            break
        nodes = [st.Z(st.node[n, f]) for n in row]
        d0 = nodes[0] - c
        d0 /= abs(d0)
        root = c + 0.92 * r * d0
        pts = [root]
        for j, z in enumerate(nodes):
            v = root + (z - root) * grow * swell
            v = v + wind * (j + 1) * (74 + 24 * np.sin(11 * t + k + j) + 26j * np.sin(9 * t + k))
            a = np.pi * (1.02 - k * 1.04 / (LOCKS - 1))  # at last: every lock a proper curl
            sit = c + (r + 58 * (j + 1)) * np.exp(1j * (a + 0.16 * (j + 1) * (1 if k % 2 else -1)))
            pts.append(v + (sit - v) * min(neat, 1.15))
        ink = HAIR[k % 4]
        z = curve(pts, 60)
        d = np.gradient(z)
        long = np.concatenate([[0], np.cumsum(abs(np.diff(z)))])
        th = 2 * np.pi * np.linspace(0, 15, 420)
        u = np.linspace(0, long[-1], 420)
        mid = np.interp(u, long, z.real) + 1j * np.interp(u, long, z.imag)
        e = np.interp(u, long, d.real) + 1j * np.interp(u, long, d.imag)
        e /= abs(e) + 1e-6
        amp = 21 * np.clip(np.linspace(0, 12, 420), 0, 1) * min(1, grow)
        wire = mid + e * amp * (0.45 * np.cos(th) + 1j * np.sin(th))
        sh.line(wire, 19, BLACK)
        sh.line(wire, 9.5, ink)
        if k in CARRY and t > BURST + 0.35 + 0.1 * k and neat < 0.5:
            e1 = pts[-1] - pts[-2]
            e1 = e1 / (abs(e1) + 1e-6)
            _loot(
                sh,
                CARRY[k],
                pts[-1],
                e1 if CARRY[k] != "dryer" else np.exp(0.5j * np.sin(3 * t)),
                t,
                k,
                _ease((t - 7) / 1),
            )
    if t > 5.2:  # what he does cut off jumps about on the floor
        for k in range(14):
            u = t - 5.2 - 0.33 * k
            if u < 0 or neat > 0.9:
                continue
            x = 250 + (173 * k) % 640 + 60 * u * (1 if k % 2 else -1)
            y = 95 + 24 * (k % 4) + 230 * abs(np.cos(4.2 * u)) * np.exp(-0.5 * u)
            e = np.exp(1j * (5 * u + k)) * 44
            z = helix(x + 1j * y - e, x + 1j * y + e, 5, 15)
            sh.line(z, 17, BLACK)
            sh.line(z, 8.5, HAIR[k % 4])
    # the customer
    glow = _rough(oval(c, 1.13 * r, 1.13 * r, n=90), boil + 7, 3)
    sh.fill(glow, OCHRE, 1, RED, 9)
    sh.fill(_rough(oval(c, r, r, n=90), boil, 2.5), NIGHT, 1, BLACK, 9)
    q = np.random.default_rng(12)
    for i in range(40):  # it has swallowed a sky
        z = c + 0.92 * r * np.sqrt(q.uniform()) * np.exp(1j * (q.uniform(0, 6.3) + 0.5 * t))
        sh.dot(z, q.uniform(2, 5), PAPER, 0.55 + 0.4 * np.sin(3 * t + i))
    if grow < 0.05:  # polished
        a = np.linspace(1.9, 2.7, 16)
        sh.tape(c + 0.82 * r * np.exp(1j * a), 19 * np.sin(np.linspace(0.1, 3.0, 16)), PAPER)
    sad = 1 - _ease((t - BURST) / 0.3)
    wow = np.exp(-(((t - 3.1) / 0.7) ** 2)) + wind * 0.5
    eye = c + 0.10j * r  # one is enough
    man = st.Z(st.J[s.barber][:, f])
    if neat > 0.4 and t < DONE + 1.0 or t % 4.1 < 0.12:
        sh.line(eye + 0.36 * r * np.exp(1j * np.linspace(3.5, 5.9, 20)), 13, PAPER)
    else:
        g = 0.42 * r * (1 + 0.22 * wow)
        sh.fill(_rough(oval(eye, g, g, n=60), 3, 2), PAPER)
        gaze = (
            (man[1] - eye) / abs(man[1] - eye)
            if up > 0.5
            else np.exp(1j * (2.4 + 0.5 * np.sin(2 * t)))
        )
        iris = eye + 0.20 * r * gaze
        sh.dot(iris, 0.23 * r, RED if wow > 0.6 else SEA)
        sh.dot(iris, 0.12 * r * (1 + 0.5 * wow), BLACK)
        sh.dot(iris + 0.05 * r * (1 + 1j), 0.035 * r, PAPER)
        if sad > 0.4:  # the lid droops
            sh.fill(eye + 0.45 * r * np.exp(1j * np.linspace(0.35, np.pi - 0.35, 20)), NIGHT)
            u = (0.6 * t) % 1
            sh.dot(eye + r * (0.24 - 0.40j - 0.35j * u), 10, SEA, 1, 1.4)
        if neat > 0.5:
            for j in range(5):  # lashes, no less
                a = np.pi / 2 + 0.33 * (j - 2)
                sh.line(eye + r * np.array([0.44, 0.60]) * np.exp(1j * a), 10, PAPER)
    x = np.linspace(-1, 1, 24)
    bend = 0.18 * (1 - 2 * sad)
    sh.line(
        c
        + r * (0.30 * x + 1j * (bend * (x * x - 0.5) - 0.56 + 0.03 * wow * np.sin(9 * x + 20 * t))),
        11,
        PAPER,
    )
    # the towel
    T = lambda *v: [c + r * complex(*p) for p in v]
    towel = T(
        (-0.80, -0.62),
        (-0.4, -0.82),
        (0, -0.88),
        (0.4, -0.82),
        (0.80, -0.62),
        (0.96, -0.94),
        (0.5, -1.32),
        (0, -1.40),
        (-0.5, -1.32),
        (-0.96, -0.94),
        (-0.80, -0.62),
    )
    _twice(sh, _rough(curve(towel, 70), 42, 3), PAPER, 0.9, ROSE)
    # the lettering, before the barber flies through it
    y = 948
    if t < BURST + 0.3:
        _hand(sh, "NO", 330 + 1j * y, 96, PAPER, 60 + boil)
    else:  # knocked down
        u = t - BURST - 0.3
        for ch, x, w in (("N", 285, 1), ("O", 372, -1)):
            q = x + 1j * y - 130j * u + 160j * u - 420j * u * u + 130 * w * u * -1
            if q.imag > -120:
                _hand(sh, ch, q, 96, PAPER, 60 + boil, 3.0 * u * w)
        k = _ease((t - BURST - 0.6) / 0.25)
        if k > 0:
            _hand(
                sh,
                "SOFT",
                318 + 1j * (y + 9 * np.sin(5 * t)),
                90 * k,
                OCHRE,
                80 + boil,
                0.05 * np.sin(4 * t),
            )
    _hand(sh, "HAIR", 660 + 1j * (y - 7 * np.sin(5 * t) * (t > BURST)), 96, PAPER, 70 + boil)
    # lamp on its own cord
    for joints, d, k in bobs(st, f):
        if k == 1:
            sh.line(joints, 9, BLACK)
            _scissors(sh, joints[-1], d, t, 0.85)
    # the barber: on his feet, in the air, on his feet again
    stand = 208 + 330j + 10j * abs(np.sin(4 * t)) * (1 + 2 * (t > DONE))
    air = complex(np.clip(man[2].real, 170, 900), np.clip(man[2].imag - 60, 330, 800))
    q = stand + (air - stand) * up
    d = man[2] - man[1]
    rot = np.exp(1j * up * (np.angle(d) + np.pi / 2)) * np.exp(0.08j * np.sin(3 * t))
    k = 1.0 - 0.14 * up
    X = lambda x, y: q + 100 * k * rot * complex(x, y)
    if up > 0.02:  # one lock has him by the collar
        lock = [st.Z(st.node[n, f]) for n in s.locks[-3]]
        z = helix(lock[2], X(0, 1.1), 9, 17)
        sh.line(z, 19, BLACK)
        sh.line(z, 9.5, HAIR[(LOCKS - 3) % 4])
    look = (c - q) / abs(c - q)
    pour = _ease((t - 0.9) / 0.5) * (1 - _ease((t - BURST) / 0.3))
    if up > 0.3:
        ends = [
            (X(1.9 + 0.3 * np.sin(9 * t), -0.6 + 0.7 * np.sin(11 * t)), 1),
            (X(-1.9, -0.5 + 0.7 * np.cos(10 * t)), -1),
        ]
    else:
        a = X(1.7, -1.9)
        b = c - 70 + 1j * (r + 120)
        ends = [(a + (b - a) * pour + 26j * (1 - pour) * np.sin(6 * t), 1)]
    fear = max(up * (0.6 + 0.4 * np.sin(5 * t)), wow * (t > BURST) * (t < 5))
    soft = _ease((t - DONE - 0.4) / 0.4)
    _barber(sh, X, k, t, look, fear, soft, ends, bool(st.hat) and t < BURST + 0.2)
    if st.hat and t >= BURST + 0.2:  # his hat has left already
        u = t - BURST - 0.2
        z = 220 + 210 * u + 1j * (560 + 520 * u - 330 * u * u)
        e = np.exp(-4j * u)
        if z.imag > -80:
            _twice(sh, [z + e * v for v in (-38, 38, 10 + 95j)], OCHRE, 0.8, RED)
    hand = ends[0][0]
    if up > 0.3:
        _scissors(sh, hand + 30 * rot, rot * np.exp(2.6j), t, 0.62)
    elif t < BURST + 0.4:
        tilt = -2.2 * _ease((t - 1.4) / 0.4)
        B = lambda x, y: hand + 46 * np.exp(1j * tilt) * complex(x, y + 0.4)
        bottle = [
            B(-0.7, -0.6),
            B(0.7, -0.6),
            B(0.7, 1.4),
            B(0.25, 1.9),
            B(0.25, 2.6),
            B(-0.25, 2.6),
            B(-0.25, 1.9),
            B(-0.7, 1.4),
        ]
        _twice(sh, _rough(bottle, 50, 1), ROSE, 0.9, OCHRE)
        sh.fill([B(-0.5, 0.0), B(0.5, 0.0), B(0.5, 1.0), B(-0.5, 1.0)], PAPER)
        sh.text("ε", B(0, 0.25), 50, BLACK, 1, tilt)
        for j in range(9):  # one drop would have been enough
            u = (t - TONIC + 0.1 - 0.09 * j) / 0.35
            if 0 < u < 1:
                g = B(0, 2.7)
                sh.dot(g + (c + 1j * r - g) * u + 60j * u * (1 - u), 13, ROSE, 1, 1.3, 0, BLACK, 5)


def finish():
    g = (1 + 0.035 * noise(8, 0.8) + 0.02 * noise(9, 4)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * g)
