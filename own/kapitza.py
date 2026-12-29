"""A pendulum on its head will stand if its support is shaken fast enough: Kapitza explained it. Rows of Cambridge dons, all
of them double pendulums, hang asleep over their benches; he turns the crank, the benches shake twenty-four
times a second, and they sit up one after another. Rutherford, whom he called the Crocodile, is
there as he is on the wall of the Mond Laboratory: carved into the brick, like everything else."""

import numpy as np
from scipy.ndimage import gaussian_filter

from artists import Sheet, curve, loop, noise, oval, _byte
from painting import W
from scenes.base import Scene
from scenes.techniques import _sway

g = lambda v: np.array([v, v, v], float)
BACK, LOW, HIGH, CUT = g(0.50), g(0.60), g(0.74), g(0.06)
ROWS = (850.0, 645.0, 440.0)
SEATS = 11
N = len(ROWS) * SEATS
L1, L2 = 66.0, 52.0
START, STOP = 3.0, 12.9
OMEGA, SHAKE = 2 * np.pi * 24, 0.034


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _dons(T, dice):
    """Double pendulums on a support that really shakes: 1200 steps a second, no averaging."""
    a = np.stack([dice.normal(0, 0.5, N), dice.normal(0, 0.7, N)])
    w = dice.normal(0, 1.5, (2, N))
    out, sub = np.zeros((T, 2, N)), 64
    h = 1 / 24 / sub
    l1, l2, m = 0.50, 0.40, 0.42
    wake = START + 0.4 + dice.permutation(N) / N * 3.6
    until, goal = np.zeros(N), np.zeros((2, N))
    way = np.where(np.arange(N) % 2, 1.0, -1.0)
    for f in range(T):
        out[f] = a
        t0 = f / 24
        on = np.clip((t0 - START) / 0.5, 0, 1) * (t0 < STOP)
        # whoever wakes pulls himself up for a second; what keeps him there is only the shaking
        up = (t0 > wake) & (t0 > until + 0.5) & (t0 < STOP - 1) & (np.cos(a).sum(0) > -1.2)
        until = np.where(up, t0 + 1.0, until)
        goal = np.where(up, (2 * np.round((a / np.pi + 0.4 * way - 1) / 2) + 1) * np.pi, goal)
        if f == int(24 * STOP):  # and off it goes
            w = w + dice.normal(0, 2.2, (2, N))
        pull = (t0 < until) & (t0 > wake) & (t0 < STOP)
        for i in range(sub):
            G = 9.0 - on * SHAKE * OMEGA**2 * np.cos(OMEGA * (t0 + i * h))
            s, c = np.sin(a[0] - a[1]), np.cos(a[0] - a[1])
            f1 = -m * l2 * w[1] ** 2 * s - G * np.sin(a[0])
            f2 = l1 * w[0] ** 2 * s - G * np.sin(a[1])
            det = 1 - m * c * c
            u = np.stack([(f1 - m * c * f2) / (l1 * det), (f2 - c * f1) / (l2 * det)])
            w = w + h * (u - 0.9 * w + pull * (70 * (goal - a) - 9 * w))
            a = a + h * w
    return out


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    st.a = _dons(T, dice)
    st.seat = np.array([92 + 89.6 * k + 1j * y for y in ROWS for k in range(SEATS)])
    t = np.arange(T) / 24
    on = np.clip((t - START) / 0.5, 0, 1) * (t < STOP)
    st.on = on
    st.jolt = on * 5 * np.where(np.arange(T) % 2, 1, -1)
    top = st.seat[None] + 1j * st.jolt[:, None]
    one = top - 1j * L1 * np.exp(1j * st.a[:, 0])
    st.joint = np.array([top, one, one - 1j * L2 * np.exp(1j * st.a[:, 1])])
    st.kind = dice.permutation(N)
    st.crank = np.cumsum(on) * 0.62
    sh = Sheet(_byte(np.ones((W, W, 3)) * BACK))
    sh.line([30 + 30j, 1050 + 30j, 1050 + 1050j, 30 + 1050j, 30 + 30j], 9, CUT)
    return sh.image


def _don(sh, st, f, t, k):
    a, b, c = st.joint[:, f, k]
    d = (b - a) / max(abs(b - a), 1e-6)
    e = (c - b) / max(abs(c - b), 1e-6)
    n, m = 1j * d, 1j * e
    kind = st.kind[k]
    awake = (e.imag > 0.6) and (d.imag > 0.5)
    # a gown with sleeves, the shoulders are at b
    sh.fill(
        loop(
            [
                a - 25 * n,
                a + 0.6 * (b - a) - 24 * n,
                b - 21 * n + 2 * d,
                b + 9 * d,
                b + 21 * n + 2 * d,
                a + 0.6 * (b - a) + 24 * n,
                a + 25 * n,
                a - 5 * d,
            ],
            40,
        ),
        HIGH if kind % 3 else LOW,
        1,
        CUT,
        5,
    )
    sh.line([a + 4 * d, b - 6 * d], 4, CUT)
    fall = -1j if not awake else 0.6j * np.sin(9 * t + kind) + 0.8
    for s in (-1, 1):
        hand = b + 19 * s * n - 4 * d + 26 * (fall if s > 0 else -np.conj(fall) if awake else fall)
        sh.line([b + 17 * s * n - 3 * d, hand], 13, CUT), sh.line(
            [b + 17 * s * n - 3 * d, hand], 6, HIGH
        )
    h = b + 0.62 * (c - b)
    sh.fill(oval(h, 18, 16, np.angle(e)), g(0.86), 1, CUT, 5)
    for s in (-1, 1):
        q = h + 7 * s * m + 1 * e
        if awake:
            sh.dot(q, 3.2, CUT)
        else:
            sh.line([q - 4 * m, q + 4 * m], 3.5, CUT)
        if kind % 4 == 1:
            sh.ring(q, 6, 2.5, CUT)
    if kind % 5 == 2:  # a beard
        sh.fill(
            loop(
                [
                    h - 13 * m - 3 * e,
                    h - 9 * m - 19 * e,
                    h + 9 * m - 19 * e,
                    h + 13 * m - 3 * e,
                    h - 7 * e,
                ],
                24,
            ),
            LOW,
            1,
            CUT,
            4,
        )
    else:
        sh.line([h - 5 * m - 8 * e, h + 5 * m - 8 * e], 3.5, CUT)
    hat = h + 15 * e
    sh.fill(
        [hat - 13 * m - 3 * e, hat + 13 * m - 3 * e, hat + 12 * m + 7 * e, hat - 12 * m + 7 * e],
        LOW,
        1,
        CUT,
        4,
    )
    sh.fill(
        [hat - 25 * m + 7 * e, hat + 25 * m + 7 * e, hat + 25 * m + 12 * e, hat - 25 * m + 12 * e],
        HIGH,
        1,
        CUT,
        4,
    )
    sh.line([hat + 20 * m + 9 * e, hat + 20 * m + 9 * e - 17j], 4, CUT)


def _crocodile(sh, t, on):
    q = 700 + 92j + 6j * on * np.sin(30 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    snap = (0.5 + 0.5 * np.sin(5 * t)) * (0.35 + 0.65 * on)
    x = np.linspace(0, 1, 40)
    tail = q + 90 + 270 * x + 1j * (10 + 170 * x**2 + 26 * x * np.sin(5 * t - 5 * x))
    sh.tape(tail, 92 * (1 - x) ** 0.8 + 6, CUT), sh.tape(tail, 80 * (1 - x) ** 0.8, HIGH)
    for i in range(4, 36, 4):
        n = 1j * (tail[i + 1] - tail[i]) / abs(tail[i + 1] - tail[i])
        r = 40 * (1 - x[i]) ** 0.8
        sh.fill([tail[i - 1] + r * n, tail[i] + (r + 19) * n, tail[i + 1] + r * n], HIGH, 1, CUT, 4)
        sh.line([tail[i] + 0.8 * r * n, tail[i] - 0.8 * r * n], 4, CUT)
    for s in (-80, 40):
        sh.line(P((s, -10), (s - 24, -48), (s - 48, -50)), 30, CUT), sh.line(
            P((s, -10), (s - 24, -48), (s - 48, -50)), 19, HIGH
        )
    sh.fill(
        loop(
            P(
                (-120, 10),
                (-100, 56),
                (0, 70),
                (100, 52),
                (120, 10),
                (100, -26),
                (0, -36),
                (-100, -26),
            ),
            60,
        ),
        HIGH,
        1,
        CUT,
        7,
    )
    for i in range(7):
        for j in range(3):
            sh.line(
                curve(
                    P(
                        (-86 + 28 * i, 40 - 24 * j),
                        (-76 + 28 * i, 30 - 24 * j),
                        (-64 + 28 * i, 40 - 24 * j),
                    ),
                    6,
                ),
                4,
                CUT,
            )
    J = q - 110 + 34j
    up, low = np.exp(-1j * (0.10 + 0.42 * snap)), np.exp(1j * (0.10 + 0.10 * snap))
    lower = J + low * np.array([20 - 26j, -60 - 34j, -206 - 24j, -210 - 10j, -10 - 2j])
    sh.fill(lower, LOW, 1, CUT, 6)
    upper = J + up * np.array(
        [26 + 40j, -30 + 54j, -74 + 34j, -190 + 24j, -214 + 34j, -226 + 14j, -210 + 2j, 0 - 2j]
    )
    sh.fill(loop(upper, 70), HIGH, 1, CUT, 6)
    for i in range(8):
        for J2, s in ((J + up * (-200 + 23 * i + 1j), -1), (J + low * (-196 + 23 * i - 11j), 1)):
            sh.fill([J2 - 8, J2 + 16j * s, J2 + 8], g(0.95), 1, CUT, 3)
    eye = J + up * (-32 + 44j)
    sh.dot(eye, 15, g(0.95), 1, 1, 0, CUT, 5), sh.dot(eye - 4, 6, CUT)
    # the moustache of Lord Rutherford
    for m in (-1, 1):
        w = J + up * np.array([-170 + 14j, -170 + 40 * m + 2j, -170 + 66 * m + 16j])
        sh.line(curve(w, 10), 17, CUT), sh.line(curve(w, 10), 8, LOW)


def _him(sh, st, f, t):
    on = st.on[f]
    q = 205 + 128j + 3j * on * np.sin(40 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    hub = 372 + 128j
    turn = np.exp(-1j * st.crank[f])
    sh.dot(hub, 74, LOW, 1, 1, 0, CUT, 7)
    for k in range(6):
        e = turn * np.exp(1j * k * np.pi / 3)
        sh.line([hub + 16 * e, hub + 66 * e], 8, CUT)
    sh.dot(hub, 18, HIGH, 1, 1, 0, CUT, 6)
    pin = hub + 48 * turn
    sh.line([pin, 372 + 318j + 1j * st.jolt[f]], 17, CUT), sh.line(
        [pin, 372 + 318j + 1j * st.jolt[f]], 8, HIGH
    )
    sh.fill(
        loop(P((-104, -96), (-96, 0), (-56, 40), (52, 40), (92, 0), (104, -96)), 60), LOW, 1, CUT, 7
    )
    for i in range(-5, 6):  # a striped tweed suit
        sh.line(P((17 * i, 24 - 2 * abs(i)), (19 * i, -92)), 3, CUT)
    sh.fill(P((-22, 40), (22, 40), (0, -46)), g(0.92), 1, CUT, 5), sh.fill(
        P((-9, 30), (9, 30), (4, -40), (-4, -40)), CUT
    )
    arm = curve([q + 86 + 10j, q + 128 - 34j, pin], 14)
    sh.line(arm, 42, CUT), sh.line(arm, 30, LOW), sh.dot(pin, 18, g(0.86), 1, 1, 0, CUT, 5)
    h = q + 104j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    sh.fill(
        loop(
            H((-50, 44), (-50, -4), (-34, -50), (0, -68), (34, -50), (50, -4), (50, 44), (0, 74)),
            60,
        ),
        g(0.86),
        1,
        CUT,
        6,
    )
    for m in (-1, 1):
        sh.fill(oval(h + 54 * m - 2j, 10, 17), g(0.86), 1, CUT, 5)
    # hair flat to one side, long lids, a pipe
    sh.fill(
        loop(
            H(
                (-54, 16),
                (-60, 66),
                (-20, 94),
                (36, 88),
                (60, 56),
                (54, 16),
                (42, 42),
                (0, 50),
                (-30, 58),
                (-44, 40),
            ),
            70,
        ),
        LOW,
        1,
        CUT,
        6,
    )
    for i in range(5):
        sh.line(
            curve(H((-34 + 10 * i, 60), (-6 + 9 * i, 78 - i), (30 + 5 * i, 62 - 5 * i)), 10),
            3.5,
            CUT,
        )
    for m in (-1, 1):
        sh.line(curve(H((22 * m - 15, 24), (22 * m, 30), (22 * m + 15, 23)), 8), 8, CUT)
        sh.dot(h + 22 * m + 8j, 10, g(1.0), 1, 0.8, 0, CUT, 4), sh.dot(
            h + 22 * m + 8j + 4 * np.exp(1j * t), 5, CUT
        )
        sh.line(H((22 * m - 12, 15), (22 * m + 12, 15)), 5, CUT)
        sh.line(curve(H((15 * m, -14), (25 * m, -26), (24 * m, -40)), 8), 4, CUT)
    sh.line(curve(H((-4, 10), (-11, -14), (7, -17)), 12), 6, CUT)
    sh.line(curve(H((-18, -36), (0, -40 + 0), (18, -33)), 10), 6, CUT)
    pipe = H((-14, -38), (-52, -50), (-66, -44))
    sh.line(pipe, 9, CUT), sh.fill(
        H((-80, -26), (-54, -26), (-58, -56), (-76, -56)), HIGH, 1, CUT, 5
    )
    u = np.linspace(0, 1, 30)
    sh.line(h - 67 - 20j + 70j * u + (4 + 14 * u) * np.sin(8 * u - 4 * t), 5, CUT)


def paint(sh, st, f, t):
    for r, y in enumerate(ROWS):
        z = 1j * (y + st.jolt[f])
        for k in range(SEATS):
            _don(sh, st, f, t, r * SEATS + k)
        sh.fill([52 + z + 10j, 1028 + z + 10j, 1028 + z - 12j, 52 + z - 12j], HIGH, 1, CUT, 6)
    sh.fill(
        [
            350 + 330j,
            394 + 330j,
            394 + 1j * (ROWS[2] - 12 + st.jolt[f]),
            350 + 1j * (ROWS[2] - 12 + st.jolt[f]),
        ],
        LOW,
        1,
        CUT,
        6,
    )
    _crocodile(sh, t, st.on[f])
    _him(sh, st, f, t)


def finish():
    """The grey picture is a depth; light falls on it from above, and the wall is of brick."""
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    high, wide = 54, 135
    row = np.floor(y / high)
    u = (x + (row % 2) * wide / 2) % wide
    v = y % high
    edge = np.minimum(np.minimum(u, wide - u), np.minimum(v, high - v)) + 0.8 * noise(3, 2.0)
    joint = np.clip((edge - 1.6) / 1.8, 0, 1).astype(np.float32)
    who = (row * 31 + np.floor((x + (row % 2) * wide / 2) / wide) * 17).astype(int) % 23
    tone = np.random.default_rng(3).uniform(-0.55, 0.55, 23)[who]
    base = (
        np.array([0.70, 0.33, 0.23])[None, None]
        * (1 + 0.13 * tone + 0.05 * noise(4, 1.0) + 0.05 * noise(5, 12))[..., None]
    )
    base = base + np.array([0.05, 0.03, -0.01]) * tone[..., None]
    base = (base * joint[..., None] + np.array([0.80, 0.72, 0.62]) * (1 - joint[..., None])).astype(
        np.float32
    )

    stone = np.array([0.95, 0.78, 0.62], np.float32) * (0.75 + 0.25 * joint[..., None])

    def carve(im):
        d = gaussian_filter(im[..., 0].astype(np.float32) / 255, 1.3)
        gy, gx = np.gradient(d)
        light = np.clip(1 + 3.4 * (gx + gy), 0.35, 1.9)
        deep = 0.22 + 0.78 * np.clip(d / 0.45, 0, 1)
        pale = np.clip((d - 0.52) * 1.7, 0, 0.75)[..., None]
        return _byte(np.clip((base + (stone - base) * pale) * (light * deep)[..., None], 0, 1))

    return carve
