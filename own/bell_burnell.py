"""Jocelyn Bell read some thirty metres of chart paper a day with her own eyes, and in it found a bit of scruff which came back
every 1.337 seconds. Six pens write here; each line is a string of ninety springs, and at every pulse a wave runs off
along it. Those who live on the lines, forty little green men with double pendulums for limbs, had been sitting
quietly. Everything is drawn by the pens, in three inks, on the red grid of the recorder."""

import numpy as np

from artists import curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, GRID, BLUE, GREEN = col("#fbf6ea"), col("#e2948a"), col("#1c2f6b"), col("#1f8f4e")
RED = col("#c8322c")
PERIOD, FIRST = 1.337, 1.6
LINES = np.array([950.0, 800.0, 650.0, 500.0, 350.0, 200.0])
NODES, MEN = 110, 42
PEN = 1000.0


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
    R = len(LINES)
    x = np.linspace(0, PEN, NODES)
    st.x = x
    u, v = np.zeros((R, NODES)), np.zeros((R, NODES))
    st.u = np.zeros((T, R, NODES))
    sub, h = 20, 1 / 480
    hiss = dice.normal(0, 1, (T, R))
    loud = dice.uniform(0.75, 1.15, 40)
    for f in range(T):
        st.u[f] = u
        t = f / 24
        s = (t - FIRST) % PERIOD if t > FIRST else 9
        n = int(max(t - FIRST, 0) / PERIOD)
        for i in range(sub):
            pen = 9 * hiss[f] * (1 if t < 14 else 1)
            pulse = (
                92
                * loud[n % 40]
                * np.exp(-(((s + i * h - 0.09) / 0.045) ** 2))
                * (1.0 - 0.06 * np.arange(R))
            )
            lap = np.zeros_like(u)
            lap[:, 1:-1] = u[:, 2:] + u[:, :-2] - 2 * u[:, 1:-1]
            v = v + h * (3600 * lap - 14 * u - 0.7 * v)
            u = u + h * v
            u[:, -1] = u[:, -1] + 0.35 * (pen + pulse - u[:, -1])
            u[:, 0] = 0
    row = np.arange(MEN) % R
    place = np.zeros(MEN)
    for r in range(R):
        w = np.where(row == r)[0]
        place[w] = np.linspace(80, 890, len(w)) + dice.uniform(-32, 32, len(w)) + 34 * (r % 2)
    st.row, st.place = row, place
    i = np.clip((place / PEN * (NODES - 1)).astype(int), 0, NODES - 1)
    base = st.u[:, row, i]
    high, up, st.men = base[0].copy(), np.zeros(MEN), np.zeros((T, MEN), complex)
    st.air = np.zeros((T, MEN))
    for f in range(T):
        speed = (base[f] - base[max(f - 1, 0)]) * 24
        land = high <= base[f] + 1
        up = np.where(land, np.where(speed > 110, 1.05 * speed, 0), up - 1500 / 24)
        high = np.maximum(high + up / 24, base[f])
        st.air[f] = high - base[f]
        st.men[f] = place + 1j * (LINES[row] + high)
    st.spin = np.cumsum(np.where(st.air > 14, 0.17 * np.where(np.arange(MEN) % 2, 1, -1), 0), 0)
    st.spin = np.where(st.air > 14, st.spin, 0)
    q = st.men
    hook = np.concatenate([q + r for r in (-9 + 34j, 9 + 34j, -6 + 18j, 6 + 18j)], 1)
    b = np.stack([dice.uniform(-1.5, 1.5, 4 * MEN), dice.uniform(-2, 2, 4 * MEN)])
    st.limb = dangle(hook, b, (16, 15), dice.uniform(-2, 2, b.shape), g=9.0, drag=0.05, px=36)
    im = np.ones((W, W, 3)) * PAPER * (1 + 0.02 * noise(4, 1.0))[..., None]
    return _byte(im)


def _ink(sh, z, w=3.0, c=BLUE):
    sh.line(z, w, c)


def _her(sh, t, u, eye):
    """As in 1967: brown hair drawn back, winged glasses, a dress with leaves, a pen."""
    q = 865 + 170j + 0.10j * u + 3j * np.sin(1.3 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    body = loop(P((-190, -200), (-150, -70), (-60, -32), (60, -32), (150, -70), (200, -200)), 60)
    sh.fill(body, PAPER, 1, BLUE, 5)
    for x, y, a in (
        (-96, -128, 0.6),
        (-36, -160, 2.2),
        (30, -122, 1.0),
        (92, -146, 2.6),
        (128, -110, 0.4),
    ):
        d = np.exp(1j * a)
        z = q + x + 1j * y
        sh.fill(loop([z - 26 * d, z + 11j * d, z + 26 * d, z - 11j * d], 24), PAPER, 1, GREEN, 4)
        sh.line([z - 20 * d, z + 20 * d], 3, GREEN)
    sh.fill(P((-32, -30), (32, -30), (24, 20), (-24, 20)), PAPER), _ink(
        sh, P((-26, 14), (-32, -30)), 4
    ), _ink(sh, P((26, 14), (32, -30)), 4)
    sh.line(curve(P((-34, -30), (0, -62), (34, -30)), 12), 5, BLUE)
    h = q + 96j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    a = np.linspace(-0.55, np.pi + 0.55, 120)  # short hair with a wave in it
    r = 1 + 0.045 * abs(np.sin(5.5 * a)) + 0.02 * np.sin(3 * a + 1)
    hair = h + 14j + r * (88 * np.cos(a) + 92j * np.sin(a))
    sh.fill(hair, BLUE)
    for i in range(26):  # hair by the pen: no black is filled in
        a = np.pi * (0.02 + 0.96 * i / 25)
        z0, z1 = h + 24j + 56 * np.cos(a) + 40j * np.sin(a), h + 18j + 90 * np.cos(
            a
        ) + 88j * np.sin(a)
        m = 0.5 * (z0 + z1) + 9 * np.exp(1j * (a + 1.6))
        _ink(sh, curve([z0, m, z0 + 0.86 * (z1 - z0)], 10), 2.4, PAPER)
    face = loop(
        H(
            (-64, 30),
            (-64, -20),
            (-44, -66),
            (0, -90),
            (44, -66),
            (64, -20),
            (64, 30),
            (30, 62),
            (-30, 62),
        ),
        60,
    )
    sh.fill(face, PAPER, 1, BLUE, 5)
    for i in range(9):  # a hatched cheek
        _ink(sh, H((36 + 3 * i, -48 + 7 * i), (50 + 1.5 * i, -40 + 7 * i)), 2)
    for m in (-1, 1):
        z = h + 30 * m + 6j
        g = (
            loop(
                [
                    z - 24,
                    z - 21 + 14j,
                    z + 0 + 17j,
                    z + 21 + (20 if m > 0 else 14) * 1j,
                    z + 25,
                    z - 17j,
                ],
                30,
            )
            if m > 0
            else loop([z + 24, z + 21 + 14j, z + 17j, z - 21 + 20j, z - 25, z - 17j], 30)
        )
        sh.fill(g, PAPER, 1, BLUE, 7)
        _ink(sh, [z + 18 * m + 15j, z + 36 * m + 27j], 9)
        d = eye - z
        sh.dot(z + 8 * d / abs(d), 7.5, BLUE), _ink(
            sh, curve([z - 13 + 3j, z + 10j, z + 13 + 3j], 8), 3
        )
        _ink(sh, curve([z - 20 + 30j, z + 38j, z + 20 + 31j], 8), 5)
    _ink(sh, H((-7, 9), (7, 9)), 6)
    _ink(sh, curve(H((-2, -6), (-11, -28), (4, -33)), 10), 4)
    glad = np.clip((t - FIRST) / 3, 0, 1)
    sh.line(curve(H((-26, -52 + 6 * glad), (0, -58 - 6 * glad), (28, -50 + 8 * glad)), 12), 6, RED)
    sh.line(curve(H((-12, -68), (0, -71), (12, -68)), 8), 3, BLUE)


def _man(sh, st, f, t, k):
    q, j = st.men[f, k], st.limb[:, f]
    up = st.air[f, k] > 14
    for i in range(4):
        z = curve(j[:, i * MEN + k], 8)
        sh.line(z, 3.4, GREEN)
        if i < 2:
            for a in (-0.6, 0, 0.6):
                d = np.exp(1j * (np.angle(z[-1] - z[-2]) + a))
                sh.line([z[-1], z[-1] + 7 * d], 2.6, GREEN)
    r = np.exp(1j * st.spin[f, k])
    c = q + 38j
    P = lambda *v: [c + r * (x + 1j * y) for x, y in v]
    kind = k % 4
    sh.fill(loop(P((-11, -20), (-12, 0), (0, 6), (12, 0), (11, -20)), 20), PAPER, 1, GREEN, 3.4)
    head = (
        P((-19, 14), (-13, 32), (13, 32), (19, 14), (0, 0))
        if kind < 2
        else P((-14, 8), (-20, 26), (0, 40), (20, 26), (14, 8), (0, 2))
    )
    sh.fill(loop(head, 28), PAPER, 1, GREEN, 3.4)
    for i in range(4):
        sh.line(P((-9 + 5 * i, 2 - 18), (-5 + 5 * i, 4)), 1.8, GREEN)
    if kind % 2:
        sh.dot(P((0, 18))[0], 8, PAPER, 1, 1, 0, GREEN, 3), sh.dot(P((0, 18))[0], 3.6, GREEN)
    else:
        for m in (-1, 1):
            sh.dot(P((8 * m, 18))[0], 5.5 if up else 4.5, PAPER, 1, 1, 0, GREEN, 2.6), sh.dot(
                P((8 * m, 18))[0], 2, GREEN
            )
    for m in (-1, 1):
        sh.line(curve(P((8 * m, 31), (12 * m, 42), (19 * m, 45)), 6), 2.6, GREEN), sh.dot(
            P((20 * m, 46))[0], 3.6, GREEN
        )
    if up:
        sh.fill(oval(P((0, 8))[0], 5, 4), RED)
    else:
        sh.line(P((-5, 8), (5, 8)), 2.6, GREEN)


def paint(sh, st, f, t):
    go = (76 * t) % 40  # the paper runs
    for i in range(-1, 28):
        x = 40 * i + 40 - go
        n = i + int(76 * t // 40)
        sh.line([x + 0j, x + 1080j], 3 if n % 5 == 0 else 1.5, GRID, 0.9 if n % 5 == 0 else 0.6)
    for i in range(28):
        sh.line(
            [40j * i + 0, 40j * i + 1080],
            3 if i % 5 == 0 else 1.5,
            GRID,
            0.9 if i % 5 == 0 else 0.6,
        )
    n = np.arange(NODES)
    for r, y in enumerate(LINES):
        z = st.x + 1j * (y + st.u[f, r])
        w = np.where(st.row == r)[0]
        show = z if r < 4 else z[st.x < 655 + 0 * n]
        sh.line(show, 4.2, BLUE)
        if r < 4:  # the pen, on its long arm
            p = z[-1]
            sh.line([p, 1088 + 1j * (y + 0.35 * st.u[f, r, -1])], 9, BLUE), sh.line(
                [p + 8, 1088 + 1j * (y + 0.35 * st.u[f, r, -1])], 4, PAPER
            )
            sh.dot(p, 8, RED, 1, 1, 0, BLUE, 3)
        for k in w:
            if r < 4 or st.place[k] < 640:
                _man(sh, st, f, t, int(k))
    # ticks of the clock along the lower edge
    for i in range(12):
        x = PEN - 76 * (t - FIRST - PERIOD * i)
        if x < PEN and x > 0 and t > FIRST + PERIOD * i:
            sh.line([x + 20j, x + 62j], 6, RED)
    sh.line([0 + 20j, 1080 + 20j], 4, RED)
    air = st.air[f] * (st.row < 4)
    _her(sh, t, st.u[f, 5, -1], st.men[f, int(np.argmax(air))])


def finish():
    n = (1 + 0.025 * noise(8, 0.9) + 0.02 * noise(9, 20)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
