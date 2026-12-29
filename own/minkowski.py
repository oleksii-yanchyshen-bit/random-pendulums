"""Space by itself and time by itself are doomed to fade away into mere shadows. Of two twins one stays at
home and one flies there and back at nearly the speed of light; the crooked way is the shorter one,
and when they meet, only one of them has grown a beard. Op art, whose squares are light cones."""

import numpy as np
from PIL import Image

from artists import Sheet, bobs, loop, _byte, _COLS, _ROWS
from oscillators import membrane
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

WHITE, BLACK, RED, BLUE, YELLOW = (
    col("#ffffff"),
    col("#0b0b0d"),
    col("#ff3a20"),
    col("#1857ff"),
    col("#ffd400"),
)
FROM, TO, LOOP = 540 + 74j, 540 + 432j, 7.5


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.boost = rng.uniform(0.7, 0.9)
    s.hero = s.node((0, 2.35), 0.4, 1.6)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(1.0, 1.5) * rng.choice((-1, 1)), 0.9)
    for x in (-3.95, 3.95):
        top = s.node((x, 5.3), 0.1)
        s.drive[top] = _sway(rng, 0.03, 0.01, 0.35, 0.6)
        s.pendulum(top, 0.95, rng.uniform(0.2, 0.3) * rng.choice((-1, 1)), (0.12, 0.34), 0)
    return s


def ground(st):
    x, y = (_COLS - 540).astype(np.float32), (W - 1 - _ROWS - 252).astype(np.float32)
    st.u, st.v = (y + x) / 74, (y - x) / 74
    # the net of light is elastic, too, and every meeting of the twins shakes it
    r = np.random.default_rng(st.s.seed)
    p = r.uniform(0, 6.28, 4)

    def pull(t, x, y):
        z = (x - 0.5) + 1j * (0.60 - y)
        hit = np.exp(-((((t % LOOP) / LOOP - 0.79) / 0.012) ** 2))
        wind = np.sin(2.3 * t + 6 * x + p[0]) * np.sin(5 * y - 1.7 * t + p[1])
        wind = wind + 1j * np.sin(2.9 * t + 7 * y + p[2]) * np.sin(5 * x + 1.3 * t + p[3])
        return 150 * wind + 5200 * hit * z / (abs(z) + 0.05) * np.exp(-((abs(z) / 0.16) ** 2))

    st.shake = membrane(st.T, 28, pull, 160.0, 7.0, 0.01, 0.8)
    return np.zeros((W, W, 3), np.uint8)


def _twin(sh, q, size, c, age, t, rocket, e=1j):
    if rocket:
        side = e / 1j
        X = lambda x, y: q + size * side * (x + 1j * y)
        fire = 1 + 0.3 * np.sin(31 * t)
        sh.fill([X(-0.5, -1.3), X(0.5, -1.3), X(0, -1.7 - 1.1 * fire)], YELLOW, 1, BLACK, 4)
        sh.fill([X(-0.9, -1.4), X(0.9, -1.4), X(0.75, 0.2), X(-0.75, 0.2)], WHITE, 1, BLACK, 5)
        sh.fill(
            loop([X(-0.75, 0.0), X(-0.9, 1.0), X(0, 2.3), X(0.9, 1.0), X(0.75, 0.0)], 40),
            WHITE,
            1,
            BLACK,
            5,
        )
        q = X(0, 0.75)
        size = 0.72 * size
    if age > 0.03:  # a beard as long as the way
        for k in range(-3, 4):
            a = q + size * (0.23 * k - 0.35j)
            sh.line(
                curve(
                    [
                        a,
                        a - 1j * size * age * 0.7 + 3 * np.sin(3 * t + k),
                        a - 1j * size * age * (1.6 - 0.1 * abs(k)) + 5 * np.sin(3 * t + k),
                    ],
                    10,
                ),
                0.34 * size,
                BLACK,
            )
        for k in range(-3, 4):
            a = q + size * (0.23 * k - 0.35j)
            sh.line(
                curve(
                    [
                        a,
                        a - 1j * size * age * 0.7 + 3 * np.sin(3 * t + k),
                        a - 1j * size * age * (1.6 - 0.1 * abs(k)) + 5 * np.sin(3 * t + k),
                    ],
                    10,
                ),
                0.2 * size,
                WHITE,
            )
    sh.dot(q, size, c, 1, 1, 0, BLACK, 5)
    for m in (-1, 1):
        sh.dot(q + size * (0.34 * m + 0.2j), 0.22 * size, WHITE)
        sh.dot(q + size * (0.34 * m + 0.2j), 0.11 * size, BLACK)
    sh.line(
        q - 0.15j * size + 0.4 * size * np.exp(1j * np.linspace(3.6, 5.8, 10)), 0.13 * size, BLACK
    )
    if age < 0.03 or not rocket and age < 0.2:
        sh.line(
            curve([q + 1j * size, q + size * (0.2 + 1.3j), q + size * (0.45 + 1.1j)], 8),
            0.16 * size,
            BLACK,
        )


def paint(sh, st, f, t):
    s = st.s
    # squares of light: a boost stretches one way and squeezes the other, the area stays
    k = np.exp(s.boost * np.sin(2 * np.pi * t / LOOP * 2))
    wide = [
        np.asarray(Image.fromarray(x.astype(np.float32)).resize((W, W), Image.BICUBIC))
        for x in (st.shake[f].real, st.shake[f].imag)
    ]
    u, v = (st.u + (wide[1] + wide[0]) / 74) * k, (st.v + (wide[1] - wide[0]) / 74) / k
    sharp = 74 / 1.6
    a, b = np.sin(np.pi * u), np.sin(np.pi * v)
    g = np.clip(a / np.pi * sharp / k, -1, 1) * np.clip(b / np.pi * sharp * k, -1, 1)
    g = 0.5 + 0.5 * g
    # his face: the same lines, thicker and thinner
    c = st.Z(st.node[s.hero, f])
    face = Sheet(np.full((W, W, 3), 255, np.uint8))
    grey = lambda q: np.ones(3) * float(np.dot(np.clip(q, 0, 1), (0.35, 0.5, 0.15)))
    _sit(
        face,
        st,
        c,
        192,
        _tilt(st, s.hero, f),
        t,
        st.look(st.node[s.hero, f], f) * 0.8,
        False,
        grey,
        1.7,
    )
    d = face.image[..., 0].astype(np.float32) / 255
    x, y = _COLS - c.real, (W - 1 - _ROWS) - c.imag
    r = np.hypot(x, y)
    wave = y + 9 * np.sin(x / 46 + 2.0 * t) + 15 * np.exp(-((x / 120) ** 2))
    line = np.clip(
        (abs((wave / 10.5) % 1 - 0.5) * 2 - (1 - np.clip(0.10 + 0.92 * d, 0, 1))) * 3.4 + 0.5, 0, 1
    )
    disc = np.clip((258 - r) / 1.5 + 0.5, 0, 1)
    out = g * (1 - disc) + line * disc
    rim = np.clip((9 - abs(r - 264)) / 1.5 + 0.5, 0, 1)
    rgb = np.repeat(out[..., None], 3, -1)
    rgb = rgb + (RED - rgb) * rim[..., None]
    sh.im[..., :3] = _byte(rgb)
    # the two ways
    p = np.clip((t % LOOP) / LOOP * 1.32, 0, 1)
    turn = FROM + 0.5 * (TO - FROM) + 158
    far = lambda w: FROM + (turn - FROM) * 2 * w if w < 0.5 else turn + (TO - turn) * (2 * w - 1)
    for w, z in ((17, WHITE), (9, BLACK)):
        sh.line([FROM, TO], w, z, 0.95)
        sh.line([FROM, turn, TO], w, z, 0.95)
    sh.line([FROM, FROM + (TO - FROM) * p], 9, BLUE)
    sh.line([FROM, far(p)] if p < 0.5 else [FROM, turn, far(p)], 9, RED)
    for i in range(1, 11):  # each one's birthdays
        if p >= i / 10:
            z = FROM + (TO - FROM) * i / 10
            sh.line([z - 17, z + 1], 7, BLUE)
    for i in range(1, 5):
        if p >= i / 4:
            z = far(i / 4)
            sh.line([z + 4, z + 24], 7, RED)
    home = FROM + (TO - FROM) * p
    e = (turn - FROM if p < 0.5 else TO - turn) if p < 1 else 1j
    e = e / abs(e)
    meet = np.clip((p - 0.86) / 0.14, 0, 1)
    _twin(
        sh,
        home - 92 * meet - 34 * (1 - meet),
        38 + 10 * meet,
        BLUE + 0.35 * (WHITE - BLUE),
        1.55 * p,
        t,
        False,
    )
    _twin(
        sh,
        far(p) + 84 * meet + 14 * (1 - meet),
        36 + 8 * meet,
        RED + 0.3 * (WHITE - RED),
        0.30 * (p > 0.97),
        t,
        True,
        e,
    )
    if p >= 1:
        z = home - 205 + 20j
        sh.text("?!", z + 45 * 1j * abs(np.sin(6 * t)) * 0.4, 72, RED)
    # space on the left and time on the right: only shadows by themselves
    fade = 0.5 + 0.5 * np.cos(2 * np.pi * t / LOOP * 2)
    for i, (joints, up, _) in enumerate(bobs(st, f)):
        q, e = joints[-1], up / 1j
        sh.line(joints, 12, WHITE)
        sh.line(joints, 5, BLACK)
        sh.dot(q, 72, WHITE, 1, 1, 0, BLACK, 8)
        full = 0.25 + 0.75 * (fade if i else 1 - fade)
        if i:
            for w, l in ((0.55 * t, 30), (6.6 * t, 48)):
                sh.line([q, q + l * full * np.exp(1j * (np.pi / 2 - w))], 9, BLACK)
        else:
            L = 54 * full
            sh.fill(
                [q + z * e for z in (-L - 17j, L - 17j, L + 17j, -L + 17j)], YELLOW, 1, BLACK, 6
            )
            for j in range(1, 6):
                z = -L + 2 * L * j / 6
                sh.line([q + (z + 17j) * e, q + (z + (2j if j % 2 else -5j)) * e], 4, BLACK)
