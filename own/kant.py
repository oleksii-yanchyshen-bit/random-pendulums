"""The town sets its clocks by his walk, or so Heine says. On this porcelain clock he goes round,
and every house he passes gets the right time. The dial is the starry heaven above him."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

WHITE, GOLD, ROSE, SKY, LEAF = (
    col(c) for c in ("#f7f4ef", "#d8a63c", "#e79aa8", "#1d2d6b", "#7fae8c")
)
SHADE, BROWN = col("#8f98b8"), col("#7a4a22")
HOUSES = [(118, 545, 1.0), (292, 575, 0.86), (788, 575, 0.86), (962, 545, 1.0)]
DIAL, RAD = 540 + 745j, 218
START, PACE = -90.0, 92.0


def motion(rng):
    s = Scene(g=9.0, d=0.001, half=5.4)
    top = s.node((0, -2.05), 0.1)
    s.drive[top] = ((0, 0), (1, 1), (0, 0))
    s.pendulum(top, 0.78, rng.choice((-1, 1)) * rng.uniform(0.5, 0.7), (0.1, 0.32), 0)
    s.man = s.node((0, 0), 0.3, 1.0)  # his little sway on the rail
    _home(s, s.man, 14)
    s.vel[s.man] = (rng.uniform(0.6, 0.9), rng.uniform(0.8, 1.1))
    s.seed = int(rng.integers(1 << 30))
    for m in (-1, 1):  # bells
        q = s.node((4.55 * m, 4.7), 0.1)
        s.drive[q] = ((0, 0), (1, 1), (0, 0))
        s.pendulum(q, 0.36, rng.uniform(0.7, 1.2) * m, (0.1, 0.2), 0)
    return s


def _flower(sh, q, r, c, turn=0.0):
    for k in range(5):
        w = turn + 2 * np.pi * k / 5
        sh.volume(oval(q + 0.62 * r * np.exp(1j * w), 0.52 * r, 0.42 * r, w), c, 0.8, c * 0.62)
    sh.dot(q, 0.28 * r, GOLD)


def _house(sh, x, y, k, n):
    X = lambda u, v: x + 100 * k * u + 1j * (y + 100 * k * v)
    roof = (ROSE, LEAF, col("#9fb6de"), col("#e8c178"))[n]
    dark = lambda c: 0.55 * c + 0.2 * SHADE
    sh.volume([X(-0.72, -1.7), X(0.72, -1.7), X(0.72, 0.6), X(-0.72, 0.6)], WHITE, 0.35, SHADE)
    sh.volume(
        [
            X(-0.9, 0.55),
            X(0.9, 0.55),
            X(0.5, 1.05),
            X(0.42, 1.5),
            X(0, 1.72),
            X(-0.42, 1.5),
            X(-0.5, 1.05),
        ],
        roof,
        0.6,
        dark(roof),
    )
    sh.line([X(-0.92, 0.55), X(0.92, 0.55)], 11 * k, GOLD)
    sh.dot(X(0, 1.8), 10 * k, GOLD)
    for u in (-0.4, 0.4):
        sh.fill(
            [X(u - 0.17, -1.35), X(u + 0.17, -1.35), X(u + 0.17, -0.75), X(u - 0.17, -0.75)],
            col("#b9cbe8"),
            1,
            GOLD,
            4,
        )
    sh.dot(X(0, 0.0), 47 * k, GOLD)
    sh.dot(X(0, 0.0), 40 * k, SNOW)


def ground(st):
    y = _ROWS / W
    im = np.stack(
        [
            np.interp(y, (0, 0.55, 1), c)
            for c in ((0.62, 0.80, 0.66), (0.75, 0.86, 0.62), (0.75, 0.82, 0.66))
        ],
        -1,
    )
    sh = Sheet(_byte(im))
    for j in range(9):  # wallpaper
        for i in range(8):
            q = 68 + 135 * i + 67 * (j % 2) + 1j * (60 + 125 * j)
            for m in (-1, 1):
                sh.line(curve([q - 40j, q + 26 * m, q + 40j], 12), 3, SNOW, 0.35)
    # the body of the clock
    sh.volume(
        loop(
            [
                330 + 330j,
                300 + 560j,
                270 + 760j,
                330 + 960j,
                540 + 1030j,
                750 + 960j,
                810 + 760j,
                780 + 560j,
                750 + 330j,
            ],
            120,
        ),
        WHITE,
        0.5,
        SHADE,
    )
    for m in (-1, 1):  # rocaille
        X = lambda x, v: 540 + m * x + 1j * v
        for pts, w in (
            ([X(250, 520), X(300, 640), X(262, 760), X(300, 870), X(230, 965), X(150, 985)], 26),
            ([X(262, 760), X(320, 740), X(330, 800), X(290, 815)], 16),
            ([X(150, 985), X(90, 1010), X(110, 1050), X(40, 1050)], 20),
        ):
            z = curve(pts, 40)
            sh.tape(z, np.linspace(w, w * 0.4, 40), GOLD * 0.6)
            sh.tape(z + 2 - 2j, np.linspace(w, w * 0.4, 40) * 0.72, GOLD)
            sh.tape(z - 2 + 3j, np.linspace(w, w * 0.4, 40) * 0.2, SNOW, 0.8)
        _flower(sh, X(238, 940), 30, ROSE, 0.3)
        _flower(sh, X(292, 878), 22, col("#9fb6de"), 0.7)
    _flower(sh, 540 + 1030j, 34, ROSE)
    for r, c in ((RAD + 26, GOLD * 0.55), (RAD + 22, GOLD), (RAD + 8, GOLD * 0.7), (RAD, SKY)):
        sh.dot(DIAL, r, c)
    r = np.random.default_rng(6)
    for _ in range(150):  # the starry heaven
        q = DIAL + RAD * 0.95 * np.sqrt(r.random()) * np.exp(2j * np.pi * r.random())
        sh.dot(q, r.uniform(1, 3.2), col("#fff3c8"), r.uniform(0.5, 1))
    for k in range(12):
        q = DIAL + 0.87 * RAD * np.exp(1j * (np.pi / 2 - k * np.pi / 6))
        sh.text(
            ("XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")[k],
            q - 9j,
            26,
            GOLD,
            1,
            0,
            "DejaVu Serif",
        )
    for n, (x, v, k) in enumerate(HOUSES):
        _house(sh, x, v, k, n)
    # the base with the promenade
    sh.volume([-20 + 0j, 1100, 1100 + 372j, -20 + 372j], WHITE, 0.10, SHADE)
    sh.volume([-20 + 352j, 1100 + 352j, 1100 + 392j, -20 + 392j], WHITE, 0.6, SHADE)
    sh.line([0 + 392j, W + 392j], 7, GOLD)
    sh.line([0 + 350j, W + 350j], 5, GOLD)
    sh.line([0 + 372j, W + 372j], 6, GOLD * 0.45)  # the groove he runs in
    win = loop(
        [
            540 + v
            for v in (
                -150 + 60j,
                -168 + 190j,
                -120 + 315j,
                335j,
                120 + 315j,
                168 + 190j,
                150 + 60j,
                36j,
            )
        ],
        90,
    )
    sh.fill(win, GOLD * 0.6, 1, GOLD, 20)
    sh.fill(win, col("#253056"))
    for m in (-1, 1):  # painted garlands
        for k in range(6):
            q = 540 + m * (232 + 58 * k) + 1j * (190 - 62 * np.sin(np.pi * k / 5))
            for e in (-0.6, 0.6, 2.4):
                sh.fill(oval(q + 24 * np.exp(1j * (e + k)), 17, 7, e + k), LEAF, 0.9)
            _flower(
                sh, q, 21 if k % 2 else 26, (ROSE, col("#8fa8dc"), col("#e8c178"))[k % 3], 0.5 * k
            )
    # the clocks: torsion springs, wrong until he comes by
    g = np.random.default_rng(st.s.seed)
    st.hands = []
    now = lambda t: 2 * np.pi * (30 + t * 0.8) / 60
    for x, _, _ in HOUSES:
        q, out, h = np.array([now(0) + g.uniform(1.6, 2.8) * g.choice((-1, 1)), 0.0]), [], 1 / 240
        for i in range(st.T * 10):
            t = i * h
            near = START + PACE * t > x - 60
            if near:
                q[1] += h * (-46 * (q[0] - now(t)) - 1.5 * q[1])
            else:
                q[1] += h * (3 * np.sin(1.3 * t + x) - 1.2 * q[1])  # runs as it likes
            q[0] += h * q[1]
            if i % 10 == 0:
                out.append((q[0], near))
        st.hands.append(np.array(out))
    return sh.image


def _hands(sh, q, r, minute, c, w, hour=None):
    hour = 3.5 + (minute - np.pi) / (2 * np.pi) if hour is None else hour
    for a, l, v in ((hour * np.pi / 6, 0.5, 1.5), (minute, 0.82, 1.0)):
        e = np.exp(1j * (np.pi / 2 - a))
        sh.line([q - 0.12 * r * e, q + l * r * e], w * v, c)


def paint(sh, st, f, t):
    s = st.s
    for (x, y, k), h in zip(HOUSES, st.hands):
        q, right = x + 1j * y, h[f, 1] > 0.5
        _hands(sh, q, 40 * k, h[f, 0], K, 5 * k)
        sh.dot(q, 5 * k, GOLD)
        speed = abs(h[f, 0] - h[max(0, f - 1), 0])
        if right and speed > 0.02:
            for a in np.linspace(0.4, np.pi - 0.4, 7):
                e = np.exp(1j * a)
                sh.line([q + 62 * k * e, q + (68 + 160 * min(speed, 0.2)) * k * e], 5, GOLD)
    _hands(sh, DIAL, RAD * 0.8, 2 * np.pi * (30 + t * 0.8) / 60, GOLD, 11)
    sh.dot(DIAL, 15, GOLD)
    for k in range(3):  # a falling star now and then
        u = (t / 5 + k / 3) % 1
        if u < 0.14:
            a = DIAL + 120 * np.exp(1j * (2 + 2 * k)) + (220 * u) * np.exp(-0.7j)
            sh.tape(np.linspace(a - 60 * np.exp(-0.7j), a, 8), np.linspace(0, 6, 8), SNOW, 0.8)
    for joints, up, i in bobs(st, f):
        if i == 0:
            sh.line(joints, 8, GOLD * 0.6)
            sh.line(joints, 4, GOLD)
            q = joints[-1]
            sh.volume(oval(q, 44, 44), GOLD, 0.9, GOLD * 0.4)
            sh.text("§", q - 17j, 48, BROWN, 1, float(np.angle(up) - np.pi / 2), "DejaVu Serif")
        else:
            sh.line(joints, 5, GOLD * 0.7)
            X = lambda a, b: joints[-1] + 42 * up * (b - 1j * a)
            sh.dot(X(0, -0.85), 9, GOLD * 0.6)
            sh.volume(
                loop(
                    [
                        X(-0.95, -0.8),
                        X(-0.55, -0.2),
                        X(-0.42, 0.6),
                        X(0, 0.95),
                        X(0.42, 0.6),
                        X(0.55, -0.2),
                        X(0.95, -0.8),
                        X(0, -0.7),
                    ],
                    50,
                ),
                WHITE,
                0.8,
                SHADE,
            )
            sh.line([X(-0.92, -0.78), X(0, -0.68), X(0.92, -0.78)], 6, GOLD)
    # the philosopher on his spring
    d = st.Z(st.node[s.man, f]) - st.Z(st.node[s.man, 0])
    x = START + PACE * t
    foot = x + 378j
    seat = foot + 88j + 1.0 * d
    sh.glow(oval(foot + 4j, 120, 12), K, 8, 0.35)
    sh.volume(oval(foot + 10j, 92, 17), WHITE, 0.7, SHADE)
    sh.line(helix(foot + 14j, seat, 4, 32), 13, GOLD * 0.5)
    sh.line(helix(foot + 14j, seat, 4, 32), 7, GOLD)
    glaze = lambda v: np.clip(0.80 * v + 0.20 * SNOW + 0.02, 0, 1)
    c = seat + 216j
    _sit(sh, st, c, 100, _tilt(st, s.man, f) - 0.03, t, 0.8 + 0.25j, True, glaze, 0.55)
    e = np.exp(1j * (1.45 + 0.22 * np.sin(4.2 * t)))  # and his cane
    hand = c + 118 - 128j
    sh.line([hand + 26 * e, hand - 200 * e], 10, BROWN)
    sh.dot(hand + 30 * e, 14, GOLD)
    sh.volume(oval(hand, 21, 18), col("#f0c8b0"), 0.8)
    for z, r in ((c - 45 - 118j, 13), (c + 70 - 128j, 9), (c - 32 + 112j, 13)):
        sh.glow(oval(z, r * 2.2, r * 0.8, 0.5), SNOW, 4, 0.75)


def finish():
    veins = np.abs(noise(11, 5)) < 0.012  # crazing of an old glaze
    craze = (0.035 * veins * (noise(12, 60) > 0.2))[..., None].astype(np.float32)
    window = np.zeros((W, W))
    for x in (170, 235):  # a window on the shiny base
        window += ((np.abs(_COLS - x - 0.12 * _ROWS) < 26) & (_ROWS > 770) & (_ROWS < 960)) * 0.10
    window = window[..., None].astype(np.float32)
    return lambda im: _byte(im / 255.0 - craze + window)
