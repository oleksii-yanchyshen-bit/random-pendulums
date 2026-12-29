"""Everything in the tin is written on its label. Inside, in one dimension more, things fall towards a
black hole; the flat label outside knows it all: the deeper a thing sinks, the wider its stain. He
jumps out of the tin and out of the print alike. A silkscreen in the manner of Warhol."""

import numpy as np

from artists import Sheet, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from oscillators import hang, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

INK, PAPER = col("#16141c"), col("#fbf6e9")
SCHEMES = [
    [col(c) for c in row]
    for row in (
        ("#f7418f", "#17b5c4", "#e4202c", "#ffd21f"),
        ("#ffd21f", "#f0592a", "#1c57c9", "#f58cc0"),
        ("#35b86b", "#f7b2cf", "#7a2bb5", "#ffd21f"),
        ("#19a5e0", "#ffd21f", "#e4202c", "#8fe0b0"),
    )
]
HOLE = 268 + 268j
FALLEN = 6


def motion(rng):
    s, k = Scene(g=0.6, d=0.002, half=5.4), rng.uniform(0.9, 1.1)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((-2.72, 2.35), 0.4, 1.4)
    foot = s.node((-2.72, -0.2), 0.1)
    s.drive[foot] = ((0, 0), (1, 1), (0, 0))
    s.edge(foot, s.hero, 16 * k, "coil")
    _home(s, s.hero, 4)
    s.vel[s.hero] = (rng.uniform(1.5, 2.1) * rng.choice((-1, 1)), rng.uniform(2.0, 2.6))
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    # whatever fell in hangs on the hole by two rods, and nobody can say where it will be
    ang = swarm(
        st.T,
        r.uniform(1.2, 3.1, (2, FALLEN)) * r.choice((-1, 1), FALLEN),
        r.uniform(-4, 4, (2, FALLEN)),
        (0.9, 0.9),
        5.0,
        0.0,
    )
    st.knee, st.thing = hang(HOLE, ang, 76, 74)
    ang = swarm(st.T, r.uniform(1.0, 2.2, (2, 1)), 0.0, (0.8, 0.5), 9.0, 0.05, 1.0)
    st.lid = hang(55 + 505j, ang, 60, 62)
    st.grain = np.clip(0.93 + 0.10 * noise(4, 0.8) + 0.07 * noise(5, 14), 0.55, 1.05).astype(
        np.float32
    )[..., None]
    u, v = (_COLS + _ROWS) / 9.0, (_COLS - _ROWS) / 9.0
    st.dots = np.hypot(u - np.round(u), v - np.round(v)).astype(np.float32)
    return _byte(np.ones((W, W, 3)) * PAPER)


def _thing(sh, k, q, r, c, t):
    if k == 0:  # a planet
        sh.dot(q, r, c, 1, 1, 0, INK, 5)
        sh.line(oval(q, 1.7 * r, 0.45 * r, 0.4, True), 6, INK)
    elif k == 1:  # a cat, of course
        sh.fill(
            loop(
                [
                    q - r,
                    q - 0.7 * r + 0.7j * r,
                    q + 0.8j * r,
                    q + 0.7 * r + 0.7j * r,
                    q + r,
                    q - 0.8j * r,
                ],
                40,
            ),
            INK,
        )
        for m in (-1, 1):
            sh.fill(
                [q + r * (0.15 * m + 0.6j), q + r * (0.95 * m + 1.35j), q + r * (0.95 * m + 0.2j)],
                INK,
            )
            sh.dot(q + r * (0.38 * m + 0.12j), 0.22 * r, c)
            sh.dot(q + r * (0.38 * m + 0.12j), 0.09 * r, INK)
            sh.line([q + r * (0.3 * m - 0.3j), q + r * (1.3 * m - 0.2j)], 2.5, c)
    else:  # a cup of coffee
        sh.line(oval(q + 1.05 * r, 0.42 * r, 0.45 * r, 0, True), 8, INK)
        sh.fill([q + r * v for v in (-1 + 0.8j, 1 + 0.8j, 0.7 - 0.9j, -0.7 - 0.9j)], c, 1, INK, 5)


def _eye(st, f, c):
    d = st.lid[1][f, 0] - c if f % 144 > 72 else st.thing[f, 0] - c
    return d / (abs(d) + 40)


def _face(st, f, t, c, r, turn):
    """The portrait in three inks: which part gets which."""
    plate = Sheet(0)
    plate.im[..., 2] = 255
    _sit(plate, st, c, r, turn, t, _eye(st, f, c), True, None, 1.3)
    v = plate.im[..., :3].astype(np.float32) / 255
    body = np.clip((v[..., 0] + v[..., 1] + abs(1 - v[..., 2])) * 8, 0, 1)
    g = v @ np.array([0.4, 0.45, 0.15], np.float32)
    return body, g


def paint(sh, st, f, t):
    s = st.s
    beat = 3.75
    n = int(t / beat) % 4
    back, other, tin, bright = SCHEMES[n]
    sh.fill([0, 540, 540 + 1080j, 1080j], back)
    sh.fill([540, 1080, 1080 + 1080j, 540 + 1080j], other)
    c = st.Z(st.node[s.hero, f])
    turn = _tilt(st, s.hero, f)
    for a, b, _ in springs(st, f, "coil"):  # a jack in the tin
        z = helix(a, b - 120j, 6, 66)
        sh.line(z, 19, INK)
        sh.line(z, 9, bright)
    # the tin
    x0, x1, y0, y1 = 58, 478, 46, 500
    side = np.concatenate(
        [oval(268 + 1j * y0, 210, 40)[len(oval(0, 210, 40)) // 2 :], [x1 + 1j * y1, x0 + 1j * y1]]
    )
    sh.fill(side, PAPER, 1, INK, 8)
    sh.dot(268 + 1j * y1, 210, INK, 1, 0.20)
    front = curve(
        [
            x0 + 1j * y1,
            160 + 1j * (y1 - 34),
            268 + 1j * (y1 - 41),
            376 + 1j * (y1 - 34),
            x1 + 1j * y1,
        ],
        40,
    )
    sh.fill(
        np.concatenate(
            [
                front,
                [x1 + 1j * (y1 - 62)],
                curve([x1 + 1j * (y1 - 62), 268 + 1j * (y1 - 103), x0 + 1j * (y1 - 62)], 30),
            ]
        ),
        tin,
        1,
        INK,
        5,
    )
    # what is inside
    sh.dot(HOLE, 178, INK)
    for k in range(7):  # space bends towards the hole
        r = 170 - 21 * k
        th = np.linspace(0, 2 * np.pi, 80)
        sh.line(HOLE + r * (1 + 0.03 * np.sin(5 * th + 2 * t + k)) * np.exp(1j * th), 3, other)
    for k in range(3):
        a = np.linspace(0, 1, 60)
        sh.line(
            HOLE + (30 + 58 * a) * np.exp(1j * (4.4 * a - 3.4 * t + 2.1 * k)),
            8 - 1.5 * k,
            (bright, tin, PAPER)[k],
        )
    sh.dot(HOLE, 30, INK, 1, 1, 0, PAPER, 4)
    spots = []
    for k in range(FALLEN):
        a, z = st.knee[f, k], st.thing[f, k]
        near = min(1.0, abs(z - HOLE) / 150)
        c_ = (bright, tin, PAPER)[k % 3]
        tail = st.thing[max(0, f - 14) : f + 1, k]
        if len(tail) > 1:
            sh.line(tail, 4, c_, 0.8)
        sh.line([HOLE, a, z], 3, PAPER)
        _thing(sh, k % 3, z, 9 + 17 * near, c_, t)  # farther down, and smaller to the eye
        spots.append((k, z, near))
    sh.line(oval(HOLE, 178, 178, 0, True), 10, INK)
    sh.line(oval(HOLE, 178, 178, 0, True), 4, PAPER)
    a, b = st.lid[0][f, 0], st.lid[1][f, 0]  # the lid still hangs on
    rot = np.angle(b - a)
    sh.line(helix(55 + 505j, a, 4, 12), 6, INK)
    sh.fill(oval(b, 100, 34, rot), PAPER, 1, INK, 7)
    sh.line(oval(b, 76, 22, rot, True), 4, INK)
    # the label, taken off and laid flat
    sh.fill([590 + 60j, 1032 + 60j, 1032 + 1022j, 590 + 1022j], PAPER, 1, INK, 8)
    sh.fill([590 + 560j, 1032 + 560j, 1032 + 1022j, 590 + 1022j], tin, 1, INK, 5)
    sh.fill([590 + 60j, 1032 + 60j, 1032 + 138j, 590 + 138j], INK)
    flat = 811 + 350j - HOLE
    for k, z, near in spots:  # near the edge a sharp dot, deep down a wide stain
        wide = 15 + 95 * (1 - near) ** 1.1
        q = z + flat
        ink = (bright, INK, tin)[k % 3]
        for j in range(5, 0, -1):
            pulse = 1 + 0.05 * np.sin(6 * t - j)
            z_ = oval(q, wide * j / 3 * pulse, wide * j / 3 * pulse, 0, True)
            z_ = np.clip(z_.real, 600, 1022) + 1j * np.clip(z_.imag, 146, 552)
            sh.line(z_, 3 + 7 * near / j + 3 * (j % 2), ink, 0.95)
        _thing(sh, k % 3, q, 12 + 3 * near, ink if k % 3 != 1 else bright, t)
    sh.text("4D  OUTSIDE", 811 + 84j, 46, PAPER, 1, 0, "DejaVu Sans")
    sh.text("CONDENSED", 811 + 604j, 58, PAPER, 1, 0, "DejaVu Serif")
    sh.dot(811 + 830j, 158, bright, 1, 1, 0, INK, 7)
    # the man himself, and the man in print
    im = sh.im[..., :3].astype(np.float32) / 255
    for x, inks, slip in ((0, (PAPER, INK, col("#ffb48a")), 0), (1, (PAPER, INK, back), 5)):
        q = c if not x else 811 + 838j + 0.5 * (c - st.Z(st.node[s.hero].mean()))
        body, g = _face(st, f, t, q, 128 if not x else 82, turn)
        if x:
            keep = np.hypot(_COLS - 811, W - _ROWS - 830) < 154
            body = body * keep
            im = im + (inks[2] - im) * (np.roll(body, (4, -7), (0, 1)))[..., None]
            dark = np.clip((0.62 - 0.5 * st.dots * 1.1 - g + 0.12) * 9, 0, 1) * body
        else:
            im = im + (np.where((g > 0.74)[..., None], PAPER, inks[2]) - im) * body[..., None]
            dark = np.clip((0.44 - g) * 9 + 0.4, 0, 1) * body
        im = im + (INK - im) * dark[..., None]
    if t % beat < 0.10:  # the next colours are being pulled
        im = 0.5 * im + 0.5 * PAPER
    sh.im[..., :3] = _byte(im)
    low = curve([x0 + 1j * (y1 - 78), 268 + 1j * (y1 - 119), x1 + 1j * (y1 - 78)], 30)
    sh.fill(np.concatenate([front, low[::-1]]), tin, 1, INK, 7)
    sh.text("5D  INSIDE", 268 + 407j, 46, PAPER, 1, 0, "DejaVu Sans")
    im = sh.im[..., :3].astype(np.float32) / 255
    sh.im[..., :3] = _byte(PAPER + (im - PAPER) * st.grain)
