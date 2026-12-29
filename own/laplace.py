"""The demon who knows every position and every speed is bored: the whole future of the double
pendulum is engraved on the plate already. Laplace looks where it is, the demon where it
is going to be. An astronomical clock in blue enamel and gold."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

BLUE, DARK, GOLD, PALE = col("#143a86"), col("#0a1a44"), col("#d9a63c"), col("#f8e6a8")
ROMAN = "XII I II III IIII V VI VII VIII IX X XI".split()
AHEAD = 36  # frames the demon is ahead of us


def motion(rng):
    s = Scene(g=9.0, d=0.003, half=5.4)
    top = s.node((0, -1.95), 0.2)
    s.drive[top] = ((0, 0), (1, 1), (0, 0))
    s.pendulum(
        top, 1.28, rng.choice((-1, 1)) * rng.uniform(1.7, 2.2), (0.2, 0.26), rng.uniform(-1, 1)
    )
    s.g = 9.0
    s.hero = s.node((0, 1.5), 0.4, 2.4)
    _home(s, s.hero, 30)
    s.vel[s.hero] = (rng.uniform(0.6, 0.9), 0.2)
    s.demon = s.node((-3.75, -3.1), 0.3, 0.8)
    _home(s, s.demon, 9)
    s.vel[s.demon] = (0.3, 1.5)
    s.gears = []
    for x, y in ((4.35, 4.35), (-4.35, 4.35), (3.9, -3.5)):
        q = s.node((x, y), 0.3, 0.8)
        _home(s, q, 14)
        s.vel[q] = rng.normal(0, 1.0, 2)
        s.gears.append(q)
        s.edge(q, s.hero, 4, "coil")
    return s


def _gear(sh, c, r, turn, n):
    a = np.arange(4 * n) * np.pi / (2 * n) + turn
    sh.volume(
        c + r * np.where((np.arange(4 * n) // 2) % 2, 1.0, 0.86) * np.exp(1j * a),
        GOLD,
        0.35,
        GOLD * 0.35,
        PALE,
    )
    sh.dot(c, 0.66 * r, DARK)
    for b in np.arange(6) * np.pi / 3 + turn:
        sh.line([c, c + 0.7 * r * np.exp(1j * b)], 0.09 * r, GOLD)
    sh.volume(oval(c, 0.2 * r, 0.2 * r), GOLD, 0.8, GOLD * 0.35, PALE)


def _star(q, r, turn, n=8):
    k = np.arange(2 * n)
    return q + r * np.where(k % 2, 0.4, 1) * np.exp(1j * (k * np.pi / n + turn))


def ground(st):
    im = (
        DARK
        + (BLUE - DARK)
        * (0.55 + 0.45 * np.cos(np.hypot(_COLS - 540, _ROWS - 390) / 240))[..., None]
    )
    sh = Sheet(_byte(im * (1 + 0.05 * noise(2, 2, 25))[..., None]))
    r = np.random.default_rng(8)
    for _ in range(90):
        sh.fill(
            _star(complex(*r.uniform(20, 1060, 2)), r.uniform(3, 9), r.uniform(0, 1), 4), GOLD, 0.8
        )
    for q, w in ((14, 16), (32, 3)):
        sh.line(
            [q + 1j * q, W - q + 1j * q, W - q + 1j * (W - q), q + 1j * (W - q), q + 1j * q],
            w,
            GOLD,
        )
    st.way = st.Z(st.J[st.pend[0]][-1])  # everything that is going to happen
    sh.line(st.way, 2.2, GOLD, 0.42)
    return sh.image


def _demon(sh, q, r, look, t):
    X = lambda x, y: q + r * (x + 1j * y)
    skin, flap = col("#7a2a6a"), 0.25 * np.sin(5 * t)
    for m in (-1, 1):
        wing = [
            X(0.5 * m, 0.1),
            X(1.2 * m, 1.0 + flap),
            X(1.9 * m, 0.9 + 1.6 * flap),
            X(1.65 * m, 0.4 + flap),
            X(1.45 * m, 0.35 + flap),
            X(1.2 * m, -0.1 + 0.5 * flap),
            X(0.95 * m, 0.0),
        ]
        sh.fill(wing, col("#4a1a4e"), 1, GOLD, 4)
        sh.fill([X(0.35 * m, 0.75), X(0.62 * m, 1.5), X(0.72 * m, 0.55)], GOLD, 1, DARK, 3)
    sh.line(curve([X(0.3, -0.9), X(1.1, -1.4), X(1.5 + 0.2 * np.sin(3 * t), -0.9)], 16), 7, skin)
    sh.volume(oval(X(0, 0), r, 0.95 * r), skin, 0.8, skin * 0.35)
    yawn = np.clip(np.sin(1.1 * t) * 1.6 - 0.5, 0, 1)
    for m in (-1, 1):  # heavy lids
        e = X(0.36 * m, 0.2)
        sh.dot(e, 0.25 * r, PALE)
        sh.dot(e + 0.10 * r * look - 0.06j * r, 0.10 * r, K)
        a = (
            np.linspace(-0.25 + 0.3 * yawn, np.pi + 0.25 - 0.3 * yawn, 16)
            if yawn < 0.5
            else np.linspace(-0.9, np.pi + 0.9, 16)
        )
        sh.fill(e + 0.27 * r * np.exp(1j * a), skin * 0.8, 1, DARK, 3)
    sh.dot(X(0, -0.42), r * (0.16 + 0.16 * yawn), K, 1, 0.25 + 1.0 * yawn, 0, PALE, 3)
    sh.line([X(-0.12, -0.05), X(0, -0.12), X(0.12, -0.05)], 4, DARK)


def paint(sh, st, f, t):
    s, way = st.s, st.way
    c = st.Z(st.node[s.hero, f])
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 13, 12), 7, DARK)
        sh.line(helix(a, b, 13, 12), 4, GOLD)
    for i, q in enumerate(s.gears):
        _gear(sh, st.Z(st.node[q, f]), (92, 92, 118)[i], (-1) ** i * 0.5 * t, (12, 12, 16)[i])
    sh.volume(oval(c, 338, 338), GOLD, 0.10, GOLD * 0.35, PALE)
    sh.dot(c, 318, col("#0d2a66"))
    sh.ring(c, 252, 5, GOLD)
    for k in range(60):
        w = np.exp(1j * np.pi * k / 30)
        sh.line([c + (300 if k % 5 else 290) * w, c + 312 * w], 3 if k % 5 else 7, PALE)
    for k, n in enumerate(ROMAN):
        a = np.pi / 2 - k * np.pi / 6
        sh.text(
            n,
            c + 270 * np.exp(1j * a) - 14 * np.exp(1j * (a)),
            34,
            PALE,
            1,
            a - np.pi / 2,
            "DejaVu Serif",
        )
    for i, (rate, v) in enumerate(
        (
            (1.6, "#c9c2b8"),
            (0.98, "#f6d9a0"),
            (0.6, "#4aa0e0"),
            (0.33, "#e05a3a"),
            (0.12, "#e8b87a"),
        )
    ):
        q = c + (228 - 0 * i) * np.exp(1j * (np.pi / 2 - rate * t - 1.2 * i))
        sh.line([c, q], 4, GOLD)
        sh.volume(oval(q, 13 + 3 * i, 13 + 3 * i), col(v), 0.8)
    sun = _star(c, 208, 0.15 * t, 16)
    sh.volume(sun, GOLD, 0.25, GOLD * 0.4, PALE)
    sh.dot(c, 164, BLUE, 1, 1, 0, PALE, 5)
    _sit(sh, st, c - 4j, 104, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), False)
    joints, up, _ = next(bobs(st, f))
    later = way[f : f + 2 * AHEAD + 1]
    for i, q in enumerate(later[::3]):
        sh.dot(q, 5.5 - 0.09 * i, PALE, 1 - 0.028 * i)
    for sec in (1, 2, 3):
        if f + 24 * sec < st.T:
            q = way[f + 24 * sec]
            sh.dot(q, 19, DARK, 0.9, 1, 0, PALE, 3)
            sh.text(str(sec), q - 9j, 24, PALE, 1, 0, "DejaVu Serif")
    sh.line(joints, 13, DARK)
    sh.line(joints, 8, GOLD)
    sh.volume(oval(joints[0], 20, 20), GOLD, 0.8, GOLD * 0.35, PALE)
    sh.volume(oval(joints[1], 25, 25), GOLD, 0.8, GOLD * 0.35, PALE)
    sh.volume(oval(joints[2], 38, 38), GOLD, 0.9, GOLD * 0.3, SNOW)
    q = st.Z(st.node[s.demon, f])
    d = way[min(st.T - 1, f + AHEAD)] - q
    _demon(sh, q, 78, d / abs(d), t)


def finish():
    shine = np.clip(
        1.02 + 0.05 * noise(9, 60) - 0.25 * ((_COLS / W - 0.5) ** 2 + (_ROWS / W - 0.5) ** 2),
        0,
        1.1,
    )[..., None]
    return lambda im: _byte(im / 255.0 * shine)
