"""The meson: a proton and a neutron are two roly-poly dolls who throw a ball on a spring.
Whoever holds it is the red one; the catch is what keeps them together. A sleepless night."""

import numpy as np

from artists import (
    K,
    SNOW,
    Flat,
    Sheet,
    bobs,
    helix,
    loop,
    noise,
    oval,
    springs,
    _COLS,
    _ROWS,
    _byte,
)
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

RED, WHITE, NIGHT, GOLD = col("#c8322a"), col("#f3ead8"), col("#1d2b4a"), col("#dcae4a")


def motion(rng):
    s, k = Scene(g=2.0, d=0.003, half=5.4), rng.uniform(0.9, 1.1)
    s.dolls = []
    for m in (-1, 1):
        foot = s.node((3.35 * m, -4.3), 0.2)
        s.drive[foot] = ((0, 0), (1, 1), (0, 0))
        top = s.node((3.35 * m, -1.9), 0.4, 9.0)  # a weight at the bottom rights it again
        s.edge(foot, top, 260, "hide")
        for x in (6.2, 0.4):
            q = s.node((x * m, -1.9), 0.1)
            s.drive[q] = ((0, 0), (1, 1), (0, 0))
            s.edge(q, top, 75, "hide")
        s.vel[top] = (rng.uniform(1.6, 2.4) * rng.choice((-1, 1)), 0)
        s.dolls.append((foot, top))
    s.ball = s.node((0, -2.6), 0.3, 0.45)
    for _, top in s.dolls:
        s.edge(top, s.ball, 7.5 * k, "bond")
    for y, kap in ((3.2, 2.2), (-7.6, 2.2)):
        q = s.node((0, y), 0.1)
        s.drive[q] = ((0, 0), (1, 1), (0, 0))
        s.edge(q, s.ball, kap, "hide")
    s.slack["bond"] = 0.25
    s.vel[s.ball] = (rng.choice((-1, 1)) * 12.5, 2.5)
    s.hero = s.node((0, 1.7), 0.4, 2.0)
    _home(s, s.hero, 18)
    s.vel[s.hero] = (rng.uniform(0.8, 1.4), 0.6)
    s.lamps = []
    for x in (-4.1, -2.7, 2.7, 4.1):
        top = s.node((x, 5.2), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.1, 0.3, 0.6)
        q = s.node((x, 4.1 - 0.3 * (abs(x) < 3)), 0.1, 0.3)
        s.edge(top, q, 22, "coil")
        s.bob(q, rng, 0.52, 3)
        s.lamps.append(q)
    return s


def ground(st):
    y = W - _ROWS
    im = np.where(
        (y > 250 + 18 * np.sin(_COLS / 130))[..., None],
        NIGHT * (1.25 - 0.55 * _ROWS[..., None] / W),
        col("#dfe6ec"),
    )
    sh = Sheet(_byte(im))
    for j in range(7):  # seigaiha, the waves of quiet water
        for i in range(-1, 15):
            q = 80 * i + 40 * (j % 2) + 1j * (258 + 26 * (6 - j))
            for r in (40, 28, 16):
                sh.dot(q, r, NIGHT * (1.1 if r != 28 else 1.65), 1, 1, 0, col("#7f98bc"), 2)
    z = [0] + [x + 1j * (252 + 20 * np.sin(x / 130)) for x in range(0, W + 40, 40)] + [W + 0j]
    sh.fill(z, col("#e4eaef"))
    sh.dot(540 + 712j, 262, col("#f7e8bc"))  # the moon that would not let him sleep
    sh.ring(540 + 712j, 262, 4, col("#c9a95c"))
    r = np.random.default_rng(3)
    for x, h in ((90, 1.0), (985, 1.1), (200, 0.7), (890, 0.65)):  # pines under the snow
        for l in range(4):
            w, b = (110 - 22 * l) * h, 262 + 62 * l * h
            tri = loop(
                [x - w + 1j * b, x + 1j * (b + 105 * h), x + w + 1j * b, x + 1j * (b + 14)], 40
            )
            sh.fill(tri, col("#1f4a44"), 1, col("#0f2824"), 3)
            sh.fill(
                loop(
                    [
                        x - 0.75 * w + 1j * (b + 18),
                        x + 1j * (b + 105 * h),
                        x + 0.75 * w + 1j * (b + 18),
                        x + 1j * (b + 50 * h),
                    ],
                    40,
                ),
                SNOW * 0.97,
            )
    return sh.image


def _daruma(sh, foot, top, charge, m, t, ball):
    e = (top - foot) / abs(top - foot)
    c = foot + 135 * e
    X = lambda x, y: c + 122 * e * (y - 1j * x)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    body = WHITE + (RED - WHITE) * charge
    trim = RED + (GOLD - RED) * charge
    sh.dot(foot.real + 1j * (foot.imag + 4), 105, NIGHT, 0.35, 0.16)
    egg = loop(
        P(
            (0, 1.22),
            (0.78, 0.8),
            (1.0, -0.1),
            (0.72, -0.85),
            (0, -1.08),
            (-0.72, -0.85),
            (-1.0, -0.1),
            (-0.78, 0.8),
        ),
        90,
    )
    sh.fill(egg, body, 1, K, 5)
    for k in (-1, 1):  # crane and tortoise, good luck
        sh.line(
            curve(P((0.88 * k, 0.1), (0.6 * k, -0.35), (0.3 * k, -0.5), (0.12 * k, -0.85)), 20),
            7,
            trim,
        )
        sh.line(curve(P((0.8 * k, -0.25), (0.55 * k, -0.6), (0.35 * k, -0.85)), 20), 5, trim)
    face = loop(
        P((0, 0.88), (0.62, 0.66), (0.66, 0.12), (0, -0.22), (-0.66, 0.12), (-0.62, 0.66)), 60
    )
    sh.fill(face, col("#f6d9bd"), 1, K, 4)
    d = ball - X(0, 0.4)
    d = d / (abs(d) + 30)
    for k in (-1, 1):
        sh.dot(X(0.28 * k, 0.40), 23, SNOW, 1, 1, 0, K, 3)
        sh.dot(X(0.28 * k, 0.40) + 10 * d, 10, K)
        sh.tape(
            curve(P((0.08 * k, 0.62), (0.32 * k, 0.78), (0.6 * k, 0.60)), 14),
            13 * np.sin(np.linspace(0.3, 3.0, 14)),
            K,
        )
    sh.line(curve(P((-0.2, 0.04), (0, -0.04 + 0.06 * charge), (0.2, 0.04)), 10), 5, RED * 0.8)
    sh.text(
        "p" if charge > 0.5 else "n",
        X(0, -0.80),
        50,
        SNOW if charge > 0.5 else K,
        1,
        np.angle(e) - np.pi / 2,
        "DejaVu Serif",
    )
    return X


def _temari(sh, q, turn, c):
    sh.dot(q, 45, c, 1, 1, 0, K, 5)
    for a in np.arange(3) * np.pi / 3 + turn:
        for v in (-14, 0, 14):
            u = np.linspace(-1, 1, 14)
            sh.line(
                q
                + np.exp(1j * a)
                * (41 * u * np.sqrt(1 - (v / 45) ** 2) + 1j * v * (1 - 0.6 * u * u)),
                3,
                (GOLD, col("#3a8a7a"), NIGHT)[int(a * 3 / np.pi) % 3],
            )
    sh.dot(q, 7, GOLD)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    r = np.random.default_rng(6)
    c = z[s.hero]
    portrait(
        Flat(sh),
        c,
        138,
        _tilt(st, s.hero, f),
        0.06 + 0.06 * np.sin(3 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "yukawa",
    )
    # his quilt, sewn of hemp leaves
    quilt = loop(
        [
            c.real + v + 1j * (c.imag - 175)
            for v in (-330 - 150j, -290 + 5j, -120 + 38j, 0 + 18j, 120 + 38j, 290 + 5j, 330 - 150j)
        ],
        90,
    )
    sh.fill(quilt, col("#3f6f9c"), 1, K, 5)
    for i in range(-4, 5):
        for j in range(2):
            q = c.real + 62 * i + 31 * (j % 2) + 1j * (c.imag - 205 - 48 * j)
            for a in np.arange(6) * np.pi / 3 + np.pi / 6:
                sh.line([q, q + 24 * np.exp(1j * a)], 3, WHITE)
    b = z[s.ball]
    left, right = z[s.dolls[0][1]], z[s.dolls[1][1]]
    x = (b.real - left.real) / (right.real - left.real)
    soft = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
    charge = soft((0.40 - x) / 0.10), soft((x - 0.60) / 0.10)
    free = 1 - charge[0] - charge[1]  # the charge is always somewhere
    for a, q, u in springs(st, f, "bond"):
        sh.line(helix(a, q, 11, 17), 9, K)
        sh.line(helix(a, q, 11, 17), 5, GOLD)
    for (foot, top), q, m in zip(s.dolls, charge, (-1, 1)):
        _daruma(sh, z[foot], z[top], q, m, t, b)
    _temari(sh, b, 0.02 * b.real, WHITE + (RED - WHITE) * free)
    if free > 0.5:
        sh.text("+", b + 42 + 34j, 44, GOLD)
    for a, q, u in springs(st, f, "coil"):
        sh.line(helix(a, q, 6, 8), 4, GOLD)
    for joints, up, k in bobs(st, f):  # paper lanterns
        sh.line(joints, 4, K)
        sh.dot(joints[1], 8, GOLD, 1, 1, 0, K, 2)
        L = lambda x, y: joints[-1] + 34 * up * (y - 1j * x)
        sh.glow(oval(joints[-1], 48, 56), col("#ffb84a"), 18, 0.5)
        sh.fill(
            loop(
                [
                    L(x, y)
                    for x, y in (
                        (0, 1.05),
                        (0.8, 0.55),
                        (0.8, -0.55),
                        (0, -1.05),
                        (-0.8, -0.55),
                        (-0.8, 0.55),
                    )
                ],
                40,
            ),
            (col("#f6b04a"), RED * 1.1)[k % 2],
            1,
            K,
            3,
        )
        for y in (-0.5, 0, 0.5):
            sh.line([L(-0.78, y), L(0.78, y)], 2.2, K, 0.6)
        sh.line([L(0, -1.05), L(0, -1.6)], 5, RED)
    for a, h, v in zip(r.uniform(0, W, 60), r.uniform(0, W, 60), r.uniform(0.6, 1.3, 60)):
        sh.dot(
            (a + 22 * np.sin(v * t + a)) % W + 1j * ((h - 62 * v * t) % W),
            3 + 4 * (v - 0.5),
            SNOW,
            0.95,
        )


def finish():
    fibre = 1 + 0.018 * noise(4, 0.9, 6)[..., None]
    paper = 1 - 0.03 * np.clip(noise(8, 30), -1, 1)[..., None]
    return lambda im: _byte(im / 255.0 * fibre * paper + 0.01)
