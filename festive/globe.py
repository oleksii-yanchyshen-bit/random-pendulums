"""A child has been given a snow globe and shakes it. Those who live in it see it differently: eleven houses on springs
bend like grass, twenty-four lamps and bells swing, skaters fly about with all their limbs, and four hundred
flakes are carried round. It grows quiet, they get up and dust themselves; then come the mittens again. Linocut.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from festive.base import dice_of, motion  # noqa: F401
from oscillators import dangle
from painting import W, col

NIGHT, SKY, ICE, WHITE = col("#132a4e"), col("#2f6ea3"), col("#a9d2e6"), col("#f8f6ee")
RED, YELLOW, SKIN = col("#df3f33"), col("#f7c33c"), col("#f3c9a5")
R, HEART = 392, 540 + 486j
SHAKES = (1.6, 6.4, 11.0)
FLOOR = -150.0


def _shake(t, dice_phase):
    x = 0.0
    for k, at in enumerate(SHAKES):
        u = (t - at) / 1.5
        x = x + np.where(
            (u > 0) & (u < 1),
            np.sin(np.pi * np.clip(u, 0, 1)) * np.sin(2 * np.pi * 4 * u + 0.4 * k),
            0,
        )
    return x


def ground(st):
    T, dice = st.T, dice_of(st)
    t = np.arange(T) / 24
    s = _shake(t, 0)
    st.move = 84 * s + 42j * _shake(t - 0.08, 0) * np.cos(7 * t)
    st.tilt = 0.20 * _shake(t - 0.05, 0)
    push = np.gradient(np.gradient(st.move)) * 24**2
    # houses: angles of reeds that touch one another
    m = 11
    st.home = np.linspace(-322, 322, m) + dice.uniform(-8, 8, m)
    st.tall = dice.uniform(150, 262, m) * (1 - 0.35 * (np.linspace(-1, 1, m)) ** 2)
    a = np.zeros((2, m))
    w = np.zeros((2, m))
    st.lean = np.zeros((T, 2, m))
    own = dice.uniform(48, 95, m)
    sub = 16
    h = 1 / 24 / sub
    for f in range(T):
        st.lean[f] = a
        for _ in range(sub):
            near = np.pad(a[0], 1, mode="edge")
            F0 = (
                -own * a[0]
                - 30 * a[0] ** 3
                + 16 * (near[2:] + near[:-2] - 2 * a[0])
                + 40 * (a[1] - a[0])
                - 0.75 * w[0]
            )
            F0 = F0 - 0.0052 * push[f].real * (1 + 0.2 * np.sin(np.arange(m)))
            F1 = -70 * (a[1] - a[0]) - 0.55 * w[1] - 0.0060 * push[f].real
            w = w + h * np.stack([F0, F1])
            a = a + h * w
    # flakes in the water: it swirls when shaken, and they sink
    n = 400
    q = 380 * np.sqrt(dice.uniform(0, 1, n)) * np.exp(1j * dice.uniform(0, 2 * np.pi, n))
    q = q.real + 1j * np.maximum(q.imag, FLOOR + 8)
    v = np.zeros(n, complex)
    st.flake = np.zeros((T, n), complex)
    st.size = dice.uniform(6, 13, n)
    swirl = 0.0
    phase = dice.uniform(0, 6, n)
    for f in range(T):
        st.flake[f] = q
        swirl = 0.962 * swirl + 0.34 * s[f]
        rough = min(1.0, abs(swirl) + 0.8 * abs(s[f]))
        for _ in range(4):
            flow = 1j * q * 1.9 * swirl + 330 * rough * (
                np.sin(q.imag / 70 + 2.1 * t[f] + phase)
                + 1j * np.sin(q.real / 62 + 1.6 * t[f] + 1.3 * phase)
            )
            flow += 130j * rough - 62j + 26 * np.sin(1.4 * t[f] + phase)
            v += (flow - v) * 0.16
            lying = (q.imag <= FLOOR + 6) & (rough < 0.12)
            q = q + np.where(lying, 0, v) / 96
            far = abs(q) > R - 16
            q = np.where(far, q / np.maximum(abs(q), 1) * (R - 16), q)
            q = q.real + 1j * np.maximum(q.imag, FLOOR + 5)
    # people: thrown up, and falling again
    p = 6
    z = np.linspace(-280, 280, p) + 1j * (FLOOR + 22)
    v = np.zeros(p, complex)
    g = np.zeros(p)
    o = np.zeros(p)
    st.folk, st.turn = np.zeros((T, p), complex), np.zeros((T, p))
    for f in range(T):
        st.folk[f], st.turn[f] = z, g
        hit = abs(s[f]) > 0.35
        for _ in range(8):
            F = -620j * np.ones(p) - 0.5 * v
            if hit:
                F = (
                    F
                    - 0.55 * push[f]
                    + 1j * 2100 * dice.uniform(0.2, 1, p)
                    + dice.normal(0, 900, p)
                )
                o = o + dice.normal(0, 0.55, p)
            low = z.imag < FLOOR + 22
            F += np.where(low, 1j * 90 * (FLOOR + 22 - z.imag) - 7 * v.real - 5j * v.imag, 0)
            o = o + (np.where(low, -26 * np.sin(g) - 5 * o, 0)) / 192
            v = v + F / 192
            z = z + v / 192
            out = abs(z) > R - 60
            e = z / np.maximum(abs(z), 1)
            v = np.where(out & ((v * e.conj()).real > 0), v - 1.6 * (v * e.conj()).real * e, v)
            z = np.where(out, e * (R - 60), z)
            g = g + o / 192
    hook = np.concatenate(
        [st.folk + np.exp(1j * st.turn) * r for r in (-21 + 32j, 21 + 32j, -13 - 19j, 13 - 19j)], 1
    )
    b = np.stack([dice.uniform(-0.8, 0.8, 4 * p), dice.uniform(-0.8, 0.8, 4 * p)])
    swing = 9 * np.sin(
        6 * t[:, None] + np.repeat([0, np.pi, np.pi, 0], p) + np.tile(np.arange(p), 4)
    )
    st.limb = dangle(hook, b, (33, 31), 0.0, g=8.0, drag=0.10, px=50, extra=swing)
    # lanterns under the eaves
    st.eave = np.array([[k, side] for k in range(m) for side in (-1, 1)] + [[5, 0], [5, 0]])
    tops = (
        np.stack([_eave(st, slice(None), int(k), side) for k, side in st.eave], 1)
        + st.move[:, None]
    )
    c = tops.shape[1]
    b = np.stack([dice.uniform(-0.6, 0.6, c), dice.uniform(-0.8, 0.8, c)])
    st.lamp = (
        dangle(tops, b, (17, 17), dice.uniform(-2, 2, b.shape), g=9.0, drag=0.06, px=60)
        - st.move[None, :, None]
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * RED))
    for k in range(40):  # wallpaper of the nursery, cut with a wide gouge
        a = 2 * np.pi * k / 40
        e = np.exp(1j * a)
        sh.line(
            [HEART + 100j + 470 * e, HEART + 100j + 900 * e], 13 if k % 2 else 26, col("#f0705a")
        )
    sh.fill([0, W, W + 96j, 96j], NIGHT)
    return sh.image


def _eave(st, f, k, side):
    """A corner of the roof of house ``k``, from the middle of the globe."""
    e = np.exp(-1j * st.lean[f, 0, k])
    g = np.exp(-1j * st.lean[f, 1, k])
    return st.home[k] + 1j * FLOOR + 1j * st.tall[k] * e + side * 42 * g


def _house(sh, X, st, f, k):
    e, g = np.exp(-1j * st.lean[f, 0, k]), np.exp(-1j * st.lean[f, 1, k])
    foot = st.home[k] + 1j * FLOOR
    top = foot + 1j * st.tall[k] * e
    wide = 34
    u = np.linspace(0, 1, 8)
    bend = foot + 1j * st.tall[k] * u * np.exp(-1j * st.lean[f, 0, k] * u) / 1
    top = bend[-1]
    wall = (WHITE, YELLOW, ICE, RED)[k % 4]
    left = bend - wide * np.exp(-1j * st.lean[f, 0, k] * u)
    right = bend + wide * np.exp(-1j * st.lean[f, 0, k] * u)
    sh.fill(X(np.concatenate([left, right[::-1]])), wall, 1, NIGHT, 7)
    for i in range(1, int(st.tall[k] // 42) + 1):
        j = min(6, int(i * 42 / st.tall[k] * 7))
        for m in (-1, 1):
            q = bend[j] + 12 * m * e - 10j * e
            sh.fill(
                X(
                    np.array(
                        [
                            q - 6 * e - 9j * e,
                            q + 6 * e - 9j * e,
                            q + 6 * e + 9j * e,
                            q - 6 * e + 9j * e,
                        ]
                    )
                ),
                YELLOW if wall is not YELLOW else NIGHT,
                1,
                NIGHT,
                4,
            )
    if k == 5:  # a little church, with a pear of a dome
        dome = np.array(
            [-30, -40 + 26j, -22 + 56j, -5 + 74j, 0 + 104j, 5 + 74j, 22 + 56j, 40 + 26j, 30]
        )
        sh.fill(X(top + g * dome), YELLOW, 1, NIGHT, 7)
        sh.line(X(top + g * np.array([102j, 134j])), 7, NIGHT), sh.line(
            X(top + g * np.array([-10 + 121j, 10 + 121j])), 7, NIGHT
        )
    else:
        sh.fill(X(top + g * np.array([14 + 20j, 14 + 58j, 26 + 58j, 26 + 10j])), NIGHT)
        sh.fill(
            X(top + g * np.array([-42 - 4j, 52j, 42 - 4j])),
            RED if wall is not RED else SKY,
            1,
            NIGHT,
            7,
        )
        sh.line(X(top + g * np.array([-40 + 2j, 52j, 40 + 2j])), 10, WHITE)


def _person(sh, X, st, f, t, k):
    p = st.folk.shape[1]
    q, e = st.folk[f, k], 1.6 * np.exp(1j * st.turn[f, k])
    coat = (RED, YELLOW, WHITE, ICE)[k % 4]
    j = st.limb[:, f]
    for i in range(4):
        z = X(j[:, i * p + k])
        sh.line(z, 21, NIGHT), sh.line(z[:2], 11, coat)
        if i > 1:
            sh.line([z[2] - 9, z[2] + 13], 5, WHITE)
    sh.fill(X(q + e * np.array([-15 + 24j, 15 + 24j, 20 - 18j, -20 - 18j])), coat, 1, NIGHT, 6)
    h = X(q + 40j * e)
    sh.dot(h, 27, SKIN, 1, 1, 0, NIGHT, 5)
    fast = abs(st.folk[min(f + 1, st.T - 1), k] - q) > 7
    for m in (-1, 1):
        sh.dot(h + e * (6 * m + 2j), 5, NIGHT)
    if fast:
        sh.dot(h - 7j * e, 8, NIGHT)
    sh.fill(
        X(q + e * np.array([-17 + 46j, 17 + 46j, 4 + 74j])),
        (NIGHT, RED)[coat is not RED],
        1,
        NIGHT,
        4,
    )
    sh.dot(X(q + e * (4 + 76j)), 7, WHITE)


def paint(sh, st, f, t):
    c = HEART + st.move[f]
    e = np.exp(1j * st.tilt[f])
    X = lambda z: c + e * np.asarray(z)
    # the child behind it: a hat, eyes and a very red nose
    h = 540 + 930j + 0.25 * st.move[f]
    joy = min(1.0, 1.4 * abs(_shake(t, 0)) + abs(_shake(t - 0.15, 0)))
    sh.fill(
        loop(
            [
                h - 190 - 130j,
                h - 205 + 10j,
                h - 120 + 110j,
                h + 120 + 110j,
                h + 205 + 10j,
                h + 190 - 130j,
            ],
            80,
        ),
        SKIN,
        1,
        NIGHT,
        12,
    )
    sh.fill(
        loop([h - 212 + 36j, h - 150 + 190j, h + 150 + 190j, h + 212 + 36j, h + 74j], 80),
        SKY,
        1,
        NIGHT,
        12,
    )
    sh.line(curve([h - 206 + 40j, h + 78j, h + 206 + 40j], 30), 46, NIGHT), sh.line(
        curve([h - 206 + 40j, h + 78j, h + 206 + 40j], 30), 30, WHITE
    )
    for m in (-1, 1):
        q = h + 82 * m - 4j
        sh.fill(oval(q, 44, 40), WHITE, 1, NIGHT, 9)
        look = (st.move[f] / 7).real + 14 * np.sin(1.1 * t) - 14j
        sh.dot(q + look, 19, NIGHT), sh.dot(q + look + 5 + 6j, 6, WHITE)
        sh.line(
            curve(
                [
                    q - 40 + (46 + 16 * joy) * 1j,
                    q + (60 + 16 * joy) * 1j,
                    q + 40 + (46 + 16 * joy) * 1j,
                ],
                12,
            ),
            12,
            NIGHT,
        )
    # the globe
    sh.dot(c, R + 12, NIGHT)
    sh.dot(c, R, SKY)
    for k in range(5):
        sh.line(
            X((R - 42 - 26 * k) * np.exp(1j * np.linspace(0.5 + 0.12 * k, 1.25 + 0.1 * k, 16))),
            9,
            ICE,
            0.8,
        )
    a = np.arcsin(FLOOR / R)
    snow = R * np.exp(1j * np.linspace(np.pi - a, 2 * np.pi + a, 60))
    for k in (0, 10, 1, 9, 2, 8, 3, 7, 4, 6, 5):
        _house(sh, X, st, f, k)
    sh.fill(X(snow), WHITE, 1, NIGHT, 7)
    for k in range(9):
        sh.line(
            X(
                np.array(
                    [
                        -300 + 70 * k + 1j * (FLOOR - 34 - 13 * (k % 3)),
                        -262 + 70 * k + 1j * (FLOOR - 40 - 13 * (k % 3)),
                    ]
                )
            ),
            7,
            ICE,
        )
    for i in range(st.lamp.shape[2]):
        z = X(st.lamp[:, f, i])
        sh.line(z, 4, NIGHT), sh.dot(z[2], 9, YELLOW if i % 2 else RED, 1, 1, 0, NIGHT, 4)
    for k in range(st.folk.shape[1]):
        _person(sh, X, st, f, t, k)
    for k, q in enumerate(st.flake[f]):
        z, r = X(q), st.size[k]
        if r > 10.5:
            for m in range(3):
                d = r * np.exp(1j * (m * np.pi / 3 + 0.05 * q.real / 5 + k))
                sh.line([z - d, z + d], 4, WHITE)
        else:
            sh.dot(z, 0.62 * r, WHITE)
    sh.line(c + (R - 30) * np.exp(1j * np.linspace(2.3, 2.9, 20)), 17, WHITE)
    base = np.array([-236 - 344j, 236 - 344j, 290 - 462j, -290 - 462j])
    sh.fill(X(base), RED, 1, NIGHT, 13)
    sh.line(X(np.array([-252 - 388j, 252 - 388j])), 13, YELLOW), sh.line(
        X(np.array([-270 - 426j, 270 - 426j])), 8, WHITE
    )
    grab = max(0.0, max(1 - abs(t - at - 0.75) / 1.25 for at in SHAKES))
    grab = min(1.0, 2.2 * grab)
    for m in (-1, 1):  # mittens
        q = X(m * (R - 12) - 60j) + m * 300 * (1 - grab) - 60j * (1 - grab)
        arm = [q + m * 60 - 30j, q + m * 330 - 190j]
        sh.line(arm, 170, NIGHT), sh.line(arm, 146, YELLOW)
        sh.fill(
            loop(
                [
                    q - m * 62 + 74j,
                    q + m * 20 + 100j,
                    q + m * 104 + 40j,
                    q + m * 104 - 70j,
                    q + 0 - 96j,
                    q - m * 66 - 40j,
                ],
                60,
            ),
            SKY,
            1,
            NIGHT,
            12,
        )
        sh.fill(
            loop([q - m * 84 + 112j, q - m * 22 + 140j, q + m * 36 + 84j, q - m * 10 + 40j], 40),
            SKY,
            1,
            NIGHT,
            12,
        )
        for k in range(3):
            d = 26 * np.exp(1j * k * np.pi / 3)
            sh.line([q + m * 24 - 10j - d, q + m * 24 - 10j + d], 9, WHITE)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    cut = (
        np.sin((y + 20 * noise(8, 50) + 0.25 * x) / 3.1) + 0.7 * noise(9, 1.0) + 0.7 * noise(10, 18)
    )
    bare = np.clip((cut - 1.7) * 1.3, 0, 0.6).astype(np.float32)[..., None]
    paper = WHITE.astype(np.float32)

    def press(im):
        v = im.astype(np.float32) / 255
        return _byte(v + (paper - v) * bare)

    return press
