"""A leak that follows the logistic map. First every drop lands on the same person; then on two in turn, then four, eight, and then
nobody can say. Each drop leaves a wet spot on the wallpaper, a little lower than the last, and what grows
there is the whole diagram. The people with pots have double pendulums for limbs, pots on springs, and no luck; Feigenbaum counts.
Flat shapes and loose lines, as at UPA in the fifties."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

WALL, WALL2, FLOOR = col("#e9c46a"), col("#e3b854"), col("#c8553d")
TEAL, NAVY, PINK, CREAM = col("#2a7f86"), col("#22304f"), col("#f0a29a"), col("#fbf3df")
WATER, INK, SKIN, FAIR = col("#2f8fc4"), col("#1e1b22"), col("#f3c9a4"), col("#fbf1c9")
RATE = 96
FOLK = 13
LEFT, RIGHT = 70.0, 1010.0
FACES = (SKIN, col("#d99f72"), PINK, col("#b9d3c0"), col("#c99a7a"))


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
    n = int(T / 24 * RATE) + 1
    st.t0 = np.arange(n) / RATE
    end = 14.0
    # the tap is opened: slowly where the splittings are close together
    s = np.clip(st.t0 / end, 0, 1)
    a = np.interp(
        s,
        [0, 0.13, 0.28, 0.38, 0.45, 0.70, 0.80, 1],
        [2.75, 3.0, 3.36, 3.52, 3.58, 3.80, 3.835, 4.0],
    )
    x = np.zeros(n)
    x[0] = 0.62
    for i in range(1, n):
        x[i] = np.clip(a[i] * x[i - 1] * (1 - x[i - 1]) + dice.normal(0, 2e-4), 0.004, 0.996)
    st.x = LEFT + (RIGHT - LEFT) * x
    st.wall = 1000 - 610 * s  # where the wet spot is made
    st.home = np.linspace(LEFT + 8, RIGHT - 8, FOLK)
    near = np.argmin(abs(st.x[:, None] - st.home[None]), 1)
    st.hits = np.zeros((T, FOLK))
    fall = 0.42
    for i in range(n):
        f = int((st.t0[i] + fall) * 24)
        if f < T:
            st.hits[f, near[i]] += 1
    st.wet = np.array([st.hits[max(0, f - 14) : f + 1].sum(0) for f in range(T)])
    ph = dice.uniform(0, 6, FOLK)
    zero = st.home + 196j + 26j * (np.arange(FOLK) % 2)

    def force(t, z, v):
        f = min(int(t * 24), T - 1)
        run = 900 * np.clip(st.wet[f], 0, 6) / 6 * np.sin(13 * t + ph)
        return 130 * (zero - z) - 5200j * np.minimum(st.hits[f], 3) + run

    st.body = network(
        T, zero, [(0, 1)], 0.0, None, 1.0, 40 * np.exp(1j * ph), 0.0, 3.5, force=force, steps=20
    )
    pot = lambda f: st.body[min(f, T - 1)] + 98j
    st.pot = network(
        T,
        pot(0),
        [(0, 1)],
        0.0,
        None,
        1.0,
        0j * ph,
        0.0,
        4.0,
        force=lambda t, z, v: 420 * (pot(int(t * 24)) - z)
        - 9000j * np.minimum(st.hits[min(int(t * 24), T - 1)], 3)
        + 2500 * np.sin(9 * t + ph),
        steps=24,
    )
    hook = np.concatenate([st.body + r for r in (-17 + 22j, 17 + 22j, -10 - 30j, 10 - 30j)], 1)
    b = np.stack([dice.uniform(-1, 1, 4 * FOLK), dice.uniform(-1.5, 1.5, 4 * FOLK)])
    kick = (
        16
        * np.sin(np.arange(T)[:, None] / 24 * 11 + np.tile(ph, 4) + np.repeat([0, 3, 3, 0], FOLK))
        * np.clip(np.tile(st.wet, 4) / 4, 0, 1)
    )
    st.limb = dangle(
        hook, b, (30, 30), dice.uniform(-2, 2, b.shape), g=8.0, drag=0.06, px=52, extra=kick
    )
    st.kind = dice.permutation(FOLK)
    t = np.arange(T)[:, None] / 24
    root = np.array([-52 + 34j, -30 + 58j, 0 + 66j, 32 + 60j, 54 + 34j])
    st.hair = dangle(
        np.repeat(root[None], T, 0),
        np.array([[-2.0, -2.6, 3.0, 2.6, 2.0], [-0.8, -1.2, 1.6, 1.2, 0.8]]),
        (52, 58),
        0.0,
        g=8.0,
        drag=0.12,
        px=80,
        extra=4 * np.sin(2.7 * t),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * WALL))
    for k in range(0, 18, 2):
        sh.fill([60 * k, 60 * k + 60, 60 * k + 60 + 1080j, 60 * k + 1080j], WALL2)
    for k in range(40):  # a few loose stars, it is the fifties
        q = dice.uniform(0, W) + 1j * dice.uniform(330, 1000)
        for i in range(3):
            d = 8 * np.exp(1j * (np.pi * i / 3 + dice.uniform(0, 1)))
            sh.line([q - d, q + d], 2, CREAM, 0.8)
    sh.fill([0, W, W + 128j, 118j], FLOOR), sh.line([0 + 119j, W + 128j], 6, INK)
    sh.fill([0 + 1080j, W + 1080j, W + 1022j, 0 + 1014j], CREAM), sh.line(
        [0 + 1014j, W + 1022j], 6, INK
    )
    st.paper = Sheet(sh.image.copy())
    st.done = 0
    return sh.image


def _person(sh, st, f, t, k):
    q, j, kind = st.body[f, k], st.limb[:, f], st.kind[k]
    wet = st.wet[f, k]
    skin, coat = FACES[kind % 5], (TEAL, NAVY, CREAM, FLOOR, PINK, WATER)[kind % 6]
    for i in range(4):
        z = curve(j[:, i * FOLK + k], 12)
        sh.line(z, 6, INK)
        if i > 1:
            d = 1 if i == 3 else -1
            sh.fill(loop([z[-1] - 4 * d, z[-1] + 7j, z[-1] + 19 * d - 1j, z[-1] - 5j], 14), INK)
        else:
            sh.dot(z[-1], 6, skin, 1, 1, 0, INK, 2.5)
    shape = kind % 3
    body = (
        [(-24, 32), (24, 32), (15, -36), (-15, -36)],
        [(-12, 32), (12, 32), (30, -38), (-30, -38)],
        [(-19, 32), (19, 32), (20, -36), (-20, -36)],
    )[shape]
    sh.fill([q + x + 1j * y + 3 * np.sin(k) for x, y in body], coat), sh.line(
        [q + x + 1j * y for x, y in [*body, body[0]]], 3, INK
    )
    h = q + 58j
    w, u = (22, 27, 19)[shape], (28, 22, 33)[shape]
    sh.fill(oval(h + 2, w, u), skin), sh.line(oval(h, w, u), 3, INK)
    for m in (-1, 1):
        if wet > 2:
            sh.dot(h + 8 * m + 5j, 6, CREAM, 1, 1, 0, INK, 2.5), sh.dot(h + 8 * m + 5j, 2, INK)
        else:
            sh.line(curve([h + 8 * m - 5 + 5j, h + 8 * m + 3j, h + 8 * m + 5 + 5j], 6), 3, INK)
    sh.line([h, h + (11 if k % 2 else -11) - 3j, h - 6j], 3, INK)
    if wet > 2:
        sh.fill(oval(h - 15j, 8, 6 + 2 * np.sin(20 * t + k)), FLOOR, 1, INK, 2.5)
    else:
        sh.line(curve([h - 7 - 13j, h - 17j, h + 7 - 13j], 6), 3, INK)
    p = st.pot[f, k]
    s = 24
    if wet or st.wet[: f + 1, k].sum() > 0:  # whoever has once been hit wears a pot
        c = (col("#8fa3ad"), TEAL, FLOOR, col("#c98b2b"))[k % 4]
        sh.fill([p - s - 15j, p + s - 15j, p + s + 5 + 17j, p - s - 5 + 17j], c), sh.line(
            [p - s - 15j, p + s - 15j, p + s + 5 + 17j, p - s - 5 + 17j, p - s - 15j], 3.5, INK
        )
        d = 1 if k % 2 else -1
        sh.line([p + d * s, p + d * (s + 26) + 6j], 7, INK)


def _him(sh, st, f, t):
    q = 540 + 470j + 8j * np.sin(1.9 * t) + 14 * np.sin(1.2 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    jacket = col("#d8c39a")
    for m in (-1, 1):
        z = curve(
            [q + 50 * m - 118j, q + 128 * m - 90j, q + 150 * m - 10j + 14j * np.sin(7 * t + m)], 14
        )
        sh.line(z, 30, INK), sh.line(z, 24, jacket)
        w = z[-1]
        up = 1 + (int(t / 14 * 5) if m > 0 else int(t * 2) % 5)
        for i in range(min(up, 5)):
            a = np.exp(1j * (np.pi / 2 + 0.32 * (i - 2) * -m))
            sh.line([w + 6 * a, w + 38 * a], 11, INK), sh.line([w + 6 * a, w + 37 * a], 6, SKIN)
        sh.dot(w, 17, SKIN, 1, 1, 0, INK, 3.5)
    body = P((-64, -78), (64, -78), (84, -232), (-84, -232))
    sh.fill(body, jacket), sh.line([*body, body[0]], 4, INK)
    sh.fill(P((-24, -74), (24, -74), (0, -170)), CREAM), sh.line(
        P((-26, -76), (0, -170), (26, -76)), 4, INK
    )
    sh.line(P((0, -170), (0, -232)), 3.5, INK)
    for m in (-1, 1):
        z = curve(P((26 * m, -230), (34 * m, -290), (28 * m, -342)), 8)
        sh.line(z, 26, INK), sh.line(z, 19, NAVY)
        sh.fill(loop([z[-1] - 14 * m, z[-1] + 12j, z[-1] + 44 * m - 4j, z[-1] - 12j], 18), INK)
    for i in (0, 4, 1, 3, 2):  # long pale hair thrown back
        z = curve(q + st.hair[:, f, i], 14)
        sh.tape(z, np.linspace(46, 12, 14), INK), sh.tape(z, np.linspace(39, 6, 14), FAIR)
    face = loop(
        P((-50, 46), (-52, -10), (-38, -66), (0, -92), (38, -66), (52, -10), (50, 46), (0, 72)), 50
    )
    sh.fill(face + 4, SKIN), sh.line(np.append(face, face[0]), 4.5, INK)
    top = loop(
        P(
            (-56, 20),
            (-62, 66),
            (-20, 98),
            (34, 94),
            (64, 60),
            (56, 20),
            (40, 56),
            (0, 50),
            (-38, 60),
        ),
        50,
    )
    sh.fill(top, FAIR), sh.line(np.append(top, top[0]), 4.5, INK)
    for i in range(4):
        sh.line(
            curve(P((-36 + 18 * i, 60), (-20 + 18 * i, 82), (6 + 16 * i, 84 - 4 * i)), 8), 3, INK
        )
    look = 6 * np.sin(8 * t) if t > 8 else 6 * np.sign(np.sin(6 * t))
    for m in (-1, 1):
        z = q + 20 * m + 10j
        sh.dot(z, 12, CREAM, 1, 1, 0, INK, 3.5), sh.dot(z + look, 5, INK)
        sh.line(curve([z - 13 + 21j, z + 25j, z + 13 + 20j], 6), 5, col("#b59a5e"))
        sh.line(curve(P((21 * m, -22), (32 * m, -36), (27 * m, -52)), 8), 3, INK)
    sh.line(P((0, 6), (17, -24), (-2, -28)), 4.5, INK)
    sh.fill(loop(P((-24, -44), (0, -48), (24, -44), (12, -64), (-12, -64)), 24), CREAM, 1, INK, 4)
    sh.line(P((-20, -52), (20, -52)), 2.5, INK)


def paint(sh, st, f, t):
    while st.done < len(st.x) and st.t0[st.done] <= t:
        i = st.done
        st.paper.dot(st.x[i] + 1j * st.wall[i], 7.0, WATER, 0.9)
        if i % 9 == 0:
            st.paper.line(
                [st.x[i] + 1j * st.wall[i], st.x[i] + 1j * (st.wall[i] - 14)], 3, WATER, 0.7
            )
        st.done += 1
    sh.im[..., :3] = st.paper.image
    _him(sh, st, f, t)
    age = t - st.t0
    for i in np.where((age >= 0) & (age < 0.42))[0]:
        u = age[i] / 0.42
        q = st.x[i] + 1j * (1012 - 690 * u**1.6)
        sh.fill([q + 26j, q - 5.5 + 3j, q - 3 - 4j, q + 3 - 4j, q + 5.5 + 3j], WATER, 1, INK, 2)
    for k in [*range(1, FOLK, 2), *range(0, FOLK, 2)]:
        _person(sh, st, f, t, k)
    for i in np.where((age >= 0.42) & (age < 0.62))[0]:
        u = (age[i] - 0.42) / 0.2
        for m in (-1, -0.4, 0.4, 1):
            sh.dot(
                st.x[i] + 34 * m * u + 1j * (322 + 40 * u - 60 * u * u), 4 * (1 - 0.6 * u), WATER
            )


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 18)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
