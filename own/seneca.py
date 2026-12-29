"""It is not that we have little time, but that we waste much. Nero, his pupil, plays the lyre, and at
every note one ring runs over the mosaic, as over water; Seneca waits until the stones lie still. Every note is
louder than the last, and sets the lamps, the grapes and the mask swinging.
In the end it is Nero who goes to pieces. A Roman floor; every stone hangs on a spring."""

import numpy as np

from artists import Sheet, bobs, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, SAND, WHITE = col("#2c2826"), col("#e4d3ae"), col("#f5eeda")
RED, OCHRE, TEAL, ROSE = col("#a83a2c"), col("#cf9234"), col("#2f7f86"), col("#dba28a")
STONE = 10  # size of a stone
PLUCKS = (1.0, 3.4, 5.6, 7.6, 9.4)
LOUD = (0.75, 0.9, 1.05, 1.25, 1.5)
FALL = 10.8


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.hero = s.node((-2.35, -0.3), 0.4, 1.6)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(0.4, 0.7) * rng.choice((-1, 1)), 0.5)
    s.nero = s.node((2.75, -0.75), 0.4, 1.0)
    _home(s, s.nero, 24)
    s.vel[s.nero] = (rng.uniform(1.4, 2.0) * rng.choice((-1, 1)), 1.2)
    for x in (-0.05, 4.4):  # oil lamps
        top = s.node((x, 4.35), 0.1)
        s.drive[top] = _sway(rng, 0.08, 0.04, 0.4, 0.7)
        s.pendulum(top, 0.8, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.28), 0)
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * SAND))
    sh.fill([0, W, W + 1j * W, 1j * W], RED)
    sh.fill([24 + 24j, 1056 + 24j, 1056 + 1056j, 24 + 1056j], WHITE)
    sh.fill([90 + 90j, 990 + 90j, 990 + 990j, 90 + 990j], SAND, 1, INK, 12)
    sh.fill([96 + 96j, 984 + 96j, 984 + 290j, 96 + 290j], OCHRE * 0.95)
    sh.line([96 + 290j, 984 + 290j], 12, INK)
    for x in (540,):  # a column between the two
        sh.fill([x - 34 + 290j, x + 34 + 290j, x + 28 + 720j, x - 28 + 720j], WHITE, 1, INK, 10)
        sh.line([x - 6 + 300j, x - 5 + 715j], 10, SAND * 0.85)
        sh.fill([x - 62 + 720j, x + 62 + 720j, x + 62 + 762j, x - 62 + 762j], WHITE, 1, INK, 10)
        sh.fill([x - 56 + 262j, x + 56 + 262j, x + 56 + 298j, x - 56 + 298j], WHITE, 1, INK, 10)
    r = np.random.default_rng(9)
    n = W // STONE + 1
    gx, gy = np.meshgrid(np.arange(n) * STONE + STONE / 2, np.arange(n) * STONE + STONE / 2)
    p = (gx + 1j * gy).ravel() + r.uniform(-1.6, 1.6, n * n) + 1j * r.uniform(-1.6, 1.6, n * n)
    st.at = p
    st.angle = r.uniform(-0.14, 0.14, n * n)
    st.shade = r.normal(1.0, 0.055, (n * n, 1))
    st.kick = r.uniform(0.6, 1.4, n * n)
    st.spin = r.uniform(-1, 1, n * n)
    st.out = np.exp(1j * r.uniform(0, 2 * np.pi, n * n))
    # grapes and a mask; every note pushes them
    t = np.arange(st.T) / 24
    hooks = np.array([205, 385, 765]) + 985j
    src = st.Z(st.node[st.s.nero]) - 118 - 205j
    gust = np.zeros((st.T, 3), complex)
    for q, k in zip(PLUCKS, LOUD):
        way = hooks - src[min(int(24 * q), st.T - 1)]
        u = t[:, None] - q - abs(way) / 430
        gust += k * 44 * np.exp(-((u / 0.09) ** 2)) * (way / abs(way)).real
    top = hooks + 9 * np.sin(1.3 * t[:, None] + np.arange(3))
    a = r.uniform(0.5, 1.0, (2, 3)) * np.array([1, -1, 1])
    st.hung = dangle(top, a, (58, 66), r.uniform(-2, 2, (2, 3)), 9.0, 0.03, 1.1, extra=-gust)
    # corners of the unit stone: every pixel of a small stamp
    m = STONE - 1
    a = np.arange(-(m // 2), m // 2 + 1)
    st.sx, st.sy = np.meshgrid(a, a)
    st.mortar = _byte(col("#b9a888") * (0.80 + 0.05 * noise(4, 1.0))[..., None])
    return sh.image


def _edge(sh, t):
    run = 0.55 * t % 1
    for side in range(4):  # the waves on the edge really run
        turn = 1j**side
        for k in range(-1, 13):
            q = -492 + 82 * (k + run) - 480j
            z = [
                q - 41 - 26j,
                q - 36 + 10j,
                q - 6 + 28j,
                q + 22 + 14j,
                q + 16 - 6j,
                q + 2 - 2j,
                q + 12 - 20j,
                q + 41 - 26j,
            ]
            sh.fill(540 + 540j + turn * np.array(z), TEAL)
    for z in (57 + 57j, 1023 + 57j, 1023 + 1023j, 57 + 1023j):
        sh.fill([z - 33 - 33j, z + 33 - 33j, z + 33 + 33j, z - 33 + 33j], RED, 1, INK, 7)
        sh.dot(z, 17, OCHRE)


def _hanging(sh, h, one, two, k):
    up = (one - two) / (abs(one - two) + 1e-6)
    X = lambda x, y: two + up * (y - 1j * x)
    sh.line([h, one, two], 11, INK)
    sh.dot(one, 13, RED, 1, 1, 0, INK, 6)
    if k < 2:  # grapes
        ink = (col("#6d3a86"), col("#7d9a3a"))[k]
        for x, y in ((-26, 4), (0, 8), (26, 4), (-14, -20), (14, -20), (0, -43)):
            sh.dot(X(x, y), 17, ink, 1, 1, 0, INK, 6)
        sh.fill([X(-4, 20), X(-34, 40), X(-22, 16)], TEAL, 1, INK, 5)
    else:  # a mask from the theatre
        sh.dot(X(0, -14), 42, OCHRE, 1, 1.12, np.angle(up) - np.pi / 2, INK, 9)
        for m in (-1, 1):
            sh.dot(X(16 * m, -4), 9, INK)
        a = np.linspace(np.pi, 2 * np.pi, 12)
        sh.fill([X(22 * np.cos(v), -24 + 20 * np.sin(v)) for v in a], INK)


def _nero(sh, q, t, pluck, gone):
    skin = col("#edbd94")
    robe = [
        q - 128 - 330j,
        q - 112 - 130j,
        q - 48 - 82j,
        q + 48 - 82j,
        q + 112 - 130j,
        q + 128 - 330j,
    ]
    sh.fill(robe, col("#7c3a86"), 1, INK, 11)
    sh.line([q + 70 - 100j, q - 70 - 290j], 30, OCHRE)
    tip = 0.13 * np.sin(2.6 * t) - 0.10 * pluck
    e = np.exp(1j * tip)
    X = lambda x, y: q + e * complex(x, y)
    sh.fill(
        [X(0, 0) + 94 * np.cos(a) + 100j * np.sin(a) for a in np.linspace(0, 2 * np.pi, 40)],
        skin,
        1,
        INK,
        11,
    )
    for k in range(8):  # the curled fringe and the wreath
        sh.dot(
            X(-78 + 22 * k, 66 + 26 * np.sin(np.pi * k / 7)), 21, col("#b5662c"), 1, 1, 0, INK, 5
        )
    for k in range(9):
        a = np.pi * (0.06 + 0.88 * k / 8)
        sh.dot(
            X(104 * np.cos(a), 30 + 88 * np.sin(a)), 24, OCHRE, 1, 0.5, a + np.pi / 2 + tip, INK, 5
        )
    for m in (-1, 1):
        if gone > 0:
            sh.dot(X(36 * m, 18), 19, WHITE, 1, 1, 0, INK, 5)
            sh.dot(X(36 * m, 18), 8, INK)
        else:
            sh.line([X(36 * m - 20, 15), X(36 * m, 24), X(36 * m + 20, 15)], 11, INK)
        sh.dot(X(62 * m, -18), 17, ROSE)
    sh.line([X(4, 12), X(-12, -14), X(6, -18)], 9, INK)
    wide = 0.35 + 0.65 * pluck
    sh.dot(X(0, -52), 32, INK, 1, wide)
    sh.dot(X(0, -52 - 12 * wide), 17, RED, 1, 0.6 * wide)
    sh.line([X(-60, -92), X(-20, -106), X(20, -106), X(60, -92)], 20, col("#b5662c"))
    # the lyre; its strings are springs
    c = q - 118 - 205j
    for m in (-1, 1):
        z = curve([c + 24 * m - 74j, c + 82 * m - 30j, c + 48 * m + 40j, c + 78 * m + 105j], 24)
        sh.line(z, 27, INK)
        sh.line(z, 14, OCHRE)
    sh.line([c - 74 + 88j, c + 74 + 88j], 26, INK)
    sh.line([c - 74 + 88j, c + 74 + 88j], 13, OCHRE)
    sh.fill(oval(c - 76j, 60, 30), OCHRE, 1, INK, 9)
    for k in range(3):
        u = np.linspace(0, 1, 18)
        z = c - 52j + 138j * u + 22 * (k - 1) + 17 * pluck * np.sin(np.pi * u) * np.sin(38 * t + k)
        sh.line(z, 7, INK)
    hand = c + 28 + 46 * pluck + 5j
    sh.line(curve([q + 60 - 150j, q + 10 - 230j, hand], 14), 48, INK)
    sh.line(curve([q + 60 - 150j, q + 10 - 230j, hand], 14), 28, skin)
    sh.dot(hand, 27, skin, 1, 1, 0, INK, 8)


def paint(sh, st, f, t):
    s = st.s
    last = [p for p in PLUCKS if p <= t]
    pluck = float(np.exp(-3.2 * (t - last[-1]))) if last else 0.0
    gone = np.clip((t - FALL) / 1.5, 0, 1)
    hero, nero = st.Z(st.node[s.hero, f]), st.Z(st.node[s.nero, f])
    look = 0.9 if gone > 0 else (-0.2 - 0.3j if pluck < 0.5 else 0.8 + 0.3j)
    _sit(sh, st, hero, 142, 0.04 * np.sin(1.4 * t), t, look, True)
    _edge(sh, t)
    for k in range(3):
        _hanging(sh, *st.hung[:, f, k], k)
    bare = sh.im[..., :3].copy()
    if t < FALL:  # he puts his whole body into it
        nero = nero + 34j * abs(np.sin(6 * (t - (last[-1] if last else 0)))) * pluck
    _nero(sh, nero, t, pluck if t < FALL else 1.0, gone)
    his = np.any(sh.im[..., :3] != bare, axis=-1)
    if last and t < FALL and t - last[-1] < 1.3:
        sh.text("LA!", nero + 10 + 185j + 8j * np.sin(20 * t), 118, RED, 1, 0.12)
    for joints, up, k in bobs(st, f):
        z = joints[-1]
        sh.line(joints, 12, INK)
        sh.fill(loop([z + 46j * up, z - 26 * up, z - 46j * up, z + 14 * up], 30), OCHRE, 1, INK, 9)
        sh.fill(
            loop([z + 46 * 1j * up + 6 * up, z + 62j * up + 40 * up, z + 32j * up + 16 * up], 20),
            RED,
        )
    # and now it is broken into stones
    pic = sh.image
    p, n = st.at, W
    ix = np.clip(p.real.astype(int), 0, n - 1)
    iy = np.clip(n - 1 - p.imag.astype(int), 0, n - 1)
    half = 2
    c = np.zeros((len(p), 3))
    for dx in (-half, 0, half):
        for dy in (-half, 0, half):
            c += pic[np.clip(iy + dy, 0, n - 1), np.clip(ix + dx, 0, n - 1)]
    c = c / 9
    move = np.zeros(len(p), complex)
    turn = st.angle.copy()
    src = nero - 118 - 205j
    lift = np.zeros(len(p))
    for q, k in zip(
        PLUCKS, LOUD
    ):  # rings run over the floor, and each stone rides on its own spring
        for m, z in (
            (1.0, src),
            (0.45, 2160 - src.real + 1j * src.imag),
            (0.45, 1j * src.imag - src.real),
        ):
            # the weaker two come back from the walls
            way = p - z
            far = abs(way)
            u = np.clip(t - q - far / 430, 0, 9)
            ring = k * m * np.exp(-2.1 * u) * np.sin(10.5 * st.kick**0.25 * u) / (1 + far / 1100)
            lift += ring
            move += 30 * ring * (way / (far + 1) + 0.30 * st.out)
            turn += 0.9 * ring * st.spin
    c = c * (1 + 0.42 * np.clip(lift, -0.7, 0.7))[:, None]  # light on the slopes
    if t > FALL:  # he falls to pieces, from the wreath down
        inside = his[iy, ix]
        start = (
            FALL + 0.9 * np.clip((nero.imag + 170 - p.imag) / 480, 0, 1) + 0.25 * (st.kick - 0.6)
        )
        u = np.clip(t - start, 0, None) * inside
        drop = 520 * u * u
        floor = 112 + 95 * st.kick * np.exp(-(((p.real - nero.real) / 130) ** 2)) * (
            0.5 + 0.5 * abs(st.spin)
        )
        land = np.minimum(drop, np.maximum(0, p.imag - floor))
        move += -1j * land + np.where(u > 0, 70 * st.spin * np.clip(u, 0, 0.8), 0)
        turn += np.where(u > 0, 5 * st.spin * np.clip(u, 0, 0.9), 0)
    q = p + move
    c = np.clip(c * st.shade, 0, 255)
    out = st.mortar.copy()
    m = (STONE - 2.4) / 2
    order = np.argsort(abs(move), kind="stable")
    q, turn, c = q[order], turn[order], c[order]
    cs, sn = np.cos(turn)[:, None], np.sin(turn)[:, None]
    X, Y = st.sx.ravel()[None], st.sy.ravel()[None]
    fx, fy = q.real - np.floor(q.real), q.imag - np.floor(q.imag)
    rx, ry = X - fx[:, None], Y - fy[:, None]
    inside = (abs(cs * rx + sn * ry) < m) & (abs(-sn * rx + cs * ry) < m)
    px = (np.floor(q.real)[:, None] + X).astype(int)
    py = n - 1 - (np.floor(q.imag)[:, None] + Y).astype(int)
    keep = inside & (px >= 0) & (px < n) & (py >= 0) & (py < n)
    bevel = 1 + 0.10 * np.clip((-(rx) + ry) / m, -1, 1)
    who = np.broadcast_to(np.arange(len(q))[:, None], keep.shape)[keep]
    out[py[keep], px[keep]] = np.clip(c[who] * bevel[keep][:, None], 0, 255).astype(np.uint8)
    sh.im[..., :3] = out
    if t > FALL + 2.2:
        g = np.clip((t - FALL - 2.2) * 3, 0, 1)
        z = oval(700 + 830j, 250 * g + 1, 62 * g + 1)
        if g > 0.6:
            sh.fill([600 + 790j, hero + 128 + 60j, 660 + 780j], WHITE, 1, INK, 9)
        sh.fill(z, WHITE, 1, INK, 7)
        if g > 0.9:
            sh.text("WHERE WAS I?", 700 + 813j, 50, INK, 1, 0, "DejaVu Serif")
