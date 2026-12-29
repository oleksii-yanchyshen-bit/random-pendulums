"""The fir tree against the cats. The tree is a pendulum standing on its head, in nine springy storeys, with sixty
baubles on double pendulums; one after another the cats jump on it and hang there by their paws, until
it throws all of them off. Printed in four flat colours like a kitchen towel."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from festive.base import dice_of, motion  # noqa: F401
from oscillators import dangle
from painting import W, col

CREAM, RED, GREEN, DEEP = col("#f6ecd6"), col("#d8352a"), col("#2f7d4f"), col("#1d4f3a")
INK, OCHRE, BLUE = col("#22201f"), col("#eab03a"), col("#5b9fc0")
FURS = (INK, col("#e58a35"), col("#8f8c88"), CREAM, col("#8a5a3a"), INK, OCHRE)
N, STEP, FOOT = 9, 84.0, 540 + 176j
SNAP = 11.0
CATS = 7


def _tree(T, dice):
    """Angles of the storeys: gravity bends them, springs straighten, cats pull to their side."""
    a = dice.normal(0, 0.03, N)
    w = dice.normal(0, 0.25, N)
    side = np.where(np.arange(CATS) % 2, 1.0, -1.0) * dice.choice((-1, 1))
    when = 1.0 + 1.25 * np.arange(CATS) + dice.uniform(0, 0.3, CATS)
    level = np.array([2, 4, 3, 6, 5, 1, 7])
    out, sub = np.zeros((T, N)), 20
    h = 1 / 24 / sub
    up = np.arange(N)
    for f in range(T):
        out[f] = a
        for i in range(sub):
            t = f / 24 + i * h
            near = np.diff(np.concatenate([[0.0], a, [a[-1]]]))
            F = 420 * (near[1:] - near[:-1]) + 5.0 * np.sin(a) - 0.40 * w
            F[0] -= 150 * a[0]
            for k in range(CATS):
                if when[k] < t < SNAP:
                    since = t - when[k]
                    pull = 2.4 + 17 * np.exp(-4 * since) + 2.0 * np.sin(5.1 * since + k)
                    F += side[k] * pull * (up <= level[k]) * 0.8
            if t < SNAP:
                F += 4.2 * np.sin(1.9 * t) * (t > 4)
            w = w + h * F
            a = a + h * w
    return out, side, when, level


def ground(st):
    T, dice = st.T, dice_of(st)
    st.a, st.side, st.when, st.level = _tree(T, dice)
    way = 1j * np.exp(-1j * st.a)
    st.trunk = np.concatenate([np.full((T, 1), FOOT), FOOT + np.cumsum(STEP * way, 1)], 1)
    st.way = np.concatenate([way, way[:, -1:]], 1)
    tips, st.where = [], []
    for k in range(N):  # a storey is a skirt with teeth, and a bauble hangs from every tooth
        wide = 330 * (1 - k / (N + 0.6)) + 34
        teeth = 9 - (k + 1) // 2 * 1
        for u in np.linspace(-1, 1, max(3, teeth)):
            z = wide * u - 1j * (26 - 34 * u * u + 30)
            spring = 9 * np.sin(np.arange(T) / 24 * (5.2 + u) + 2 * k + 3 * u)
            tips.append(st.trunk[:, k] + 40 * way[:, k] + (z + 1j * spring) * way[:, k] / 1j)
            st.where.append((k, u))
    st.tips = np.array(tips).T
    n = st.tips.shape[1]
    b = np.stack([dice.uniform(-1.2, 1.2, n), dice.uniform(-1.6, 1.6, n)])
    st.balls = dangle(st.tips, b, (26, 25), dice.uniform(-3, 3, b.shape), g=9.0, drag=0.03, px=62)
    st.kind = dice.integers(0, 5, n)
    # cats: held by the paws, and the body and the tail are the pendulum
    hold = []
    for k in range(CATS):
        j = st.level[k]
        wide = (330 * (1 - j / (N + 0.6)) + 34) * 0.80
        hold.append(st.trunk[:, j] + (40 + st.side[k] * wide / 1j - 26) * way[:, j])
    st.hold = np.array(hold).T
    b = np.stack([dice.uniform(-1.3, 1.3, CATS), dice.uniform(-1.8, 1.8, CATS)])
    st.cats = dangle(st.hold, b, (74, 62), dice.uniform(-3, 3, b.shape), g=9.0, drag=0.02, px=110)
    f = min(int(24 * SNAP), T - 1)  # thrown off: every joint keeps its speed
    v = 24 * (st.hold[f] - st.hold[max(f - 2, 0)]) / 2
    st.fly = 0.7 * v + st.side * dice.uniform(260, 470, CATS) + 1j * dice.uniform(560, 860, CATS)
    st.spin = dice.uniform(5, 9, CATS) * -st.side
    sh = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    for x in range(-60, W + 90, 90):  # wallpaper
        for y in range(230, W + 90, 90):
            q = x + 45 * ((y // 90) % 2) + 1j * y
            sh.fill([q - 12, q + 17j, q + 12, q - 17j], col("#efdcb8"))
    sh.fill([0, W, W + 178j, 178j], RED)
    for x in range(0, W, 54):
        sh.fill([x + 178j, x + 27 + 146j, x + 54 + 178j], CREAM)
        sh.dot(x + 27 + 60j, 9, CREAM)
    window = [70 + 560j, 270 + 560j, 270 + 880j, 70 + 880j]
    sh.fill(window, BLUE, 1, INK, 13)
    for k in range(26):
        sh.dot(dice.uniform(84, 256) + 1j * dice.uniform(575, 866), 5, CREAM)
    sh.line([170 + 560j, 170 + 880j], 9, INK), sh.line([70 + 720j, 270 + 720j], 9, INK)
    return sh.image


def _cat(sh, z, k, t, scale=1.0, wild=False):
    """Hanging: paws up at the first joint, the head under them, a long belly, legs and a tail."""
    paw, mid, low = z
    fur = FURS[k]
    line = CREAM if fur is INK else INK
    d = (mid - paw) / max(abs(mid - paw), 1e-6)
    e = (low - mid) / max(abs(low - mid), 1e-6)
    n = 1j * d
    for m in (-1, 1):
        sh.line([mid - 34 * d + 13 * m * n, paw + 11 * m * n], 21 * scale, INK)
        sh.line([mid - 34 * d + 13 * m * n, paw + 11 * m * n], 13 * scale, fur)
        sh.line(
            [low + 12 * m * 1j * e, low + 34 * e + (14 + 6 * np.sin(9 * t + k)) * m * 1j * e],
            21,
            INK,
        )
        sh.line(
            [low + 12 * m * 1j * e, low + 34 * e + (14 + 6 * np.sin(9 * t + k)) * m * 1j * e],
            13,
            fur,
        )
    w = np.linspace(0, 1, 18)
    tail = (
        low
        + 8 * e
        + 74 * w * e * np.exp(1j * (1.1 * np.sin(4 * t + k) + 1.4 * w * np.sin(6 * t + k)))
    )
    sh.line(tail, 18, INK), sh.line(tail, 10, fur)
    body = curve([mid - 30 * d, mid + 8 * d, low - 14 * e, low + 6 * e], 20)
    sh.tape(body, np.linspace(50, 70, 20), INK), sh.tape(body, np.linspace(40, 60, 20), fur)
    sh.dot(low, 33, INK), sh.dot(low, 28, fur)
    if k % 3 == 1:
        for i in (6, 10, 14):
            v = 1j * (body[i + 1] - body[i]) / abs(body[i + 1] - body[i])
            sh.line([body[i] - 17 * v, body[i] + 17 * v], 7, INK)
    h = mid - 26 * d
    for m in (-1, 1):
        ear = h + 25 * m * n
        sh.fill(
            [ear - 17 * n * m - 14 * d, ear + 9 * m * n - 48 * d, ear + 10 * m * n - 2 * d],
            fur,
            1,
            INK,
            6,
        )
    sh.fill(oval(h, 44, 36, np.angle(n)), fur, 1, INK, 6)
    for m in (-1, 1):
        q = h + 17 * m * n - 4 * d
        sh.dot(q, 13, OCHRE if fur is not OCHRE else CREAM, 1, 1, 0, INK, 4)
        sh.dot(q + 3 * np.exp(1j * (3 * t + k)), 9 if wild else 6, INK)
        for a in (-0.22, 0.12):
            sh.line(
                [h + 26 * m * n + 12 * d, h + (54 * m * n) * np.exp(1j * a * m) + 12 * d], 3, line
            )
    sh.fill([h - 6 * n + 9 * d, h + 6 * n + 9 * d, h + 16 * d], RED)
    if wild:
        sh.fill(oval(h + 23 * d, 9, 8), RED, 1, INK, 4)


def _dog(sh, t, look):
    q = 905 + 178j
    bark = max(0.0, np.sin(9.4 * t)) * (np.sin(1.1 * t) > -0.2)
    z = curve([q + 82 + 24j, q + 128 + 70j, q + 112 + (112 + 22 * np.sin(14 * t)) * 1j], 14)
    sh.line(z, 27, INK), sh.line(z, 17, CREAM)
    sh.fill(
        loop([q - 70, q - 58 + 96j, q + 24 + 120j, q + 100 + 66j, q + 104], 50), CREAM, 1, INK, 9
    )
    h = q - 46 + 148j + 9j * bark
    sh.fill(
        loop(
            [
                h - 86 - 14j - 16j * bark,
                h - 62 + 22j,
                h - 14 + 50j,
                h + 48 + 34j,
                h + 54 - 26j,
                h - 10 - 44j - 14j * bark,
            ],
            60,
        ),
        CREAM,
        1,
        INK,
        9,
    )
    sh.fill(loop([h + 20 + 40j, h + 66 + 34j, h + 74 - 44j, h + 40 - 40j], 40), RED, 1, INK, 8)
    sh.dot(h - 88 + 4j, 13, INK)
    sh.dot(h - 22 + 18j, 14, CREAM, 1, 1, 0, INK, 5), sh.dot(h - 22 + 18j + 6 * look, 6, INK)
    if bark > 0.3:
        for a in (2.7, 3.1, 3.5):
            sh.line([h - 6 + 112 * np.exp(1j * a), h - 6 + 142 * np.exp(1j * a)], 9, RED)


def _bauble(sh, z, kind, i):
    a, b, c = z
    sh.line([a, b, c], 4, INK)
    d = (c - b) / max(abs(c - b), 1e-6)
    ink = (RED, OCHRE, BLUE, CREAM)[i % 4]
    if kind == 0:
        sh.dot(c, 19, ink, 1, 1, 0, INK, 5), sh.line([c - 15j * d, c + 15j * d], 6, INK)
    elif kind == 1:
        sh.fill([c - 24 * d, c + 15j * d, c + 27 * d, c - 15j * d], ink, 1, INK, 5)
    elif kind == 2:  # a gingerbread man has no fear
        for a in (0.7, 2.4, 3.9, 5.5):
            sh.line([c, c + 20 * np.exp(1j * a) * d], 12, col("#a9652f"))
        sh.dot(c - 17 * d, 11, col("#a9652f"), 1, 1, 0, INK, 3)
    elif kind == 3:
        for s in (0, 1, 2):
            e = 19 * np.exp(1j * s * np.pi / 3) * d
            sh.line([c - e, c + e], 7, CREAM)
    else:
        w = c + 11 * d * np.exp(1j * np.linspace(-0.3, 3.4, 12)) + 0
        w = np.concatenate([[c + 25 * d - 11 * d], w])
        sh.line([c - 6 * d + 9j * d, c + 26 * d + 9j * d], 11, CREAM), sh.line(w, 11, RED)


def paint(sh, st, f, t):
    z, way = st.trunk[f], st.way[f]
    pot = [FOOT - 66 - 66j, FOOT + 66 - 66j, FOOT + 84 + 28j, FOOT - 84 + 28j]
    sh.line(curve(z, 40), 40, INK), sh.line(curve(z, 40), 28, col("#8a5a3a"))
    sh.fill(pot, OCHRE, 1, INK, 11)
    sh.line([FOOT - 74 - 12j, FOOT + 74 - 12j], 13, RED)
    levels = np.array([k for k, _ in st.where])
    for k in range(N):  # from the bottom upwards, every skirt over the last
        tip = st.tips[f, levels == k]
        e = way[k]
        top = z[k] + (STEP + 54) * e
        edge = []
        for i, q in enumerate(tip):
            edge.append(q)
            if i + 1 < len(tip):
                edge.append((q + tip[i + 1]) / 2 + 30 * e)
        for shift, ink, line in ((7 - 6j, DEEP, None), (0, GREEN, INK)):
            shape = np.array([top - 26 * e / 1j, *edge, top + 26 * e / 1j]) + shift
            sh.fill(shape, ink, 1, line, 8 if line is not None else 0)
        for i, q in enumerate(tip[1:-1]):
            sh.line([q + 34 * e, q + 0.36 * (top - q) + 24 * e], 7, DEEP)
        for i in np.where(levels == k)[0]:
            _bauble(sh, st.balls[:, f, i], st.kind[i], i)
    e = way[-1]
    star = z[-1] + 74 * e
    rays = [
        star + (62 if i % 2 == 0 else 25) * e * np.exp(1j * (np.pi / 5 * i + 0.25 * np.sin(7 * t)))
        for i in range(10)
    ]
    sh.fill(rays, OCHRE, 1, INK, 9)
    for m in (-1, 1):
        sh.dot(star + 10 * m * e / 1j + 4 * e, 5, INK)
    sh.dot(star - 9 * e, 5 if t < SNAP else 9, INK)
    for k in range(CATS):
        c = st.cats[:, f, k]
        if t < st.when[k] - 0.55:
            continue
        if t < st.when[k]:  # the jump
            u = (t - st.when[k] + 0.55) / 0.55
            goal = st.hold[f, k]
            start = (W + 140 if st.side[k] > 0 else -140) + 200j
            q = start + (goal - start) * u + 1j * 230 * np.sin(np.pi * u)
            d = -(goal - start) / abs(goal - start)
            _cat(sh, (q, q + 74 * d, q + 134 * d), k, t)
        elif t < SNAP:
            _cat(sh, c, k, t)
        else:
            u = t - SNAP
            g = min(int(24 * SNAP), st.T - 1)
            old = st.cats[:, g, k]
            turn = np.exp(1j * st.spin[k] * u)
            q = old[1] + st.fly[k] * u - 460j * u * u
            if q.imag > -200:
                _cat(sh, q + (old - old[1]) * turn, k, t, 1.0, True)
    _dog(sh, t, np.exp(1j * (2.2 + 0.4 * np.sin(2 * t))))


def finish():
    y, x = np.mgrid[0:W, 0:W]
    weave = 1 + 0.030 * np.sin(x * np.pi / 2) + 0.030 * np.sin(y * np.pi / 2) + 0.03 * noise(3, 1.2)
    weave = weave.astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * weave)
