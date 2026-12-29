"""The idea came to Weinberg at the wheel, driving to work in his red Camaro. When the world was hot, all the carriers of
the electroweak force were the same light, quick beasts. Then it cooled, something thick filled all space, and
it stuck to the W and the Z and made them fat, while the photon tore on as before. Painted as hot rods
were in those years, after Ed Roth: bulging eyes, tongues, flames, and all of it on double pendulums.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

HOT, FIRE, COLD, ICE = col("#ffb21e"), col("#ff6a1a"), col("#19b5b0"), col("#0e7f93")
INK, WHITE, RED, DEEP = col("#120d16"), col("#fffaf0"), col("#e3151d"), col("#8f0a18")
YELLOW, GOO, SLIME = col("#ffe52e"), col("#ff5fa8"), col("#c92c7c")
CHROME, SKIN, FLUSH = col("#cfd9e2"), col("#f6b58c"), col("#e07f62")
BEAST = [col(c) for c in ("#8cd21f", "#f4731c", "#9a4bd8")]  # W, W, Z once they are heavy
LIGHT, HEAVY = 4, 12
N = LIGHT + HEAVY
COOL = 5.4


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _bubble(t):
    return max(0.0, 760 * (t - COOL)) if t > COOL else 0.0


SEED = 800 + 830j  # where it begins to cool


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    z = dice.uniform(80, 1000, N) + 1j * dice.uniform(560, 1000, N)
    v = 520 * np.exp(1j * dice.uniform(0, 2 * np.pi, N))
    hook = np.concatenate([np.zeros(LIGHT), dice.permutation(np.linspace(60, 1020, HEAVY))]) + 1110j
    rope = np.concatenate(
        [np.zeros(LIGHT), np.where(np.arange(HEAVY) % 2, 190, 400) + dice.uniform(-30, 30, HEAVY)]
    )
    order = LIGHT + np.argsort(hook[LIGHT:].real)
    fat = np.zeros(N)
    st.z, st.fat = np.zeros((T, N), complex), np.zeros((T, N))
    h, sub = 1 / 24 / 10, 10
    for f in range(T):
        st.z[f], st.fat[f] = z, fat
        for i in range(sub):
            t = f / 24 + i * h
            caught = (np.arange(N) >= LIGHT) & (abs(z - SEED) < _bubble(t))
            fat += h * 1.6 * np.where(caught | (fat > 0), 1 - fat, 0)
            stuck = fat > 0
            F = np.zeros(N, complex)
            d = z[:, None] - z[None]
            a = abs(d) + 1e3 * np.eye(N)
            reach = 84 + 34 * (fat[:, None] + fat[None])
            F += (np.where(a < reach, 60 * (reach - a), 0) * d / a).sum(1)
            far = abs(z - hook) + 1e-6
            F += np.where(
                stuck, -1100j - 26 * np.maximum(far - rope, 0) * (z - hook) / far - 0.35 * v, 0
            )
            for p, q in zip(
                order[:-1], order[1:]
            ):  # threads of the thick stuff from one to the next
                if stuck[p] and stuck[q]:
                    e = z[q] - z[p]
                    pull = 5 * (abs(e) - 190) * e / max(abs(e), 1)
                    F[p] += pull
                    F[q] -= pull
            free = ~stuck
            speed = 520 + 160 * free * (t > COOL)
            F += np.where(free, 4 * v * (speed / np.maximum(abs(v), 1) - 1), 0)
            v = v + h * F
            z = z + h * v
            x, y = z.real, z.imag
            v = np.where((x < 55) & (v.real < 0) | (x > 1025) & (v.real > 0), -v.conj(), v)
            v = np.where(((y < 500) & (v.imag < 0) | (y > 1040) & (v.imag > 0)) & free, v.conj(), v)
    r = 40 + 34 * st.fat
    root = np.concatenate([st.z - 0.8 * r, st.z + 0.8 * r, st.z - 0.35j * r], 1)
    b = np.stack([dice.uniform(-2.6, 2.6, 3 * N), dice.uniform(-2.8, 2.8, 3 * N)])
    st.arms = dangle(
        root, b, (44, 42), dice.uniform(-6, 6, b.shape), g=7.0, drag=0.06, px=170, steps=14
    )
    # flames want to go backwards, as pendulums want to go down
    b = np.stack([dice.uniform(-1.4, 1.4, 26), dice.uniform(-2.0, 2.0, 26)])
    st.flame = swarm(T, b, dice.uniform(-5, 5, (2, 26)), (0.9, 0.85), 11.0, 0.02, 1.0)
    b = np.stack([dice.uniform(0.2, 1.2, 9), dice.uniform(-1.5, 1.5, 9)])
    st.wind = swarm(T, b, dice.uniform(-4, 4, (2, 9)), (0.62, 0.55), 7.0, 0.02, 1.0)
    sh = Sheet(_byte(np.ones((W, W, 3)) * HOT))
    for k in range(28):  # a hot sky
        a, w = 2 * np.pi * k / 28, np.pi / 56
        c = 560 + 470j
        sh.fill([c, c + 1200 * np.exp(1j * (a - w)), c + 1200 * np.exp(1j * (a + w))], FIRE)
    st.grain = noise(5, 1.0)
    return sh.image


def _beast(sh, st, f, t, k):
    z, fat = st.z[f, k], st.fat[f, k]
    r = 40 + 34 * fat
    v = st.z[min(f + 1, st.T - 1), k] - st.z[max(f - 1, 0), k]
    c = YELLOW if k < LIGHT else YELLOW + fat * (BEAST[k % 3] - YELLOW)
    dark = 0.72 * c
    j = st.arms[:, f]
    speed = abs(v)
    if fat < 0.2 and speed > 4:  # it flies
        d = v / speed
        for m in (-1, 0, 1):
            a = z + 20j * m * d - 34 * d
            sh.line([a, a - (70 + 24 * (m == 0)) * d], 9, WHITE)
    for m in (0, 1):
        w = curve(j[:, m * N + k], 14)
        sh.line(w, 22 + 8 * fat, INK)
        sh.line(w, 11 + 8 * fat, c)
        e = w[-1]
        d = (w[-1] - w[-2]) / abs(w[-1] - w[-2])
        for a in (-0.7, 0, 0.7):  # claws
            q = d * np.exp(1j * a)
            sh.line([e, e + 21 * q], 13, INK)
            sh.line([e, e + 17 * q], 6, c)
    ang = np.linspace(0, 2 * np.pi, 70, endpoint=False)
    hair = 1 + (0.13 * (np.arange(70) % 2)) * (1 - 0.4 * fat)
    sag = 1 + 0.10 * fat * np.sin(9 * t + k)
    body = z + r * hair * (np.cos(ang) * (1 + 0.16 * fat) / sag + 1j * np.sin(ang) * sag)
    sh.fill(body, c, 1, INK, 9)
    if fat > 0.3:
        for y in (0.55, 0.8):  # folds of the belly
            sh.line(
                z
                - 1j * y * r
                + 0.55
                * r
                * np.exp(1j * np.linspace(np.pi + 0.5, 2 * np.pi - 0.5, 14))
                * (1.1 - 0.4 * y)
                + 0.2j * r,
                6,
                dark,
            )
    # jaws and tongue
    gape = 0.30 + 0.10 * np.sin(8 * t + 2 * k)
    mouth = oval(z - 0.32j * r, 0.70 * r, gape * r)
    sh.fill(mouth, INK, 1, INK, 5)
    for i in range(6):
        x = z + (-0.5 + 0.2 * i) * r - 0.32j * r
        up = 1j * gape * r * np.sqrt(max(0, 1 - ((-0.5 + 0.2 * i) / 0.7) ** 2))
        sh.fill([x - 0.1 * r + up, x + 0.1 * r + up, x + up - 0.24j * r], WHITE)
    w = curve(j[:, 2 * N + k], 16)
    wide = np.linspace(17, 25, 16)
    sh.tape(w, wide + 9, INK)
    sh.tape(w, wide, RED)
    sh.line(w[2:-1], 3, DEEP)
    for m in (-1, 1):  # eyes on the point of falling out
        e = z + (0.42 * m + 0.52j) * r
        sh.dot(e, 0.44 * r, WHITE, 1, 1, 0, INK, 7)
        for a in np.arange(0.4, 6.2, 1.1):
            sh.line([e + 0.41 * r * np.exp(1j * a), e + 0.24 * r * np.exp(1j * (a + 0.25))], 3, RED)
        sh.dot(e + 0.10 * r * np.exp(1j * (5 * t + k + m)), 0.13 * r, INK)


def _car(sh, st, f, t, q):
    """A Camaro of 1967, standing on its hind wheels."""
    tilt = 0.10 + 0.05 * np.sin(6.1 * t) + 0.03 * np.sin(15 * t)
    e = np.exp(1j * tilt)
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 90)
    a = st.flame[f]
    out = P(
        *[
            (
                (-300 + 6 * (k % 2), 22 + 5 * (k % 5))
                if k < 10
                else (222 + 27 * ((k - 10) % 8), 196 + 9 * ((k - 10) // 8))
            )
            for k in range(26)
        ]
    )
    for big in (1.0, 0.55):
        for k, z in enumerate(out):
            back = -1.0 if k < 10 else np.exp(1j * 2.55)
            s = 1.75 if k < 10 else 0.85
            one = z + s * 90 * back * np.exp(1j * a[0, k])
            two = one + s * 85 * back * np.exp(1j * a[1, k])
            w = curve([z, one, two], 18)
            wide = big * s * np.linspace(40, 3, 18)
            if big == 1.0:
                sh.tape(w, wide + 11, INK)
            sh.tape(w, wide, (RED, FIRE)[k % 2] if big == 1.0 else YELLOW)
    # smoke from the tyre
    for k in range(9):
        u = (t * 1.6 + k / 9) % 1
        sh.dot(
            q - 230 - 300 * u + 1j * (-90 + 120 * u + 26 * np.sin(k * 2.1)),
            30 + 62 * u,
            WHITE,
            1,
            1,
            0,
            INK,
            7,
        )
    sh.fill(
        c(
            (-330, 60),
            (-322, 108),
            (-200, 118),
            (-110, 112),
            (40, 104),
            (150, 116),
            (330, 100),
            (362, 70),
            (366, 10),
            (340, -28),
            (200, -30),
            (0, -30),
            (-200, -30),
            (-310, -28),
            (-334, 0),
        ),
        RED,
        1,
        INK,
        12,
    )
    sh.fill(P((-316, 22), (346, 14), (338, -20), (-298, -22)), DEEP)
    sh.line(curve(P((-316, 82), (-60, 84), (140, 88), (344, 74)), 40), 8, WHITE)
    sh.line(P((-96, 100), (-96, -14), (96, -14), (96, 98)), 6, INK)
    sh.line(P((62, 62), (86, 62)), 10, CHROME)
    sh.fill(P((330, 86), (368, 72), (370, 30), (336, 34)), INK)
    sh.dot(P((344, 58))[0], 21, YELLOW, 1, 1, 0, INK, 6)
    sh.fill(oval(P((372, -6))[0], 13, 32, tilt), CHROME, 1, INK, 7)
    sh.fill(oval(P((-334, 4))[0], 13, 32, tilt), CHROME, 1, INK, 7)
    shake = 4 * np.sin(40 * t)  # an engine that does not fit
    sh.fill(
        P((190, 108 + shake), (326, 104 + shake), (316, 176 + shake), (200, 178 + shake)),
        CHROME,
        1,
        INK,
        9,
    )
    for k in range(8):
        x = 212 + 27 * (k % 4) + 12 * (k // 4)
        sh.line(P((x, 150 + shake), (x - 6, 208)), 20, INK)
        sh.line(P((x, 150 + shake), (x - 6, 204)), 10, CHROME)
    for x, big in ((-196, 122), (232, 84)):
        z = P((x, -46 + (big - 84) * 0.55))[0]
        sh.dot(z, big, INK)
        for k in range(18):
            d = np.exp(1j * (k * np.pi / 9 - 11 * t))
            sh.line([z + 0.93 * big * d, z + 1.05 * big * d], 13, INK)
        sh.dot(z, 0.60 * big, CHROME, 1, 1, 0, WHITE, 5)
        for k in range(5):
            d = np.exp(1j * (k * 2 * np.pi / 5 - 11 * t))
            sh.line([z, z + 0.52 * big * d], 0.17 * big, INK)
        sh.dot(z, 0.16 * big, RED, 1, 1, 0, INK, 5)
    return P


def _him(sh, st, f, t, q):
    """Too large for the car, like everybody in this kind of picture; the likeness is of 2010."""
    e = np.exp(1j * (0.05 * np.sin(5.3 * t) - 0.06))
    q = q + 5j * np.sin(9 * t)
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 90)
    cut = lambda *v, w=6, ink=INK: sh.line(curve(P(*v), 8 * len(v)), w, ink)
    tweed = col("#8b8d92")
    sh.fill(
        c((-150, -270), (-132, -170), (-70, -132), (70, -132), (132, -170), (150, -270)),
        tweed,
        1,
        INK,
        11,
    )
    for k in range(-5, 6):
        cut((26 * k, -160 - 3 * abs(k)), (26 * k - 10, -250), w=3, ink=col("#5d5f66"))
    sh.fill(P((-52, -120), (52, -120), (0, -230)), col("#c9b6e6"), 1, INK, 8)
    # the tie, in the wind
    a = st.wind[f, :, 0]
    z0 = P((0, -146))[0]
    one = z0 + 62 * np.exp(1j * (np.pi * 0.96 + 0.8 * a[0]))
    two = one + 60 * np.exp(1j * (np.pi * 0.96 + 0.8 * a[1]))
    w = curve([z0, one, two], 16)
    sh.tape(w, np.linspace(26, 48, 16), INK)
    sh.tape(w, np.linspace(14, 35, 16), col("#223a8c"))
    # wisps at the sides, blown back
    for k in range(8):
        m = -1 if k < 5 else 1
        r = P((m * 128, 62 - 24 * (k % 5)))[0]
        a = st.wind[f, :, 1 + k]
        one = r + 40 * np.exp(1j * (np.pi * 0.94 + 0.7 * a[0]))
        two = one + 36 * np.exp(1j * (np.pi * 0.94 + 0.8 * a[1]))
        w = curve([r + 12, one, two], 14)
        sh.tape(w, np.linspace(36, 8, 14) + 9, INK)
        sh.tape(w, np.linspace(36, 6, 14), WHITE)
    for m in (-1, 1):
        sh.fill(c((124 * m, 26), (156 * m, 38), (154 * m, -20), (122 * m, -36)), SKIN, 1, INK, 9)
    sh.fill(
        c(
            (-134, 40),
            (-124, 110),
            (-72, 158),
            (0, 170),
            (72, 158),
            (124, 110),
            (134, 40),
            (132, -30),
            (112, -96),
            (58, -136),
            (0, -144),
            (-58, -136),
            (-112, -96),
            (-132, -30),
        ),
        SKIN,
        1,
        INK,
        12,
    )
    sh.fill(
        c((88, 134), (124, 92), (128, -30), (108, -94), (56, -132), (88, -70), (104, 10)),
        FLUSH,
        0.65,
    )
    sh.fill(oval(P((-44, 122))[0], 34, 15, 0.4), WHITE, 0.8)
    for y in (104, 88):
        cut((-52, y), (0, y + 6), (54, y - 2), w=5, ink=col("#a5503d"))
    for m in (-1, 1):
        z = P((50 * m, 34))[0]
        sh.fill(oval(z, 47, 38), WHITE, 1, INK, 9)
        for a in np.arange(0.3, 6.2, 0.9):
            sh.line([z + 40 * np.cos(a) + 32j * np.sin(a), z + 26 * np.exp(1j * (a + 0.2))], 3, RED)
        look = 13 * np.exp(1j * (0.7 + 0.9 * np.sin(1.6 * t)))
        sh.dot(z + look, 17, col("#4a2a16"))
        sh.dot(z + look, 8, INK)
        sh.dot(z + look - 6 + 6j, 5, WHITE)
        cut((14 * m, 74), (52 * m, 92), (98 * m, 70), w=15, ink=INK)
        cut((14 * m, 74), (52 * m, 92), (98 * m, 70), w=8, ink=CHROME)
        cut((20 * m, -10), (54 * m, -20), (90 * m, 0), w=5, ink=col("#a5503d"))
        cut((38 * m, -30), (72 * m, -52), (74 * m, -86), w=6)
    sh.fill(c((-20, 22), (-34, -24), (0, -36), (34, -24), (20, 22)), SKIN)
    cut((-18, 14), (-34, -18), (-18, -32), (0, -28), (18, -32), (34, -18), w=8)
    sh.fill(
        c((-42, -70), (0, -62), (42, -70), (28, -98), (0, -104), (-28, -98)), WHITE, 1, INK, 9
    )  # he grits his teeth
    for x in (-24, -8, 8, 24):
        cut((x, -67), (x * 0.9, -98), w=4)
    cut((-36, -83), (0, -80), (36, -83), w=4)
    cut((-22, -122), (0, -127), (22, -122), w=5)
    # hand on a gear lever as tall as he is
    knob = P((196 + 14 * np.sin(4.2 * t), 40 + 18 * np.sin(8.4 * t)))[0]
    low = P((178, -250))[0]
    sh.line([low, knob], 21, INK)
    sh.line([low, knob], 10, CHROME)
    arm = curve([P((116, -210))[0], P((214, -170))[0], knob - 6 - 36j], 20)
    sh.line(arm, 60, INK)
    sh.line(arm, 42, tweed)
    sh.dot(knob, 31, RED, 1, 1, 0, INK, 8)
    for i in range(4):
        z = knob - 24 - 12j + 15 * i
        sh.line([z - 14j, z + 8j], 23, INK)
        sh.line([z - 14j, z + 7j], 13, SKIN)


def paint(sh, st, f, t):
    r = _bubble(t)
    if 0 < r < 1700:
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        edge = SEED + r * (1 + 0.035 * np.sin(9 * a + 5 * t)) * np.exp(1j * a)
        sh.fill(edge, COLD, 1, INK, 14)
    elif r:
        sh.fill([0, W, W + W * 1j, W * 1j], COLD)
    if r:
        for k in range(1, 7):
            if r > 190 * k:
                sh.dot(SEED, 190 * k - 60 + 30 * np.sin(1.1 * t + k), ICE, 0.35, 1, 0, ICE, 5)
    # the thick stuff runs down from above and holds them
    who = LIGHT + np.argsort(st.z[-1, LIGHT:].real)
    slack = np.linspace(0, 1, 18)
    for wide, c in ((13, INK), (0, GOO)):
        if r:
            x = np.linspace(0, W, 90)
            low = min(1.0, r / 900)
            y = 1090 - low * (44 + 20 * np.sin(x / 47 + 0.8 * t) + 16 * np.sin(x / 19 - t))
            sh.fill([W * 1j + 20j, *(x + 1j * (y - wide * 0.6)), W + W * 1j + 20j], c)
        for a, b in zip(who[:-1], who[1:]):
            g = min(st.fat[f, a], st.fat[f, b])
            if g > 0.15:
                p, q = st.z[f, a], st.z[f, b]
                sh.tape(
                    p + (q - p) * slack - 4j * 60 * slack * (1 - slack),
                    g * (10 + 34 * (2 * slack - 1) ** 2) + wide,
                    c,
                )
        for k in range(LIGHT, N):
            g = st.fat[f, k]
            if g > 0.15:
                p = st.z[f, k]
                q = p.real * 0.9 + 0.1 * 540 + 1075j
                sh.tape(q + (p - q) * slack, g * (15 + 46 * (2 * slack - 1) ** 2) + wide, c)
    for k in np.argsort(-st.fat[f]):
        _beast(sh, st, f, t, int(k))
    sh.fill([0, W, W + 96j, 96j], col("#3a3440"))
    sh.line([96j, W + 96j], 10, INK)
    for k in range(7):
        x = (k * 200 - 1150 * t) % 1400 - 200
        sh.fill([x + 34j, x + 110 + 34j, x + 124 + 50j, x + 14 + 50j], YELLOW)
    q = 545 + 196j + 6j * abs(np.sin(11 * t))
    _him(sh, st, f, t, q - 18 + 282j)
    _car(sh, st, f, t, q)
    for k in range(5):
        y = 150 + 74 * k
        x = (k * 331 - 1500 * t) % 1700 - 300
        sh.line([x + 1j * y, x + 150 + 1j * y], 6, WHITE)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    dots = (1 - 0.05 * ((np.sin(x * 0.9) * np.sin(y * 0.9)) > 0.3)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * dots)
