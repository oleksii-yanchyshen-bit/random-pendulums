"""In Escher's houses each inhabitant has a floor of their own, and what is a wall for one is a stair for another. Here three gravities pull
at once: from the same beams lamps, bells and lizards hang down, to the left and to the right, sixty double
pendulums, and every few seconds the world is turned over and all of them must fall to another side; only he walks on calmly.
A wood engraving in black and white."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import swarm, hang
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER = col("#141312"), col("#f2ecdc")
MID = col("#9a9284")
N = 33


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _hatched(sh, z, step, a, w, c=INK, back=PAPER, edge=5):
    """A plane of the building: parallel cuts of the graver."""
    z = np.asarray(z, complex)
    if back is not None:
        sh.fill(z, back)
    d = np.exp(1j * a)
    p = z / d
    q = np.roll(p, -1)
    for v in np.arange(p.imag.min() + step / 2, p.imag.max(), step):
        s = (p.imag - v) * (q.imag - v) < 0
        if s.sum() >= 2:
            r = np.sort((p[s] + (q[s] - p[s]) * (v - p[s].imag) / (q[s].imag - p[s].imag)).real)
            for m in range(0, len(r) - 1, 2):
                sh.line(np.array([r[m] + 1j * v, r[m + 1] + 1j * v]) * d, w, c)
    if edge:
        sh.line(np.append(z, z[0]), edge, INK)


def _stairs(sh, a, b, n, deep, tone):
    """Steps from a to b; their undersides are the steps of somebody else."""
    d = (b - a) / n
    y = d.imag
    for k in range(n):
        p = a + k * d
        _hatched(
            sh, [p, p + 1j * y, p + 1j * y + deep, p + deep], 7, 0.0, 3.4 if tone else 1.8, edge=0
        )
        _hatched(sh, [p + 1j * y, p + d, p + d + deep, p + 1j * y + deep], 9, 0.5, 1.2, edge=0)
        sh.line([p, p + 1j * y, p + d], 4, INK), sh.line(
            [p + deep, p + 1j * y + deep, p + d + deep], 4, INK
        ), sh.line([p + 1j * y, p + 1j * y + deep], 2.5, INK)


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    # which way is down: it is turned over a third of a circle at a time
    turns = np.array([3.0, 6.6, 10.2])
    way = np.zeros(T)
    for w in turns:
        u = np.clip((t - w) / 0.6, 0, 1)
        way += 2 * np.pi / 3 * u * u * (3 - 2 * u)
    st.way = way
    own = 2 * np.pi / 3 * (np.arange(N) % 3)  # everyone has a gravity of their own to begin with
    down = np.exp(1j * (own[None] + way[:, None]))  # 1 is straight down
    g = 9.0
    shake = -1j * g * (1 - down)  # the engine pulls down by itself; this makes it pull elsewhere
    a = np.angle(down[0]) + dice.normal(0, 0.7, (2, N))
    st.kind = np.arange(N) // 3 % 3
    st.len = (76.0, 66.0)
    angle = swarm(T, a, dice.normal(0, 1.5, (2, N)), (0.62, 0.54), g, 0.10, 1.0, shake)
    beams = [
        (40 + 846j, 1040 + 846j),
        (250 + 1050j, 250 + 330j),
        (836 + 1050j, 836 + 330j),
        (30 + 500j, 330 + 500j),
        (760 + 500j, 1050 + 500j),
    ]
    count = [9, 7, 7, 5, 5]
    st.top = np.concatenate([np.linspace(p, q, n + 2)[1:-1] for (p, q), n in zip(beams, count)])
    st.top = st.top[dice.permutation(N)]
    st.p, st.q = hang(np.repeat(st.top[None], T, 0), angle, *st.len)
    st.down = down
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    # three rooms at once: a floor, and walls that are floors as well
    _hatched(sh, [0, W, 830 + 250j, 250 + 250j], 13, 0.0, 2.2)
    _hatched(sh, [0, 250 + 250j, 250 + 1080j, 1080j], 12, np.pi / 2, 4.5)
    _hatched(sh, [W, W + 1080j, 830 + 1080j, 830 + 250j], 12, np.pi / 2, 1.8)
    _hatched(sh, [250 + 250j, 830 + 250j, 830 + 1080j, 250 + 1080j], 15, 0.78, 1.1)
    for k in range(-8, 9):
        sh.line([540 + 70 * k * 0.52 + 250j, 540 + 70 * k * 1.5 + 0j], 2.2, INK)
    for q, s in ((400 + 930j, 1), (680 + 930j, 1)):  # arches with a night behind them
        z = np.r_[q - 72 - 150j, q + 72 - 150j, q + 72 * np.exp(1j * np.linspace(0, np.pi, 24))]
        sh.fill(z, INK), sh.line(np.append(z, z[0]), 12, PAPER), sh.line(np.append(z, z[0]), 4, INK)
        for i in range(9):
            p = q + dice.uniform(-52, 52) + 1j * dice.uniform(-120, 45)
            sh.dot(p, dice.uniform(1.5, 3.5), PAPER)
    _stairs(sh, 262 + 262j, 520 + 560j, 9, 66 + 24j, True)
    _stairs(sh, 818 + 262j, 560 + 560j, 9, -66 + 24j, False)
    for z in (
        [0 + 830j, W + 830j, W + 862j, 862j],
        [236 + 1080j, 264 + 1080j, 264 + 300j, 236 + 300j],
        [822 + 1080j, 850 + 1080j, 850 + 300j, 822 + 300j],
        [0 + 488j, 340 + 488j, 340 + 514j, 0 + 514j],
        [748 + 488j, W + 488j, W + 514j, 748 + 514j],
    ):
        a = 0.0 if abs(np.array(z).real.max() - np.array(z).real.min()) > 100 else np.pi / 2
        _hatched(sh, z, 7, a, 2.6)
    return sh.image


def _thing(sh, st, f, t, k):
    o, p, q = st.top[k], st.p[f, k], st.q[f, k]
    d = (q - p) / max(abs(q - p), 1e-6)
    P = lambda *v: np.array([q + 1.3 * (x * 1j + y) * d for x, y in v])  # y further down, x across
    sh.dot(o, 8, PAPER, 1, 1, 0, INK, 4)
    kind = st.kind[k]
    if kind == 0:  # a lamp
        sh.line([o, p, q], 5, INK), sh.dot(p, 6, PAPER, 1, 1, 0, INK, 3)
        sh.fill(P((-9, 0), (9, 0), (25, 24), (-25, 24)), INK), sh.fill(
            P((-18, 24), (18, 24), (8, 38), (-8, 38)), PAPER, 1, INK, 3
        )
        for i in (-1, 0, 1):
            sh.line(P((14 * i, 44), (22 * i, 60)), 2.6, INK)
    elif kind == 1:  # a bell
        sh.line([o, p, q], 4, INK), sh.dot(p, 5, INK)
        sh.fill(
            loop(P((-6, 0), (6, 0), (15, 18), (26, 34), (-26, 34), (-15, 18)), 30), PAPER, 1, INK, 5
        )
        for i in range(4):
            sh.line(P((3 + 3 * i, 8 + 6 * i), (6 + 4.6 * i, 32)), 2.4, INK)
        sh.dot(P((9 * np.sin(8 * t + k), 40))[0], 6, INK)
    else:  # a lizard holding on by its tail; one that crawls is white, the next is black
        c, e = (PAPER, INK) if k % 2 else (INK, PAPER)
        z = curve([o, p, q, q + 34 * d], 22)
        w = np.interp(np.linspace(0, 1, 22), [0, 0.45, 0.68, 0.85, 0.93, 1], [4, 13, 27, 15, 22, 7])
        n = 1j * np.gradient(z) / np.abs(np.gradient(z))
        for i, s in ((12, 1), (12, -1), (18, 1), (18, -1)):
            m = 5 * np.sin(9 * t + k + i + s)
            h = z[i] + s * 27 * n[i] + (m + 6) * d
            for c0, wide in ((INK, 9), (c, 4.5)):
                sh.line([z[i], z[i] + 17 * s * n[i], h], wide, c0)
                for u in (-0.6, 0, 0.6):
                    sh.line([h, h + 9 * s * n[i] * np.exp(1j * u)], wide * 0.5, c0)
        sh.tape(z, w + 7, INK), sh.tape(z, w, c)
        for i in range(6, 18, 2):
            sh.line([z[i] - 0.3 * w[i] * n[i], z[i] + 0.3 * w[i] * n[i]], 2.4, e)
        for s in (-1, 1):
            sh.dot(z[-4] + 7 * s * n[-4], 3, e)


def _walker(sh, q, u, s, step, bag):
    """One of the faceless tenants."""
    P = lambda *v: np.array([q + s * (x + 1j * y) * u for x, y in v])
    for m in (-1, 1):
        x = 15 * np.sin(step + (0 if m > 0 else np.pi))
        sh.line(curve(P((0, 46), (0.7 * x + 4, 24), (x, 0)), 8), 13 * s, INK), sh.line(
            P((x - 5, 0), (x + 11, 0)), 6 * s, INK
        )
    z = loop(P((-12, 42), (-14, 74), (0, 92), (14, 74), (12, 42)), 26)
    sh.fill(z, PAPER, 1, INK, 5 * s)
    for i in range(4):
        sh.line(P((2 + 3 * i, 46), (3 + 3 * i, 82 - 4 * i)), 2.2 * s, INK)
    x = 13 * np.sin(step)
    sh.line(P((0, 80), (6 - x, 62), (12 - x, 50)), 8 * s, INK)
    if bag:
        sh.fill(P((2 - x, 50), (24 - x, 50), (24 - x, 32), (2 - x, 32)), PAPER, 1, INK, 4 * s)
    sh.fill(oval(P((1, 106))[0], 12 * s, 16 * s, np.angle(u)), PAPER, 1, INK, 4.5 * s)


def _escher(sh, st, f, t):
    """A long narrow face, a swept-back crest of grey hair, wild brows, a pointed beard and moustache; all in cut lines."""
    q = 540 + 226j + 3j * np.sin(1.5 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    coat = loop(P((-250, -260), (-206, -130), (-84, -86), (84, -86), (206, -130), (250, -260)), 50)
    _hatched(sh, coat, 7, 1.0, 4.6, edge=8)
    sh.fill(P((-52, -84), (52, -84), (0, -240)), PAPER, 1, INK, 6), sh.fill(
        P((-14, -112), (14, -112), (20, -240), (-20, -240)), INK
    )
    sh.fill(P((-44, -60), (44, -60), (40, -124), (0, -146), (-40, -124)), PAPER, 1, INK, 5)
    for s in (-1, 1):
        sh.fill(
            loop(P((84 * s, 34), (106 * s, 42), (104 * s, -16), (84 * s, -34)), 24),
            PAPER,
            1,
            INK,
            5,
        )
    face = loop(
        P(
            (-86, 90),
            (-88, 0),
            (-70, -70),
            (-34, -128),
            (0, -146),
            (34, -128),
            (70, -70),
            (88, 0),
            (86, 90),
            (46, 146),
            (-46, 146),
        ),
        80,
    )
    sh.fill(face, PAPER, 1, INK, 6)
    for i in range(17):  # the shadow side is cut in curves which follow the form
        y = 112 - 13.5 * i
        w = 86 * np.sqrt(max(1 - ((y - 4) / 158) ** 2, 0))
        sh.line(curve(P((w, y), (w - 22, y - 7), (w - 40 + 9 * np.sin(i), y - 4)), 8), 3.6, INK)
    for i in range(3):
        sh.line(curve(P((-46, 98 + 13 * i), (0, 92 + 13 * i), (40, 100 + 13 * i)), 10), 3, INK)
    down = np.exp(1j * st.way[f]) * -1j  # the hair knows which way things fall
    g = np.random.default_rng(5)
    for i in range(46):
        x = -84 + 168 * (i % 23) / 22
        a = q + x + 1j * (92 + 62 * np.sqrt(max(1 - (x / 96) ** 2, 0)) - (14 if i > 22 else 0))
        d = np.exp(1j * (np.pi / 2 - 0.55 * x / 90 - 0.5 + 0.12 * np.sin(2.5 * t + i)))
        z = curve([a, a + 26 * d, a + 50 * d + 15 * down + 8 * g.normal()], 10)
        sh.tape(z, np.linspace(15, 3, 10), INK), sh.tape(z[:-1], np.linspace(9, 1, 9), PAPER)
    here = st.q[f][np.argsort(abs(st.q[f] - q - 200j))[0]] - q
    here = here / abs(here)
    for s in (-1, 1):
        e = q + 37 * s + 28j
        sh.fill(
            loop([e - 25, e - 8 + 13j, e + 10 + 12j, e + 25, e - 10j], 30), PAPER, 1, INK, 5
        ), sh.dot(e + 7 * here.real + 4j * here.imag, 8, INK), sh.dot(
            e + 7 * here.real + 4j * here.imag + 2 + 3j, 2.4, PAPER
        )
        for i in range(8):  # brows like brushes
            b = e - 30 * s + 8.5 * i * s + (25 + 5 * np.sin(i / 2.4)) * 1j
            sh.tape(
                curve([b, b + 8 * s + 10j, b + 20 * s + (15 + 3 * i) * 1j], 6),
                np.linspace(8, 2, 6),
                INK,
            )
        for i in range(3):
            sh.line(
                curve([e - 18 + 2j * i - 16j - 7j * i, e - 20j - 8j * i, e + 18 - 15j - 7j * i], 8),
                2.6,
                INK,
            )
        sh.line(curve(P((26 * s, -34), (48 * s, -62), (44 * s, -86)), 10), 4.5, INK)
    sh.line(curve(P((-9, 44), (-14, 0), (-24, -28), (-10, -40), (12, -36)), 20), 6, INK), sh.line(
        curve(P((14, -20), (22, -30), (13, -38)), 8), 5, INK
    )
    for i in range(-9, 10):
        m = q + 3.4 * i - 48j
        sh.tape(
            curve([m, m + 2.4 * i - 13j, m + 4.4 * i - 24j], 6),
            np.linspace(8, 2, 6),
            PAPER if i % 2 else INK,
        )
    sh.line(P((-20, -82), (20, -82)), 5, INK)
    for i in range(-6, 7):
        m = q + 5.5 * i - 98j
        z = curve([m, m - 1.2 * i - 34j, m - 3.0 * i + 9 * np.sin(2 * t) - 74j + 5j * abs(i)], 8)
        sh.tape(z, np.linspace(13, 3, 8), INK), sh.tape(z[:-1], np.linspace(8, 1, 7), PAPER)


def paint(sh, st, f, t):
    for k in range(N):
        _thing(sh, st, f, t, k)
    for k in range(4):  # tenants on the stairs, on the beam, on the walls
        u = (t / 15 + k * 0.25) % 1
        (
            _walker(
                sh,
                262 + 262j + (258 + 298j) * min(np.floor(u * 9) / 9 + 1 / 9, 1) + 30 + 12j,
                1.0,
                0.72,
                4.2 * t + k,
                k % 2,
            )
            if k < 2
            else None
        )
        v = (t / 13 + k * 0.31) % 1
        if k == 2:
            _walker(sh, 40 + 1000 * v + 862j, 1.0, 0.95, 5 * t, True)
        elif k == 3:
            _walker(sh, 60 + 960 * (1 - v) + 830j, -1.0, 0.95, 5 * t, False)
    for k in range(3):
        v = (t / 14 + k * 0.33) % 1
        _walker(sh, 264 + 1j * (330 + 720 * v), -1j, 0.8, 5 * t + k, k == 1)
        _walker(sh, 822 + 1j * (1050 - 720 * v), 1j, 0.8, 5 * t + 2 * k, k == 0)
    _escher(sh, st, f, t)


def finish():
    g = (noise(8, 0.9) * 0.02 + noise(9, 1.6, 0.8) * 0.05).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * (1 + g) + 0.01, 0, 1))
