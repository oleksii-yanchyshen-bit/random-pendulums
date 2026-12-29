"""Nobody asked to be here: everybody is thrown. All over the Black Forest people fall out of the night into
the world, arms and legs flying, bounce off firs, a hut and each other, and off the bald head of the man who
found the word for it. A woodcut of the expressionists, two blocks."""

import numpy as np

from artists import Sheet, noise, _blur, _byte, _COLS, _ROWS
from oscillators import FPS, network, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

PAPER, INK, FIRE = col("#efe3c6"), col("#17130f"), col("#cf4420")
PEOPLE, FIRS = 26, 8
HEAD, BALD = 540 + 455j, 205
# one of the thrown: head, neck, hip, elbows, hands, knees, feet
BODY = np.array(
    [
        0,
        -20j,
        -58j,
        -22 - 34j,
        -38 - 52j,
        22 - 34j,
        38 - 52j,
        -12 - 86j,
        -18 - 116j,
        12 - 86j,
        18 - 116j,
    ]
)
BONES = [(0, 1), (1, 2), (1, 3), (3, 4), (1, 5), (5, 6), (2, 7), (7, 8), (2, 9), (9, 10)]


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, -0.85), 0.4, 1.8)
    _home(s, s.hero, 26)
    s.vel[s.hero] = (rng.uniform(0.6, 0.9) * rng.choice((-1, 1)), 1.0)
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    n = len(BODY)
    x = np.linspace(40, 1040, PEOPLE)[r.permutation(PEOPLE)]
    y = np.linspace(720, 2250, PEOPLE)
    st.big = r.uniform(0.85, 1.25, PEOPLE)
    turn = np.exp(1j * r.uniform(0, 6.28, PEOPLE))
    z = np.concatenate([a + 1j * b + s * e * BODY for a, b, s, e in zip(x, y, st.big, turn)])
    who = np.repeat(np.arange(PEOPLE), n)
    edges = [(n * k + a, n * k + b) for k in range(PEOPLE) for a, b in BONES]
    edges += [(n * k + a, n * k + b) for k in range(PEOPLE) for a, b in ((0, 2), (4, 6), (8, 10))]
    v = np.repeat(r.uniform(-130, 130, PEOPLE) + 1j * r.uniform(-160, 60, PEOPLE), n)
    spin = np.repeat(r.uniform(-5, 5, PEOPLE), n)
    v = v + 1j * spin * (z - np.repeat(z.reshape(-1, n).mean(1), n))
    firs = np.linspace(20, 1060, FIRS)
    tall = r.uniform(330, 420, FIRS) + 60 * abs(np.linspace(-1, 1, FIRS)) ** 1.5
    c0 = st.Z(st.node[st.s.hero])
    st.hit = np.zeros(st.T)
    goal = r.uniform(480, 760, PEOPLE)

    def bounce(t, z, v):
        F = np.zeros(len(z), complex)
        c = c0[min(int(t * FPS), st.T - 1)] + 42j
        d = z - c  # his head
        far = abs(d)
        deep = np.clip(BALD - far, 0, 60)
        F += 700 * deep * d / (far + 1e-6)
        st.hit[min(int(t * FPS), st.T - 1)] += deep.sum() / 24
        F += 1j * 260 * np.clip(95 - z.imag, 0, 120)  # the ground is a mattress
        F += 160 * np.clip(20 - z.real, 0, 90) - 160 * np.clip(z.real - 1060, 0, 90)
        mid = np.bincount(who, z.real, PEOPLE) / n + 1j * np.bincount(who, z.imag, PEOPLE) / n
        rise = np.bincount(who, v.imag, PEOPLE) / n
        low = (mid.imag < 215) & (rise < goal)  # and it throws them back
        F += (low * (120 * np.cos(17 * goal) + 3000j))[who]
        e = mid[:, None] - mid[None]  # they knock against each other
        g = abs(e) + 1e-6
        push = (260 * np.clip(80 - g, 0, 80) * e / g).sum(1) / n
        return F + push[who]

    k = np.array([5200.0] * (len(edges) - 3 * PEOPLE) + [260.0] * 3 * PEOPLE)
    st.folk = network(st.T, z, edges, k, None, 1.0, v, 330.0, 0.05, (), bounce, 22)
    # the firs: rows of boughs, bending as pendulums turned upside down
    a = r.uniform(-0.25, 0.25, (2, FIRS))
    t = np.arange(st.T)[:, None] / FPS
    gust = 4.5 * np.sin(1.7 * t + firs / 160) + 3.0 * np.sin(3.9 * t + firs / 60)
    st.bend = swarm(st.T, a, 0.0, (1.0, 0.8), 9.0, 0.15, 1.0, gust.astype(complex))
    st.firs, st.tall = firs, tall
    # which way the gouge went: along rings round his head, warped a little
    st.wood = (9 * noise(4, 60) + 3 * noise(5, 14)).astype(np.float32)
    st.grit = (0.07 * noise(6, 1.0)).astype(np.float32)
    st.plank = (0.05 * np.sin((_COLS + 26 * noise(7, 90)) / 5.2)).astype(np.float32)
    return _byte(np.ones((W, W, 3)) * 0.5)


def _fir(sh, x, h, a, b, g):
    """A black fir with light on its left side."""
    foot = x + 40j
    mid = foot + 0.5 * h * 1j * np.exp(-1j * a)
    top = mid + 0.62 * h * 1j * np.exp(-1j * b)
    axis = curve([foot, mid, top], 40)
    d = np.gradient(axis)
    d = d / abs(d)
    for k in range(6):
        i, j = 2 + 6 * k, min(39, 15 + 6 * k)
        w = (0.24 - 0.031 * k) * h
        q = [
            axis[i] + w * d[i] * 1j - 6 * d[i],
            axis[i] + 0.4 * w * d[i] * 1j + 7 * d[i],
            axis[i] - 0.4 * w * d[i] * 1j + 7 * d[i],
            axis[i] - w * d[i] * 1j - 6 * d[i],
            axis[j],
        ]
        sh.fill(q, np.ones(3) * g, 1, np.zeros(3), 7)
        sh.line([q[0], q[4]], 6, np.ones(3))


def _hut(sh, t):
    """Todtnauberg: a roof, a window with a light, smoke."""
    q = 905 + 150j
    sh.fill([q - 95, q + 105, q + 105 + 78j, q - 95 + 78j], np.ones(3) * 0.30)
    sh.fill([q - 135 + 66j, q + 145 + 66j, q + 78 + 168j, q - 62 + 168j], np.ones(3) * 0.93)
    for k in range(5):
        sh.line(
            [q - 120 + 13 * k + 1j * (76 + 18 * k), q + 130 - 13 * k + 1j * (76 + 18 * k)],
            3,
            np.zeros(3),
        )
    sh.fill([q - 45 + 18j, q + 10 + 18j, q + 10 + 58j, q - 45 + 58j], np.ones(3))
    sh.line([q - 17 + 18j, q - 17 + 58j], 5, np.zeros(3))
    for k in range(5):
        u = (0.25 * t + k / 5) % 1
        sh.dot(
            q + 45 + 172j + 150j * u + 24 * np.sin(5 * u + 2 * t),
            9 + 26 * u,
            np.ones(3) * (0.9 - 0.4 * u),
        )


def _thrown(sh, z, s, k, t, black):
    """One small Dasein."""
    skin, cloth = (0.97, 0.80 if k % 3 else 0.30)
    if black:
        for a, b in BONES:
            sh.line([z[a], z[b]], (30 if a in (1, 2) and b == 2 else 21) * s, np.zeros(3))
        sh.dot(z[0], 26 * s, np.zeros(3))
        return
    for a, b in BONES[2:]:
        sh.line([z[a], z[b]], 9.5 * s, np.ones(3) * (cloth if b in (3, 5, 7, 9) else skin))
    sh.line([z[1], z[2]], 19 * s, np.ones(3) * cloth)
    e = (z[0] - z[1]) / (abs(z[0] - z[1]) + 1e-6)
    h = z[0]
    sh.dot(h, 18 * s, np.ones(3) * skin)
    for m in (-1, 1):
        sh.dot(h + 18 * s * e * (0.15 + 0.40j * m), 4.2 * s, np.zeros(3))
    sh.dot(h - 8 * s * e, (4 + 2.5 * np.sin(9 * t + k)) * s, np.zeros(3))
    if k % 4 == 0:
        sh.line([h + 14 * s * e + 17j * s * e, h + 14 * s * e - 17j * s * e], 8 * s, np.zeros(3))


def paint(sh, st, f, t):
    c = st.Z(st.node[st.s.hero, f])
    hit = min(1.0, st.hit[f] / 90)
    g = np.ones((W, W), np.float32)
    up = (W - 1 - _ROWS).astype(np.float32)
    far = np.hypot(_COLS - c.real, up - c.imag - 30)
    # a clearing: light round him, night above
    g = 0.86 - 0.80 * np.clip((far - 235) / 330, 0, 1) ** 0.75
    g = np.where(up < 120, 0.88 - 0.25 * np.clip((abs(_COLS - 540) - 200) / 300, 0, 1), g)
    beam = np.arctan2(up - c.imag - 30, _COLS - c.real)
    g = g + 0.16 * (np.sin(13 * beam + 0.5 * np.sin(0.8 * t)) > 0.35) * (far > 250)
    sh.im[..., :3] = _byte(np.repeat(np.clip(g, 0, 1)[..., None], 3, -1))
    moon = 158 + 925j
    sh.dot(moon, 74, np.ones(3))
    for k in np.argsort(-st.tall):
        _fir(
            sh,
            st.firs[k],
            st.tall[k],
            st.bend[f, 0, k] * 0.6,
            st.bend[f, 1, k] * 0.9,
            0.46 + 0.12 * (k % 2),
        )
    _hut(sh, t)
    folk = st.folk[f].reshape(PEOPLE, -1)
    look = folk[abs(folk[:, 0] - c - 150j).argmin(), 0] - c

    def tone(v):
        v = np.clip(v, 0, 1)
        return np.ones(3) * float(np.clip(1.25 * (v @ np.array([0.42, 0.44, 0.14])) - 0.06, 0, 1))

    # he takes it badly
    squash = 6 * hit * np.sin(40 * t)
    before = sh.im[..., :3].copy()
    _sit(
        sh,
        st,
        c - 1j * abs(squash),
        205,
        0.05 * np.sin(1.4 * t) + 0.01 * squash,
        t,
        look / (abs(look) + 60),
        True,
        tone,
        2.6,
    )
    man = abs(sh.im[..., :3].astype(int) - before).max(-1) > 3
    if hit > 0.25:
        for k in range(9):
            a = np.exp(1j * (0.35 + 0.30 * k))
            sh.line([c + 60j + 238 * a, c + 60j + (270 + 30 * (k % 2)) * a], 8, np.ones(3))
    coat = _blur((man & (up < c.imag - 175)).astype(np.float32), 1.5)
    small = Sheet(0)
    order = range(PEOPLE)
    for black in (True, False):
        for k in order:
            if folk[k, 0].imag < W + 150:
                _thrown(sh, folk[k], st.big[k], k, t, black)
    del small
    g = sh.im[..., 0].astype(np.float32) / 255
    # the gouge: rings round his face, straight strokes in the coat, all of it a little crooked
    along = np.where(coat > 0.5, 0.75 * _COLS + 0.66 * up, far * 1.0)
    cut = np.sin(2 * np.pi * (along + st.wood) / 9.5)
    ink = g + 0.34 * cut * (1 - abs(2 * g - 1) ** 3) + st.grit
    white = np.clip((ink - 0.5) * 9 + 0.5, 0, 1)[..., None]
    fire = np.clip(
        coat + _blur((np.hypot(_COLS - moon.real, up - moon.imag) < 74).astype(np.float32), 1), 0, 1
    )
    q = 905 + 150j
    lit = (abs(_COLS - q.real + 17) < 27) & (abs(up - q.imag - 38) < 20)
    fire = np.maximum(fire, lit)[..., None]
    paper = PAPER * (1 + st.plank)[..., None]
    base = paper + (FIRE - paper) * fire
    sh.im[..., :3] = _byte(INK + (base - INK) * white)
