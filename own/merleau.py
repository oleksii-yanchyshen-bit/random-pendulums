"""The hand that touches is touched. Two hands meet, and the eye opens now in one palm and
now in the other. Everything, his face too, is printed with the skin of a finger."""

import numpy as np

from artists import bobs, helix, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

PAPER, INK, RED, BLUE = col("#f5efe2"), col("#191a2c"), col("#c8402c"), col("#2456a4")


def motion(rng):
    s, k = Scene(g=0.8, d=0.010, half=5.4), rng.uniform(0.9, 1.1)
    s.hands = []
    for m in (-1, 1):
        P = np.array([3.2 * m, -3.25])
        palm = s.node(P, 0.4, 1.4)
        _home(s, palm, 9)
        s.vel[palm] = (-m * rng.uniform(0.8, 1.5), rng.uniform(-1.4, 1.4))
        wrist = s.node(P + [1.6 * m, -0.7], 0.2, 0.6)
        _home(s, wrist, 9)
        s.edge(wrist, palm, 150, "hide")
        fingers = []
        for a, L in ((1.25, 2.0), (0.50, 3.05), (0.21, 3.1), (-0.08, 2.85), (-0.40, 2.4)):
            e = np.array([-m * np.cos(a), np.sin(a)])
            tail = s.node(P + 1.0 * np.array([-e[1], e[0]]), 0.1, 0.08)
            chain = [palm] + [s.node(P + e * L * u, 0.1, 0.13) for u in (0.45, 0.75, 1.0)]
            for i in range(4):
                for j in range(i):
                    s.edge(chain[j], chain[i], 130 * k, "hide")
                s.edge(tail, chain[i], (120, 60, 34, 20)[i] * k, "hide")
            s.edge(wrist, tail, 60, "hide")
            s.edge(wrist, chain[1], 40, "hide")
            if fingers:  # skin between them
                for i in (1, 2, 3):
                    s.edge(fingers[-1][i], chain[i], 14, "hide")
            home = s.node(P + e * (L + 2.5), 0.1)
            s.drive[home] = (
                (0.25, 0.25),
                (rng.uniform(0.2, 0.5), rng.uniform(0.2, 0.5)),
                (rng.uniform(0, 6), rng.uniform(0, 6)),
            )
            s.edge(home, chain[-1], 2.2, "hide")
            s.vel[chain[-1]] = rng.normal(0, 2.2, 2)
            fingers.append(chain)
        s.hands.append((palm, fingers))
    s.edge(s.hands[0][1][1][-1], s.hands[1][1][1][-1], 5, "coil")
    s.hero = s.node((0, 1.75), 0.4, 2.2)
    _home(s, s.hero, 18)
    s.vel[s.hero] = (rng.uniform(1.0, 1.6), 0.4)
    for m in (-1, 1):  # nerves
        s.edge(s.hero, s.hands[m > 0][0], 3, "nerve")
        top = s.node((4.05 * m, 3.7), 0.1)
        s.drive[top] = _sway(rng, 0.15, 0.1, 0.3, 0.6)
        s.bob(top, rng, 0.8, 2)
    return s


def ground(st):
    return _byte(np.ones((W, W, 3)) * PAPER)


def paint(sh, st, f, t):
    s = st.s
    feel = 0.5 + 0.5 * np.tanh(3 * np.sin(1.25 * t))  # whose turn it is to feel
    c = st.Z(st.node[s.hero, f])
    for a, b, u in springs(st, f, "nerve"):
        sh.line(helix(a, b, 13, 17), 7, INK)
    tone = lambda v: 1 - (1 - INK) * np.clip(1 - np.dot(v, (0.38, 0.5, 0.12)), 0, 1) ** 1.15
    _sit(sh, st, c, 176, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), True, tone, 1.2)
    for (palm, fingers), v, on, m in zip(s.hands, (RED, BLUE), (feel, 1 - feel), (-1, 1)):
        q = st.Z(st.node[palm, f])
        v = v + (1 - v) * 0.35 * (1 - on)
        wrist = q + m * np.array([70 - 40j, 330 - 170j])
        sh.line(wrist, 190, PAPER)
        for j, chain in enumerate(fingers):
            z = curve(st.Z(st.node[chain, f]), 20)
            sh.line(z, 84 - 5 * (j == 4), PAPER)
        sh.dot(q, 122, PAPER, 1, 0.93)
        sh.line(wrist, 165, v)
        for j, chain in enumerate(fingers):
            z = curve(st.Z(st.node[chain, f]), 20)
            sh.line(z[6:], 66 - 6 * (j == 4), v)
        sh.dot(q, 110, v, 1, 0.93)
        for u in (0.35, 0.62):  # the lines of the palm
            sh.line(
                curve(
                    [
                        q - m * 80 + 1j * (60 - 90 * u),
                        q + 1j * (40 - 130 * u),
                        q + m * 70 - 1j * 150 * u,
                    ],
                    14,
                ),
                6,
                PAPER,
            )
        lid = 0.06 + 0.94 * on
        x = np.linspace(-1, 1, 21)
        eye = np.concatenate(
            [q + 62 * x + 40j * lid * (1 - x * x), (q + 62 * x - 34j * lid * (1 - x * x))[::-1]]
        )
        sh.fill(eye, PAPER, 1, INK, 7)
        if on > 0.25:
            g = q + 12 * st.look(st.node[palm, f], f)
            sh.dot(g, 25 * min(1, lid * 1.1), INK)
            sh.dot(g - 6 + 7j, 7, PAPER)
    for a, b, u in springs(st, f, "coil"):
        glow = np.exp(-((abs(a - b) / 70) ** 2))
        sh.line(helix(a, b, 5, 10), 6, INK)
        for k in range(12):
            e = np.exp(1j * np.pi * k / 6)
            sh.line([(a + b) / 2 + 46 * e, (a + b) / 2 + (52 + 34 * glow) * e], 6, INK, glow)
    for joints, up, k in bobs(st, f):  # loose fingertips
        sh.line(joints, 6, INK)
        sh.fill(oval(joints[-1], 48, 36, np.angle(up)), (BLUE, RED)[k])
        sh.dot(joints[1], 12, INK)


def finish():
    x, y = _COLS - 540.0, W - _ROWS - 700.0
    warp = 16 * noise(4, 70)
    R = np.hypot(x * 1.12, y * 0.86 + 0.0006 * x * x) + warp
    whorl = R + 8 * np.arctan2(y, x) / (2 * np.pi)
    ridge = (0.5 + 0.5 * np.cos(2 * np.pi * whorl / 8.0) + 0.10 * noise(5, 1.3)).astype(np.float32)
    dry = np.clip(1.0 + 0.5 * noise(6, 2, 40), 0.35, 1.0).astype(np.float32)

    def go(im):
        v = im.astype(np.float32) / 255
        d = np.clip((1 - v / PAPER).max(-1), 0, 1)
        ink = np.clip((d * 1.25 * dry - ridge) * 3.5 + 0.45, 0, 1) * np.clip(d * 12 - 0.6, 0, 1)
        ink = np.maximum(ink, np.clip((d - 0.74) * 8, 0, 1) * 0.95)
        pure = np.clip(PAPER - (PAPER - v) / np.maximum(d, 0.08)[..., None] * 0.9, 0, 1)
        return _byte(PAPER + (pure - PAPER) * ink[..., None])

    return go
