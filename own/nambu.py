"""Spontaneous symmetry breaking in ink: a brush stands on its tip, every direction is as
good as any other; it falls to one side, and all the reeds bow the way it fell."""

import numpy as np

from artists import Flat, Sheet, helix, loop, noise, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

INK, SEAL = col("#16151a"), col("#c4281e")


def motion(rng):
    s, k, side = Scene(g=7.0, d=0.012, half=5.4), rng.uniform(0.9, 1.15), rng.choice((-1, 1))
    s.side = side
    s.top = s.node((-1.6, 1.0), 0.3)
    s.drive[s.top] = _sway(rng, 0.10, 0.06, 0.15, 0.3)
    s.pendulum(s.top, 1.45, np.pi - side * rng.uniform(0.02, 0.05), (0.2, 0.3), 0.0)
    s.reeds = []
    for i, x in enumerate(np.linspace(-5.0, 5.0, 17)):
        foot, tip = s.node((x, -4.9), 0.1), s.node((x, -2.9 + 0.35 * np.sin(2.1 * i)), 0.1, 0.16)
        s.drive[foot] = ((0, 0), (1, 1), (0, 0))
        s.edge(foot, tip, 26, "hide")
        calm = s.node((x + 1.7 * side, -3.9), 0.1)  # where the reed would rather be
        s.drive[calm] = ((0, 0), (1, 1), (0, 0))
        s.edge(calm, tip, 13, "soft")
        _home(s, tip, 5, 3.0)
        s.vel[tip] = (0.8 * side, 0)
        s.reeds.append((foot, tip))
    for a, b in zip(s.reeds, s.reeds[1:]):  # what one does, the next one feels
        s.edge(a[1], b[1], 7 * k, "coil")
    s.slack["soft"] = 0.62
    s.hero = s.node((2.35, 0.35), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(-1.5, -1), 0.4)
    a, b = s.node((-0.1, 4.3), 0.1), s.node((5.0, 4.4), 0.1)  # an open string, and its quarks
    s.string = [a]
    for u in np.linspace(0, 1, 11)[1:-1]:
        q = s.node((-0.1 + 5.1 * u, 4.35), 0.1, 0.12)
        s.vel[q] = (0, 2.6 * np.sin(np.pi * u) * side + 3 * np.sin(3 * np.pi * u))
        s.string.append(q)
    s.string.append(b)
    for q in (a, b):
        s.drive[q] = _sway(rng, 0.15, 0.2)
    for p, q in zip(s.string, s.string[1:]):
        s.edge(p, q, 60 * k, "string")
    return s


def ground(st):
    fibre = noise(3, 1.0, 25)
    im = col("#efe8d6") * (1 + 0.02 * fibre[..., None])
    d = np.hypot(_COLS - 775, (W - _ROWS) - 590)  # a pale wash behind the head
    im = im * (1 - 0.13 * np.clip(1.25 - d / 300 + 0.06 * noise(5, 12, 50), 0, 1) ** 0.5)[..., None]
    sh = Sheet(_byte(im))
    r = np.random.default_rng(4)
    for _ in range(260):
        z, a = complex(*r.uniform(0, W, 2)), r.uniform(0, 6.3)
        sh.line(
            curve([z, z + 22 * np.exp(1j * a), z + 40 * np.exp(1j * (a + 0.5))], 8),
            1.2,
            col("#c9bd9f"),
            0.6,
        )
    a = np.linspace(0, 2 * np.pi, 90)  # all the directions that it could have fallen
    c = st.Z(st.node[st.s.top, 0])
    for x in np.arange(0, 2 * np.pi, np.pi / 18):
        sh.line([c + 300 * np.exp(1j * x), c + 312 * np.exp(1j * x)], 4, INK, 0.35)
    return sh.image


def _tone(c):
    g = float(np.dot(c, (0.3, 0.55, 0.15)))
    red = c[0] - max(c[1], c[2]) > 0.45
    return (
        SEAL
        if red
        else col("#f4eddc") * (0.08 + 0.94 * np.clip(1.12 * g**0.62 * min(1, 0.25 + 2.2 * g), 0, 1))
    )


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    fine = st.Z(st.fine[0][: 4 * f + 1])
    old = fine[max(0, len(fine) - 520) :: 2]  # five seconds of wet ink
    if len(old) > 8:
        v = np.abs(np.gradient(old))
        w = np.clip(34 - 2.0 * v, 7, 34)
        n = len(old)
        for i in range(0, n - 6, 6):
            j = np.arange(i, min(n, i + 9))
            age = 1 - (i + 4) / n if n >= 250 else 1 - (i + 4) / max(n, 60)
            grey = INK + (col("#c8c0b0") - INK) * np.clip(age, 0, 1) ** 1.2
            sh.tape(old[j], w[j] * (1 + 0.10 * np.sin(1.7 * i)), grey, 0.92 if age < 0.93 else 0.4)
            if v[i] > 9:  # a dry, fast stroke shows its hairs
                d = np.gradient(old[j])
                e = 1j * d / (abs(d) + 1e-6)
                for m in (-0.3, 0.05, 0.33):
                    sh.line(old[j] + e * m * w[j], 1.6, col("#efe8d6"), 0.75)
    for i, (foot, tip) in enumerate(s.reeds):
        a, b = z[foot], z[tip]
        body = curve([a, a + 0.5j * abs(b - a), b], 18)
        g = INK + 0.18 * (i % 3)
        sh.tape(body, np.linspace(13, 5, 18), g)
        for k in (5, 9, 13):
            sh.line([body[k] - 7, body[k] + 7], 2.5, col("#efe8d6"))
        d = (b - body[-4]) / abs(b - body[-4])
        for m, l in ((0.35, 62), (-0.45, 52), (0.05, 78)):
            e = d * np.exp(1j * m)
            sh.tape(
                [b, b + 0.4 * l * e, b + l * e * np.exp(-0.15j * s.side)], np.array([4, 13, 0.5]), g
            )
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 5, 8), 3, INK, 0.85)
    q = z[s.string]
    for a, b in zip(q, q[1:]):
        sh.line(helix(a, b, 4, 11), 4, INK)
    for e in (q[0], q[-1]):
        sh.dot(e, 17, SEAL)
    c = z[s.hero]
    portrait(
        Flat(sh, _tone, 1.15),
        c,
        158,
        _tilt(st, s.hero, f),
        0.08 + 0.07 * np.sin(4 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "nambu",
    )
    joints = st.Z(st.J[s.top][:, f])  # string, handle and hair of the brush
    top, mid, tip = joints
    sh.line(helix(top, mid, 8, 9), 4, INK)
    sh.dot(top, 13, SEAL)
    e = (tip - mid) / abs(tip - mid)
    n = 1j * e
    sh.fill(
        [mid - 9 * n, mid + 9 * n, tip - 58 * e + 12 * n, tip - 58 * e - 12 * n],
        col("#a8814a"),
        1,
        INK,
        3,
    )
    sh.fill(
        [
            tip - 62 * e - 14 * n,
            tip - 62 * e + 14 * n,
            tip - 46 * e + 15 * n,
            tip - 46 * e - 15 * n,
        ],
        INK,
    )
    flow = st.fine[0][min(4 * f + 1, len(st.fine[0]) - 1)] - st.fine[0][max(0, 4 * f - 3)]
    drag = -flow / (abs(flow) + 0.05) * 10
    sh.fill(
        loop(
            [
                tip - 46 * e + 15 * n,
                tip - 18 * e + 19 * n,
                tip + 16 * e + drag,
                tip - 18 * e - 19 * n,
                tip - 46 * e - 15 * n,
            ],
            40,
        ),
        INK,
    )
    sh.dot(mid, 8, INK)
    p = 95 + 420j  # the seal: a circle that lost its balance
    sh.fill([p + v for v in (-34 - 34j, 34 - 34j, 34 + 34j, -34 + 34j)], SEAL)
    sh.ring(p, 21, 5, col("#f4eddc"))
    sh.dot(p + 21 * np.exp(1j * (0.35 if s.side > 0 else np.pi - 0.35)), 8, col("#f4eddc"))
