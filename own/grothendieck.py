"""A nut need not be cracked. Let the sea rise, wait, and the shell opens by itself; hammer
and chisel go under unused. Watercolour, which is made of the same water."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, noise, springs, _COLS, _ROWS, _blur, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

PAPER, DEEP, AQUA, SHELL = col("#fbf7ec"), col("#1f5f8a"), col("#58a8b8"), col("#b98350")


def motion(rng):
    s = Scene(g=2.0, d=0.008, half=5.4)
    s.water = []
    for x in np.linspace(-6, 6, 25):
        q = s.node((x, 0), 0.1, 0.12)
        for y in (-3, 3):
            a = s.node((x, y), 0.1)
            s.drive[a] = ((0, 0.10), (0.35, 0.35), (0, 0.5 * x))
            s.edge(a, q, 1.6, "hide")
        s.vel[q] = (0, 1.3 * np.sin(1.1 * x + rng.uniform(0, 1.5)))
        if s.water:
            s.edge(s.water[-1], q, 14, "hide")
        s.water.append(q)
    s.nut = s.node((0, 0), 0.4, 2.0)
    _home(s, s.nut, 9)
    s.vel[s.nut] = (rng.uniform(1.0, 1.6), 0.8)
    s.lid = s.node((0, 2.0), 0.3, 0.4)  # what is left of the hinge shakes the shell
    s.edge(s.nut, s.lid, 18, "hide")
    _home(s, s.lid, 5)
    s.vel[s.lid] = (rng.uniform(-2, 2), 1.5)
    for x in (-4.0, 4.0):
        a = s.node((x, 4.9), 0.1)
        s.drive[a] = _sway(rng, 0.15, 0.1, 0.25, 0.5)
        q = s.node((x, 3.0), 0.2, 0.5)
        s.edge(a, q, 9, "coil")
        s.vel[q] = rng.normal(0, 1.2, 2)
        s.bob(q, rng, 0.85, 1.5)
    return s


def ground(st):
    y = 1 - _ROWS / W
    sky = np.clip((y - 0.35) * 1.3, 0, 1)[..., None] * (0.75 + 0.25 * noise(3, 70))[..., None]
    im = PAPER + (col("#a9c9dc") - PAPER) * np.clip(sky, 0, 1)
    warm = np.exp(-(((y - 0.42) / 0.16) ** 2))[..., None] * 0.65
    im = im + (col("#f6c9a0") - im) * warm
    sh = Sheet(_byte(im))
    for q, c, a in (
        ((-20 + 300j, 160 + 460j, 330 + 360j, 520 + 300j), "#7f9ab0", 0.55),
        ((430 + 300j, 700 + 420j, 880 + 500j, 1100 + 390j, 1100 + 300j), "#8aa0b4", 0.45),
    ):
        z = curve(q, 40)
        sh.fill(np.append(z, [1100 + 0j, -20 + 0j]), col(c), a)
    sh.fill(
        curve([-20 + 210j, 200 + 250j, 540 + 175j, 860 + 245j, 1100 + 215j], 40).tolist()
        + [1100 + 0j, -20 + 0j],
        col("#d9b98a"),
    )
    return sh.image


def level(t):
    u = np.clip(t / 12.5, 0, 1)
    return 95 + 330 * u * u * (3 - 2 * u)


def _tool(sh, joints, up, k):
    X = lambda x, y: joints[-1] + 46 * up * (y - 1j * x)
    if k:  # a chisel
        sh.fill([X(-0.22, 1.4), X(0.22, 1.4), X(0.18, 0.2), X(-0.18, 0.2)], col("#a8622e"), 1, K, 3)
        sh.fill([X(-0.15, 0.2), X(0.15, 0.2), X(0.3, -1.3), X(-0.3, -1.3)], col("#8a98a4"), 1, K, 3)
    else:
        sh.fill(
            [X(-0.14, 1.6), X(0.14, 1.6), X(0.16, -0.7), X(-0.16, -0.7)], col("#a8622e"), 1, K, 3
        )
        sh.fill(
            [X(-0.95, -0.5), X(0.75, -0.5), X(1.0, -0.8), X(0.75, -1.15), X(-0.95, -1.15)],
            col("#6a7680"),
            1,
            K,
            3,
        )


def _half(q, a, b, rot, top):
    th = np.linspace(0, np.pi, 40) * (1 if top else -1)
    r = 1 + 0.025 * np.sin(9 * th)
    return q + np.exp(1j * rot) * (a * np.cos(th) * r + 1j * b * np.sin(th) * r)


def _wrinkles(sh, q, a, b, rot, top, c):
    e = np.exp(1j * rot)
    s = 1 if top else -1
    for k, x0 in enumerate(np.linspace(-0.78, 0.78, 8)):
        v = np.linspace(0.08, 0.92, 14) * np.sqrt(1 - x0 * x0)
        z = a * (x0 * (1 - 0.35 * v) + 0.04 * np.sin(9 * v + 2 * k)) + 1j * s * b * v
        sh.line(q + e * z, 6, c, 0.65)


def paint(sh, st, f, t):
    s, h = st.s, level(t)
    z = st.Z(st.node[s.water, f]) - 540j
    line = lambda d, k: curve(
        z.real + 1j * (h + d + z.imag * (1 - 0.18 * k) + 8 * np.sin(z.real / 90 + 1.6 * t + 2 * k)),
        90,
    )
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 7, 13), 5, col("#5a5048"))
    for joints, up, k in bobs(st, f):
        sh.line(joints[:2], 5, col("#5a5048"))
        _tool(sh, joints, up, k)
    far = line(46, 0)
    sh.fill(np.append(far, [far[-1].real, far[0].real]), AQUA, 0.55)
    nut = st.Z(st.node[s.nut, f]) - 540j
    base = max(238, h + 88)  # it stands on the sand until it floats
    free = np.clip((h - 150) / 80, 0, 1)
    q = nut.real + 1j * (base + free * nut.imag)
    rot = 0.09 * free * np.sin(1.1 * t) + 0.02 * (nut.real - 540) / 100
    A, B, e = 232, 176, np.exp(1j * rot)
    soft = np.clip((t - 5.5) / 6.0, 0, 1)
    soft = soft * soft * (3 - 2 * soft)
    shake = 0.10 * (st.node[s.lid, f] - st.node[s.nut, f]).real
    hinge = q - A * e
    turn = rot + 1.95 * soft + shake * (0.2 + soft)
    lid = hinge + A * np.exp(1j * turn)
    wet = SHELL * (1 - 0.20 * np.clip((h - 120) / 200, 0, 1))
    inner = _half(lid, A, B, turn, True)
    if soft > 0.02:
        sh.fill(inner, col("#e6c08e"), 1, col("#6a4020"), 7)
        sh.dot(q + 4j, A - 10, col("#e6c08e"), 1, 0.16, rot, col("#6a4020"), 6)
        c = q + 118j * e * (0.55 + 0.45 * soft) - 30j * (1 - soft)
        if soft > 0.12:
            _sit(
                sh,
                st,
                c,
                104 * (0.8 + 0.2 * soft),
                _tilt(st, s.nut, f) + rot,
                t,
                st.look(st.node[s.nut, f], f),
            )
        if soft < 0.62:
            sh.fill(inner, wet, 1 - np.clip((soft - 0.45) * 6, 0, 1), col("#6a4020"), 7)
            _wrinkles(sh, lid, A, B, turn, True, col("#6a4020"))
    else:
        sh.fill(inner, wet, 1, col("#6a4020"), 7)
        _wrinkles(sh, lid, A, B, turn, True, col("#6a4020"))
    sh.fill(_half(q, A, B, rot, False), wet, 1, col("#6a4020"), 7)
    _wrinkles(sh, q, A, B, rot, False, col("#6a4020"))
    for d, k, c, a in ((-6, 1, AQUA, 0.62), (-60, 2, DEEP * 1.15, 0.45), (-125, 3, DEEP, 0.45)):
        w = line(d, k)
        sh.fill(np.append(w, [w[-1].real, w[0].real]), c, a)
        sh.line(w, 4, SNOW, 0.6)
    r = np.random.default_rng(5)
    for i in range(18):  # bubbles from the shell
        u = (0.18 * t + r.uniform()) % 1
        y = u * (h - 20)
        if t > 3:
            sh.ring(
                q.real + r.uniform(-240, 240) + 8 * np.sin(3 * t + i) + 1j * y,
                r.uniform(4, 11),
                2.5,
                SNOW,
                0.7,
            )
    for i in range(3):  # gulls
        g = (200 + 330 * i + 26 * t) % 1150 + 1j * (900 - 60 * (i % 2) + 10 * np.sin(t + i))
        w = 15 * np.sin(5 * t + 2 * i)
        sh.line(
            curve([g - 34 + 1j * w, g - 14 + 10j, g, g + 14 + 10j, g + 34 + 1j * w], 14),
            4.5,
            col("#4a5058"),
        )


def finish():
    n1, n2 = noise(7, 5, 14), noise(8, 5, 14)
    rows = np.clip(_ROWS + 2.6 * n1, 0, W - 1).astype(int)
    cols = np.clip(_COLS + 2.6 * n2, 0, W - 1).astype(int)
    tooth = noise(9, 1.0)[..., None].astype(np.float32)
    bloom = noise(10, 22, 60)[..., None].astype(np.float32)
    x, y = np.minimum(_COLS, W - 1 - _COLS), np.minimum(_ROWS, W - 1 - _ROWS)
    rim = np.clip((np.minimum(x, y) - 26 - 7 * noise(11, 12)) / 5, 0, 1)[..., None]

    def go(im):
        v = im[rows, cols].astype(np.float32) / 255
        lum = v.mean(-1)
        edge = np.clip(_blur(lum, 5) - _blur(lum, 1.2), 0, 1)[
            ..., None
        ]  # pigment gathers at the rim
        dens = (1 - v) * (1 + 0.20 * bloom + 0.16 * tooth) * 0.92
        out = np.exp(-1.18 * dens - 0.9 * edge) * PAPER
        return _byte(PAPER + (out - PAPER) * rim)

    return go
