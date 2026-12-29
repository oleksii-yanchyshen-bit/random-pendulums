"""A bottle without an inside, blown of glass. The walker carries a flag; after one round it is
back at the same place on the other side of the wall. Contents: nought."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, noise, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

NIGHT, ICE, AMBER, ROSE = col("#071018"), col("#a8e4e6"), col("#ffb347"), col("#ff5a7a")
C0 = 640 + 580j


def motion(rng):
    s, k = Scene(g=5.0, d=0.003, half=5.4), rng.uniform(0.9, 1.1)
    c = ((C0.real - 540) / 100, (C0.imag - 540) / 100)
    s.jar = s.node(c, 0.4, 2.0)
    _home(s, s.jar, 5)
    s.vel[s.jar] = (rng.uniform(1.2, 1.7), rng.uniform(1.0, 1.5))
    for x in (-1, 1):
        top = s.node((c[0] + 2.4 * x, 5.3), 0.1)
        s.drive[top] = ((0, 0), (1, 1), (0, 0))
        s.edge(top, s.jar, 6 * k, "coil")
    s.hero = s.node((-3.1, -2.75), 0.4, 2.0)
    _home(s, s.hero, 22)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2), 0)
    for x, l in ((-3.9, 0.85), (4.5, 0.6)):
        top = s.node((x, 5.0), 0.1)
        s.drive[top] = _sway(rng, 0.1, 0.06, 0.3, 0.5)
        s.pendulum(top, l, rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), (0.16, 0.25), 0)
    return s


def _bottle(u, v):
    c, s, a = np.cos(u), np.sin(u), np.cos(v)
    x = -2 / 15 * c * (3 * a - 30 * s + 90 * c**4 * s - 60 * c**6 * s + 5 * c * a * s)
    y = (
        -1
        / 15
        * s
        * (
            3 * a
            - 3 * c**2 * a
            - 48 * c**4 * a
            + 48 * c**6 * a
            - 60 * s
            + 5 * c * a * s
            - 5 * c**3 * a * s
            - 80 * c**5 * a * s
            + 80 * c**7 * a * s
        )
    )
    z = 2 / 15 * (3 + 5 * c * s) * np.sin(v)
    return np.stack([x, y - 2.1, z], -1)


def _normal(u, v, h=1e-3):
    n = np.cross(_bottle(u + h, v) - _bottle(u - h, v), _bottle(u, v + h) - _bottle(u, v - h))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


NU, NV = 76, 32


def ground(st):
    u, v = np.meshgrid(
        np.linspace(0, np.pi, NU + 1), np.linspace(0, 2 * np.pi, NV + 1), indexing="ij"
    )
    P = _bottle(u, v)
    st.quads = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
    um, vm = (u[:-1, :-1] + u[1:, 1:]) / 2, (v[:-1, :-1] + v[1:, 1:]) / 2
    st.norm = _normal(um, vm).reshape(-1, 3)
    R = np.hypot(_COLS - 640, _ROWS - 500) / 700
    im = NIGHT + (col("#12384a") - NIGHT) * np.exp(-2.6 * R**2)[..., None]
    sh = Sheet(_byte(im))
    for k in range(14):  # lamps far behind
        r = np.random.default_rng(k)
        q = complex(r.uniform(0, W), r.uniform(60, W))
        sh.glow(
            np.asarray(q + r.uniform(16, 46) * np.exp(1j * np.linspace(0, 6.2, 24))),
            (AMBER, ICE, ROSE)[k % 3],
            5,
            0.10,
        )
    sh.fill([0j, W, W + 92j, 92j], col("#0b1a22"))
    sh.line([92j, W + 92j], 3, ICE, 0.35)
    return sh.image


def _turn(P, a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    x, z = ca * x + sa * z, -sa * x + ca * z
    y, z = cb * y - sb * z, sb * y + cb * z
    return np.stack([x, y, z], -1)


def paint(sh, st, f, t):
    s = st.s
    c = st.Z(st.node[s.jar, f])
    tilt = _tilt(st, s.jar, f, 0.07)
    a, b = 0.55 * np.sin(0.42 * t) + 0.25, 0.32 + 0.16 * np.sin(0.6 * t)
    size = 158
    hook = c + 1j * size * 2.05 * np.exp(1j * tilt)
    for q, _, _ in springs(st, f, "coil"):
        z = helix(q, hook, 9, 16)
        sh.line(z, 8, ICE, 0.25)
        sh.line(z, 3, SNOW, 0.8)
    Q, N = _turn(st.quads, a, b), _turn(st.norm, a, b)
    flat = c + size * (Q[..., 0] + 1j * Q[..., 1]) * np.exp(1j * tilt)
    depth = Q[..., 2].mean(1)
    face = np.abs(N[:, 2])
    rim = (1 - face) ** 2.2
    light = np.abs(N @ (np.array([-0.55, 0.6, 0.58])))
    spark = np.clip((light - 0.86) / 0.14, 0, 1) ** 3
    warm = np.clip(N[:, 0] * np.sign(N[:, 2]), 0, 1)
    # one trip: the tube is walked twice before the flag comes home
    trip = (t / 7.0) % 2
    walkers = []
    for shift in (0.0, 1.0):
        w = (trip + shift) % 2
        k = int(w)
        u = (w - k) * np.pi
        v = 0.75 if k == 0 else np.pi - 0.75
        p, n = _bottle(np.array(u), np.array(v)), _normal(np.array(u), np.array(v))
        n = n if k == 0 else -n
        walkers.append((_turn(p, a, b), _turn(n, a, b)))
    marks = sorted(range(2), key=lambda i: walkers[i][0][2])
    pend = [(walkers[i][0][2], i) for i in marks]

    def walker(i):
        p, n = walkers[i]
        q = c + size * (p[0] + 1j * p[1]) * np.exp(1j * tilt)
        e = (n[0] + 1j * n[1]) * np.exp(1j * tilt)
        tone = (AMBER, ROSE)[i]
        tip = q + 62 * e
        sh.glow(q + 26 * np.exp(1j * np.linspace(0, 6.2, 20)), tone, 11, 0.75)
        sh.line([q, tip], 5, SNOW)
        d = 1j * e / (abs(e) + 1e-6)
        sh.fill([tip, tip - 24 * e, tip - 12 * e + d * (32 + 5 * np.sin(9 * t))], tone, 1, SNOW, 2)
        sh.dot(q, 11, tone, 1, 1, 0, SNOW, 3)

    for j in np.argsort(depth):
        while pend and pend[0][0] < depth[j]:
            walker(pend.pop(0)[1])
        tone = ICE + (AMBER - ICE) * 0.55 * warm[j]
        sh.fill(flat[j], tone + (SNOW - tone) * rim[j], 0.07 + 0.48 * rim[j])
        if spark[j] > 0.02:
            sh.fill(flat[j], SNOW, 0.6 * spark[j])
    for _, i in pend:
        walker(i)
    q = st.Z(st.node[s.hero, f])

    def frost(v):  # etched into the glass of the table
        g = np.clip(np.dot(v, (0.35, 0.5, 0.15)), 0, 1)
        return NIGHT + (ICE * 0.55 + SNOW * 0.45 - NIGHT) * np.clip(1.1 * g, 0, 1) ** 1.1

    d = c - q
    _sit(sh, st, q, 142, _tilt(st, s.hero, f), t, 0.9 * d / abs(d), True, frost, 0.7)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 3, ICE)
        X = lambda x, y: joints[-1] + 56 * up * (y - 1j * x)
        if k == 0:
            sh.fill(
                [
                    X(-1.25, -0.6),
                    X(1.25, -0.6),
                    X(1.25, 0.45),
                    X(0.95, 0.75),
                    X(-0.95, 0.75),
                    X(-1.25, 0.45),
                ],
                col("#efe3c4"),
                1,
                NIGHT,
                4,
            )
            sh.text("0 ml", X(0, -0.32), 46, NIGHT, 1, np.angle(X(1, 0) - X(0, 0)), "DejaVu Serif")
            sh.dot(X(0, 0.56), 6, NIGHT)
        else:  # its cork
            sh.fill(
                [X(-0.42, -0.7), X(0.42, -0.7), X(0.55, 0.6), X(-0.55, 0.6)],
                col("#c08a50"),
                1,
                NIGHT,
                4,
            )
            for x, y in ((-0.2, 0.2), (0.15, -0.2), (0.2, 0.35), (-0.15, -0.45)):
                sh.dot(X(x, y), 4, col("#7a4f28"))


def finish():
    g = (0.014 * noise(4, 0.7))[..., None].astype(np.float32)

    def go(im):
        v = im.astype(np.float32) / 255
        small = v[::6, ::6].copy()
        lum = np.clip(small - 0.55, 0, 1)
        from scipy.ndimage import gaussian_filter, zoom

        halo = zoom(gaussian_filter(lum, (3, 3, 0)), (6, 6, 1), order=1)[:W, :W]
        return _byte(v + 0.55 * halo + g)

    return go
