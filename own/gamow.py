"""The cover of a thriller that was true: in 1932 Gamow tried to leave by kayak over the Black
Sea, and the weather threw the boat back. A wave function has a better way: it leaks through."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

NIGHT, SEA, FOAM, YEL, RED = (
    col(c) for c in ("#152046", "#1c6f8c", "#d8f0ea", "#ffd23c", "#e2362c")
)
LEAP = 9.2  # the moment when he is found on the other side


def motion(rng):
    s = Scene(g=3.0, d=0.006, half=5.4)
    s.water = []
    for x in np.linspace(-5.8, 5.8, 30):
        q = s.node((x, -2.2), 0.1, 0.12)
        _home(s, q, 1.7)
        s.vel[q] = (0, 1.7 * np.sin(1.3 * x + rng.uniform(0, 1.2)))
        if s.water:
            s.edge(s.water[-1], q, 26, "hide")
        s.water.append(q)
    v, a = rng.uniform(2.6, 3.2), rng.uniform(0.7, 1.2)
    s.boats = []
    for x in (-3.25, 3.25):  # the same man twice, only the odds differ
        q = s.node((x, -1.35), 0.3, 1.2)
        for d, y in ((-3.5, 0), (3.5, 0), (0, 3.0), (0, -3.0)):
            p = s.node((x + d, -1.35 + y), 0.1)
            s.drive[p] = ((0, 0.18 if not y else 0), (0.42, 0.42), (0, 0))
            s.edge(p, q, 5, "hide")
        s.vel[q] = (v, 0.5)
        s.pendulum(q, 0.62, a, (0.12, 0.2), 1.0)
        s.boats.append(q)
    s.title = []
    for i in range(6):
        q = s.node((-3.5 + 1.4 * i, 4.0), 0.3, 0.5)
        p = s.node((-3.5 + 1.4 * i, 5.9), 0.1)
        s.drive[p] = ((0, 0.12), (0.5, 0.5), (0, 0.6 * i))
        s.edge(p, q, 26, "coil")
        _home(s, q, 16)
        s.vel[q] = rng.normal(0, 1.3, 2)
        s.title.append(q)
    return s


def ground(st):
    y = 1 - _ROWS / W
    stops = [(0.3, "#e8743a"), (0.42, "#a83a5c"), (0.6, "#3a2a6a"), (1.0, "#0e1434")]
    x = [a for a, _ in stops]
    im = np.stack([np.interp(y, x, [col(c)[i] for _, c in stops]) for i in range(3)], -1)
    sh = Sheet(_byte(im * (1 + 0.05 * noise(3, 3, 40))[..., None]))
    r = np.random.default_rng(3)
    for _ in range(70):
        sh.dot(r.uniform(0, W) + 1j * r.uniform(560, W), r.uniform(1, 3.2), SNOW, 0.8)
    sh.dot(850 + 640j, 62, col("#ffe9b0"))  # the free side has a moon
    sh.fill([0, 210, 170 + 330j, 110 + 420j, 60 + 440j, 440j], col("#0c0f22"))
    for a, b in ((40, 20), (110, 130)):  # a watch tower
        sh.line([a + 430j, b + 640j], 9, col("#0c0f22"))
    sh.fill([5 + 640j, 145 + 640j, 135 + 720j, 15 + 720j], col("#0c0f22"))
    sh.fill([-10 + 720j, 160 + 720j, 75 + 765j], col("#0c0f22"))
    return sh.image


def _wave(x):
    """The barrier, as a wall of water."""
    return 455 * np.exp(-(np.abs((x - 540) / 105) ** 2.6))


def paint(sh, st, f, t):
    s = st.s
    a = -0.42 + 0.30 * np.sin(0.9 * t)  # the searchlight
    q = 75 + 690j
    sh.fill(
        [q, q + 1500 * np.exp(1j * (a - 0.07)), q + 1500 * np.exp(1j * (a + 0.07))],
        col("#fff2a8"),
        0.34,
    )
    sh.dot(q, 17, col("#fff2a8"))
    z = st.Z(st.node[s.water, f])
    x = np.linspace(-20, W + 20, 260)
    top = np.interp(x, z.real, z.imag) + _wave(x)
    top += 9 * np.sin(x / 23 - 3 * t) * (1 + 1.2 * np.exp(-(((x - 540) / 150) ** 2)))
    sea = np.concatenate([x + 1j * top, [W + 20, -20]])
    p = np.interp(t, (LEAP - 0.25, LEAP + 0.25), (0.86, 0.12))
    for boat, side, seen in zip(s.boats, (-1, 1), (p, 1 - p)):
        st.seen = seen
        back = sh.image.astype(np.float32)
        c = st.Z(st.node[boat, f])
        tilt = 0.10 * np.sin(1.7 * t)
        e = np.exp(1j * tilt)
        r = 82
        _sit(sh, st, c + 60j, r, tilt, t, st.look(st.node[boat, f], f))
        hull = (
            c
            - 50j
            + e * np.array([-205 + 46j, -120 + 12j, 120 + 12j, 205 + 46j, 130 - 42j, -130 - 42j])
        )
        sh.fill(loop(hull, 60), RED, 1, K, 7)
        sh.line(c - 50j + e * np.array([-170 + 16j, 170 + 16j]), 6, YEL)
        w = 0.55 * np.sin(4.2 * t)
        paddle = c - 5j + np.exp(1j * (tilt + w)) * np.array([-190, 190])
        sh.line(paddle, 13, K)
        sh.line(paddle, 7, col("#e0a45a"))
        for u, m in zip(paddle, (-1, 1)):
            sh.fill(oval(u, 40, 17, tilt + w), YEL, 1, K, 5)
        for joints, up, k in bobs(st, f):  # two protons and two neutrons come along
            if k == s.boats.index(boat):
                joints = joints + 168 * e  # from the bow
                sh.line(joints, 5, K)
                for j, d in enumerate((-15 - 12j, 15 - 12j, 13j, -2 + 0j)):
                    sh.dot(
                        joints[-1] + 1.15 * d * up / 1j,
                        17,
                        (RED, col("#cfd6e6"))[j % 2],
                        1,
                        1,
                        0,
                        K,
                        3,
                    )
        box = np.s_[:, : W // 2] if side < 0 else np.s_[:, W // 2 :]
        now = sh.image.astype(np.float32)
        now[box] = back[box] + (now[box] - back[box]) * seen
        other = np.s_[:, W // 2 :] if side < 0 else np.s_[:, : W // 2]
        now[other] = back[other]
        sh.im[..., :3] = now.astype(np.uint8)
    sh.fill(sea, SEA, 0.94, K, 6)
    for k in range(1, 6):
        u = x[8:-8]
        h = top[8:-8]
        y = h * (1 - 0.17 * k) + 6 * np.sin(u / 31 + k + 2 * t)
        sh.line(u + 1j * y, 7, (FOAM, NIGHT)[k % 2], 0.55)
    crest = np.abs(x - 540) < 118
    for m, q0 in enumerate((x + 1j * top)[crest][::4]):
        sh.dot(q0 + 6 * np.exp(1j * (5 * t + m)), 15 + 6 * np.sin(m * 2.3), FOAM, 1, 1, 0, K, 3)
    # psi: a wave before the wall, a dying curve within it, a small wave behind it
    k, w = 2 * np.pi / 120, 5.0
    amp = np.where(x < 440, 1.0, np.where(x < 640, np.exp(-(x - 440) / 105), np.exp(-200 / 105)))
    phase = k * np.where(x < 440, x - 440, np.where(x < 640, 0, x - 640)) - w * t
    psi = 205 + 1j * 0 + 74 * amp * np.cos(phase)
    sh.line(x + 1j * psi.real, 15, K)
    sh.line(x + 1j * psi.real, 8, YEL)
    sh.text("ψ", 60 + 78j, 74, YEL)
    for a0, b0, u in springs(st, f, "coil"):
        sh.line(helix(a0, b0, 5, 13), 9, K)
        sh.line(helix(a0, b0, 5, 13), 5, YEL)
    for i, q in enumerate(s.title):
        z0 = st.Z(st.node[q, f]) - 62j
        rot = 0.12 * np.sin(1.3 * t + i)
        for d in np.arange(12, 0, -2):
            sh.text("TUNNEL"[i], z0 + d * (1 - 1j), 178, K, 1, rot, "poster")
        sh.text("TUNNEL"[i], z0, 178, YEL if i % 2 else col("#ffb01c"), 1, rot, "poster")
    star = (
        960
        + 100j
        + np.where(np.arange(28) % 2, 62, 84) * np.exp(1j * (np.arange(28) * np.pi / 14 + 0.2 * t))
    )
    sh.fill(star, RED, 1, K, 5)
    sh.text("15¢", 960 + 82j, 50, SNOW, 1, 0.12, "poster")


def finish():
    a = np.pi / 8
    u, v = (_COLS * np.cos(a) + _ROWS * np.sin(a)) * 0.95, (
        _ROWS * np.cos(a) - _COLS * np.sin(a)
    ) * 0.95
    dots = (0.5 + 0.25 * (np.cos(u) + np.cos(v)))[..., None].astype(np.float32)
    worn = np.clip(1 + 0.03 * noise(5, 1.2, 50), 0, 1.1)[..., None]
    rub = np.clip(noise(8, 1.4, 90) - 2.5, 0, 1)[..., None]
    paper = col("#f3e2b8")

    def go(im):
        v = im.astype(np.float32) / 255
        v[..., 0] = np.roll(v[..., 0], 3, 1)
        v[..., 2] = np.roll(v[..., 2], -2, 0)
        v = v + 0.20 * (v > dots) * (1 - v) - 0.14 * (v <= dots) * v
        v = v * worn * np.array([1.0, 0.97, 0.88])
        return _byte(v + (paper - v) * np.clip(rub * 2, 0, 0.8))

    return go
