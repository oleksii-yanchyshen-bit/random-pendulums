"""Asymptotic freedom in chalk on asphalt: three quarks play in an elastic bag. Close to
each other they do as they like; the farther one runs, the harder it is pulled back."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, noise, oval, outline, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

RGB = [col(c) for c in ("#ff5a5a", "#5fe08a", "#5aa8ff")]
CHALK = col("#f6f2ea")


def motion(rng):
    s, k = Scene(g=0.6, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.hero = s.node((0, 0.1), 0.4, 2.6)
    _home(s, s.hero, 22)
    s.vel[s.hero] = (rng.uniform(1.0, 1.6), 0.4)
    n, s.skin = 26, []
    for a in 2 * np.pi * np.arange(n) / n:
        q = s.node((4.45 * np.cos(a), 0.1 + 4.35 * np.sin(a)), 0.1, 0.12)
        s.skin.append(q)
        s.vel[q] = 1.4 * np.cos(3 * a + rng.uniform(0, 0.4)) * np.array([np.cos(a), np.sin(a)])
        s.edge(s.hero, q, 2.6 * k, "hide")
    for i, q in enumerate(s.skin):
        s.edge(q, s.skin[(i + 1) % n], 60 * k, "loop")
        s.edge(q, s.skin[(i + 2) % n], 22 * k, "hide")
    s.quarks, turn = [], rng.uniform(0, 2.0)
    for j in range(3):
        a = turn + 2 * np.pi * j / 3
        e = np.array([np.cos(a), np.sin(a)])
        q = s.node((3.05 * e[0], 0.1 + 3.05 * e[1]), 0.4, 0.7)
        s.vel[q] = 2.6 * np.array([-e[1], e[0]]) + rng.uniform(2.0, 4.6) * e
        s.quarks.append(q)
        s.edge(s.hero, q, 9, "hide")
        for i in range(n):  # the wall of the bag, felt from inside
            if i % 13 == round(a / (2 * np.pi) * n) % 13:
                s.edge(q, s.skin[i], 2.2, "hide")
    for a, b in ((0, 1), (1, 2), (2, 0)):
        s.edge(s.quarks[a], s.quarks[b], 7.5 * k, "glue")
    s.slack["glue"] = 0.72
    for q in s.quarks:
        s.bob(q, rng, 0.42, 4)
    return s


def ground(st):
    grain = noise(3, 0.8) * 0.05 + noise(4, 2.2) * 0.03 + noise(5, 60) * 0.02
    im = np.ones((W, W, 3)) * col("#3b3d42") * (1 + 2.2 * grain[..., None])
    sh = Sheet(_byte(im))
    r = np.random.default_rng(6)
    for _ in range(1500):
        q = complex(*r.uniform(0, W, 2))
        sh.dot(q, r.uniform(1, 3.2), col("#6d7076") * r.uniform(0.5, 1.3), 0.7)
    crack = np.cumsum(
        np.concatenate([[0 + 210j], r.uniform(10, 40, 40) + 1j * r.normal(0, 14, 40)])
    )
    sh.line(crack, 5, col("#1c1d20"))
    return sh.image


def paint(sh, st, f, t):
    back = sh.image
    sh.im[..., :3] = 0  # chalk goes on a sheet of its own
    s, z = st.s, st.Z(st.node[:, f])
    c = z[s.hero]
    jig = np.random.default_rng(f // 4)  # lines are redrawn six times a second
    shake = (
        lambda q, a=1.6: np.asarray(q)
        + jig.normal(0, a, np.shape(q))
        + 1j * jig.normal(0, a, np.shape(q))
    )
    for i, (x, y) in enumerate(
        ((60, 60), (60, 160), (60, 260), (920, 60), (920, 160), (920, 260))
    ):  # hopscotch
        q = x + 1j * y
        sh.line(shake([q, q + 100, q + 100 + 100j, q + 100j, q]), 6, CHALK * 0.8)
        sh.text(str(i + 1), q + 50 + 30j, 58, RGB[i % 3])
    skin = outline(st, s.skin, f)
    sh.fill(skin, SNOW, 0.13)
    for w, v in ((0, CHALK), (11, RGB[0]), (-11, RGB[2])):
        p = c + (skin - c) * (1 + w / 440)
        sh.line(shake(p, 0.7), 6, v)
    for k, (a, b) in enumerate(s.edges):  # gluons: a spring that has two colours
        if s.look[k] != "glue":
            continue
        p, q = z[a], z[b]
        i, j = s.quarks.index(a), s.quarks.index(b)
        d = abs(p - q) / 100
        pull = np.clip((d - 2.4) / 3.6, 0, 1)  # nothing near, everything far away
        n = 260
        u = np.linspace(0, 1, n)
        e = (q - p) / abs(q - p)
        env = np.clip(np.minimum(u, 1 - u) * 10, 0, 1)
        away = (
            1j
            * e
            * (
                1
                if ((p + q) / 2 - c).real * (1j * e).real + ((p + q) / 2 - c).imag * (1j * e).imag
                > 0
                else -1
            )
        )
        bend = max(0, 160 - abs((((c - p) / e).imag))) * 1.15
        coil = (
            p
            + (q - p) * u
            + away * bend * np.sin(np.pi * u)
            + env * (24 - 9 * pull) * e * np.exp(2j * np.pi * 12 * u)
        )
        for m in range(12):
            part = coil[m * n // 12 : (m + 1) * n // 12 + 1]
            sh.line(part, 4 + 9 * pull, RGB[(i, j)[m % 2]], 0.55 + 0.45 * pull)
    for joints, up, k in bobs(st, f):
        v = RGB[k % 3]
        sh.line(joints, 5, CHALK)
        q = joints[-1]  # the anti-colour
        sh.fill(
            shake([q + 26 * up, q - 13 * up + 23j * up, q - 13 * up - 23j * up]),
            1 - v * 0.75,
            1,
            CHALK,
            4,
        )
    speed = [
        abs(st.node[q, min(f + 1, st.T - 1)] - st.node[q, max(f - 1, 0)]) * 12 for q in s.quarks
    ]
    for i, q in enumerate(s.quarks):
        p, v = z[q], RGB[i]
        far = np.clip((max(abs(st.node[q, f] - st.node[o, f]) for o in s.quarks) - 3.4) / 2.6, 0, 1)
        sh.dot(p, 62, v, 1, 1, 0, CHALK, 7)
        look = 8 * (z[s.quarks[(i + 1) % 3]] - p) / abs(z[s.quarks[(i + 1) % 3]] - p)
        for m in (-1, 1):
            sh.dot(p + 22 * m + 14j, 15, SNOW, 1, 1, 0, K, 3)
            sh.dot(p + 22 * m + 14j + look, 6, K)
        if far > 0.45:  # held by the collar
            sh.dot(p - 22j, 13, K, 1, 0.8)
        else:
            sh.line(p + 24 * np.exp(1j * np.linspace(3.5, 5.9, 12)), 6, K)
        sh.text("uud"[i], p + 72 + 40j, 54, CHALK)
        for m in range(3):  # speed marks
            d = z[q] - st.Z(st.node[q, max(f - 2, 0)])
            if speed[i] > 2.5 and abs(d) > 0:
                e = d / abs(d)
                sh.line(
                    [p - e * 78 + 1j * e * 24 * (m - 1), p - e * 118 + 1j * e * 24 * (m - 1)],
                    6,
                    CHALK,
                )
    sh.dot(c + 6j, 158, K * 0 + 0.17, 1)
    sh.line(shake(oval(c + 6j, 158, 158, 0, True)), 7, CHALK)
    _sit(sh, st, c, 106, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), False)
    st.chalk = sh.image.astype(np.float32) / 255
    ink = st.chalk.max(-1)
    tooth = st.__dict__.setdefault(
        "tooth",
        np.clip(0.78 + 0.34 * noise(9, 0.9) + 0.12 * noise(10, 3), 0.12, 1).astype(np.float32),
    )
    near = np.hypot(_COLS - c.real, W - _ROWS - c.imag) < 150
    cover = (np.clip(ink * 3.2, 0, 1) * np.where(near, 0.45 + 0.55 * tooth, tooth))[..., None]
    sh.im[..., :3] = _byte(back / 255.0 * (1 - cover) + st.chalk * cover)
