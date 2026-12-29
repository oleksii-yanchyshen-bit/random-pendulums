"""The porcupines of Schopenhauer: cold drives them together, quills drive them apart.
Springs pull, a force pushes, and the herd breathes for ever; cut in wood and coloured by hand."""

import numpy as np

from artists import (
    K,
    SNOW,
    Sheet,
    bobs,
    loop,
    noise,
    oval,
    springs,
    zigzag,
    _COLS,
    _ROWS,
    _byte,
)
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt


def motion(rng):
    s, k = Scene(g=1.5, d=0.002, half=5.4), rng.uniform(0.9, 1.15)
    s.hero = s.node((0, -0.1), 0.5, 5.0)
    _home(s, s.hero, 30)
    s.herd = []
    n = 7
    for i in range(n):
        a = np.pi / 2 + 2 * np.pi * (i + 0.5) / n
        e = np.array([np.cos(a), np.sin(a)])
        q = s.node((4.15 * e[0], 3.6 * e[1] - 0.05), 0.4, 0.8)
        s.vel[q] = -e * rng.uniform(3.0, 3.7) + rng.normal(0, 0.5, 2)  # all of them feel the cold
        s.edge(s.hero, q, 5.5 * k, "warm")
        s.herd.append(q)
    for i, q in enumerate(s.herd):
        s.edge(q, s.herd[(i + 1) % n], 6.0 * k, "coil")
        _home(s, q, 0.8)
    s.slack.update(warm=0.88, coil=0.92)
    for x in (-3.4, 3.4):
        top = s.node((x, 4.9), 0.2)
        s.drive[top] = _sway(rng, 0.3, 0.1)
        s.bob(top, rng, 0.6, 3)
    return s


def ground(st):
    n = noise(3, 50)
    y = 1 - _ROWS / W
    v = np.where(y < 0.3 + 0.02 * np.sin(_COLS / 90), 0.95, 0.60 + 0.25 * (1 - y)) + 0.03 * n
    im = np.stack([v * 0.93, v * 0.98, v * 1.06], -1)
    sh = Sheet(_byte(im))
    r = np.random.default_rng(5)
    for x in np.concatenate([r.uniform(0, 260, 5), r.uniform(820, W, 5)]):  # bare winter trees
        z, h = x + 1j * r.uniform(290, 330), r.uniform(260, 430)
        c = col("#6d7682") * r.uniform(0.9, 1.25)
        sh.tape([z, z + 0.5j * h + 5, z + 1j * h], np.array([20, 12, 3.0]), c)
        for u in np.linspace(0.3, 0.95, 9):
            m = r.choice((-1, 1))
            b = z + 1j * u * h
            sh.line(
                curve([b, b + (45 * m + 35j) * (1.2 - u), b + (75 * m + 95j) * (1.2 - u)], 10),
                5 * (1.2 - u),
                c,
            )
    return sh.image


def _porcupine(sh, q, to, size, near, t, i, look):
    """``near`` is how close the next one is: 0 is frost, 1 is a prick."""
    m = 1 if to.real >= q.real else -1  # it faces the others
    shake = 2.5 * (1 - near) * np.sin(38 * t + i)  # shivers with cold
    q = q + shake
    X = lambda x, y: q + size * (m * x + 1j * y)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    r = np.random.default_rng(i)
    up = 0.35 + 0.65 * near  # the quills rise when somebody comes near
    for layer, (c, l) in enumerate((("#1c1a1e", 1.0), ("#f2ead8", 0.86), ("#4a4038", 0.7))):
        for a in np.linspace(0.25, 3.35, 30 - 5 * layer) + r.uniform(-0.05, 0.05, 30 - 5 * layer):
            back = a + (1 - up) * 0.75 * (a > 0.3)
            root = 0.5 * np.cos(a) - 0.12, 0.42 * np.sin(a)
            tip = root[0] + l * 0.85 * np.cos(back), root[1] + l * 0.85 * np.sin(back) * (
                0.6 + 0.4 * up
            )
            sh.tape(
                P(root, ((root[0] + tip[0]) / 2, (root[1] + tip[1]) / 2 + 0.03), tip),
                np.array([7, 5, 0.8]) * size / 100,
                col(c),
            )
    sh.volume(
        loop(
            P(
                (0.95, -0.18),
                (0.62, 0.22),
                (0, 0.42),
                (-0.65, 0.2),
                (-0.75, -0.25),
                (0, -0.5),
                (0.6, -0.42),
            ),
            60,
        ),
        col("#8a6a4c"),
        0.8,
        col("#3a2a20"),
    )
    for x in (-0.45, 0.35):
        sh.line(P((x, -0.38), (x + 0.03, -0.62), (x + 0.16, -0.64)), 0.13 * size, col("#4a3426"))
    sh.dot(X(0.4, 0.2), 0.12 * size, col("#6a4a34"), 1, 1, 0, K, 2)
    sh.dot(X(0.97, -0.17), 0.075 * size, K)
    if near > 0.75:  # it hurts
        sh.line(P((0.55, 0.12), (0.68, 0.04), (0.55, -0.04)), 0.045 * size, K)
        for a in (0.2, 0.7, 1.2):
            z = X(1.15 + 0.1 * a, 0.25 * a)
            d = np.exp(1j * a) if m > 0 else -np.exp(-1j * a)
            sh.line([z, z + 0.28 * size * d], 5, col("#d8281e"))
    else:
        sh.dot(X(0.62, 0.05), 0.085 * size, SNOW)
        sh.dot(X(0.62, 0.05) + 0.03 * size * look, 0.05 * size, K)
        sh.line(
            curve(P((0.88, -0.27), (0.76, -0.33), (0.66, -0.28 - 0.05 * near)), 8), 0.035 * size, K
        )
        if near < 0.3:  # breath in the frost
            for j in range(3):
                u = (0.6 * t + j / 3 + 0.2 * i) % 1
                sh.glow(
                    oval(X(1.1 + 0.6 * u, -0.1 + 0.35 * u), 9 + 20 * u, 8 + 14 * u),
                    SNOW,
                    5,
                    0.6 * (1 - u),
                )


def _snowflake(sh, q, r, turn):
    for a in np.arange(6) * np.pi / 3 + turn:
        e = np.exp(1j * a)
        sh.line([q, q + r * e], 5, SNOW)
        for m in (-1, 1):
            sh.line([q + 0.55 * r * e, q + r * (0.55 * e + 0.32 * e * np.exp(0.9j * m))], 4, SNOW)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    herd = np.array(s.herd)
    mid = abs(st.node[herd] - st.node[s.hero])
    low, high = np.percentile(mid, 8), np.percentile(mid, 85)
    near = 1 - np.clip((mid[:, f] - low) / (high - low), 0, 1)
    warm = near.mean()
    sh.glow(oval(z[s.hero], 330, 300), col("#f08a3c"), 110, 0.75 * warm)
    for look, c in (("warm", "#c8402c"), ("coil", "#2c2a30")):
        for a, b, u in springs(st, f, look):
            sh.line(zigzag(a, b, 11, 17 - 14 * np.clip(u, -0.6, 0.5)), 7, col(c))
    for q in np.argsort(-z[herd].imag):
        i = int(q)
        if z[herd[i]].imag > z[s.hero].imag:
            _porcupine(
                sh, z[herd[i]], z[s.hero], 112, near[i], t, i, st.look(st.node[herd[i], f], f)
            )
    c, r = z[s.hero], 142
    _sit(sh, st, c, r, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f))
    for q in np.argsort(-z[herd].imag):
        i = int(q)
        if z[herd[i]].imag <= z[s.hero].imag:
            _porcupine(
                sh, z[herd[i]], z[s.hero], 122, near[i], t, i, st.look(st.node[herd[i], f], f)
            )
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, K)
        sh.dot(joints[1], 12, col("#c8402c"), 1, 1, 0, K, 3)
        _snowflake(sh, joints[-1], 44, np.angle(up))
    r = np.random.default_rng(1)
    x, y, v = r.uniform(0, W, 80), r.uniform(0, W, 80), r.uniform(0.6, 1.4, 80)
    for a, b, u in zip(x, y, v):
        q = (a + 26 * np.sin(u * t + a)) % W + 1j * ((b - 95 * u * t) % W)
        sh.dot(q, 3.5 + 3 * u, SNOW, 1 - 0.7 * warm)


def finish():
    """Wood engraving: tone becomes the width of the lines, colour is a wash by hand."""
    warp = 9 * noise(8, 70)
    a = 2 * np.pi * (_ROWS + warp + 6 * np.sin(_COLS / 150)) / 7.0
    b = 2 * np.pi * (_ROWS * 0.6 + _COLS * 0.8 + warp) / 7.0
    one, two = 0.5 + 0.5 * np.sin(a), 0.5 + 0.5 * np.sin(b)
    paper = col("#f5ecd6") + 0.012 * noise(2, 1.0, 40)[..., None]
    ink = col("#1d1716")

    def go(im):
        v = im.astype(np.float32) / 255
        g = v @ np.array([0.3, 0.55, 0.15], np.float32)
        line = np.clip((one - 1.18 * g) * 3.2 + 0.25, 0, 1)
        cross = np.clip((two - 2.3 * g) * 3.2 + 0.2, 0, 1)
        solid = np.clip((0.17 - g) * 12, 0, 1)
        cover = np.maximum(np.maximum(line, cross), solid)[..., None]
        hue = v / (v.max(-1, keepdims=True) + 1e-3)
        wash = paper * (0.32 + 0.68 * np.clip(hue * 1.02, 0, 1) ** 1.35)
        return _byte(wash * (1 - cover) + ink * cover)

    return go
