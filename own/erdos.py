"""My brain is open: Erdős lived out of a suitcase, and here is its lid. Every door he
knocked at leaves a sticker, and all of them are tied to him by springs."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, _COLS, _ROWS, _blur, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

LEATHER = col("#7a4726")
PLACES = (  # text, colours, shape, place
    ("BUDAPEST", "#d8402c", "#fdf1d0", 0, (-3.6, 3.5)),
    ("MANCHESTER", "#1e6a5a", "#ffd76a", 1, (3.35, 3.75)),
    ("PRINCETON", "#f08a1c", "#1c1a18", 2, (-4.0, 0.7)),
    ("HAIFA", "#1f7ac0", "#ffffff", 3, (4.0, 1.0)),
    ("MEMPHIS", "#d23c78", "#fff3c4", 1, (-3.55, -2.35)),
    ("WARSZAWA", "#2c3a7a", "#ffd76a", 0, (3.75, -1.9)),
    ("ANOTHER ROOF", "#ffd23c", "#1c1a18", 4, (-2.45, -4.45)),
    ("ANOTHER PROOF", "#3cb0a0", "#1c1a18", 4, (2.45, -4.45)),
)


def motion(rng):
    s, k = Scene(g=0.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.hero = s.node((0, -0.75), 0.4, 3.0)
    _home(s, s.hero, 22)
    s.vel[s.hero] = (rng.uniform(1.2, 1.8), 0.4)
    s.brain = s.node((0, 1.95), 0.3, 0.5)
    s.edge(s.hero, s.brain, 9, "hide")
    for m in (-1, 1):
        p = s.node((4.5 * m, 1.95), 0.1)
        s.drive[p] = ((0, 0), (1, 1), (0, 0))
        s.edge(p, s.brain, 2.5, "hide")
    s.vel[s.brain] = (rng.uniform(-1, 1), 2.8)
    s.stick = []
    for *_, (x, y) in PLACES:
        q = s.node((x, y), 0.3, 0.6)
        _home(s, q, 6)
        s.edge(q, s.hero, 4 * k, "coil")
        s.vel[q] = rng.normal(0, 1.6, 2)
        s.stick.append(q)
    for a, b in ((0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 7)):
        s.edge(s.stick[a], s.stick[b], 3 * k, "coil")
    for i in (2, 3):
        s.pendulum(s.stick[i], 0.8, rng.uniform(-1, 1), (0.12, 0.2), rng.uniform(-3, 3))
    return s


def ground(st):
    grain = 0.10 * noise(3, 1.0) + 0.06 * noise(4, 3) + 0.08 * noise(5, 60)
    sh = Sheet(_byte(LEATHER * (1 + grain)[..., None]))
    for x in (250, 830):  # belts
        sh.fill([x - 48, x + 48, x + 48 + W * 1j, x - 48 + W * 1j], col("#4a2814"))
        for m in (-38, 38):
            for y in range(8, W, 26):
                sh.line([x + m + 1j * y, x + m + 1j * (y + 14)], 3.5, col("#d8b07a"))
    q = 22
    for m in range(q, W - q, 26):
        for a, b in (
            (m + 1j * q, m + 14 + 1j * q),
            (m + 1j * (W - q), m + 14 + 1j * (W - q)),
            (q + 1j * m, q + 1j * (m + 14)),
            (W - q + 1j * m, W - q + 1j * (m + 14)),
        ):
            sh.line([a, b], 4, col("#d8b07a"))
    for sx in (0, 1):
        for sy in (0, 1):
            c, d = complex(sx * W, sy * W), complex(1 - 2 * sx, 1 - 2 * sy)
            sh.volume(
                [c, c + 120 * d.real, c + 90 * d.real + 90j * d.imag, c + 120j * d.imag],
                col("#b98a3c"),
                0.5,
            )
    return sh.image


def _outline(kind, r):
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if kind == 0:
        return r * np.exp(1j * a)
    if kind == 1:
        return 1.25 * r * np.cos(a) + 0.78j * r * np.sin(a)
    if kind == 2:  # a shield
        return r * loop([-0.95 + 0.85j, 0.95j, 0.95 + 0.85j, 0.9 - 0.2j, -1.1j, -0.9 - 0.2j], 60)
    if kind == 3:
        return r * (0.92 + 0.10 * np.cos(12 * a)) * np.exp(1j * a)
    return r * np.array([-1.9 - 0.45j, 1.9 - 0.45j, 1.9 + 0.45j, -1.9 + 0.45j])


def _sticker(sh, q, z, c, rot, lift=6):
    e = np.exp(1j * rot)
    sh.glow(q + e * z * 1.10 + lift * (0.7 - 1j), K, 6, 0.5)
    sh.fill(q + e * z * 1.10, SNOW, 1, SNOW, 6)
    sh.fill(q + e * z, c)


def _icon(sh, i, q, r, v, w):
    X = lambda x, y: q + r * (x + 1j * y)
    if i == 0:  # a bridge
        sh.line(X(0, 0) + r * np.array([-0.9 + 0.1j, 0.9 + 0.1j]), 8, v)
        for m in (-0.45, 0.45):
            sh.line([X(m, -0.1), X(m, 0.6)], 11, v)
        x = np.linspace(-0.45, 0.45, 14)
        sh.line([X(u, 0.16 + 2.1 * u * u) for u in x], 5, v)
    elif i == 1:  # rain
        sh.fill(X(0, 0.15) + 0.5 * r * np.exp(1j * np.linspace(0, np.pi, 24)), v)
        sh.line([X(0, 0.15), X(0, -0.12)], 6, v)
    elif i == 2:
        for m in (-0.3, 0, 0.3):
            sh.fill(
                [
                    X(m - 0.12, 0.05),
                    X(m + 0.12, 0.05),
                    X(m + 0.12, 0.45),
                    X(m, 0.75),
                    X(m - 0.12, 0.45),
                ],
                v,
            )
    elif i == 3:
        for k in range(3):
            x = np.linspace(-0.6, 0.6, 20)
            sh.line([X(u, 0.15 + 0.2 * k + 0.07 * np.sin(9 * u + k)) for u in x], 7, v)
    elif i == 4:  # a guitar
        sh.dot(X(-0.25, 0.08), 0.2 * r, v)
        sh.dot(X(-0.02, 0.18), 0.15 * r, v)
        sh.line([X(0, 0.2), X(0.6, 0.45)], 8, v)
    else:
        sh.fill(
            [
                X(-0.3, 0.05),
                X(0.3, 0.05),
                X(0.3, 0.35),
                X(0.12, 0.35),
                X(0.12, 0.6),
                X(0, 0.95),
                X(-0.12, 0.6),
                X(-0.12, 0.35),
                X(-0.3, 0.35),
            ],
            v,
        )


def paint(sh, st, f, t):
    s = st.s
    born = lambda i: 0.2 + 0.75 * i
    for k, (a, b) in enumerate(s.edges):
        if s.look[k] == "coil":
            on = max([born(s.stick.index(q)) for q in (a, b) if q in s.stick])
            if t > on:
                p, q = st.Z(st.node[a, f]), st.Z(st.node[b, f])
                h = helix(p, q, max(6, int(abs(p - q) / 26)), 11)
                sh.line(h, 8, col("#2a160a"))
                sh.line(h, 4.5, col("#e8d8b8"))
    for i, (word, v, w, kind, _) in enumerate(PLACES):
        u = t - born(i)
        if u < 0:
            continue
        grow = 1 + 1.2 * np.exp(-9 * u) * np.cos(16 * u)  # slapped on
        q, r = st.Z(st.node[s.stick[i], f]), 112 * max(0.1, grow)
        rot = (
            (0.14 * (-1) ** i + 0.08 * np.sin(1.4 * t + i))
            if kind < 4
            else 0.05 * np.sin(1.4 * t + i)
        )
        v, w, e = col(v), col(w), np.exp(1j * rot)
        z = _outline(kind, r)
        _sticker(sh, q, z, v, rot)
        if kind < 4:
            sh.line(q + e * np.append(z, z[0]) * 0.92, 3, w)
            _icon(sh, i, q + 0.05j * r, r * 0.9, w, v)
            size = min(38, 1.75 * r / (0.72 * len(word))) * max(0.3, min(grow, 1.3))
            sh.text(word, q - 0.38j * r * e, size, w, 1, rot, "poster")
        else:
            sh.text(word, q - 0.18j * r * e, 48 * max(0.3, min(grow, 1.3)), w, 1, rot, "poster")
    for joints, up, k in bobs(st, f):  # luggage labels
        if t > born(k + 2):
            sh.line(joints, 4, col("#e8d8b8"))
            X = lambda x, y: joints[-1] + 40 * up * (y - 1j * x)
            sh.fill(
                [X(-0.6, -1), X(0.6, -1), X(0.6, 0.6), X(0, 1.1), X(-0.6, 0.6)],
                col("#e8c98a"),
                1,
                K,
                3,
            )
            sh.text("№1", X(0, -0.35), 27, K, 1, np.angle(up) - np.pi / 2)
    # the portrait is a sticker too, and its top comes off
    c, r = st.Z(st.node[s.hero, f]), 168
    b = st.Z(st.node[s.brain, f])
    key = np.array([255, 0, 255], np.uint8)
    own = Sheet(np.full((W, W, 3), key, np.uint8))
    _sit(own, st, c, r, 0.0, t, st.look(st.node[s.hero, f], f), False)
    pic = own.image
    cover = (pic != key).any(-1)
    pink = (pic[..., 0] > 150) & (pic[..., 1] < 110) & (pic[..., 2] > 150)
    cover &= ~pink
    cut = int(W - (c.imag + 0.60 * r))
    rows, cols = np.nonzero(cover)
    half = (cols.max() - cols.min()) / 2
    halo = _blur(cover.astype(np.float32), 9)
    lift = max(0, int(b.imag - (c.imag + 0.60 * r) + 40))
    low = _ROWS >= cut
    white = (halo > 0.10) & low
    sh.im[white, :3] = 255
    sh.im[cover & low, :3] = pic[cover & low]
    e0 = c + 0.60j * r
    row = cover[min(cut + 3, W - 1)]
    x0, x1 = np.nonzero(row)[0][[0, -1]] if row.any() else (c.real - half, c.real + half)
    mid, wide = (x0 + x1) / 2, (x1 - x0) / 2
    sh.dot(mid + 1j * e0.imag, wide + 6, SNOW, 1, 0.24)
    sh.dot(mid + 1j * e0.imag, wide - 4, col("#5a1a24"), 1, 0.22)
    spring = helix(mid + 1j * (e0.imag - 8), b - 40j, 7, 34)
    sh.line(spring, 13, K)
    sh.line(spring, 8, col("#c8d0dc"))
    B = lambda x, y: b + 100 * (x + 1j * y)
    brain = B(0, 0) + 100 * (1.0 + 0.07 * np.cos(9 * np.linspace(0, 2 * np.pi, 90))) * (
        np.cos(np.linspace(0, 2 * np.pi, 90)) * 1.12 + 0.72j * np.sin(np.linspace(0, 2 * np.pi, 90))
    )
    sh.fill(brain, SNOW, 1, SNOW, 16)
    sh.volume(brain, col("#f2909c"), 0.7, col("#a83a54"))
    for m in (-1, 1):
        for y0, d in ((0.42, 0.2), (0.12, 0.3), (-0.2, 0.25), (-0.46, 0.12)):
            x = np.linspace(0.12, 0.92 - 0.4 * abs(y0), 16)
            sh.line([B(m * u, y0 + 0.10 * np.sin(11 * u + 4 * y0)) for u in x], 6, col("#a83a54"))
    sh.line([B(0, 0.68), B(0.03, 0), B(0, -0.68)], 7, col("#a83a54"))
    rise = int(max(lift + 6, 0))  # the lid rides on top of the brain
    for grow, src in ((True, halo > 0.10), (False, cover)):
        ys, xs = np.nonzero(src & ~low)
        up = ys - rise
        ok = up >= 0
        sh.im[up[ok], xs[ok], :3] = 255 if grow else pic[ys[ok], xs[ok]]


def finish():
    y, x = _ROWS / W, _COLS / W
    gloss = (
        0.05 * np.exp(-(((x + y - 0.72) / 0.10) ** 2))
        + 0.03 * np.exp(-(((x + y - 0.98) / 0.03) ** 2))
    )[..., None]
    return lambda im: _byte(im / 255.0 * (1 - gloss) + gloss)
