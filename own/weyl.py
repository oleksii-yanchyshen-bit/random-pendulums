"""In 1918 he let length depend on the road, and then nobody can say how big anything is: every ruler here
is one metre, the mouse and the elephant are equals. Einstein: beautiful, but. In 1929 the
same idea came back as a phase, and was right. The lid of a tin of cocoa, going on for ever."""

import numpy as np

from artists import Flat, Sheet, loop, noise, oval, zigzag, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home

DARK, CREAM, GOLD = col("#2a1712"), col("#fbeccb"), col("#e8b94a")
RED, TEAL, COCOA, PINK = col("#c8372d"), col("#1f7f83"), col("#6b3d28"), col("#ef9f8f")
C = 540 + 540j
RING = np.log(1.9)  # one turn of the spiral is so much bigger than the last
ARMS = 6
STOP, NEW = 6.6, 8.3  # Einstein's objection; the second try
KINDS = ("weyl", "ruler", "elephant", "einstein", "cup", "mouse")
RIM = 492


def motion(rng):
    s, k = Scene(g=0.6, d=0.008, half=5.4), rng.uniform(0.9, 1.1)
    s.web = []
    for j in range(5):  # what is seen of it are the shifts, not the places
        row = []
        for i in range(ARMS):
            n = s.node((-3.6 + 1.45 * i, -3 + 1.5 * j), 0.1, 0.4)
            _home(s, n, 2.2)
            s.vel[n] = tuple(rng.normal(0, 1.5, 2))
            if i:
                s.edge(row[-1], n, 9 * k, "hide")
            if j:
                s.edge(s.web[-1][i], n, 9 * k, "hide")
            row.append(n)
        s.edge(row[0], row[-1], 2 * k, "hide")
        s.web.append(row)
    for x in (-4.75, 4.75):  # cocoa beans in the corners
        top = s.node((x, 5.3), 0.1)
        s.drive[top] = ((0.08, 0.03), (0.5, 0.7), (0, 1 + x))
        s.pendulum(top, 0.44, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.2), 0)
    return s


def ground(st):
    z = _COLS - 540 + 1j * (W - _ROWS - 540)
    st.rho = np.log(np.maximum(abs(z), 1.5)).astype(np.float32)
    st.arg = np.angle(z).astype(np.float32)
    sh = Sheet(_byte(np.ones((W, W, 3)) * RED))
    for k in range(4):  # corners of stamped tin
        q = (40 + 40j, 1040 + 40j, 1040 + 1040j, 40 + 1040j)[k]
        e = (C - q) / abs(C - q)
        for r, c in ((330, COCOA), (308, GOLD), (296, RED * 0.8), (180, GOLD), (170, TEAL)):
            sh.dot(q - 60 * e, r, c)
        for a in np.linspace(-0.7, 0.7, 7):
            z1 = q + e * 150 * np.exp(1j * a)
            sh.fill(
                loop(
                    [
                        z1,
                        z1 + e * np.exp(1j * a) * (50 + 22j),
                        z1 + 96 * e * np.exp(1j * a),
                        z1 + e * np.exp(1j * a) * (50 - 22j),
                    ],
                    24,
                ),
                GOLD,
                1,
                DARK,
                3,
            )
    sh.dot(C, RIM + 34, DARK)
    sh.dot(C, RIM + 28, GOLD)
    sh.dot(C, RIM + 12, DARK)
    for k in range(72):
        sh.dot(C + (RIM + 20) * np.exp(2j * np.pi * k / 72), 5, RED, 1, 1, 0, DARK, 2)
    st.rim = np.exp(st.rho) > RIM + 6
    st.lid = sh.image
    y = np.clip(np.exp(st.rho) / 60, 0, 1)
    st.fade = y[..., None]
    return st.lid


def _zoom(t):
    """How many rings have gone by, and the turn of the whole."""
    if t < STOP:
        return 0.62 * t + 0.02 * t * t
    top, v, u = 0.62 * STOP + 0.02 * STOP**2, 0.62 + 0.04 * STOP, t - STOP
    ring = top + v * np.sin(9 * u) / 9 * np.exp(-1.9 * u)  # a jolt, and it rings
    return ring - 0.30 * max(0, t - NEW) * np.clip((t - NEW) / 1.5, 0, 1)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.27:
        return DARK
    if v[0] - v[2] > 0.10:
        return (COCOA, col("#d98a63"), col("#f5bd92"), col("#fcdcb4"))[
            int(np.clip((g - 0.27) / 0.15, 0, 3))
        ]
    return np.round(v * 4) / 4 * 0.94 + 0.04


def _medal(sh, X, r, who, t, k, c):
    sh.dot(X(0), 1.02 * r, DARK)
    sh.dot(X(0), 0.97 * r, GOLD)
    sh.dot(X(0), 0.86 * r, c, 1, 1, 0, DARK, 0.03 * r)
    if r > 34:
        for a in np.arange(20) * np.pi / 10:
            sh.dot(X(0.915 * np.exp(1j * a)), 0.03 * r, DARK)
    if r < 13:
        sh.dot(X(-0.05j), 0.55 * r, col("#f5bd92"))
        return
    rot = float(np.angle(X(1) - X(0))) + 0.12 * np.sin(2.4 * t + k)
    look = np.exp(1j * (1.1 * t + k))
    portrait(
        Flat(sh, _tone, 0.6 * r / 60),
        X(-0.02j),
        0.56 * r,
        rot,
        0.13 + 0.1 * np.sin(6 * t + k),
        look,
        t,
        who,
        False,
    )


def _ruler(sh, X, r, t, k):
    v = np.linspace(-1, 1, 24)
    bend = 0.16 * np.sin(3 * t + k) + 0.08
    line = v + 1j * bend * (1 - v * v) * 1.6
    z = np.concatenate([line + 0.27j, (line - 0.27j)[::-1]])
    sh.fill(X(z), GOLD, 1, DARK, 0.055 * r)
    if r > 10:
        for i in range(1, 23):
            sh.line(
                [X(line[i] + 0.27j), X(line[i] + (0.02j if i % 4 == 0 else 0.13j))], 0.032 * r, DARK
            )
        rot = float(np.angle(X(1) - X(0)))
        sh.text("1 m", X(1j * (bend * 1.5 - 0.22)), 0.36 * r, RED * 0.8, 1, rot, "poster")


def _elephant(sh, X, r, t, k):
    c, w = col("#8fa3ad"), 0.05 * r
    g = 0.13 * np.sin(7 * t + k)
    for x, s in ((-0.55, 1), (-0.25, -1), (0.12, 1), (0.36, -1)):
        sh.fill(
            X(
                np.array(
                    [
                        x - 0.12 + s * g - 0.78j,
                        x + 0.12 + s * g - 0.78j,
                        x + 0.13 - 0.2j,
                        x - 0.13 - 0.2j,
                    ]
                )
            ),
            c * 0.85,
            1,
            DARK,
            w,
        )
    sh.fill(
        X(
            loop(
                [
                    -0.85 - 0.1j,
                    -0.6 + 0.5j,
                    0.0 + 0.58j,
                    0.5 + 0.4j,
                    0.55 - 0.2j,
                    0 - 0.42j,
                    -0.6 - 0.4j,
                ],
                40,
            )
        ),
        c,
        1,
        DARK,
        w,
    )
    trunk = curve([0.75 + 0.2j, 1.12 + 0.05j, 1.1 - 0.35j + 1j * g, 1.32 - 0.38j + 3j * g], 16)
    sh.tape(X(trunk), r * np.linspace(0.36, 0.17, 16), DARK)
    sh.tape(X(trunk), r * np.linspace(0.27, 0.09, 16), c)
    sh.fill(X(oval(0.62 + 0.25j, 0.38, 0.36)), c, 1, DARK, w)
    f = 0.09 * np.sin(5 * t + k)
    sh.fill(
        X(loop([0.45 + 0.52j, 0.12 + 0.55j - f, 0.05 + 0.1j - f, 0.35 - 0.1j, 0.5 + 0.2j], 26)),
        PINK,
        1,
        DARK,
        w,
    )
    sh.dot(X(0.76 + 0.32j), 0.055 * r, DARK)
    sh.line(X(curve([-0.84 + 0.1j, -1.02 - 0.05j, -1.0 - 0.3j + 2 * f], 8)), 0.05 * r, DARK)
    sh.fill(X(np.array([-0.45 + 0.52j, 0.02 + 0.58j, 0.0 + 0.2j, -0.45 + 0.12j])), RED, 1, DARK, w)


def _mouse(sh, X, r, t, k):
    c, w = CREAM, 0.05 * r
    g = 0.1 * np.sin(9 * t + k)
    sh.line(
        X(curve([-0.6 - 0.45j, -1.0 - 0.4j, -1.0 + 0.1j + 2j * g, -0.75 + 0.35j], 14)),
        0.09 * r,
        DARK,
    )
    sh.fill(
        X(
            loop(
                [-0.62 - 0.5j, -0.55 + 0.1j, -0.1 + 0.3j, 0.3 + 0.0j, 0.35 - 0.6j, -0.2 - 0.68j], 36
            )
        ),
        c,
        1,
        DARK,
        w,
    )
    for m, x in ((0, 0.0), (1, 0.52)):
        sh.fill(X(oval(x + 0.05 + 0.72j, 0.28, 0.30)), c, 1, DARK, w)
        sh.fill(X(oval(x + 0.05 + 0.72j, 0.17, 0.19)), PINK)
    sh.fill(
        X(
            loop(
                [-0.05 + 0.45j, 0.3 + 0.68j, 0.62 + 0.45j, 0.88 + 0.12j, 0.45 + 0.0j, 0.05 + 0.1j],
                36,
            )
        ),
        c,
        1,
        DARK,
        w,
    )
    sh.dot(X(0.90 + 0.13j), 0.09 * r, RED)
    sh.dot(X(0.52 + 0.36j), 0.07 * r, DARK)
    for m in (-1, 1):
        sh.line([X(0.72 + 0.12j), X(0.95 - 0.12j + 0.12j * m)], 0.03 * r, DARK)
    z = 0.42 - 0.25j + 1j * g  # a cup of its own
    sh.fill(
        X(z + np.array([-0.17 + 0.14j, 0.17 + 0.14j, 0.11 - 0.14j, -0.11 - 0.14j])),
        TEAL,
        1,
        DARK,
        w,
    )


def _cup(sh, X, r, t, k):
    w = 0.05 * r
    for i in range(3):
        v = np.linspace(0, 1, 14)
        z = -0.32 + 0.32 * i + 0.09 * np.sin(6 * v - 5 * t + i + k) + 1j * (0.42 + 0.5 * v)
        sh.tape(X(z), r * 0.13 * np.sin(np.pi * v), CREAM)
    sh.fill(X(oval(-0.52j, 0.95, 0.2)), GOLD, 1, DARK, w)
    sh.line(X(0.62 - 0.05j + 0.25 * np.exp(1j * np.linspace(-1.9, 1.9, 14))), 0.19 * r, DARK)
    sh.line(X(0.62 - 0.05j + 0.25 * np.exp(1j * np.linspace(-1.9, 1.9, 14))), 0.09 * r, TEAL)
    b = np.linspace(np.pi, 2 * np.pi, 20)
    sh.fill(
        X(np.append(0.68 * np.cos(b) + 0.78j * np.sin(b) + 0.25j, [0.68 + 0.25j])), TEAL, 1, DARK, w
    )
    sh.fill(X(oval(0.25j, 0.68, 0.17)), COCOA, 1, DARK, w)
    sh.dot(X(-0.12j), 0.2 * r, RED, 1, 1, 0, GOLD, 0.05 * r)


def _say(sh, q, words, size):
    w, h = 0.32 * size * len(words) + 24, 0.72 * size
    sh.fill(oval(q, w, h), CREAM, 1, DARK, 0.1 * size + 1)
    sh.text(words, q - 0.36j * size, size, DARK, 1, 0, "poster")


def _spiral(st, z0, turn, lift):
    """The bands of enamel between the arms."""
    a = (st.arg - turn) / (2 * np.pi) * ARMS
    b = (st.rho - z0) / RING
    v = a - 1.0 * b
    band = np.floor(v).astype(int) % 6
    edge = abs(v - np.round(v)) * np.exp(st.rho) * 2 * np.pi / ARMS / 1.41
    C6 = np.array([COCOA, CREAM * 0.93, RED, TEAL, CREAM * 0.93, PINK], np.float32)
    im = C6[band]
    fine = np.sin(2 * np.pi * (b * 6 + 3 * a / ARMS * 2))  # engraved
    im = im * (1 - 0.10 * (fine > 0.3))[..., None]
    line = np.clip(1.6 - edge / np.maximum(0.018 * np.exp(st.rho), 0.8), 0, 1)[..., None]
    return im + (GOLD.astype(np.float32) - im) * line


def _phase(im, st, t):
    """Turn the colour of every place by its own angle, as the gauge of 1929 does."""
    k = np.clip((t - NEW) / 1.2, 0, 1)
    if k == 0:
        return im
    front = 520 * np.clip((t - NEW) / 1.6, 0, 1)
    on = np.clip((front - np.exp(st.rho)) / 40 + 1, 0, 1)
    chi = on * k * (2.6 * (t - NEW) - 1.5 * (st.rho - 4.5) + 0.8 * np.sin(3 * st.arg - 1.7 * t))
    y = im @ np.float32([0.299, 0.587, 0.114])
    u = (0.595 * im[..., 0] - 0.274 * im[..., 1] - 0.321 * im[..., 2]) + 1j * (
        0.211 * im[..., 0] - 0.523 * im[..., 1] + 0.312 * im[..., 2]
    )
    u = 0.85 * u * np.exp(1j * chi)
    i, q = u.real, u.imag
    new = [y + 0.956 * i + 0.621 * q, y - 0.272 * i - 0.647 * q, y - 1.106 * i + 1.703 * q]
    return np.stack(new, -1).astype(np.float32)


def paint(sh, st, f, t):
    s = st.s
    ring, turn = _zoom(t), 0.10 * t
    z0 = (ring % ARMS) * RING
    sh.im[..., :3] = _byte(_spiral(st, z0, turn, t))
    D = st.Z(st.node[np.array(s.web), f]) - st.Z(st.node[np.array(s.web), 0])
    D = np.clip(abs(D), 0, 90) * np.exp(1j * np.angle(D)) / 100
    old = int(np.floor(ring))
    jolt = np.exp(-1.6 * (t - STOP)) if t > STOP else 0.0
    place, size, name, number = [], [], [], []
    for k in range(-9, 4):
        own = k - old  # the same ring keeps its number while it grows
        rho = np.log(RIM) + (k - 1 + ring % 1) * RING
        for i in range(ARMS):
            # one step along the arms is a sixth of a ring
            r1 = rho + RING * i / ARMS
            a = turn + 2 * np.pi * (i + 0.5 + (r1 - z0) / RING) / ARMS
            d = D[own % 5, i]
            r1 = r1 + 0.22 * d.real
            a = a + 0.22 * d.imag + 0.05 * jolt * np.sin(38 * t + i)
            place.append(C + np.exp(r1 + 1j * a))
            size.append(np.exp(r1) * 0.285 * (1 + 0.10 * np.sin(2.2 * t + i + own)))
            name.append(i)
            number.append(own)
    n = len(place)
    for a in range(n):  # the springs of the scale
        for b in (a + 1, a + ARMS):
            if b < n and size[a] > 2 and abs(place[b] - C) < 1100:
                e = place[b] - place[a]
                sh.line(zigzag(place[a], place[b], 9, 0.12 * size[a]), 0.055 * size[a] + 0.8, DARK)
                sh.line(zigzag(place[a], place[b], 9, 0.12 * size[a]), 0.022 * size[a] + 0.3, CREAM)
    said = None
    for a in range(n):
        q, r = place[a], size[a]
        if r < 2.2 or abs(q - C) - 1.1 * r > RIM + 8:
            continue
        e = (q - C) / abs(q - C) * -1j  # feet towards the middle
        X = lambda v, q=q, e=e, r=r: q + r * e * v
        kind, k = KINDS[name[a]], number[a] * 1.7 + name[a]
        if kind == "weyl":
            _medal(sh, X, r, "weyl", t, k, TEAL)
        elif kind == "einstein":
            _medal(sh, X, r, "einstein", t, k, PINK)
            if 50 < r < 135 and (said is None or r > said[1]):
                said = q, r
        else:
            dict(ruler=_ruler, elephant=_elephant, cup=_cup, mouse=_mouse)[kind](
                sh, X, 0.92 * r, t, k
            )
    word = None
    if 1.8 < t < 4.6 or t > 11.6:
        word = "SCHÖN!"
    elif 5.6 < t < NEW:
        word = "ABER..."
    im = _phase(sh.im[..., :3].astype(np.float32) / 255, st, t)
    sh.im[..., :3] = _byte(im)
    sh.im[st.rim, :3] = st.lid[st.rim]
    if word and said:
        q, r = said
        to = q + 1.0j * r if q.imag < 700 else q - 1.0j * r
        to = complex(np.clip(to.real, 210, 870), to.imag)
        _say(sh, to, word, np.clip(0.55 * r, 36, 66))
    # the lettering of the tin
    new = t > NEW
    pop = 1 + 0.5 * np.exp(-6 * (t - NEW)) if new else 1.0 + 0.2 * jolt * np.sin(30 * t)
    for q, word, z in (
        (108 + 62j, "WEYLS", 46),
        (972 + 62j, "KAKAO", 46),
        (110 + 916j, "19", 86 * pop),
        (970 + 916j, "29" if new else "18", 86 * pop),
    ):
        for d, c in ((3 - 4j, DARK), (0, CREAM)):
            sh.text(word, q + d, z, c, 1, 0, "poster")
    for joints, up in ((st.Z(st.J[m][:, f]), -st.unit(m, f)) for m in st.pend):
        sh.line(joints, 5, DARK)
        sh.dot(joints[1], 12, GOLD, 1, 1, 0, DARK, 3)
        bean = oval(joints[2], 34, 20, float(np.angle(up)))
        sh.fill(bean, COCOA, 1, DARK, 4)
        sh.line([joints[2] - 27 * up, joints[2] + 27 * up], 4, CREAM)


def finish():
    shine = (1 + 0.02 * noise(5, 0.8) + 0.035 * noise(6, 40)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * shine)
