"""With his foot on the step of an omnibus he saw that his functions live in another geometry. Here is
the whole plane of it in one disc: all the tiles are equally big, he and the omnibus take turns, and
nobody ever gets to the rim. A wood engraving that owes everything to Escher."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from artists import Sheet, bobs, helix, noise, oval, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

CREAM, OCHRE, DEEP, RED = col("#f4ead0"), col("#dd9c35"), col("#1c3a48"), col("#b8432f")
SIZE, HALF, RAD = 540, 0.5176, 440  # a tile in pixels, its circumradius in the disc, the disc
STEP = 4 * np.arccosh(np.sqrt(2))  # after such a shift the tiling is the same again


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.hero = s.node((0, 0), 0.5, 2.0)
    s.vel[s.hero] = (rng.uniform(1.3, 1.9) * rng.choice((-1, 1)), rng.uniform(1.2, 1.8))
    k = rng.uniform(0.9, 1.1)
    for a in (1, 3, 5, 7):
        q = s.node(8.2 * np.array([np.cos(a * np.pi / 4), np.sin(a * np.pi / 4)]), 0.1)
        s.drive[q] = _sway(rng, 0.05, 0.05, 0.3, 0.6)
        s.edge(q, s.hero, 26 * k, "coil")
    s.soul = s.node((0, 0), 0.2, 1.0)  # its swing carries the plane to and fro
    _home(s, s.soul, 1.3)
    s.vel[s.soul] = tuple(rng.uniform(1.2, 1.8, 2) * rng.choice((-1, 1), 2))
    for m in (-1, 1):
        top = s.node((4.55 * m, 5.2), 0.1)
        s.drive[top] = _sway(rng, 0.08, 0.04, 0.4, 0.7)
        s.pendulum(top, 0.5, m * rng.uniform(0.5, 0.9), (0.12, 0.22), 0)
    s.turn = rng.uniform(0, 2 * np.pi)
    return s


def fold(z):
    """Bring points of the disc into the middle hexagon by mirrors; how many mirrors, odd or even."""
    z, odd = z.copy(), np.zeros(z.shape, bool)
    left = np.arange(z.size)
    for _ in range(40):
        v = z[left]
        c = np.sqrt(2) * np.exp(1j * np.pi / 3 * np.round(np.angle(v) * 3 / np.pi))
        d = v - c
        out = abs(d) < 1 - 1e-9
        left, d, c = left[out], d[out], c[out]
        if not left.size:
            break
        z[left] = c + 1 / d.conj()
        odd[left] ^= True
    return z, odd


def ground(st):
    r = np.random.default_rng(5)
    x, y = _COLS - W / 2, _ROWS - W / 2
    rays = np.clip(
        np.sin(np.arctan2(y, x) * 150 + 0.4 * noise(3, 20)) * 1.6
        + 0.4 * np.cos(np.hypot(x, y) / 26),
        0,
        1,
    )
    sh = Sheet(_byte(DEEP * (0.62 + 0.30 * rays)[..., None]))
    for _ in range(46):
        sh.dot(complex(r.uniform(0, W), r.uniform(0, W)), r.uniform(1.5, 4), CREAM)
    return sh.image


def _tone(v):
    g = float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15)))
    return (
        DEEP * max(0, 1 - 2.2 * g) + OCHRE * (1 - abs(2.2 * g - 1)) + CREAM * (2.2 * g - 1)
        if g < 0.9
        else CREAM
    )


def _rim(sh, c):
    """The sides of a tile are springs, too."""
    corner = 540 + 540j + SIZE * np.exp(1j * np.pi / 6 * np.arange(1, 14, 2))
    for i in range(6):
        mid = np.sqrt(2) * np.exp(1j * np.pi / 3 * (i + 1)) / HALF * SIZE
        a, b = corner[i] - 540 - 540j - mid, corner[i + 1] - 540 - 540j - mid
        turn = np.angle(b / a)
        th = np.linspace(0, 1, 460)
        arc = 540 + 540j + mid + a * np.exp(1j * turn * th)
        out = np.exp(1j * (np.angle(a) + turn * th))
        coil = 26 * (np.cos(26 * np.pi * th) + 1j * np.sin(26 * np.pi * th))
        sh.line(arc + coil * out, 13, c)


def _him(st, f, t):
    sh = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    for k in range(40):  # a bright idea has rays
        a = 2 * np.pi * k / 40
        q = 540 + 610j
        sh.line(
            [
                q + 285 * np.exp(1j * a),
                q + (330 + 60 * (k % 2) + 30 * np.sin(5 * t)) * np.exp(1j * a),
            ],
            13,
            OCHRE,
        )
    _sit(
        sh,
        st,
        540 + 590j,
        205,
        0.07 * np.sin(2.1 * t),
        t,
        0.8 * np.exp(1j * 0.9 * t),
        True,
        _tone,
        1.5,
    )
    _rim(sh, DEEP)
    return sh.image


def _omnibus(t):
    sh = Sheet(_byte(np.ones((W, W, 3)) * DEEP))
    b = 14 * np.sin(5 * t)
    q = 540 + 1j * (540 + b)
    sh.line([110 + 215j, 970 + 215j], 14, OCHRE)
    for x in (330, 750):
        sh.line(helix(x + 290j, x + 1j * (400 + b), 3, 24), 13, CREAM)
    sh.fill([q - 330 - 130j, q + 330 - 130j, q + 330 + 190j, q - 330 + 190j], OCHRE, 1, CREAM, 10)
    sh.fill([q - 355 + 185j, q + 355 + 185j, q + 325 + 235j, q - 325 + 235j], RED, 1, CREAM, 8)
    for i, x in enumerate((-225, -75, 75)):
        w = q + x + 80j
        sh.fill([w - 58 - 62j, w + 58 - 62j, w + 58 + 68j, w - 58 + 68j], CREAM, 1, DEEP, 9)
        sh.dot(w - 8j + 1j * 5 * np.sin(4 * t + i), 32, col("#e8b48c"), 1, 1, 0, DEEP, 5)
        for m in (-12, 12):
            sh.dot(w + m - 4j, 4.5, DEEP)
        sh.fill([w - 40 + 18j, w + 40 + 18j, w + 40 + 26j, w - 40 + 26j], DEEP)
        sh.fill([w - 24 + 24j, w + 24 + 24j, w + 24 + 60j, w - 24 + 60j], (RED, DEEP, DEEP)[i])
    sh.fill(
        [q + 165 - 128j, q + 318 - 128j, q + 318 + 150j, q + 165 + 150j], RED, 1, DEEP, 9
    )  # the door
    sh.dot(q + 188 + 0j, 11, CREAM)
    sh.line([q + 170 - 190j, q + 315 - 190j], 24, CREAM)  # and the famous step
    for x in (180, 305):
        sh.line([q + x - 130j, q + x - 190j], 10, CREAM)
    sh.text("OMNIBUS", q - 85 - 95j, 74, DEEP, 1, 0, "DejaVu Serif")
    for x in (330, 750):
        sh.dot(x + 290j, 82, DEEP, 1, 1, 0, CREAM, 15)
        for k in range(6):
            sh.line([x + 290j, x + 290j + 76 * np.exp(1j * (np.pi * k / 3 - 3 * t))], 9, CREAM)
        sh.dot(x + 290j, 16, RED)
    _rim(sh, CREAM)
    return sh.image[:, ::-1]  # an odd number of mirrors turns it back


def _pyramid(im):
    out = [im]
    while out[-1].shape[0] > 34:
        out.append(np.asarray(Image.fromarray(out[-1]).reduce(2)))
    return out


def paint(sh, st, f, t):
    s = st.s
    c = st.Z(st.node[s.hero, f])
    for k, (a, b) in enumerate(s.edges):
        if s.look[k] == "coil":
            q = st.Z(st.node[a, f])
            e = (q - c) / abs(q - c)
            z = helix(q, c + e * (RAD + 10), 9, 24)
            sh.line(z, 15, DEEP * 0.4)
            sh.line(z, 8, OCHRE)
    for joints, up, k in bobs(st, f):
        q = joints[-1]
        sh.line(joints, 5, CREAM)
        X = lambda x, y: q + 40 * up * (y - 1j * x)
        if k:  # a carriage lamp and a hat
            sh.glow(oval(q, 60, 60), OCHRE, 22, 0.6)
            sh.fill([X(-0.6, 0.8), X(0.6, 0.8), X(0.9, -0.7), X(-0.9, -0.7)], CREAM, 1, OCHRE, 7)
        else:
            sh.fill(
                [X(-0.75, 0.9), X(0.75, 0.9), X(0.65, -0.6), X(-0.65, -0.6)],
                DEEP * 0.5,
                1,
                CREAM,
                4,
            )
            sh.fill(
                [X(-1.3, -0.55), X(1.3, -0.55), X(1.3, -0.8), X(-1.3, -0.8)],
                DEEP * 0.5,
                1,
                CREAM,
                4,
            )
    x0, y0 = c.real, W - c.imag
    a0, a1 = np.clip([int(y0 - RAD), int(y0 + RAD) + 2], 0, W)
    b0, b1 = np.clip([int(x0 - RAD), int(x0 + RAD) + 2], 0, W)
    yy, xx = np.mgrid[a0:a1, b0:b1]
    w = ((xx + 0.5 - x0) - 1j * (yy + 0.5 - y0)) / RAD
    inside = abs(w) < 0.9985
    v = w[inside]
    v = v * np.exp(0.10j * np.sin(0.9 * t))
    p = st.node[s.soul, f]
    far = np.tanh(0.5 * ((0.55 * t + 0.8 * p.real) % STEP))  # on and on along one line
    v = (v + far) / (1 + far * v)
    side = 1j * np.tanh(0.30 * p.imag)
    v = (v + side) / (1 + side.conjugate() * v)
    small = 1 - abs(w[inside]) ** 2
    z, odd = fold(v)
    grow = (1 - abs(z) ** 2) / small * SIZE / HALF / RAD  # texture pixels in one of ours
    level = np.clip(np.round(np.log2(np.maximum(grow, 1))), 0, 5).astype(int)
    out = np.zeros((v.size, 3), np.float32)
    for mirror, picture in ((False, _him(st, f, t)), (True, _omnibus(t))):
        for k, im in enumerate(_pyramid(picture)):
            on = np.flatnonzero((odd == mirror) & (level == k))
            if on.size:
                n = im.shape[0]
                at = [
                    (0.5 - z[on].imag / HALF / 2) * n - 0.5,
                    (0.5 + z[on].real / HALF / 2) * n - 0.5,
                ]
                for ch in range(3):
                    out[on, ch] = map_coordinates(
                        im[..., ch], at, np.float32, order=1, mode="nearest"
                    )
    sh.im[a0:a1, b0:b1, :3][inside] = np.clip(out, 0, 255).astype(np.uint8)
    for r, wide, ink in ((RAD + 4, 18, DEEP * 0.4), (RAD + 4, 9, OCHRE), (RAD + 14, 3, CREAM)):
        sh.line(oval(c, r, r, 0, True, 200), wide, ink)


def finish():
    x, y = _COLS, _ROWS
    cut = np.sin((y + 5 * np.sin(x / 40.0) + 3 * noise(6, 30)) * 2 * np.pi / 6.0).astype(np.float32)
    grain = (0.02 * noise(7, 0.8)).astype(np.float32)[..., None]

    def go(im):
        v = im.astype(np.float32) / 255
        g = v @ np.array([0.35, 0.5, 0.15], np.float32)
        mark = np.clip(cut - 0.35, 0, 1) * np.clip(
            1 - 2.2 * abs(g - 0.5), 0, 1
        )  # the graver works in the half-tones
        return _byte(v * (1 - 0.30 * mark[..., None]) + grain)

    return go
