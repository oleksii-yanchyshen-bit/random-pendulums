"""Invert, always invert, he used to say. So he is the Jack of the pack, J like his determinant. Four
double pendulums hang on the corners of the card, one of them heavier, and nobody can tell when
it will turn over next; when it does, the table is inverted too. Whoever is upside down spills
his coffee, and the rest of the pack flies about. A playing card."""

import numpy as np
from PIL import Image

from artists import K, Sheet, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from oscillators import dangle
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

RED, YELLOW, BLUE = col("#d4242c"), col("#f6c62e"), col("#1f4e9e")
CARD, FELT, COFFEE = col("#fbf6e8"), col("#1f6b4a"), col("#6b3a1e")
HW, HH = 300, 440  # half of the card
SMALL = 0.66
TILT = 0.30  # slope of the line between the two halves


def motion(rng):
    s = Scene(g=9.0, d=0.0, half=5.4)
    s.hero = s.node((0, 0), 0.5, 1.2)
    _home(s, s.hero, 16)
    s.vel[s.hero] = tuple(rng.uniform(1.6, 2.6, 2) * rng.choice((-1, 1), 2))
    x, y, w = SMALL * HW / 100, SMALL * HH / 100, rng.uniform(3.4, 4.4) * rng.choice((-1, 1))
    s.corner = []
    for k, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        q = s.node((a * x, b * y), 0.1, 0.25)
        s.vel[q] = (s.vel[s.hero][0] - w * b * y, s.vel[s.hero][1] + w * a * x)
        s.edge(s.hero, q, 900, "hide")
        size = (0.2, 0.42) if k == 1 else (0.16, 0.24)
        s.pendulum(q, 0.8, rng.uniform(-2.5, 2.5), size, rng.uniform(-3, 3))
        s.corner.append(q)
    for k in range(4):
        s.edge(s.corner[k], s.corner[(k + 1) % 4], 900, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _heart(q, r, rot=0.0):
    e = r * np.exp(1j * rot)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return (
        q
        + e
        * (
            16 * np.sin(t) ** 3
            + 1j * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        )
        / 16
    )


def ground(st):
    s, r = st.s, np.random.default_rng(st.s.seed)
    side = st.node[s.corner[1]] - st.node[s.corner[0]] + st.node[s.corner[2]]
    st.turn = np.unwrap(np.angle(side - st.node[s.corner[3]]))
    side = np.cos(st.turn) > 0
    st.wash = np.zeros(st.T)  # how far the table is inverted
    for f in range(st.T):
        near = np.arange(st.T) <= f
        st.wash[f] = np.mean((~side)[near][-6:])
    x = np.array([70, 250, 430, 650, 830, 1010, -10, 1090, -10, 1090])
    y = np.array([1070, 1090, 1070, 1070, 1090, 1070, 640, 640, 330, 330])
    t = np.arange(st.T)[:, None] / 24
    hook = x + 1j * y + 26 * np.sin(5.0 * t + r.uniform(0, 6, 10)) + 14j * np.sin(6.1 * t + x)
    st.pack = dangle(hook, r.uniform(-2.8, 2.8, (2, 10)), (120, 125), r.uniform(-4, 4, (2, 10)))
    im = np.ones((W, W, 3)) * (1 + 0.05 * noise(2, 0.8) + 0.05 * noise(3, 40))[..., None]
    x, y = _COLS - 540, _ROWS - 540
    st.felt = im * (1.12 - 0.42 * np.clip(np.hypot(x, y) / 760, 0, 1) ** 2)[..., None]
    return _byte(st.felt * FELT)


def _pack(sh, z, a, k, invert):
    """Another card of the pack."""
    e = 0.62 * np.exp(1j * a)
    v = np.array([-88 - 126j, 88 - 126j, 88 + 126j, -88 + 126j])
    red = (k % 2 == 0) != invert
    sh.fill(z + e * v, K if invert else CARD, 1, CARD if invert else K, 4)
    c = RED if red else (CARD if invert else K)
    word = ("Q", "K", "10", "7", "A", "9", "2", "Q", "K", "5")[k % 10]
    for m in (1, -1):
        turn = a + (np.pi if m < 0 else 0)
        sh.text(word, z + m * e * (-56 + 76j), 30, c, 1, turn, "DejaVu Serif")
    if red:
        sh.fill(_heart(z, 24, a), RED)
    else:
        sh.fill(_heart(z + 4j * e, 22, a + np.pi), c)
        sh.fill(z + e * np.array([-16 - 52j, 16 - 52j, 5, -5]), c)


def _half(st, f, t, k):
    """One of the two gentlemen, the right way up; the card is still as large as the page."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * CARD))
    c = 540 + 8 * np.sin(2.3 * t + 2 * k) + 1j * (740 + 7 * np.sin(3.1 * t + k))
    main, other = ((RED, BLUE), (BLUE, RED))[k]
    look = -0.5j + (0.7 if k else -0.7)
    for m in (-1, 1):  # a heart behind him, in stripes
        for j in range(7):
            sh.line(
                [
                    c + m * (120 + 24 * j) + 1j * (140 - 9 * j * j / 3),
                    c + m * (120 + 24 * j) - 250j,
                ],
                9,
                (YELLOW, main, K)[j % 3],
            )
    _sit(sh, st, c, 112, 0.10 * np.sin(1.9 * t + 3 * k), t + 1.7 * k, look, True)
    robe = [
        540 - 236 + 420j,
        540 - 210 + 540j,
        540 - 104 + 622j,
        540 - 44 + 640j,
        540 + 1j * 560,
        540 + 44 + 640j,
        540 + 104 + 622j,
        540 + 210 + 540j,
        540 + 236 + 420j,
    ]
    sh.fill(robe, main, 1, K, 6)
    for j in range(5):
        d = 34 * j
        z = [
            540 - 196 + 420j + d,
            540 - 92 + 610j + 0.55 * d - 20j * j,
            540 + 92 + 610j - 0.55 * d - 20j * j,
            540 + 196 + 420j - d,
        ]
        sh.line(z[:2], 13, (YELLOW, K, CARD, other, YELLOW)[j])
        sh.line(z[2:], 13, (YELLOW, K, CARD, other, YELLOW)[j])
    for j in range(6):
        sh.dot(540 + 1j * (585 - 30 * j), 9, YELLOW, 1, 1, 0, K, 3)
    collar = [
        540 - 112 + 626j,
        540 - 58 + 655j,
        540 + 600j,
        540 + 58 + 655j,
        540 + 112 + 626j,
        540 + 1j * 556,
    ]
    sh.fill(collar, YELLOW, 1, K, 5)
    for j in range(7):
        sh.dot(540 - 90 + 30 * j + 1j * (616 - 22 * (1 - ((j - 3) / 3) ** 2) - 8), 7, other)
    hand = 540 - 205 + 590j  # the cup
    sh.line(curve([540 - 190 + 500j, 540 - 232 + 545j, hand], 12), 46, K)
    sh.line(curve([540 - 190 + 500j, 540 - 232 + 545j, hand], 12), 34, main)
    q = hand + 34j
    sh.line(oval(q - 38, 17, 19, 0, True), 9, K)
    sh.fill([q - 38 + 34j, q + 38 + 34j, q + 28 - 30j, q - 28 - 30j], CARD, 1, K, 6)
    sh.fill([q - 31 + 9j, q + 31 + 9j, q + 29 - 4j, q - 29 - 4j], other)
    sh.dot(hand - 4j, 24, col("#eab796"), 1, 0.8, 0, K, 5)
    # and a pendulum for a sceptre
    grip = 540 + 208 + 570j
    a = 0.7 * np.sin(2.9 * t + 1.3 * k)
    top = grip + 150j
    sh.line([grip - 60j, top], 13, K)
    sh.line([grip - 60j, top], 6, YELLOW)
    tip = top - 112j * np.exp(1j * a)
    sh.line(helix(top, tip, 6, 9), 6, K)
    sh.dot(tip, 21, RED if k else BLUE, 1, 1, 0, K, 5)
    sh.dot(top, 11, YELLOW, 1, 1, 0, K, 4)
    sh.line(curve([540 + 190 + 500j, 540 + 230 + 530j, grip], 12), 46, K)
    sh.line(curve([540 + 190 + 500j, 540 + 230 + 530j, grip], 12), 34, main)
    sh.dot(grip, 24, col("#eab796"), 1, 0.8, 0, K, 5)
    q = 540 - HW + 48 + 1j * (540 + HH - 78)  # the index
    sh.text("J", q, 84, RED, 1, 0, "DejaVu Serif")
    sh.fill(_heart(q - 40j, 24), RED)
    return sh.image


def _card(st, f, t):
    a, b = _half(st, f, t, 0), _half(st, f, t, 1)[::-1, ::-1]
    x, y = _COLS - 540, 540 - _ROWS
    im = np.where((y > TILT * x)[..., None], a, b)
    sh = Sheet(im)
    e = (1 + 1j * TILT) / abs(1 + 1j * TILT)
    sh.fill(
        [540 + 540j + e * p for p in (-330 - 29j, 330 - 29j, 330 + 29j, -330 + 29j)],
        YELLOW,
        1,
        K,
        6,
    )
    for m in (-1, 1):  # the same both ways up
        for i in range(1, 5):
            q = 540 + 540j + m * 58 * i * e
            if i % 2:
                p = (17j, 12, -17j, -12)
                sh.fill([q + e * v for v in p], BLUE, 1, K, 4)
            else:
                sh.fill(_heart(q, 15, np.angle(e) + (np.pi if m > 0 else 0)), RED)
    sh.fill(_heart(540 + 540j, 20, np.angle(e)), RED)
    x0, x1, y0, y1 = 540 - HW, 540 + HW, 540 - HH, 540 + HH
    for d, w, c in ((62, 5, BLUE), (0, 10, K)):
        sh.line(
            [
                x0 + d + 1j * (y0 + 0.35 * d),
                x1 - d + 1j * (y0 + 0.35 * d),
                x1 - d + 1j * (y1 - 0.35 * d),
                x0 + d + 1j * (y1 - 0.35 * d),
                x0 + d + 1j * (y0 + 0.35 * d),
            ],
            w,
            c,
        )
    return sh.image


def paint(sh, st, f, t):
    s, a = st.s, float(st.turn[f])
    wash = float(st.wash[f])
    if wash > 0:
        sh.im[..., :3] = _byte(st.felt * (FELT + (col("#9c1f2b") - FELT) * wash))
    e, c = SMALL * np.exp(1j * a), st.Z(st.node[s.hero, f])
    corner = np.array([-HW - 1j * HH, HW - 1j * HH, HW + 1j * HH, -HW + 1j * HH])
    now = c + e * corner
    for q in (-30 - 30j, W + 30 - 30j, W + 30 + 1j * (W + 30), -30 + 1j * (W + 30)):
        z = helix(q, c, 17, 22)
        sh.line(z, 13, K)
        sh.line(z, 6, col("#d9dde0"))
    pack = st.pack[:, f]
    for k in range(pack.shape[1]):
        h, one, two = pack[:, k]
        sh.line([h, one, two], 6, K)
        sh.line([h, one, two], 3, YELLOW)
        _pack(sh, one, np.angle(one - h) + np.pi / 2, k, wash > 0.5)
        _pack(sh, two, np.angle(two - one) + np.pi / 2, k + 5, wash > 0.5)
    sh.glow(now + 16 - 22j, K, 16, 0.45)
    im = Image.fromarray(_card(st, f, t))
    cos, sin = np.cos(a) / SMALL, np.sin(a) / SMALL
    x0, y0 = c.real, W - c.imag
    spin = (cos, -sin, 540 - cos * x0 + sin * y0, sin, cos, 540 - sin * x0 - cos * y0)
    page = np.asarray(im.transform((W, W), Image.AFFINE, spin, Image.BICUBIC))
    box, cover = sh._box(now, 2)
    if box is not None:
        sh._mix(box, cover, page[box].astype(np.float32) / 255)
    sh.line([*now, now[0], now[1]], 8, K)
    for m in (1, -1):  # coffee follows gravity, not the card
        cup = c + m * e * (-205 + 122j)
        down = -(m * e * 1j).imag / SMALL
        if down > 0.1:
            for j in range(11):
                u = (2.2 * t + j / 11) % 1
                q = cup + 26 * np.sin(5 * j) * u + 1j * (-560 * u * u - 20 * u)
                r = (14 - 7 * u) * min(1.0, 2.2 * down)
                sh.fill([q + 1.9j * r, q + 0.8 * r, q - 0.9j * r, q - 0.8 * r], COFFEE)
                sh.dot(q - 0.2j * r, 0.85 * r, COFFEE)
    for joints, up, k in bobs(st, f):
        z = helix(joints[0], joints[1], 4, 10)
        sh.line(z, 10, K)
        sh.line(z, 5, YELLOW)
        sh.line(joints[1:], 10, K)
        sh.line(joints[1:], 5, YELLOW)
        sh.dot(joints[1], 20, BLUE, 1, 1, 0, K, 5)
        rot, z, r = np.angle(up) - np.pi / 2, joints[-1], 58 if k == 1 else 38
        if k % 2:
            sh.fill(_heart(z, r, rot), RED, 1, K, 6)
        else:
            sh.fill(loop([z + 50 * up, z + 30j * up, z - 50 * up, z - 30j * up], 40), RED, 1, K, 5)


def finish():
    grain = (1 + 0.018 * noise(6, 0.8)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * grain)
