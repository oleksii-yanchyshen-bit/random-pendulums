"""Three quarks for Muster Mark. He is out fishing for one, but the string that holds a quark stores
energy until it snaps, and out of the energy comes a partner: never one duck alone. The score of free
quarks stays nought. An 8-bit game."""

import numpy as np

from artists import Sheet, bobs, helix, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

SMALL, BIG = 180, 6
PALETTE = np.array(
    [
        col(c)
        for c in (
            "#0f1020",
            "#fdfdf5",
            "#e8413c",
            "#39b54a",
            "#2f6fe0",
            "#ffcc33",
            "#5fc8f0",
            "#1f5fa8",
            "#ffb48c",
            "#c96f4a",
            "#7a4a2a",
            "#8a8f9c",
            "#2a7d3a",
            "#f58ac0",
            "#18a0a0",
            "#c9d0d8",
        )
    ],
    np.float32,
)
BLACK, WHITE, RED, GREEN, BLUE, YELLOW, SKY, SEA = PALETTE[:8]
QUARKS = (RED, GREEN, BLUE)
LONG = 5.0  # one round of the game
GLYPHS = {  # five rows of three
    "A": "010101111101101",
    "C": "111100100100111",
    "D": "110101101101110",
    "E": "111100110100111",
    "F": "111100110100100",
    "G": "111100101101111",
    "H": "101101111101101",
    "I": "111010010010111",
    "K": "101101110101101",
    "L": "100100100100111",
    "M": "101111111101101",
    "N": "111101101101101",
    "O": "111101101101111",
    "P": "111101111100100",
    "Q": "111101101111001",
    "R": "110101110101101",
    "S": "111100111001111",
    "T": "111010010010010",
    "U": "101101101101111",
    "V": "101101101101010",
    "W": "101101111111101",
    "X": "101101010101101",
    "Y": "101101010010010",
    "!": "010010010000010",
    "0": "111101101101111",
    "1": "010110010010111",
    "2": "111001111100111",
    "3": "111001111001111",
    "4": "101101111001001",
    "5": "111100111001111",
    "6": "111100111101111",
    "7": "111001001001001",
    "8": "111101111101111",
    "9": "111101111001111",
    ":": "000010000010000",
    " ": "000000000000000",
}


def motion(rng):
    s, k = Scene(g=0.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.duck = [s.node(p, 0.3, 0.8) for p in ((-3.7, -2.6), (-1.2, -2.6), (-2.45, -4.0))]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        s.edge(s.duck[a], s.duck[b], 7 * k, "gluon")
    for q in s.duck:
        _home(s, q, 2.2)
        s.vel[q] = tuple(rng.uniform(0.9, 1.4, 2) * rng.choice((-1, 1), 2))
    s.hero = s.node((3.1, -0.8), 0.4, 1.5)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2), 0.7)
    top = s.node((0.2, 4.35), 0.1)  # the sun, on a string
    s.drive[top] = _sway(rng, 0.1, 0.03, 0.4, 0.6)
    s.pendulum(top, 0.6, rng.uniform(0.7, 1.1), (0.1, 0.24), 0)
    return s


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * SKY))
    for x, y, w in ((120, 800, 1.0), (770, 850, 0.8), (930, 640, 0.6), (420, 660, 0.7)):
        for dx, dy, r in ((-55, 0, 36), (0, 18, 48), (55, 0, 36)):
            sh.dot(x + w * dx + 1j * (y + w * dy), w * r, WHITE)
        sh.fill(
            [
                x - 90 * w + 1j * (y - 32 * w),
                x + 90 * w + 1j * (y - 32 * w),
                x + 90 * w + 1j * y,
                x - 90 * w + 1j * y,
            ],
            WHITE,
        )
    sh.fill(
        [410j, 210 + 520j, 420 + 440j, 640 + 540j, 860 + 450j, W + 520j, W + 380j, 380j],
        PALETTE[12],
    )
    sh.fill([0, W, W + 402j, 402j], SEA)
    sh.fill([690, W, W + 330j, 830 + 330j, 760 + 200j, 700 + 90j], PALETTE[3])
    sh.fill([690, W, W + 296j, 852 + 296j, 790 + 180j, 730 + 70j], PALETTE[10])
    for k in range(6):
        for j in range(3):
            q = 860 + 40 * k + 1j * (40 + 90 * j)
            sh.fill([q, q + 18, q + 18 + 12j, q + 12j], PALETTE[9])
    return sh.image


def _duck(sh, q, c, t, k, face=1, anti=False):
    """Pixel poultry; an antiduck is dark and wears its colour as a collar."""
    q = q + 5j * np.sin(4 * t + 2 * k)
    P = lambda x, y: q + 40 * (x * face + 1j * y)
    body = BLACK if anti else c
    sh.fill(
        [P(-1.5, 0.7), P(-1.1, -0.6), P(0.9, -0.6), P(1.3, 0.0), P(1.1, 0.5), P(-0.9, 0.4)], body
    )
    sh.dot(P(0.85, 1.0), 31, body)
    if anti:
        sh.line([P(0.25, 0.42), P(1.35, 0.42)], 13, c)
    else:
        sh.fill([P(-0.7, 0.1), P(0.4, 0.2), P(0.1, -0.35), P(-0.6, -0.3)], WHITE)
    gape = 0.25 if np.sin(7 * t + 2 * k) > 0.4 else 0.0
    sh.fill([P(1.5, 1.25), P(2.3, 1.05 + gape), P(1.5, 0.95)], YELLOW)
    sh.fill([P(1.5, 0.95), P(2.2, 0.90 - gape), P(1.5, 0.72)], PALETTE[9])
    sh.dot(P(0.98, 1.2), 11, WHITE)
    sh.dot(P(1.06, 1.2), 5.5, BLACK)


def _wire(sh, a, b, w):
    z = helix(a, b, 6, 17)
    sh.line(z, w, WHITE)


def _write(px, words, x, y, c, k=2):
    for ch in words:
        g = GLYPHS[ch]
        for j in range(5):
            for i in range(3):
                if g[3 * j + i] == "1":
                    px[y + k * j : y + k * j + k, x + k * i : x + k * i + k] = c
        x += 4 * k


def paint(sh, st, f, t):
    f -= f % 2
    t = f / 24
    s = st.s
    game, u = int(t / LONG), (t % LONG) / LONG
    for joints, up, _ in bobs(st, f):
        q = joints[-1]
        sh.line(joints, 7, WHITE)
        for k in range(8):
            a = np.exp(1j * (np.pi * k / 4 + int(3 * t) * 0.39))
            sh.line([q + 52 * a, q + 72 * a], 12, YELLOW)
        sh.dot(q, 42, YELLOW)
    for k in range(8):  # the eightfold way: six round two
        a = np.exp(1j * np.pi / 3 * k) if k < 6 else 0.30 * (-1) ** k
        q = 270 + 760j + 44 * np.sin(0.8 * t) + 92 * a.real + 78j * a.imag
        y = 12 * np.sin(8 * t + k)
        sh.line([q - 22 + 1j * y, q, q + 22 + 1j * y], 8, BLACK)
    for k in range(7):
        x = (150 * k + 70 * t) % (W + 200) - 100
        sh.line([x + 1j * (40 + 52 * k), x + 70 + 1j * (40 + 52 * k)], 9, PALETTE[14])
    d = [st.Z(st.node[q, f]) for q in s.duck]
    who = game % 3
    c = st.Z(st.node[s.hero, f])
    tip = c - 330 + 1j * (190 + 60 * np.clip(u * 1.7, 0, 1))
    snap = 0.62
    pull = float(np.clip((u - 0.16) / (snap - 0.16), 0, 1))
    goal = tip - 60j
    home = d[who]
    caught = home + (goal - home) * pull**1.5
    rest = [k for k in range(3) if k != who]
    if u < snap:
        ends = {who: caught, rest[0]: d[rest[0]], rest[1]: d[rest[1]]}
    else:
        ends = {who: home, rest[0]: d[rest[0]], rest[1]: d[rest[1]]}
    for a, b in ((0, 1), (1, 2), (2, 0)):
        tense = u < snap and who in (a, b)
        _wire(sh, ends[a], ends[b], 13 - 6 * pull * tense)
    rod = curve([c - 105 - 150j, c - 210 + 60j, tip + 40 + 30j, tip], 24)
    sh.line(rod, 15, PALETTE[10])
    if 0.05 < u < snap:
        sh.line([tip, caught + 50j], 5, BLACK)
    elif u >= snap:
        sh.line([tip, tip - 40j], 5, BLACK)
    for k in range(3):
        if not (k == who and u >= snap and u < snap + 0.04):
            _duck(sh, ends[k], QUARKS[k], t, k, 1 if k != 1 else -1)
    if u >= snap:  # two flew away where one was wanted
        v = (u - snap) / (1 - snap)
        q = goal + 130 * v - 1j * (0 - 520 * v**1.6)
        _wire(sh, q - 62, q + 62, 11)
        _duck(sh, q - 66, QUARKS[who], 2 * t, 0, 1)
        _duck(sh, q + 66, QUARKS[who], 2 * t, 1, -1, True)
        if v < 0.45:
            z = (goal + home) / 2
            a = np.pi * np.arange(24) / 12
            sh.fill(
                z + (150 + 40 * v) * np.where(np.arange(24) % 2, 0.55, 1.0) * np.exp(1j * a), YELLOW
            )
            sh.fill(z + 105 * np.where(np.arange(24) % 2, 0.55, 1.0) * np.exp(1j * a), RED)
    look = (ends[who] if u < snap else goal + 500j * (u - snap)) - c
    _sit(sh, st, c, 128, 0.04 * np.sin(3 * t), t, look / abs(look), True, None, 1.8)
    sh.line([c + 60 - 205j, c - 105 - 150j], 48, PALETTE[10])
    sh.dot(c - 108 - 148j, 27, PALETTE[8], 1, 1, 0, BLACK, 7)
    im = sh.im[..., :3].astype(np.float32).reshape(SMALL, BIG, SMALL, BIG, 3)
    px = im[:, 1:5, :, 1:5].mean((1, 3)) / 255
    weight = np.array([0.55, 0.75, 0.45], np.float32)
    near = (((px[:, :, None] - PALETTE[None, None]) * weight) ** 2).sum(-1).argmin(-1)
    px = PALETTE[near]
    px[:15] = BLACK
    _write(px, "FREE QUARKS:0", 4, 3, WHITE)
    _write(px, f"DUCKS:{3 + 2 * game + 2 * (u >= snap)}", 120, 3, YELLOW)
    if u >= snap and u < snap + 0.17:
        z = (goal + home) / 2
        _write(px, "POP!", int(z.real / BIG) - 15, int(SMALL - z.imag / BIG) - 5, WHITE)
    if u >= 0.82 and int(6 * t) % 2:
        _write(px, "TRY AGAIN!", 14, 74, YELLOW)
    big = np.repeat(np.repeat(px, BIG, 0), BIG, 1)
    big[BIG - 1 :: BIG] *= 0.90  # the lines of the screen
    sh.im[..., :3] = _byte(big)
