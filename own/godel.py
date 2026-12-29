"""A sentence that says of itself that it has no proof runs in a ring round his head and bites its own
tail; in his glasses sits he himself, with glasses. The list of axioms grows and never helps.
In the manner of Basquiat: oil stick and house paint on an old door."""

import numpy as np

from artists import Sheet, _scrawl, basquiat_finish, bobs, noise, oval, springs, zigzag, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

BLACK, WHITE, RED, YELLOW = col("#141213"), col("#f4efe2"), col("#d6291f"), col("#f3c51f")
BLUE, PINK, AQUA, SKIN = col("#2560b4"), col("#ea8fa6"), col("#4fa7ad"), col("#e3ab86")
RING = "THIS SENTENCE HAS NO PROOF "
CAPS = {
    "A": "0,0 .35,1 .7,0|.15,.4 .55,.4",
    "C": ".7,.85 .35,1 0,.6 0,.3 .35,0 .7,.15",
    "D": "0,0 0,1 .45,.9 .7,.5 .45,.1 0,0",
    "E": ".7,1 0,1 0,0 .7,0|0,.5 .5,.5",
    "F": "0,0 0,1 .7,1|0,.55 .5,.55",
    "H": "0,0 0,1|.7,0 .7,1|0,.5 .7,.5",
    "I": ".35,0 .35,1",
    "L": "0,1 0,0 .65,0",
    "M": "0,0 0,1 .4,.4 .8,1 .8,0",
    "N": "0,0 0,1 .7,0 .7,1",
    "O": ".35,1 .1,.85 0,.5 .1,.15 .35,0 .6,.15 .7,.5 .6,.85 .35,1",
    "P": "0,0 0,1 .6,.9 .6,.55 0,.45",
    "R": "0,0 0,1 .6,.9 .6,.55 0,.45 .7,0",
    "S": ".7,.9 .3,1 .05,.75 .6,.3 .3,0 0,.1",
    "T": "0,1 .8,1|.4,1 .4,0",
    "U": "0,1 0,.2 .35,0 .7,.2 .7,1",
    "X": "0,0 .7,1|0,1 .7,0",
    "1": ".1,.75 .4,1 .4,0",
    "2": "0,.8 .3,1 .6,.75 0,0 .7,0",
    "3": "0,.9 .5,1 .5,.6 .2,.5 .6,.4 .5,0 0,.1",
    "4": ".5,0 .5,1 0,.35 .7,.35",
    "5": ".6,1 .1,1 .1,.55 .6,.5 .5,0 0,.1",
    "=": "0,.35 .7,.35|0,.65 .7,.65",
    "0": ".35,1 .1,.85 0,.5 .1,.15 .35,0 .6,.15 .7,.5 .6,.85 .35,1",
    ".": ".2,0 .3,.05",
}


def motion(rng):
    s, k, n = Scene(g=3.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1), len(RING)
    s.hero = s.node((-0.35, 0.1), 0.5, 3.0)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(1.0, 1.6) * rng.choice((-1, 1)), rng.uniform(0.6, 1.0))
    s.ring = []
    for i in range(n):  # an elastic ring, fastened to him
        a = np.pi / 2 - 2 * np.pi * i / n
        e = np.array([np.cos(a), np.sin(a)])
        q = s.node(np.array([-0.35, 0.05]) + e * (3.75, 4.05), 0.1, 0.2)
        s.vel[q] = tuple(2.6 * np.cos(3 * a + rng.uniform(0, 0.5)) * e)
        s.edge(q, s.hero, 5 * k, "spoke" if i % 9 == 4 else "hide")
        _home(s, q, 0.5)
        s.ring.append(q)
    for a, b in zip(s.ring, s.ring[1:] + s.ring[:1]):
        s.edge(a, b, 45 * k, "string")
    top = s.node((4.45, 4.9), 0.1)
    s.drive[top] = _sway(rng, 0.10, 0.05, 0.4, 0.7)
    s.pendulum(top, 0.65, rng.uniform(0.7, 1.1), (0.13, 0.26), 0)
    return s


def _say(sh, r, words, q, h, w, c, rot=0.0, struck=False):
    e, x = h * np.exp(1j * rot), 0.0
    for ch in words:
        for part in CAPS[ch].split("|") if ch != " " else ():
            v = [complex(*map(float, p.split(","))) for p in part.split()]
            _scrawl(sh, r, [q + e * (x + 0.85 * p.real + 1j * p.imag) for p in v], w, c, 1.3)
        x += 0.55 if ch in "I. " else 0.88
    if struck:
        for y in (0.40, 0.62):
            _scrawl(
                sh, r, [q + e * (-0.15 + 1j * y), q + e * (x + 0.05 + 1j * (y + 0.06))], w, c, 1.5
            )


def ground(st):
    sh, r = Sheet(
        _byte(np.ones((W, W, 3)) * col("#e6d9bd") + 0.03 * noise(8, 1, 25)[..., None])
    ), np.random.default_rng(31)
    for x, y, w, h, c in (
        (-20, 620, 330, 480, "#ea8fa6"),
        (250, 760, 560, 340, "#f3c51f"),
        (770, 480, 340, 620, "#2560b4"),
        (-20, 180, 260, 470, "#4fa7ad"),
        (-20, -20, 640, 230, "#141213"),
        (600, -20, 520, 350, "#d6291f"),
        (200, 180, 600, 640, "#efe6d0"),
        (820, 290, 300, 220, "#e6d9bd"),
    ):
        for i in range(int(h / 26)):  # house paint, rolled on in a hurry
            v = y + 26 * i + r.uniform(-6, 6)
            u = np.linspace(x + r.uniform(-14, 30), x + w - r.uniform(-14, 60), 12)
            sh.line(u + 1j * (v + r.normal(0, 3, 12)), 36, col(c) * r.uniform(0.94, 1.06), 0.93)
        for _ in range(5):
            u = r.uniform(x + 30, x + w - 50)
            sh.line(
                [u + 1j * (y + 10), u + r.uniform(-3, 3) + 1j * (y - r.uniform(30, 120))],
                r.uniform(3, 7),
                col(c),
                0.9,
            )
    for x in (18, W - 18):  # it was a door once
        sh.line([x, x + 1j * W], 5, BLACK, 0.5)
    im = sh.image / 255.0
    dry = np.clip(noise(21, 1.2) * 0.5 + noise(22, 9) * 0.5, -2, 2)
    return _byte(im + (0.05 * dry)[..., None] - 0.05 * (dry > 1.1)[..., None])


def _head(sh, r, c, h, rot, look, t, deep=0):
    """Long and narrow, combed back, behind very round glasses. Each lens shows him again."""
    e = h * np.exp(1j * rot)
    P = lambda *v: np.array([c + e * complex(*p) for p in v])
    w = max(1.6, 0.050 * h)
    if deep == 0:  # suit, shirt, tie
        coat = P((-0.55, -1.5), (-1.7, -1.9), (-2.0, -3.4), (2.0, -3.4), (1.7, -1.9), (0.55, -1.5))
        sh.fill(coat, BLACK)
        for k in range(9):
            _scrawl(
                sh,
                r,
                P((-1.75 + 0.1 * k, -2.1 - 0.13 * k), (-0.9 + 0.1 * k, -2.0 - 0.13 * k)),
                7,
                BLUE if k % 2 else WHITE,
                2.5,
            )
        sh.fill(P((-0.5, -1.45), (0.5, -1.45), (0.1, -2.7)), WHITE)
        _scrawl(
            sh,
            r,
            P(
                (-0.1, -1.6),
                (0.12, -1.6),
                (0.02, -1.8),
                (0.14, -2.5),
                (0, -2.7),
                (-0.12, -2.5),
                (0, -1.8),
                (-0.1, -1.6),
            ),
            9,
            RED,
            2,
            2,
        )
        sh.fill(P((-0.33, -0.9), (0.33, -0.9), (0.4, -1.6), (-0.4, -1.6)), SKIN * 0.8)
        for m in (-1, 1):
            ear = c + e * complex(1.0 * m, -0.05)
            sh.fill(oval(ear, 0.2 * h, 0.32 * h, rot), PINK)
            _scrawl(sh, r, oval(ear, 0.2 * h, 0.32 * h, rot, True), w, BLACK, 1.5, 2)
    face = P(
        (-0.95, 0.75),
        (-0.62, 1.42),
        (0.0, 1.62),
        (0.64, 1.42),
        (0.95, 0.75),
        (0.93, 0.0),
        (0.74, -0.72),
        (0.40, -1.22),
        (0.0, -1.34),
        (-0.42, -1.2),
        (-0.76, -0.70),
        (-0.94, 0.0),
    )
    face = curve(np.append(face, face[0]), 60)
    sh.fill(face, SKIN)
    if deep == 0:
        for x, y, u, v, q in (
            (-0.5, 1.05, 0.6, 0.22, WHITE),
            (0.55, 0.85, 0.5, 0.3, YELLOW),
            (-0.66, -0.45, 0.42, 0.3, RED),
            (0.62, -0.5, 0.42, 0.26, PINK),
            (0.05, -1.05, 0.55, 0.14, AQUA),
        ):
            for d in np.linspace(-v, v, 5):
                _scrawl(sh, r, P((x - u / 2, y + d), (x + u / 2, y + d + 0.08)), 0.11 * h, q, 2.5)
        for k in range(3):  # thought runs in circles behind the brow
            _scrawl(
                sh,
                r,
                P((-0.45, 0.88 + 0.15 * k), (0, 0.95 + 0.15 * k), (0.45, 0.88 + 0.15 * k)),
                0.6 * w,
                BLACK,
                1.6,
            )
    _scrawl(sh, r, face, 1.3 * w, BLACK, 0.012 * h, 2)
    for k in range(15 if deep == 0 else 7):  # hair, combed back, with a white streak
        x = np.linspace(-0.95, 0.95, 15 if deep == 0 else 7)[k]
        lift = 0.04 * np.sin(3 * t + k)
        _scrawl(
            sh,
            r,
            P(
                (x, 0.75 + 0.75 * np.sqrt(max(0, 1 - x * x)) ** 0.8),
                (1.12 * x + lift, 1.55 + 0.32 * (1 - x * x)),
                (1.05 * x + 2 * lift, 1.72 + 0.42 * (1 - x * x)),
            ),
            (0.13 if deep == 0 else 0.2) * h,
            WHITE if k in (4, 5) and deep == 0 else BLACK,
            0.012 * h,
        )
    for m in (-1, 1):
        q = c + e * complex(0.46 * m, 0.12)
        sh.dot(q, 0.40 * h, (YELLOW, WHITE)[m > 0] if deep == 0 else WHITE)
        if deep < 2:
            _head(
                sh, r, q - 0.05j * e, 0.19 * h, rot + 0.25 * np.sin(1.7 * t + m), look, t, deep + 1
            )
        else:
            sh.dot(q, 0.12 * h, BLACK)
        _scrawl(
            sh,
            r,
            oval(q, 0.40 * h, 0.40 * h, 0, True),
            1.7 * w,
            BLACK,
            0.010 * h,
            2 if deep == 0 else 1,
        )
        _scrawl(
            sh,
            r,
            P((0.12 * m, 0.70), (0.8 * m, 0.74 + 0.05 * np.sin(2 * t))),
            1.6 * w,
            BLACK,
            0.012 * h,
        )
    _scrawl(sh, r, P((-0.08, 0.16), (0.08, 0.16)), 1.6 * w, BLACK, 0.5)
    _scrawl(
        sh, r, P((0.02, 0.05), (-0.16, -0.46), (0.02, -0.54), (0.16, -0.46)), w, BLACK, 0.01 * h
    )
    talk = 0.05 + 0.05 * np.sin(5 * t)
    if deep == 0:
        sh.fill(
            P((-0.36, -0.80), (0.36, -0.80), (0.28, -0.90 - talk), (-0.28, -0.90 - talk)), WHITE
        )
        for x in np.linspace(-0.26, 0.26, 6):
            _scrawl(sh, r, P((x, -0.80), (x, -0.90 - talk)), 4, BLACK, 1)
    _scrawl(sh, r, P((-0.38, -0.80), (0.38, -0.79)), 1.2 * w, BLACK, 0.01 * h)
    _scrawl(sh, r, P((-0.3, -0.90 - talk), (0.3, -0.90 - talk)), w, BLACK, 0.01 * h)


def _crown(sh, r, q, h, c, rot=0.0):
    P = q + h * np.exp(1j * rot) * np.array(
        [-0.9, -1.0 + 1.1j, -0.45 + 0.5j, 1.3j, 0.45 + 0.5j, 1.0 + 1.1j, 0.9, -0.9]
    )
    _scrawl(sh, r, P, 0.13 * h, c, 1.8, 2)


def paint(sh, st, f, t):
    r = np.random.default_rng(50 + f // 5)
    s = st.s
    c = st.Z(st.node[s.hero, f])
    for k in range(int(np.clip(1 + t / 2.4, 1, 6))):  # one more axiom, and one more
        _say(
            sh,
            r,
            f"AXIOM {k + 1}" if k < 5 else "AXIOM ...",
            846 + 1j * (236 - 43 * k),
            29,
            5,
            WHITE,
            0,
            k < min(5, int(t / 2.4)),
        )
    _say(sh, r, "TRUE", 906 + 618j, 44, 8, YELLOW)
    _crown(sh, r, 978 + 688j, 36, YELLOW, 0.06 * np.sin(2 * t))
    _say(sh, r, "PROOF", 30 + 1010j, 50, 8, BLACK, 0, True)
    _say(sh, r, "0=1", 34 + 62j, 60, 8, RED, 0, True)
    _say(sh, r, "ADELE", 24 + 246j, 36, 6, WHITE)
    _say(sh, r, "TASTES", 24 + 200j, 30, 5, WHITE)
    for a, b, _ in springs(st, f, "spoke"):
        _scrawl(sh, r, zigzag(b, a, 9, 16), 7, BLACK, 1.0)
        _scrawl(sh, r, zigzag(b + 3, a + 3, 9, 14), 2.6, WHITE, 1.0)
    _head(sh, r, c + 40j, 148, _tilt(st, s.hero, f), st.look(st.node[s.hero, f], f), t)
    ring = st.Z(st.node[s.ring, f])
    n = len(ring)
    path = curve(np.concatenate([ring[-3:], ring, ring[:4]]), 12 * (n + 6) + 1)
    at = lambda u: complex(
        np.interp(12 * (u % n + 3), np.arange(len(path)), path.real),
        np.interp(12 * (u % n + 3), np.arange(len(path)), path.imag),
    )
    move = 0.55 * t
    round_ = np.array([at(u + move) for u in np.linspace(0, n - 1.6, 150)])
    sh.line(round_, 74, BLACK, 0.95)  # the snake
    _scrawl(sh, r, round_, 3, RED, 2)
    for i, ch in enumerate(RING):
        if ch == " ":
            continue
        q, e = at(i + move + 0.35), at(i + move + 0.75) - at(i + move - 0.05)
        e /= abs(e)
        _say(sh, r, ch, q - 0.32 * 50 * e - 25j * e, 50, 8.5, (WHITE, YELLOW)[i > 21], np.angle(e))
    q, e = at(n - 1.35 + move), at(n - 1.0 + move) - at(n - 1.7 + move)
    e /= abs(e)
    bite = 0.35 + 0.25 * np.sin(6 * t)
    for m in (-1, 1):  # its jaws, about to close on the first word
        jaw = [q - 40 * e, q + e * (m * 46j), q + e * np.exp(1j * m * bite) * 92, q + 12 * e]
        sh.fill(jaw, RED)
        _scrawl(sh, r, jaw, 6, BLACK, 1.6)
        for k in range(3):
            z = q + e * np.exp(1j * m * bite) * (34 + 18 * k)
            sh.fill([z - 6 * e, z + 6 * e, z - 14j * m * e], WHITE)
    sh.dot(q - 12 * e + 24j * e, 8, YELLOW)
    for joints, up, _ in bobs(st, f):  # an apple, tried first
        _scrawl(sh, r, joints, 6, BLACK, 1.2)
        z = joints[-1]
        sh.dot(joints[1], 12, YELLOW)
        sh.dot(z, 38, RED)
        _scrawl(sh, r, oval(z, 38, 38, 0, True), 6, BLACK, 1.8, 2)
        for d in (34, 24 + 20j):
            sh.dot(z + d, 13, WHITE)


def finish():
    return basquiat_finish()
