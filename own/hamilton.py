"""On the 16th of October 1843 he was walking with his wife along the Royal Canal, and at Broom Bridge he took out a
penknife. Three beasts i, j, k bite one another by the tail: run round one way they give a plus,
and the other way a minus. Every sign he cuts hatches more vermin of the scribes, and they do not
commute either. She is waiting. A page after the Book of Kells, just as Irish."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

INK, VELLUM = col("#2a1c14"), col("#ecdcb4")
LEAD, GREEN, GOLD, PLUM, BLUE = (
    col(c) for c in ("#c63d27", "#2f7f6c", "#e8b533", "#74406f", "#3b6ea5")
)
SIGNS = ("i²", "=", "j²", "=", "k²", "=", "ijk", "=", "−1")
CUTS = np.linspace(0.8, 11.2, len(SIGNS))
BACK = 7.4  # when the beasts turn round
HUB = 540 + 770j


def motion(rng):
    s, k, n = Scene(g=3.0, d=0.010, half=5.4), rng.uniform(0.9, 1.1), 18
    s.ring = []
    for i in range(n):
        a = 2 * np.pi * i / n
        q = s.node((1.75 * np.cos(a), 2.30 + 1.75 * np.sin(a)), 0.1, 0.2)
        _home(s, q, 2.0)
        s.vel[q] = tuple(1.3 * np.sin(3 * a + rng.uniform(0, 1)) * np.array([np.cos(a), np.sin(a)]))
        s.ring.append(q)
    for i in range(n):
        s.edge(s.ring[i], s.ring[(i + 1) % n], 30 * k, "hide")
    s.hero = s.node((-3.05, -0.15), 0.4, 1.6)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), 0.6)
    s.wife = s.node((3.3, -0.2), 0.3, 1.2)
    _home(s, s.wife, 8)
    s.vel[s.wife] = (rng.uniform(0.6, 0.9), 0.9)
    for x, a in ((-3.7, 1), (3.7, -1)):  # hanging lamps
        top = s.node((x, 4.55), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.04, 0.4, 0.6)
        s.pendulum(top, 0.62, a * rng.uniform(0.7, 1.1), (0.12, 0.26), 0)
    return s


def _band(sh, z, w, c, edge=6):
    """A ribbon with the outline and the inner line of the scribes."""
    sh.tape(z, np.asarray(w) + 2 * edge, INK)
    sh.tape(z, w, c)
    sh.tape(z, np.asarray(w) * 0.30, c * 0.62 + VELLUM * 0.38)


def _plait(sh, a, b, turns, amp, w, c1, c2, t):
    """Two strands, over and under."""
    n = 24 * turns
    x = np.linspace(0, 1, n + 1)
    d = (b - a) / abs(b - a)
    y = amp * np.cos(np.pi * x * turns + 0.0) * (1 + 0.10 * np.sin(2 * t + 9 * x))
    p, q = a + (b - a) * x + 1j * d * y, a + (b - a) * x - 1j * d * y
    _band(sh, p, w, c1, 4)
    _band(sh, q, w, c2, 4)
    for k in range(1, turns, 2):
        i = int(24 * (k + 0.5))
        _band(sh, p[i - 9 : i + 10], w, c1, 4)


def _dots(sh, z, step, c=LEAD, r=3.4):
    """The scribes put red dots round everything."""
    z = np.append(z, z[0])
    l = np.concatenate([[0], np.cumsum(abs(np.diff(z)))])
    for v in np.arange(0, l[-1], step):
        sh.dot(np.interp(v, l, z.real) + 1j * np.interp(v, l, z.imag), r, c)


def ground(st):
    im = np.ones((W, W, 3)) * VELLUM * (1 + 0.035 * noise(3, 1.0, 30, 120))[..., None]
    sh = Sheet(_byte(im))
    y = np.linspace(0, 330, 34)
    for v in y[::3]:  # the canal
        x = np.linspace(0, W, 120)
        sh.line(x + 1j * (v + 9 * np.sin(x / 21 + v)), 4, BLUE, 0.7)
    return sh.image


def _beast(sh, z, letter, c, back, t, k):
    """A long dog, swallowing the tail in front of it."""
    n = len(z)
    w = 44 * np.sin(np.linspace(0.22, 2.75, n)) ** 0.7 + 6
    _band(sh, z, w, c, 7)
    for i in range(16, n - 26, 9):
        sh.dot(z[i], 5, GOLD if c is not GOLD else LEAD)
    d = z[-1] - z[-5]
    d /= abs(d)
    for i, m in ((26, 1), (n - 34, -1)):  # legs
        g = (z[i + 1] - z[i]) / abs(z[i + 1] - z[i])
        o = -1j * g
        foot = z[i] + o * 78 + g * (30 * np.sin(6 * t + i + k))
        leg = curve([z[i], z[i] + o * 44 - g * 16, foot, foot + g * 26], 14)
        _band(sh, leg, np.linspace(22, 12, 14), c, 5)
        for v in (-6, 4, 13):
            sh.line([leg[-1], leg[-1] + 15 * g * np.exp(0.06j * v)], 5, INK)
    h = z[-1]
    P = lambda *v: [h + 46 * d * complex(*p) for p in v]
    bite = 0.22 + 0.14 * np.sin(7 * t + 2 * k)
    ear = curve(P((-0.2, 0.5), (-1.2, 1.5), (-2.2, 0.9 + 0.2 * np.sin(4 * t)), (-1.6, 0.6)), 16)
    _band(sh, ear, np.linspace(24, 8, 16), c, 5)
    for m in (1, -1):
        jaw = P(
            (-0.7, 0.62 * m),
            (0.4, (0.72 if m > 0 else 0.55) * m),
            (1.6, (0.30 + bite) * m),
            (1.95, (0.12 + bite) * m),
            (1.5, (0.02 + bite) * m),
            (0.3, 0.02 * m),
            (-0.7, -0.1 * m),
        )
        sh.fill(loop(jaw, 40), c, 1, INK, 7)
        for v in range(3):
            q = P(
                (0.8 + 0.3 * v, (0.10 + 0.75 * bite) * m),
                (0.95 + 0.3 * v, (0.12 + 0.8 * bite) * m),
                (0.88 + 0.3 * v, -0.10 * m + 0.5 * bite * m),
            )
            sh.fill(q, VELLUM, 1, INK, 2)
    e = P((0.15, 0.30))[0]
    sh.dot(e, 15, VELLUM, 1, 1, 0, INK, 5)
    sh.dot(e + 4 * np.exp(3j * t * (1 if back else 0.4)), 6, INK)
    q = z[n // 2]
    sh.dot(q, 45, INK), sh.dot(q, 39, VELLUM), sh.ring(q, 33, 3, c)
    sh.text(
        letter,
        q - 19j + (-3 if letter == "j" else 0) + (8j if letter == "j" else 0),
        62,
        INK,
        1,
        0,
        "DejaVu Serif",
    )


def _wife(sh, q, t, cross):
    """She taps her foot; everything about her is made of spirals."""
    P = lambda *v: [q + 100 * complex(*p) for p in v]
    a = 0.07 * np.sin(2.0 * t)
    sh.fill(
        loop(
            P(
                (-0.5, -0.5),
                (0.5, -0.5),
                (0.95, -1.5),
                (1.15, -2.35),
                (0, -2.45),
                (-1.15, -2.35),
                (-0.95, -1.5),
            ),
            60,
        ),
        PLUM,
        1,
        INK,
        8,
    )
    for k, c in enumerate((GOLD, GREEN, LEAD)):
        for m in (-1, 1):
            o = P((0.42 * m, -1.05 - 0.48 * k))[0]
            v = np.linspace(0, 9 + 2 * k, 40)
            sh.line(
                o + (3 + (2.3 + 0.35 * k) * v) * np.exp(1j * m * (v + 0.8 * np.sin(1.5 * t + k))),
                7,
                c,
            )
    shoe = 0.35 * abs(np.sin(7 * t))
    sh.fill(
        [
            q + 100 * (-0.5 - 2.42j) + 60 * np.exp(1j * (np.pi - shoe)) * complex(*p)
            for p in ((0, -0.2), (1.2, -0.2), (1.35, 0.05), (0.4, 0.35), (0, 0.4))
        ],
        INK,
    )
    e = np.exp(1j * a)
    H = lambda *v: [q + 100 * e * complex(*p) for p in v]
    sh.fill(
        loop(
            H(
                (0, 1.12),
                (0.85, 0.75),
                (0.95, -0.1),
                (0.55, -0.62),
                (-0.55, -0.62),
                (-0.95, -0.1),
                (-0.85, 0.75),
            ),
            50,
        ),
        GREEN,
        1,
        INK,
        8,
    )  # a bonnet
    _dots(
        sh,
        np.array(
            loop(
                H(
                    (0, 0.98),
                    (0.72, 0.65),
                    (0.80, -0.1),
                    (0.5, -0.5),
                    (-0.5, -0.5),
                    (-0.80, -0.1),
                    (-0.72, 0.65),
                ),
                50,
            )
        ),
        17,
        GOLD,
        4,
    )
    sh.fill(
        loop(
            H((0, 0.70), (0.52, 0.45), (0.55, -0.1), (0, -0.62), (-0.55, -0.1), (-0.52, 0.45)), 50
        ),
        col("#f3d3b3"),
        1,
        INK,
        6,
    )
    for m in (-1, 1):  # the almond eyes of the evangelists
        o = H((0.24 * m, 0.16))[0]
        x = np.linspace(-1, 1, 14)
        z = np.concatenate(
            [o + 21 * e * (x + 0.55j * (1 - x**2)), o + 21 * e * (x[::-1] - 0.55j * (1 - x**2))]
        )
        sh.fill(z, VELLUM, 1, INK, 4)
        sh.dot(o - 7 * e + (4 if np.sin(1.1 * t) > 0.4 else -2), 8, INK)
        sh.line(
            curve(
                H(
                    (0.08 * m, 0.34 - 0.07 * cross),
                    (0.24 * m, 0.42),
                    (0.42 * m, 0.34 + 0.05 * cross),
                ),
                10,
            ),
            6,
            INK,
        )
        sh.dot(H((0.36 * m, -0.12))[0], 11, LEAD, 0.55)
    sh.line(curve(H((0.06, 0.22), (-0.03, -0.08), (0.06, -0.12)), 8), 5, INK)
    sh.line(
        curve(
            H(
                (-0.13, -0.33 - 0.03 * cross),
                (0, -0.29 + 0.03 * cross),
                (0.13, -0.33 - 0.03 * cross),
            ),
            8,
        ),
        7,
        LEAD,
    )
    # the umbrella
    top = q + 100 * complex(-1.18, 0.0) + 5 * np.sin(2 * t)
    sh.line([top, top - 205j], 9, INK)
    sh.fill(
        [top - 10j, top + 20 - 40j, top + 13 - 150j, top - 13 - 150j, top - 20 - 40j],
        LEAD,
        1,
        INK,
        6,
    )
    sh.line(curve([q - 52 - 78j, q - 100 - 62j, top - 22j], 10), 30, INK)
    sh.line(curve([q - 52 - 78j, q - 100 - 62j, top - 22j], 10), 19, PLUM)
    sh.dot(top - 20j, 15, col("#f3d3b3"), 1, 1, 0, INK, 5)


def _creature(sh, q, r, way, kind, c, t, seed):
    """Vermin out of a margin: a hound, a goose, a hare, a cat or a fish, all of one ribbon."""
    e = r * np.exp(1j * way * (0.10 * np.sin(8 * t + seed)))
    P = lambda *v: [q + e * complex(p[0] * way, p[1]) for p in v]
    run = 13 * t + seed
    w = max(4.0, 0.16 * r)
    if kind == 4:  # a fish swims
        wag = 0.35 * np.sin(run)
        sh.fill(P((-1.0, 0), (-1.9, 0.7 + wag), (-1.6, 0), (-1.9, -0.7 + wag)), GOLD, 1, INK, w)
        z = P((1.3, 0.05), (0.5, 0.62), (-0.5, 0.45), (-1.15, 0), (-0.5, -0.45), (0.5, -0.55))
        sh.fill(loop(z, 40), c, 1, INK, w)
        for k in range(3):
            sh.line(
                curve(P((0.2 - 0.4 * k, 0.4), (0.38 - 0.4 * k, 0), (0.2 - 0.4 * k, -0.4)), 8),
                w * 0.8,
                GOLD,
            )
        sh.dot(P((0.78, 0.15))[0], 0.2 * r, VELLUM, 1, 1, 0, INK, 3), sh.dot(
            P((0.84, 0.15))[0], 0.08 * r, INK
        )
        return
    for k in range(4 if kind != 1 else 2):  # legs
        x = (-0.75, -0.5, 0.45, 0.7)[k] if kind != 1 else (-0.1, 0.15)[k]
        a = 0.75 * np.sin(run + 2.4 * k)
        foot = complex(x + 0.62 * np.sin(a), -0.35 - 0.68 * np.cos(a))
        z = P((x, -0.2), (foot.real, foot.imag), (foot.real + 0.28, foot.imag))
        sh.line(z, w * 2.3, INK), sh.line(z, w * 1.1, GOLD if kind == 1 else c)
    x = np.linspace(0, 1, 26)
    if kind == 1:  # a goose
        body = P(*zip(-1.1 + 1.7 * x, 0.35 * np.sin(np.pi * x) * 0.4 - 0.05 + 0.3 * (1 - x)))
        _band(sh, np.array(body), r * (0.12 + 0.85 * np.sin(np.pi * x) ** 0.7), c, w)
        flap = np.sin(run)
        sh.fill(
            loop(
                P((0.2, 0.1), (-0.5, 0.75 + 0.5 * flap), (-1.1, 0.5 + 0.6 * flap), (-0.6, 0.0)), 24
            ),
            GOLD,
            1,
            INK,
            w,
        )
        z = curve(P((0.45, 0.05), (0.95, 0.5), (0.65, 1.0), (0.95, 1.35)), 16)
        _band(sh, z, 0.26 * r, c, w)
        head = P((1.05, 1.42))[0]
        snap = 0.12 + 0.14 * np.sin(run)
        for m in (-1, 1):
            sh.fill(
                [
                    head,
                    head + e * way * 0.3 + 0.12j * m * r,
                    head + e * complex(0.95 * way, m * snap),
                ],
                LEAD,
                1,
                INK,
                w * 0.7,
            )
        sh.dot(head, 0.26 * r, c, 1, 1, 0, INK, w)
        sh.dot(head + 0.05j * r, 0.1 * r, VELLUM), sh.dot(head + 0.05j * r, 0.05 * r, INK)
        return
    tail = np.linspace(0, 7.0, 40)  # it ends in a spiral
    o = P((-1.55, 0.75))[0]
    z = np.concatenate([o + 0.075 * r * tail * np.exp(1j * way * (tail + 0.6 * np.sin(run / 3)))])
    z = np.concatenate([z, curve([z[-1], P((-1.0, 0.0))[0]], 5)])
    if kind != 2:
        _band(sh, z, 0.14 * r, c, w * 0.8)
    body = np.array(P(*zip(-0.95 + 1.8 * x, 0.12 * np.sin(run + 5 * x) + 0.1)))
    _band(sh, body, r * (0.34 + 0.32 * np.cos(2 * np.pi * x) ** 2), c, w)
    for k in range(4):
        sh.dot(body[5 + 5 * k], 0.07 * r, GOLD if c is not GOLD else LEAD)
    if kind == 2:  # a hare has ears to spare
        for m in (0, 1):
            z = curve(
                P(
                    (0.95, 0.6),
                    (0.7 - 0.3 * m, 1.35),
                    (0.15 - 0.5 * m, 1.6 + 0.3 * np.sin(run + m)),
                ),
                12,
            )
            _band(sh, z, np.linspace(0.3, 0.12, 12) * r, c, w * 0.8)
        sh.dot(P((-1.1, 0.25))[0], 0.24 * r, VELLUM, 1, 1, 0, INK, w)
    head = P((1.08, 0.42))[0]
    if kind == 0:  # a hound bites whatever is ahead
        bite = 0.18 + 0.16 * np.sin(run)
        for m in (-1, 1):
            j = [
                (-0.3, 0.38 * m),
                (0.35, (0.35 + bite) * m),
                (1.05, (0.25 + bite) * m),
                (0.9, bite * m),
                (0, 0),
            ]
            sh.fill(loop([head + e * complex(p[0] * way, p[1]) for p in j], 24), c, 1, INK, w)
        z = curve(P((0.9, 0.7), (0.4, 1.2), (-0.1, 0.9)), 10)
        _band(sh, z, np.linspace(0.26, 0.08, 10) * r, c, w * 0.8)
    else:
        sh.dot(head, 0.46 * r, c, 1, 1, 0, INK, w)
        if kind == 3:
            for m in (-1, 1):
                sh.fill(
                    [
                        head + e * complex(p[0], p[1])
                        for p in ((0.4 * m, 0.25), (0.42 * m, 0.85), (0.05 * m, 0.45))
                    ],
                    c,
                    1,
                    INK,
                    w,
                )
                for v in (-0.1, 0.1):
                    sh.line(
                        [head + e * complex(0.2 * m, -0.1), head + e * complex(0.85 * m, -0.1 + v)],
                        3,
                        INK,
                    )
        sh.dot(head + 0.42 * e * way - 0.05j * r, 0.09 * r, LEAD, 1, 1, 0, INK, 2)
    sh.dot(head + e * complex(0.1 * way, 0.16), 0.17 * r, VELLUM, 1, 1, 0, INK, 3)
    sh.dot(head + e * complex(0.16 * way, 0.16), 0.07 * r, INK)


# where they run, when they hatch and from which sign, what they are, their colour, size and haste
VERMIN = [
    (
        ("back", "stone", "stone", "water", "air")[k % 5],
        CUTS[k * 9 // 40],
        k * 9 // 40,
        (0, 2, 3, 4, 1)[k % 5] if k % 10 < 5 else (3, 0, 2, 4, 1)[k % 5],
        (LEAD, GREEN, BLUE, PLUM, GOLD)[(k * 2 + k // 5) % 5],
        26 + 6 * (k * 7 % 5),
        (120 + 61 * (k * 5 % 7)) * (-1) ** (k // 2),
        k,
    )
    for k in range(40)
]


def _vermin(sh, v, t, x, crown):
    """Out of the sign, onto its lane, and round and round; when i j becomes j i they all turn back."""
    lane, when, sign, kind, c, r, speed, k = v
    since = t - when
    if since < 0:
        return
    gone = speed * (since if t < BACK or when > BACK else (BACK - when) - (t - BACK) * 1.25)
    way = np.sign(speed) * (1 if t < BACK or when > BACK else -1)
    birth = 132 + 88 * sign
    at = (birth + gone + 80) % (W + 160) - 80
    hop = abs(np.sin(6.5 * t + k))
    top = np.interp(at, x, crown)
    if lane == "back":
        q = at + 1j * (top + 30 + 42 * hop)
    elif lane == "stone":
        under = 172 * np.sqrt(max(0.0, 1 - ((at - 540) / 384) ** 2)) if abs(at - 540) < 384 else 0
        q = at + 1j * (max(28 + 75 * (k % 3), under + 42) + 26 * hop)
    elif lane == "water":
        at = 540 + 235 * np.sin(speed / 250 * since * (1 if t < BACK else -1) + k)
        way = np.sign(np.cos(speed / 250 * since * (1 if t < BACK else -1) + k) * speed) * (
            1 if t < BACK else -1
        )
        q = at + 1j * (22 + 22 * (k % 3) + 120 * max(0.0, np.sin(2.2 * t + k)) ** 6)
    else:
        q = at + 1j * (905 + 60 * np.sin(2.3 * t + k))
    u = min(1.0, since / 0.7)
    egg = birth + 1j * (np.interp(birth, x, crown) - 70)
    if u < 1:
        q = egg + (q - egg) * u + 150j * u * (1 - u)
    _creature(sh, q, r * (0.35 + 0.65 * u), way, kind, c, t, k)


def _hamilton(sh, c, r, turn, t, look, jolt):
    """An evangelist of the scribes: the face of one line, the eyes of an owl, whiskers of spirals."""
    e = r * np.exp(1j * turn)
    P = lambda *v: [c + e * complex(*p) for p in v]
    skin = col("#f3d3b3")
    robe = P(
        (-0.5, -0.9),
        (0.5, -0.9),
        (1.35, -1.25),
        (1.75, -2.1),
        (1.8, -3.1),
        (-1.8, -3.1),
        (-1.75, -2.1),
        (-1.35, -1.25),
    )
    sh.fill(loop(robe, 70), PLUM, 1, INK, 9)
    for k, tint in enumerate((GREEN, GOLD, LEAD, BLUE, GOLD)):  # folds, one within another
        for m in (-1, 1):
            z = curve(
                P(
                    ((0.30 + 0.27 * k) * m, -0.98 - 0.10 * k),
                    ((0.42 + 0.27 * k) * m, -1.6),
                    ((0.12 + 0.26 * k) * m, -2.6),
                ),
                16,
            )
            _band(sh, z, 13, tint, 4)
    halo = c + 0.12j * e + e * 1.62 * np.exp(1j * np.linspace(0, 2 * np.pi, 90))
    sh.fill(halo, GOLD, 1, INK, 9)
    sh.fill(c + 0.12j * e + 0.90 * (halo - c - 0.12j * e), GREEN, 1, INK, 5)
    for k in range(20):  # the beading of the nimbus
        sh.dot(
            c + 0.12j * e + 1.33 * e * np.exp(1j * (k * np.pi / 10 + 0.3 * t)),
            10,
            GOLD if k % 2 else LEAD,
            1,
            1,
            0,
            INK,
            3,
        )
    _dots(sh, c + 0.12j * e + 1.08 * (halo[:-1] - c - 0.12j * e), 17)
    for m in (-1, 1):  # ears and whiskers
        sh.fill(
            loop(P((0.78 * m, 0.30), (1.08 * m, 0.34), (1.02 * m, -0.14), (0.78 * m, -0.18)), 20),
            skin,
            1,
            INK,
            6,
        )
        for k, (x, y, w) in enumerate(
            ((0.98, 0.62, 0.24), (1.10, 0.22, 0.25), (1.06, -0.22, 0.25), (0.92, -0.62, 0.24))
        ):
            o = P((x * m, y))[0] + jolt * 5 * np.exp(1j * (9 * t + k))
            sh.dot(o, w * r + 5, INK), sh.dot(o, w * r, GOLD)
            v = np.linspace(0, 8.5, 36)
            sh.line(o + e * w * 0.105 * v * np.exp(1j * m * (v + 0.7 * np.sin(2 * t + k))), 5, INK)
    face = P(
        (0, 1.28),
        (0.55, 1.12),
        (0.82, 0.62),
        (0.80, 0.0),
        (0.62, -0.60),
        (0.26, -0.98),
        (-0.26, -0.98),
        (-0.62, -0.60),
        (-0.80, 0.0),
        (-0.82, 0.62),
        (-0.55, 1.12),
    )
    sh.fill(loop(face, 70), skin, 1, INK, 8)
    for k in range(3):  # a great brow, ruled by the scribe
        z = curve(
            P(
                (-0.40 + 0.05 * k, 0.74 + 0.13 * k),
                (0, 0.80 + 0.13 * k),
                (0.40 - 0.05 * k, 0.74 + 0.13 * k),
            ),
            12,
        )
        sh.line(z, 4, LEAD, 0.8)
    up = 0.06 * np.sin(2.3 * t) + 0.10 * jolt
    for m in (-1, 1):
        o = P((0.37 * m, 0.24))[0]
        x = np.linspace(-1, 1, 18)
        lid = lambda a, h: np.concatenate(
            [o + a * e * (x + h * 1j * (1 - x**2)), o + a * e * (x[::-1] - h * 1j * (1 - x**2))]
        )
        sh.fill(lid(0.33, 0.72), GOLD, 1, INK, 5)
        sh.fill(lid(0.25, 0.70), VELLUM, 1, INK, 4)
        p = o + 0.09 * r * look
        sh.dot(p, 0.115 * r, GREEN, 1, 1, 0, INK, 3), sh.dot(p, 0.055 * r, INK)
        for k in range(3):  # the cheek is a triskele
            v = np.linspace(0, 4.2, 18)
            sh.line(
                P((0.50 * m, -0.27))[0] + e * 0.032 * v * np.exp(1j * m * (v + 2.1 * k + t)),
                4,
                LEAD,
            )
    # brow, nose and nostrils are one stroke of the pen
    v = np.linspace(0, 6.0, 26)[::-1]
    curl = lambda m: np.array(P((0.13 * m, -0.24))) + e * 0.021 * v * np.exp(1j * m * (v - 1.2))
    left = curve(
        P((-0.70, 0.52 + up), (-0.36, 0.66 + up), (-0.10, 0.46), (-0.08, 0.05), (-0.17, -0.20)), 30
    )
    right = curve(
        P((0.70, 0.52 + up), (0.36, 0.66 + up), (0.10, 0.46), (0.08, 0.05), (0.17, -0.20)), 30
    )
    for z, m in ((left, -1), (right, 1)):
        sh.tape(z, np.linspace(17, 7, 30), INK)
        sh.line(curl(m), 5, INK)
    grin = 0.05 + 0.10 * jolt
    sh.line(curve(P((-0.30, -0.52 + grin), (0, -0.60), (0.30, -0.52 + grin)), 12), 9, INK)
    sh.line(curve(P((-0.26, -0.525 + grin), (0, -0.60), (0.26, -0.525 + grin)), 12), 4, LEAD)
    sh.line(curve(P((-0.13, -0.74), (0, -0.78), (0.13, -0.74)), 8), 5, INK)


def _say(sh, q, words, t, size=34):
    half = 0.31 * size * len(words) + 34
    z = oval(q, half, 42, 0, True, 60)
    sh.fill(z, VELLUM, 1, INK, 7)
    sh.fill([q - 6 - 37j, q + 34 - 34j, q + 26 - 84j], VELLUM)
    sh.line([q - 6 - 39j, q + 26 - 84j, q + 34 - 37j], 6, INK)
    sh.text(words, q - 0.33j * size, size, INK, 1, 0, "DejaVu Serif")


def paint(sh, st, f, t):
    s = st.s
    # lamps
    for joints, up, _ in bobs(st, f):
        sh.line(helix(joints[0], joints[1], 5, 9), 6, INK)
        sh.line(joints[1:], 7, INK)
        q = joints[-1]
        sh.dot(q, 47, INK), sh.dot(q, 41, GOLD)
        for k in range(3):
            v = np.linspace(0, 7.5, 40)
            sh.line(q + 4.2 * v * np.exp(1j * (v + 2.1 * k + 0.8 * t)), 5, (LEAD, GREEN, INK)[k])
    # the ring of beasts
    turn = 0.42 * t if t < BACK else 0.42 * BACK - 0.55 * (t - BACK)
    wild = float(np.clip((t - CUTS[-1]) / 0.8, 0, 1))  # with the last sign they all go mad
    turn = -turn + 2.2 * wild * max(0.0, t - CUTS[-1])  # i, j, k run clockwise
    back = t > BACK
    ring = st.Z(st.node[s.ring, f])
    r = abs(ring - HUB)
    th = 2 * np.pi * np.arange(len(ring)) / len(ring)
    halo = HUB + 250 * np.exp(1j * np.linspace(0, 2 * np.pi, 120))
    sh.fill(halo, GOLD, 0.42)
    _dots(sh, halo[:-1], 20)
    bodies = []
    for k in range(3):
        u = np.linspace(0, 1, 90)
        a = turn - 2 * np.pi * k / 3 - (u * 2.32 - 0.1)
        w = np.interp((a % (2 * np.pi)), np.append(th, 2 * np.pi), np.append(r, r[0]))
        w = w + wild * (26 + 34 * np.sin(9 * t + 5 * a))
        z = HUB + (w + 26 * np.sin(np.pi * 2.5 * u + 0.8) * np.sin(np.pi * u)) * np.exp(1j * a)
        bodies.append(z)
    names, tints = "ijk", (LEAD, GREEN, BLUE)
    for k in range(3):
        _beast(sh, bodies[k], names[k], tints[k], back, t, k)
    k = int(t / 1.25) % 3
    a, b, c = names[k], names[(k + 1) % 3], names[(k + 2) % 3]
    sh.dot(HUB, 96, INK), sh.dot(HUB, 89, VELLUM), sh.ring(HUB, 80, 5, GOLD)
    words = f"{b}{a} = −{c}" if back else f"{a}{b} = {c}"
    flash = np.exp(-5 * (t / 1.25 % 1))
    sh.text(
        words,
        HUB - 17j,
        (35 if back else 44) + 6 * flash,
        LEAD if back else INK,
        1,
        0,
        "DejaVu Serif",
    )
    x = np.linspace(-20, W + 20, 80)
    crown = 385 + 20 * np.cos((x - 540) / 540 * 1.4)
    at = np.array([92, 178, 262, 348, 432, 518, 630, 742, 838]) + 40
    done = int(np.sum(t >= CUTS))
    now = min(done, len(SIGNS) - 1)
    tip = at[now] + 1j * (np.interp(at[now], x, crown) - 66) if done < len(SIGNS) else None
    # she waits
    w = st.Z(st.node[s.wife, f]) + 46j
    _wife(sh, w, t, float(np.clip(t / 8, 0, 1)))
    for a, b, words in (
        (2.0, 4.0, "William?"),
        (6.0, 8.2, "We are late."),
        (12.2, 14.6, "Is that all?"),
    ):
        if a < t < b:
            _say(sh, w + (-45 if len(words) > 10 else 0) + 176j, words, t)

    h = st.Z(st.node[s.hero, f])
    d = (tip - h) if tip is not None else 200 + 40j
    for v in VERMIN:
        if v[0] == "back":
            _vermin(sh, v, t, x, crown)
    jolt = float(sum(np.exp(-5 * (t - v)) for v in CUTS if t > v))
    _hamilton(
        sh, h + 34j, 104, _tilt(st, s.hero, f) + 0.04 * np.sin(3 * t), t, d / (abs(d) + 60), jolt
    )
    if t > 4.2:  # one of them has found his whiskers
        q = h + 176 + 62j + 9 * np.sin(13 * t)
        _creature(sh, q, 30, -1, 0, BLUE, t, 3)
    # Broom Bridge
    arch = (
        540
        + 330 * np.cos(np.linspace(0, np.pi, 50))
        + 1j * (-60 + 175 * np.sin(np.linspace(0, np.pi, 50)))
    )
    body = np.concatenate([x + 1j * crown, [W + 20 - 20j], arch, [-20 - 20j]])
    sh.fill(body, col("#cdbb93"), 1, INK, 9)
    for k in range(17):  # the stones of the arch
        a = np.pi * k / 16
        z = [540 + p * np.cos(a) + 1j * (-60 + v * np.sin(a)) for p, v in ((334, 178), (384, 226))]
        sh.line(z, 6, INK)
    sh.line(
        540
        + 384 * np.cos(np.linspace(0, np.pi, 50))
        + 1j * (-60 + 226 * np.sin(np.linspace(0, np.pi, 50))),
        6,
        INK,
    )
    sh.line(x + 1j * (crown + 9), 26, INK), sh.line(x + 1j * (crown + 9), 14, GREEN)
    for k in range(15):
        sh.dot(36 + 72 * k + 1j * (np.interp(36 + 72 * k, x, crown) + 9), 6, GOLD)
    # and what he cuts into it
    for word, when, q in zip(SIGNS, CUTS, at):
        if t < when:
            break
        y = np.interp(q, x, crown) - 88
        since = t - when
        jump = 26 * np.exp(-6 * since) * np.cos(18 * since)
        gilt = t > CUTS[-1] + 0.8
        y += 7 * np.sin(9 * t + q / 40) * min(1.0, since) * (1 + 1.6 * wild)
        sh.text(word, q + 3 + 1j * (y - 4), 74 + jump, VELLUM, 1, 0, "DejaVu Serif")
        sh.text(word, q + 1j * y, 74 + jump, LEAD if gilt else INK, 1, 0, "DejaVu Serif")
    for v in VERMIN:
        if v[0] != "back":
            _vermin(sh, v, t, x, crown)
    if tip is not None:  # the penknife, and chips of stone
        p = tip + 13 * np.sin(17 * t) + 9j * np.cos(23 * t)
        knife = p + np.array([0, -20 + 52j, -34 + 66j, -14 + 18j])
        hand = p - 30 + 66j
        arm = helix(h + 118 - 70j, hand, 9, 17)  # it has to reach
        sh.line(arm, 17, INK), sh.line(arm, 8, GOLD)
        sh.fill(knife, col("#dfe3e0"), 1, INK, 5)
        sh.dot(hand, 24, col("#f3d3b3"), 1, 1, 0, INK, 6)
        for k in range(7):
            v = (t * 1.7 + 0.143 * k) % 1
            q = tip + (120 * v * np.cos(2.2 * k) + 1j * (150 * v - 230 * v * v))
            sh.fill(
                q + 10 * np.exp(1j * (7 * t + k)) * np.array([1, 1j, -0.8, -0.6j]),
                VELLUM,
                1,
                INK,
                3,
            )
    # the frame
    for a, b, n in (
        (30 + 34j, 30 + 1046j, 15),
        (1050 + 34j, 1050 + 1046j, 15),
        (62 + 1050j, 1018 + 1050j, 15),
    ):
        z = np.array([a, b])
        sh.line(z, 62, INK), sh.line(z, 50, GOLD * 0.96)
        _plait(sh, a, b, n, 12, 9, LEAD, GREEN, t)
    for q in (30 + 1050j, 1050 + 1050j):
        sh.fill(q + 42 * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), PLUM, 1, INK, 7)
        v = np.linspace(0, 9, 50)
        for m in (0, np.pi):
            sh.line(q + 3.6 * v * np.exp(1j * (v + m + 0.9 * t)), 5, GOLD)


def finish():
    worn = np.clip(noise(8, 1.5, 11) - 1.6, 0, 1).astype(np.float32)[..., None] * 0.45
    k = (1 + 0.03 * noise(6, 0.8) + 0.03 * noise(7, 60)).astype(np.float32)[..., None]

    def done(im):
        v = im.astype(np.float32) / 255 * k
        return _byte(v + (VELLUM.astype(np.float32) - v) * worn)

    return done
