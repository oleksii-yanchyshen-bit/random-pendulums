"""Every morning his cat follows him into the bathroom and looks. Who is looking at whom, and who am I then?
He was serious about that shame. The cat also corrects his spelling: an "a" for an "e", which nobody can
hear; after that no letter knows its place, the tub is at sea, and the two of them come out of it mixed.
He is drawn with the same line as the cat, and with three rubber stamps, as Steinberg drew."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, oval, _blur, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

PEN, PAPER = col("#1a1a1f"), col("#fbf8ef")
RED, BLUE, MINT, SKIN = col("#c23a35"), col("#2d4a9a"), col("#9fc4b8"), col("#e9b48c")
RIM = 420
SWAP = 10.6  # the two change places
WORD = "différ_nce"
STEP = np.cumsum([0, 52, 40, 30, 30, 46, 46, 52, 56, 50])  # where the letters stand
MORE = (
    (3.6, 300 + 770j, 128, 1),
    (4.5, 985 + 640j, 118, -1),
    (5.3, 560 + 815j, 108, 1),
    (6.1, 455 + 40j, 200, 1),
)  # and more of them


def motion(rng):
    s = Scene(g=8.0, d=0.006, half=5.4)
    s.foam = []
    xs = np.linspace(-3.6, 3.7, 15)
    for i, x in enumerate(xs):
        q = s.node((x, -0.95 + 0.25 * np.sin(2.1 * i)), 0.2, 0.25)
        _home(s, q, 1.9)
        s.vel[q] = (rng.uniform(-1.5, 1.5), rng.uniform(1.6, 3.2) * rng.choice((-1, 1)))
        s.foam.append(q)
    for a, b in zip(s.foam, s.foam[1:]):
        s.edge(a, b, 5, "hide")
    s.hero = s.node((-1.9, 0.5), 0.4, 1.5)
    _home(s, s.hero, 9)
    s.vel[s.hero] = (rng.uniform(1.6, 2.4) * rng.choice((-1, 1)), 1.4)
    s.tail = s.node((3.55, -1.15), 0.1)  # the cat's tail is a double pendulum
    s.drive[s.tail] = _sway(rng, 0.10, 0.05, 0.6, 1.0)
    s.pendulum(s.tail, 0.80, rng.uniform(1.4, 2.4) * rng.choice((-1, 1)), (0.12, 0.16), 3)
    s.hook = s.node((-4.35, 4.9), 0.1)
    s.drive[s.hook] = ((0, 0), (1, 1), (0, 0))
    s.wrist = s.node((-4.2, 3.5), 0.1, 0.4)
    s.edge(s.hook, s.wrist, 20, "coil")
    _home(s, s.wrist, 1.2)
    s.vel[s.wrist] = (2.4, rng.uniform(1.6, 2.4))
    s.pendulum(s.wrist, 0.75, rng.uniform(1.7, 2.6) * rng.choice((-1, 1)), (0.12, 0.3), 4)
    s.word = []  # every letter hangs by a spring, and on its neighbours
    for i, x in enumerate(STEP):
        x = (x + 316 - 540) / 100
        rail = s.node((x, 5.0), 0.1)
        s.drive[rail] = ((0, 0), (1, 1), (0, 0))
        q = s.node((x, 3.55), 0.1, 0.22)
        s.edge(rail, q, 9, "thread")
        _home(s, q, 1.4)
        s.vel[q] = (rng.uniform(-0.5, 0.5), rng.uniform(-1.6, 1.6))
        s.word.append(q)
    for a, b in zip(s.word, s.word[1:]):
        s.edge(a, b, 4, "hide")
    s.boat = s.node((0.0, -3.0), 0.5, 3.0)  # the tub itself
    _home(s, s.boat, 13)
    s.vel[s.boat] = (rng.uniform(1.6, 2.2) * rng.choice((-1, 1)), 1.2)
    return s


def ground(st):
    sh = Sheet(_byte(PAPER * (1 + 0.012 * noise(3, 0.8) + 0.008 * noise(4, 30))[..., None]))
    wash = Sheet(255)
    for k in range(6):  # tiles, only hinted at
        for i in range(12):
            if (i * 5 + k * 3) % 7 < 3:
                q = 90 * i + 1j * (440 + 90 * k)
                wash.fill([q + 4 + 4j, q + 86 + 4j, q + 86 + 86j, q + 4 + 86j], MINT, 0.5)
    w = _blur3(wash.image / 255, 3)
    sh.im[..., :3] = _byte(sh.image / 255 * w)
    st.rough = np.clip(0.72 + 0.5 * noise(7, 1.1), 0.15, 1).astype(np.float32)
    return sh.image


def _blur3(im, s):
    return np.stack([_blur(im[..., i].astype(np.float32), s) for i in range(3)], -1)


def _pen(sh, z, w=4.0, c=PEN, part=1.0, seed=0):
    """An even pen line that trembles a little; ``part`` of it has been drawn so far."""
    z = np.asarray(z, complex)
    n = max(2, int(len(z) * part))
    r = np.random.default_rng(seed)
    k = np.arange(len(z))
    shake = sum(np.sin(k * f + r.uniform(0, 6)) for f in (0.9, 0.37, 0.21))
    d = np.gradient(z)
    z = z + 0.55 * shake * 1j * d / (abs(d) + 1e-6)
    sh.line(z[:n], w, c)
    return z[n - 1]


def _cat(q, h):
    """The whole animal in one line, from the tip of its paw round to its back."""
    P = [
        (0.62, 0),
        (0.70, 0.22),
        (0.62, 0.55),
        (0.42, 0.86),
        (0.36, 1.00),
        (0.47, 1.18),
        (0.45, 1.36),
    ]
    P += [(0.46, 1.62), (0.27, 1.49), (0.04, 1.49), (-0.15, 1.62), (-0.17, 1.34), (-0.18, 1.14)]
    P += [(-0.06, 0.98), (-0.10, 0.74), (-0.16, 0.42), (-0.16, 0.05), (-0.02, 0.0), (0.04, 0.12)]
    P += [(0.08, 0.38), (0.12, 0.10), (0.20, 0.0), (0.34, 0.02)]
    return curve([q + h * complex(*p) for p in P], 260)


def _look_cat(sh, q, h, stare, gaze, t):
    c = q + h * (0.14 + 1.24j)
    blink = 0.1 if (t % 3.7) < 0.12 else 1.0
    for m in (-1, 1):
        e = c + h * 0.145 * m
        sh.dot(e, 0.098 * h, col("#cfe08a"), 1, 0.92 * blink, 0, PEN, 4)
        if blink > 0.5:
            sh.dot(e + 0.03 * h * gaze, (0.030 + 0.036 * stare) * h, PEN, 1, 1.25)
    n = c - 0.13j * h
    sh.fill([n - 8 + 4j, n + 8 + 4j, n - 7j], RED)
    for m in (-1, 1):
        _pen(sh, curve([n - 7j, n + 9 * m - 17j, n + 24 * m - 10j], 12), 3)
        for k in range(3):
            a = n + 34 * m - 4j
            sh.line([a, a + 78 * m + 1j * (16 - 14 * k + 3 * np.sin(6 * t + k))], 1.8, PEN)


def _stamp(st, sh, q, r, words, small, c, rot, a):
    """A round office stamp, unevenly inked."""
    lay = Sheet(0)
    for rr, w in ((r, 6), (0.70 * r, 3)):
        lay.ring(q, rr, w, np.ones(3))
    n = len(words)
    for k, ch in enumerate(words):
        if ch == " ":
            continue
        u = rot + np.pi / 2 - (k - (n - 1) / 2) * 0.235
        lay.text(ch, q + 0.765 * r * np.exp(1j * u), 0.20 * r, np.ones(3), 1, u - np.pi / 2)
    for k, s in enumerate(small):
        e = np.exp(1j * rot)
        lay.text(s, q + e * 1j * r * (0.10 - 0.34 * k), 0.24 * r, np.ones(3), 1, rot)
    m = lay.im[..., 0].astype(np.float32) / 255 * st.rough * a
    im = sh.im[..., :3].astype(np.float32) / 255
    sh.im[..., :3] = _byte(im * (1 - m[..., None] * (1 - c)))


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _head(sh, c, r, rot, t, look, shame, cat=0.0):
    """The philosopher, by the hand that drew the cat."""
    e = np.exp(1j * rot)
    X = lambda x, y: c + r * e * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    f = 0.03 * np.sin(5 * t)
    face = curve(
        P(
            (-0.60, 0.42),
            (-0.64, 0.05),
            (-0.60, -0.30),
            (-0.44, -0.72),
            (-0.16, -0.98),
            (0.12, -1.0),
            (0.38, -0.78),
            (0.56, -0.34),
            (0.62, 0.05),
            (0.60, 0.44),
        ),
        80,
    )
    mane = curve(
        P(
            (-0.60, -0.10),
            (-0.80, -0.02),
            (-0.90, 0.30),
            (-0.98 - f, 0.66),
            (-0.90, 1.00),
            (-0.60, 1.30 + f),
            (-0.16, 1.44),
            (0.10, 1.36),
            (0.42, 1.54 + f),
            (0.84, 1.34),
            (1.06 + f, 0.94),
            (1.00, 0.52),
            (1.10 + f, 0.22),
            (0.84, 0.04),
            (0.61, -0.10),
        ),
        190,
    )
    sh.fill(np.concatenate([mane, face[::-1]]), PAPER)
    sh.fill(face, PAPER)
    sh.glow(
        oval(c + e * r * (0.07 - 0.12j), 0.52 * r, 0.80 * r, rot), SKIN, 8, 0.8
    )  # colour misses the line
    for m in (-1, 1):
        sh.glow(oval(X(0.36 * m, -0.30), 0.22 * r, 0.16 * r), RED, 7, 0.85 * shame)
    if cat > 0:
        for m in (-1, 1):
            ear = P((0.30 * m, 1.12), (0.62 * m, 1.12 + 0.72 * cat), (0.84 * m, 0.86))
            sh.fill(ear, PAPER)
            _pen(
                sh,
                np.concatenate([np.linspace(ear[0], ear[1], 14), np.linspace(ear[1], ear[2], 14)]),
                5,
                seed=m + 4,
            )
    _pen(sh, face, 5, seed=1)
    _pen(sh, mane, 5, seed=2)
    for k, z in enumerate(
        (
            P((-0.60, 0.40), (-0.50, 0.84), (-0.10, 1.10), (0.36, 1.18), (0.74, 1.02)),
            P((-0.34, 0.82), (0.10, 0.96), (0.52, 0.86), (0.80, 0.58)),
            P((0.60, 0.42), (0.40, 0.72), (0.0, 0.84), (-0.30, 0.78)),
            P((-0.72, 0.30), (-0.78, 0.72), (-0.50, 1.08), (-0.10, 1.26)),
            P((0.74, 0.20), (0.86, 0.50), (0.88, 0.86), (0.60, 1.20)),
        )
    ):
        _pen(sh, curve(z, 24), 3.5, seed=20 + k)
    for m in (-1, 1):
        brow = curve(P((0.10 * m, 0.17), (0.28 * m, 0.27), (0.50 * m, 0.15)), 14)
        sh.tape(brow, 0.115 * r * np.sin(np.linspace(0.5, 2.7, 14)), PEN)
        q = X(0.28 * m, 0.0)
        shut = (t % 2.9) < 0.12
        sh.dot(q, 0.125 * r, PAPER, 1, 0.1 if shut else 0.72, rot, PEN, 4)
        if not shut:
            sh.dot(q + 0.05 * r * look, 0.055 * r, PEN)
        _pen(sh, curve(P((0.16 * m, -0.15), (0.29 * m, -0.19), (0.42 * m, -0.13)), 12), 2.5, seed=8)
    _pen(
        sh,
        curve(P((0.06, 0.10), (0.02, -0.18), (0.17, -0.38), (0.04, -0.46), (-0.08, -0.41)), 26),
        5,
        seed=5,
    )
    _pen(sh, curve(P((-0.20, -0.66), (0.0, -0.63 - 0.05 * shame), (0.23, -0.67)), 18), 5, seed=6)
    _pen(sh, curve(P((-0.06, -0.78), (0.07, -0.78)), 6), 3, seed=7)
    _pen(sh, P((0.02, -0.88), (0.03, -0.95)), 3)
    if cat > 0:
        for m in (-1, 1):
            for k in range(3):
                a = X(0.30 * m, -0.50 - 0.05 * k)
                sh.line(
                    [
                        a,
                        a
                        + e
                        * r
                        * cat
                        * complex(0.75 * m, 0.16 - 0.14 * k + 0.04 * np.sin(7 * t + k)),
                    ],
                    2.5,
                    PEN,
                )


def _bubble(sh, q, r, k, t):
    sh.dot(q, r, PAPER, 0.96)
    _pen(sh, oval(q, r, r, 0.7 * k, True), 3.0, seed=k)
    sh.line(q + 0.66 * r * np.exp(1j * np.linspace(1.9, 2.8, 8)), 3, BLUE, 0.5)


def _duck(sh, q, r, rot, t):
    X = lambda x, y: q + r * np.exp(1j * rot) * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    z = loop(
        P(
            (-1.1, 0.35),
            (-0.4, 0.05),
            (0.2, 0.2),
            (0.15, 0.9),
            (0.6, 1.15),
            (0.95, 0.75),
            (0.8, 0.2),
            (0.6, -0.5),
            (-0.6, -0.5),
        ),
        60,
    )
    sh.fill(z, col("#f3d35a"), 0.9)
    _pen(sh, np.append(z, z[0]), 4, seed=3)
    _pen(sh, P((0.9, 0.85), (1.35, 0.7), (0.92, 0.6)), 4, RED)
    sh.dot(X(0.62, 0.82), 0.09 * r, PEN)


def _pipe(sh, q, r, rot):
    X = lambda x, y: q + r * np.exp(1j * rot) * complex(x, y)
    z = [
        X(*p)
        for p in (
            (-0.9, 0.5),
            (-0.95, -0.3),
            (-0.4, -0.45),
            (-0.2, 0.0),
            (1.2, 0.35),
            (1.2, 0.55),
            (-0.3, 0.3),
            (-0.3, 0.5),
            (-0.9, 0.5),
        )
    ]
    sh.fill(z, SKIN)
    _pen(sh, np.concatenate([np.linspace(a, b, 8) for a, b in zip(z, z[1:])]), 4)


def _mirror(sh, st, f, t, wild):
    box = [262 + 812j, 850 + 812j, 850 + 1016j, 262 + 1016j]
    turn = np.exp(0.05j * wild * np.sin(3.1 * t))
    mid = 556 + 914j
    box = [mid + turn * (z - mid) for z in box]
    sh.fill(box, col("#e4ecea"))
    for d in (1.0, 1.06):
        z = [mid + d * (q - mid) for q in box]
        _pen(
            sh,
            np.concatenate([np.linspace(a, b, 40) for a, b in zip(z, z[1:] + z[:1])]),
            4,
            seed=int(90 * d),
        )
    return mid, turn


def _letters(sh, st, f, t, swapped, wild):
    s, at = st.s, None
    for k, ch in enumerate(WORD):
        n = s.word[k]
        z, rest = st.Z(st.node[n, f]), st.Z(st.node[n, 0])
        d = z - rest
        # they get loose one after the other; the later ones go swimming
        free = wild * (0.4 + 0.6 * ((k * 3) % 4) / 3)
        far = 1j * (-430 * np.clip(free * np.sin(0.9 * (t - 7.4) + 0.8 * k), 0, 1)) * (k != 6)
        q = rest + d * (0.10 + 1.5 * wild) + far - 26j
        rot = wild * (0.02 * d.real + (0.8 * np.sin(1.7 * t + 2 * k) if far else 0.2))
        size = 82 + 26 * wild * np.sin(2.3 * t + k)
        if wild > 0.02 and k != 6:
            _pen(sh, helix(st.Z(st.node[n, 0]) + 145j, q + 62j, 7, 9), 2.2, seed=k)
        if ch == "_":
            at = q
            sh.text(
                "e",
                q + 30j * swapped,
                82 - 26 * swapped,
                BLUE,
                1 - 0.35 * swapped,
                0,
                "DejaVu Serif",
            )
            if swapped > 0:
                sh.text(
                    "a",
                    q - 16j,
                    1 + swapped * (92 + 30 * np.exp(-3 * max(0, t - 7.0)) * np.sin(15 * t)),
                    RED,
                    1,
                    -0.06,
                    "DejaVu Serif",
                )
                for m in (-1, 1):  # crossed out, but one can still read it
                    a, b = -19 + 1j * (18 - 19 * m), 19 + 1j * (18 + 19 * m)
                    _pen(sh, np.linspace(q + 30j + a, q + 30j + b, 12), 4, RED)
        else:
            sh.text(ch, q, size, BLUE, 1, rot, "DejaVu Serif")
    return at


def _more(sh, t, c, wild, cats):
    many = 1 - _ease((t - SWAP + 0.2) / 0.3)
    for j, (when, q, h, m) in enumerate(cats):
        part = _ease((t - when) / 0.7) * (many if j else 1)
        if part < 0.02:
            continue
        q = q + 14 * np.sin(2.1 * t + j) * wild + 18j * wild * abs(np.sin(3.3 * t + j))
        z = _cat(q, h)
        if part > 0.97:
            sh.fill(z, PAPER)
        end = _pen(sh, z, 4, part=part)
        if part < 0.97:
            sh.fill([end, end + 18 + 44j, end + 34 + 36j], PEN)
        else:
            _look_cat(sh, q, h, 0.8, (c - q) / abs(c - q), t + 0.7 * j)


def paint(sh, st, f, t):
    s = st.s
    new = t > SWAP + 0.5
    fade = np.clip(abs(t - SWAP - 0.5) / 0.5, 0, 1)  # both lines are pulled out and drawn again
    stare = _ease((t - 2.0) / 0.5)
    shame = _ease((t - 2.8) / 0.8)
    wild = _ease((t - 7.0) / 0.9)  # after the "a" nothing stays where it was
    swapped = _ease((t - 6.7) / 0.25)
    _mirror(sh, st, f, t, wild)
    at = _letters(sh, st, f, t, swapped, wild) if wild < 0.02 else st.Z(st.node[s.word[6], f])
    boat = st.Z(st.node[s.boat, f]) - st.Z(st.node[s.boat, 0])
    lean = (0.0008 + 0.0011 * wild) * boat.real + 0.10 * wild * np.sin(2.3 * t)
    pivot = 540 + 60j
    move = (
        lambda z: pivot
        + (np.asarray(z) - pivot) * np.exp(1j * lean)
        + 0.5 * boat.real * wild
        + 34j * wild * abs(np.sin(2.3 * t))
    )
    slope = lambda x: (np.asarray(x) - 540) * lean
    # the shower: a spring and a double pendulum, and it is on
    a, b = st.Z(st.node[s.hook, f]), st.Z(st.node[s.wrist, f])
    _pen(sh, curve([-10 + 1060j, 60 + 1064j, a + 20j, a], 30), 9)
    _pen(sh, helix(a, b, 9, 17), 3.5)
    for joints, up, k in bobs(st, f):
        if k == 0:
            tail = joints
            continue
        _pen(sh, np.linspace(joints[0], joints[1], 10), 7)
        _pen(sh, np.linspace(joints[1], joints[2], 10), 7)
        X = lambda x, y: joints[-1] + 46 * up * (y - 1j * x)
        rose = [X(-0.35, 0.5), X(0.35, 0.5), X(1.0, -0.3), X(-1.0, -0.3), X(-0.35, 0.5)]
        sh.fill(rose, PAPER)
        _pen(sh, np.concatenate([np.linspace(p, q, 14) for p, q in zip(rose, rose[1:])]), 4)
        hist = st.J[st.pend[k]][:, max(0, f - 22) : f + 1]
        for j in range(hist.shape[1] - 1):  # drops remember where they were let go
            u = (hist.shape[1] - 1 - j) / 24
            tip, prev = st.Z(hist[2, j]), st.Z(hist[1, j])
            d = (tip - prev) / (abs(tip - prev) + 1e-6)
            for m in (-0.34, 0.0, 0.34):
                q = tip + 40 * d + d * np.exp(1j * m) * 620 * u - 520j * u * u
                if q.imag > RIM - 20:
                    sh.line([q, q - (d * 18 - 20j * u)], 3.5, BLUE, 0.75)
    tub = curve(
        [120 + RIM * 1j, 150 + 210j, 270 + 110j, 540 + 96j, 820 + 110j, 935 + 210j, 965 + RIM * 1j],
        120,
    )
    c = st.Z(st.node[s.hero, f])
    turn = 2 * _tilt(st, s.hero, f)
    cat_at = complex(move(730 + (RIM + 12) * 1j))
    # more and more of them look
    _more(sh, t, c, wild, MORE[:3])
    if not new:
        # behind the foam sits the philosopher
        c = complex(move(c)) + 40j - 1j * (46 * shame + 60 * wild * np.sin(2.6 * t) ** 2)
        eye = (cat_at + 160 + 320j - c) if stare > 0.3 else -1j
        if t > 4.0 and t < 6.4:  # he counts them
            eye = np.exp(1j * (1.2 + 1.5 * np.sin(5 * t)))
        if fade > 0.35:
            _head(sh, c, 128, turn, t, 0.9 * eye / abs(eye), shame * fade)
        else:
            _pen(sh, oval(c, 90, 128, 1.2, True, 80), 4, part=fade / 0.35)
    else:
        q = complex(move(330 + 1j * (RIM - 118))) + 18j * np.sin(3 * t)
        z = _cat(q, 270)
        if fade > 0.9:
            sh.fill(z, PAPER)
        _pen(sh, z, 5, part=fade)
        if fade > 0.9:  # the cat has got his hair and his eyebrows
            _look_cat(sh, q, 270, 0.2, 0.5 * np.exp(0.3j), t)
            H = lambda x, y: q + 270 * complex(x, y)
            g = 0.03 * np.sin(5 * t)
            wig = [
                (-0.24, 1.18),
                (-0.40, 1.34),
                (-0.30, 1.52 + g),
                (-0.34, 1.76),
                (-0.08, 1.74 - g),
                (0.10, 1.96),
                (0.28, 1.76 + g),
                (0.56, 1.84),
                (0.56, 1.58),
                (0.72, 1.40 - g),
                (0.50, 1.20),
            ]
            low = [(0.44, 1.44), (0.30, 1.50), (0.14, 1.46), (-0.02, 1.50), (-0.16, 1.42)]
            z = np.concatenate([curve([H(*p) for p in wig], 80), curve([H(*p) for p in low], 30)])
            sh.fill(z, PAPER)
            _pen(sh, np.append(z, z[0]), 4.5, seed=6)
            for m in (-1, 1):
                brow = curve(
                    [H(0.14 + 0.06 * m, 1.36), H(0.14 + 0.15 * m, 1.41), H(0.14 + 0.26 * m, 1.35)],
                    12,
                )
                sh.tape(brow, 15 * np.sin(np.linspace(0.5, 2.7, 12)), PEN)
    rim = [120 + (RIM - 3) * 1j, 965 + (RIM - 3) * 1j, 950 + 330j, 134 + 330j]
    sh.fill(move(tub), PAPER)
    sh.fill(move(rim), MINT, 0.35)
    for k, n in enumerate(s.foam):
        q = st.Z(st.node[n, f]) + 1j * 10 - 1j * float(slope(st.Z(st.node[n, f]).real)) * 1.6
        q = complex(move(q))
        if k in (1, 11):
            _duck(sh, q + 44j, 40, 0.5 * np.sin(3 * t + k), t)
        if k == 8:
            _pipe(sh, q + 40j, 34, 0.6 * np.sin(2.6 * t))
        _bubble(sh, q, 46 - 9 * (k % 3), k, t)
        _bubble(sh, q + (30 + 24j) * (1 if k % 2 else -1) - 26j, 26 - 4 * (k % 3), k + 40, t)
    body = np.concatenate([[120 + (RIM - 20) * 1j], tub[4:-4], [965 + (RIM - 20) * 1j]])
    sh.fill(move(body), PAPER)
    _pen(sh, move(tub), 5, seed=2)
    lip = curve(
        [
            88 + RIM * 1j,
            104 + (RIM - 26) * 1j,
            540 + (RIM - 24) * 1j,
            978 + (RIM - 26) * 1j,
            996 + RIM * 1j,
        ],
        90,
    )
    _pen(sh, move(lip), 5, seed=3)
    for x in (300, 780):  # lion's feet, which have started to walk
        kick = 26 * wild * np.sin(4.6 * t + x)
        foot = curve(
            [
                x - 30 + 112j,
                x - 44 + 70j + kick,
                x - 20 + 52j + kick,
                x + 26 + 52j + kick,
                x + 44 + 74j + kick,
                x + 30 + 110j,
            ],
            40,
        )
        _pen(sh, move(foot), 5, seed=x)
    # the water that went over the rim
    level = 52 + 120 * _ease((t - 7.6) / 4.5)
    x = np.linspace(-10, W + 10, 120)
    sea = x + 1j * (level + wild * (17 * np.sin(x / 52 + 4 * t) + 9 * np.sin(x / 23 - 6 * t)))
    if wild > 0.02:
        sh.fill([-10, *sea, W + 10], BLUE, 0.20)
        for k in range(9):  # splashes from both ends
            u = (1.1 * t + 0.37 * k) % 1
            m = -1 if k % 2 else 1
            q = (
                complex(move(540 + 440 * m + RIM * 1j))
                + m * 210 * u
                + 1j * (260 * u - 560 * u * u) * (0.6 + 0.1 * k)
            )
            _bubble(sh, q, 9 + 3 * (k % 4), k, t)
    _pen(sh, sea, 3.5, seed=9)
    _more(sh, t, c, wild, MORE[3:])
    # the one who looks
    if not new:
        part = _ease(t / 1.6) * fade
        reach = _ease((t - 6.0) / 0.5) * (1 - _ease((t - 7.0) / 0.5))
        z = _cat(cat_at, 262)
        if part > 0.97:
            sh.fill(z, PAPER)
        end = _pen(sh, z, 5, part=part)
        if part < 0.97:  # the pen itself
            sh.fill([end, end + 26 + 62j, end + 48 + 50j], PEN)
        else:
            shift = cat_at - (730 + (RIM + 12) * 1j)
            tz = curve([cat_at + 262 * 0.6 + 10j, *(tail + shift)], 40)
            _pen(sh, tz, 15)
            _pen(sh, tz, 6, PAPER)
            _look_cat(
                sh, cat_at, 262, stare, (c - cat_at) / abs(c - cat_at) if t > 1.9 else 0.4j, t
            )
            if reach > 0:  # a spring for an arm
                a = cat_at + 262 * (-0.08 + 0.80j)
                b = a + (at + 30 - 24j - a) * reach
                _pen(sh, helix(a, b, 9, 15), 4)
                sh.dot(b, 19, PAPER, edge=PEN, w=4)
                for m in (-1, 0, 1):
                    sh.line([b + 7 * m + 6j, b + 9 * m + 17j], 3, PEN)
    else:
        q = complex(move(742 + 1j * (RIM + 116))) + 10j * np.sin(4 * t)
        if fade > 0.35:
            _head(
                sh,
                q,
                126,
                0.16 * np.sin(2.3 * t),
                t,
                -0.95 + 0.05j,
                0.0,
                _ease((t - SWAP - 0.8) / 0.5),
            )
        else:
            _pen(sh, oval(q, 90, 125, 1.2, True, 80), 4, part=fade / 0.35)
        for m in (-1, 1):  # paws on the rim
            for j in range(4):
                z = complex(move(742 + m * 128 + 14 * (j - 1.5) + 1j * (RIM - 6)))
                sh.dot(z, 9, PAPER, 1, 1.6, 0, PEN, 3.5)
        if fade > 0.6:
            tz = curve([complex(move(866 + (RIM + 20) * 1j)), tail[0], tail[1], tail[2]], 40)
            _pen(sh, tz, 15)
            _pen(sh, tz, 6, PAPER)
    if wild >= 0.02:
        _letters(sh, st, f, t, swapped, wild)
    # one thinks something, and soon all of them do
    thoughts = (
        (2.6, 610 + 690j, 1),
        (3.9, 400 + 960j, 1),
        (4.8, 890 + 800j, 1),
        (5.5, 660 + 1000j, 1),
        (3.3, 150 + 700j, -1),
        (8.4, 640 + 730j, 1),
        (9.3, 330 + 760j, -1),
        (12.6, 560 + 730j, -1),
    )
    for start, q, m in thoughts:
        u = _ease((t - start) / 0.2) * (1 - _ease((t - start - 1.5) / 0.2))
        if u > 0.05:
            for g, r in ((1.0, 7), (0.55, 11)):
                sh.dot(q + m * 62 * g - 62j * g, r * u, PAPER, edge=PEN, w=3.5)
            sh.dot(q, 48 * u, PAPER, edge=PEN, w=4)
            sh.text("?", q - 24j * u, 68 * u, PEN, 1, 0.2 * np.sin(6 * t), "DejaVu Serif")
    _stamp(st, sh, 978 + 968j, 82, "EL BIAR", ("15 JUL", "1930"), BLUE, -0.12, 0.9)
    if t > 11.8:
        a = 1 + 0.5 * max(0, 1 - (t - 11.8) / 0.12)
        _stamp(
            st,
            sh,
            906 + 236j,
            104 * a,
            "SOUS RATURE",
            ("L'ANIMAL", "QUE DONC", "JE SUIS"),
            RED,
            0.2,
            0.85,
        )
