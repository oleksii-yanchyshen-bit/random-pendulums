"""The dancer Loie Fuller asked the Curies for a dress of radium. It was far too dear; so she came and danced for
them at home instead. The silk is a net of springs on two long sticks, and whatever Marie
touches goes on glowing to this day. Luminous paint in a dark room."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from artists import Sheet, bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

ROOM, DIM, GLOW, ICE = col("#070b12"), col("#2b3a48"), col("#6dffb0"), col("#c9fff0")
VIOLET, PINK, GOLD = col("#9a5cff"), col("#ff5fa8"), col("#ffc44d")
NX, NY = 9, 7
LAMPS = 5.6


def motion(rng):
    s, k = Scene(g=3.2, d=0.11, half=5.4), rng.uniform(0.9, 1.1)
    s.wing, beat, lag = [], rng.uniform(0.42, 0.5), rng.uniform(0, 6)
    for m in (-1, 1):
        rows = []
        for j in range(NY):
            row = []
            for i in range(NX):
                u, v = i / (NX - 1), j / (NY - 1)
                x = 1.35 + m * (0.18 + 3.5 * u * (1 - 0.12 * v))
                y = 2.35 + 0.8 * u - 4.9 * v * (1 - 0.30 * u)
                q = s.node((x, y), 0.1, 0.10)
                if j == 0:  # the stick
                    s.drive[q] = (
                        (0.45 * u, 1.45 * u),
                        (beat, beat),
                        (lag, lag + 1.2 + (0.5 if m > 0 else 0)),
                    )
                elif i:
                    s.edge(row[-1], q, 12 * k, "hide")
                if j:
                    s.edge(rows[-1][i], q, 14 * k, "hide")
                    if i:
                        s.edge(rows[-1][i - 1], q, 8 * k, "hide")
                row.append(q)
            rows.append(row)
        s.wing.append(rows)
    s.hero = s.node((-3.15, -2.55), 0.3, 1.2)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(0.7, 1.0) * rng.choice((-1, 1)), 0.5)
    for x in (-4.5, -3.0):  # flasks from the ceiling
        top = s.node((x, 5.45), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.03, 0.4, 0.8)
        s.pendulum(top, 0.6, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.2), 0)
    return s


def ground(st):
    im = np.ones((W, W, 3)) * ROOM * (1 + 0.10 * noise(3, 1.4))[..., None]
    sh = Sheet(_byte(im))
    for k in range(10):  # the shed: planks and a skylight
        sh.line([108 * k + 200j, 108 * k + 1080j], 2.5, DIM, 0.35)
    sh.line([200j, W + 200j], 4, DIM, 0.8)
    for k in range(6):
        sh.line([540 + 200j + 0, -400 + 390 * k + 0j], 2.5, DIM, 0.35)
    return sh.image


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.2:
        return col("#12332c")
    if g < 0.45:
        return col("#1f6b57")
    return col("#3fae86") if g < 0.66 else col("#9df5cf")


def _bubble(sh, q, w, h, tail, c):
    z = oval(q, w, h)
    sh.line([q - 24, tail, q + 24], 7, c)
    sh.fill(z, ROOM)
    sh.line(np.append(z, z[:2]), 7, c)
    sh.fill([q - 21 + 0j, q + 21 + 0j, q + (tail - q) * 0.55 + 9, q + (tail - q) * 0.55 - 9], ROOM)


def _dress(sh, q, r, c, rays):
    sh.fill(
        [
            q - 0.2 * r + 0.8j * r,
            q + 0.2 * r + 0.8j * r,
            q + 0.24 * r + 0.2j * r,
            q + 0.9 * r - 0.8j * r,
            q - 0.9 * r - 0.8j * r,
            q - 0.24 * r + 0.2j * r,
        ],
        c,
    )
    if rays:
        for a in np.linspace(0, 2 * np.pi, 11, endpoint=False):
            sh.line([q + 1.15 * r * np.exp(1j * a), q + 1.42 * r * np.exp(1j * a)], 6, c)


def _cat(sh, q, t, lit):
    c = DIM + (GLOW - DIM) * lit
    sh.fill(loop([q - 46, q - 40 + 60j, q + 66j, q + 38 + 40j, q + 48], 40), c)
    tail = curve([q + 40 + 8j, q + 92 + 16j, q + 100 + 1j * (62 + 14 * np.sin(3 * t))], 16)
    sh.line(tail, 15, c)
    h = q - 24 + 92j + 3 * np.sin(2.5 * t)
    sh.dot(h, 33, c)
    for m in (-1, 1):
        sh.fill([h + 29 * m + 6j, h + 26 * m + 48j, h + 4 * m + 28j], c)
        sh.dot(h + 12 * m + 5j, 8, ROOM)
        sh.dot(h + 12 * m + 5j + 3 * np.exp(1j * (0.6 + 0.5 * np.sin(t))), 3.4, ICE)
        for a in (-0.25, 0.1):
            sh.line([h + 14 * m - 9j, h + 52 * m + 1j * (-9 + 60 * a)], 2.5, c)


def _paw(sh, q, a, k):
    sh.dot(q, 11, GLOW, a)
    for d in (-11, 0, 11):
        sh.dot(q + d + 1j * (15 - abs(d) * 0.3), 5, GLOW, a)


def _hand(sh, q, a, rot=0.0, r=1.0):
    e = r * np.exp(1j * rot)
    sh.dot(q, 19 * r, GLOW, a)
    for k in range(4):
        sh.line([q, q + 44 * e * np.exp(1j * (np.pi / 2 + 0.30 * (k - 1.5)))], 10 * r, GLOW, a)
    sh.line([q, q + 36 * e * np.exp(1j * 0.35)], 11 * r, GLOW, a)


def _dancer(sh, st, f, t, lit):
    """Three lamps under a glass floor colour the silk, as she invented."""
    s = st.s
    body = 675 + 700j
    inks = np.array([VIOLET, PINK, GOLD, GLOW, ICE])
    for side, rows in enumerate(s.wing):
        G = st.Z(st.node[np.array(rows), f])
        cells = []
        for j in range(NY - 1):
            for i in range(NX - 1):
                z = np.array([G[j, i], G[j, i + 1], G[j + 1, i + 1], G[j + 1, i]])
                area = 0.5 * abs(np.sum(z.conj() * np.roll(z, -1)).imag)
                fold = np.clip(area / 2400.0, 0.12, 1.0)
                v = 0.55 * j + 0.35 * i + 0.8 * t + 1.3 * side
                k = int(v) % 5
                hue = inks[k] + (inks[(k + 1) % 5] - inks[k]) * (v % 1)
                c = DIM * (0.7 + 0.8 * fold) * (1 - lit) + hue * (0.28 + 0.72 * fold) * lit
                cells.append((z, c))
        for z, c in cells:
            sh.fill(z, c, 0.96, c, 2)
        for i in range(0, NX):
            sh.line(curve(G[:, i], 30), 3, ICE * (0.35 + 0.65 * lit), 0.35 + 0.35 * lit)
        hem = curve(G[-1], 60)
        sh.line(hem, 6, ICE * (0.4 + 0.6 * lit))
        sh.line(curve(G[0], 20), 9, GOLD * (0.5 + 0.5 * lit))
        sh.line(curve(G[:, -1], 30), 5, ICE * (0.4 + 0.6 * lit))
    skin = col("#8fa39f") * (1 - lit) + col("#ffe9d2") * lit
    robe = DIM * 1.2 * (1 - lit) + col("#b8327a") * lit
    sh.fill(
        loop(
            [
                body + 34 + 60j,
                body + 26,
                body + 46 - 190j,
                body + 92 - 440j,
                body - 92 - 440j,
                body - 46 - 190j,
                body - 26,
                body - 34 + 60j,
            ],
            60,
        ),
        robe,
    )
    for m in (-1, 1):
        g = st.Z(st.node[s.wing[(m + 1) // 2][0][3], f])
        sh.line(curve([body + 30 * m + 52j, (body + g) / 2 + 30j - 10j, g], 14), 21, skin)
        sh.dot(g, 14, skin)
        foot = body + 34 * m - 455j + 16j * abs(np.sin(4 * t + m))
        sh.line([body + 34 * m - 430j, foot], 19, skin)
        sh.line([foot, foot + 24 * m - 6j], 15, skin)
    h = body + 118j + 6 * np.sin(2.2 * t)
    sh.line([body + 50j, h], 24, skin)
    hair = col("#6b4a2f") * (0.7 + 0.5 * lit)
    sh.dot(h + 12j, 56, hair)
    sh.dot(h + 66j, 25, hair)
    sh.dot(h, 45, skin, 1, 1.1)
    sh.fill([h + 47 * np.exp(1j * a) for a in np.linspace(0.45, np.pi - 0.45, 20)], hair)
    for m in (-1, 1):
        e = h + 16 * m - 2j
        sh.line(e + 8 * np.exp(1j * np.linspace(0.2, np.pi - 0.2, 8)), 4.5, ROOM)
        sh.dot(h + 25 * m - 17j, 9, PINK, 0.6)
    sh.line(
        h - 16j + 13 * np.exp(1j * np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 10)), 5, col("#b02545")
    )
    return h


def paint(sh, st, f, t):
    s = st.s
    u = np.clip((t - LAMPS) / 1.0, 0, 1)
    lit = float(u * u * (3 - 2 * u)) * (0.92 + 0.08 * np.sin(3 * t))
    if LAMPS - 0.05 < t < LAMPS + 0.5:  # the lamps catch
        lit = lit * (0.5 + 0.5 * (int(14 * t) % 2)) + 0.12
    if lit > 0.02:
        for k, (x, c) in enumerate(((430, VIOLET), (675, GOLD), (930, PINK))):
            sh.fill([x - 26 + 170j, x + 26 + 170j, x + 190 + 1080j, x - 190 + 1080j], c, 0.13 * lit)
            sh.fill(oval(x + 168j, 48, 14), c, lit)
    head = _dancer(sh, st, f, t, lit)
    # what she has touched
    marks = np.clip(t / 0.4 - np.arange(9) * 2.6, 0, 1)
    for k, (q, rot) in enumerate(
        ((70 + 560j, 0.2), (300 + 640j, -0.3), (112 + 700j, -0.1), (330 + 505j, 0.5))
    ):
        _hand(sh, q, 0.75 * marks[2 * k] * (0.8 + 0.2 * np.sin(2 * t + k)), rot, 0.9)
    c = st.Z(st.node[s.hero, f])
    no = 0.0
    if 3.0 < t < 5.0:
        no = 0.17 * np.sin(11 * t)
    look = (head - c) / abs(head - c)
    _sit(sh, st, c + 26j, 132, _tilt(st, s.hero, f) + no, t, look, True, _tone, 1.4)
    if lit > 0.3:  # the show is reflected on her cheek
        sh.glow(oval(c + 62 + 6j, 26, 70, 0.1), PINK, 26, 0.34 * lit)
    # table with a notebook, a tube, a spoon and the cat
    sh.fill([0, 560 + 0j, 520 + 108j, 108j], col("#0e1a22"))
    sh.line([108j, 520 + 108j], 7, col("#1f6b57"))
    q = 330 + 128j
    page = GLOW * (0.75 + 0.25 * np.sin(2.1 * t))
    sh.fill(
        [q - 104 - 14j, q - 4 - 22j, q + 100 - 14j, q + 88 + 44j, q - 4 + 34j, q - 92 + 44j],
        page * 0.8,
        1,
        ICE,
        4,
    )
    sh.line([q - 4 - 22j, q - 4 + 34j], 4, ROOM)
    for k in range(3):
        for m in (-1, 1):
            sh.line(
                [q + 24 * m - 4 + 1j * (-4 + 15 * k), q + 80 * m + 1j * (2 + 15 * k)], 4, ROOM, 0.8
            )
    q = 60 + 112j
    shake = 5 * np.sin(5 * t)
    hold = c + 122 - 108j + 1j * shake
    sh.line(curve([c + 138 - 200j, c + 176 - 150j, hold], 14), 36, col("#1f6b57"))
    sh.dot(hold, 22, col("#9df5cf"))
    e = np.exp(1j * (1.25 + 0.06 * np.sin(3 * t)))
    sh.line([hold - 34 * e, hold + 88 * e], 30, ICE)
    sh.line([hold - 32 * e, hold + 84 * e], 21, ROOM)
    sh.line([hold - 32 * e, hold + 26 * e], 21, GLOW)
    for k in range(3):
        v = (0.7 * t + k / 3) % 1
        sh.dot(hold + (30 + 70 * v) * e + 6 * np.sin(6 * t + 2 * k), 5, ICE, 1 - v)
    walk = np.clip((t - 6.5) / 5.5, 0, 1)
    x = 1130 - 380 * walk
    for k in range(int(380 * walk / 46)):
        _paw(sh, 1130 + 40 - 46 * k + 1j * (52 + 20 * (k % 2)), 0.85, k)
    if walk > 0:
        _cat(sh, x + 1j * (54 + 9 * abs(np.sin(9 * t)) * (walk < 1)), t, 1.0)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, GLOW * 0.6)
        q = joints[2]
        X = lambda a, b: q + 46 * up * (b - 1j * a)
        flask = [
            X(-0.24, 1.2),
            X(0.24, 1.2),
            X(0.24, 0.45),
            X(0.9, -0.75),
            X(-0.9, -0.75),
            X(-0.24, 0.45),
        ]
        sh.fill(flask, ROOM, 1, ICE, 5)
        lev = 0.12 * np.sin(6 * t + k)
        sh.fill(
            [X(-0.62, -0.05 - lev), X(0.62, -0.05 + lev), X(0.8, -0.65), X(-0.8, -0.65)],
            (GLOW, VIOLET)[k],
        )
        sh.dot(joints[1], 15, ICE)
    if 0.5 < t < 3.0:
        q = 860 + 975j
        pop = min(1, 6 * (t - 0.5))
        _bubble(sh, q, 158 * pop, 82 * pop, head + 40 + 74j, ICE)
        if pop == 1:
            _dress(sh, q - 74, 46, GLOW, True)
            sh.text("Ra ?", q + 62 - 22j, 62, GLOW, 1, 0, "poster")
    elif 3.0 <= t < 5.3:
        q = 250 + 700j
        pop = min(1, 6 * (t - 3.0))
        _bubble(sh, q, 218 * pop, 76 * pop, c + 20 + 168j, ICE)
        if pop == 1:
            sh.text("TROP CHER!", q - 21j, 58, GOLD, 1, 0, "poster")
    elif t > 8.2:
        for k in range(3):
            v = (0.55 * t + k / 3) % 1
            sh.text("tic", 430 + 60 * v + 30 * (k % 2) + 1j * (190 + 130 * v), 30, GLOW, 1 - v)


def finish():
    def bloom(im):
        v = im.astype(np.float32) / 255
        small = (
            np.asarray(Image.fromarray(im).resize((W // 4, W // 4), Image.BOX), np.float32) / 255
        )
        small = np.clip(small - 0.30, 0, 1)
        soft = np.stack(
            [
                gaussian_filter(small[..., i], 4) + 0.8 * gaussian_filter(small[..., i], 14)
                for i in range(3)
            ],
            -1,
        )
        big = (
            np.asarray(Image.fromarray(_byte(soft)).resize((W, W), Image.BICUBIC), np.float32) / 255
        )
        return _byte(1 - (1 - v) * (1 - 0.75 * np.clip(big, 0, 1)))

    return bloom
