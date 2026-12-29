"""His tiling never repeats itself, and once it turned up quilted on toilet paper without anybody having asked him.
The kitten knows nothing about the law: it unrolls the evidence from an impossible triangle, and calls
its friends, until the owner of the design is rolled up as well. The whole wall is laid with the same two rhombs, and swells after Vasarely.
"""

import numpy as np

from artists import bobs, helix, loop, oval, springs, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

INK, PAPER = col("#120f2b"), col("#fbf8ef")
DEEP = [col(c) for c in ("#1d1a5e", "#5b1a78", "#0d5a86", "#8d1b5a", "#163f7a")]
LIT = [col(c) for c in ("#ff7a2f", "#ffc62e", "#ff4f7b", "#38c6b4", "#f7a3c4")]
PULLS = (1.6, 4.4, 7.4, 10.2)  # when the kitten tugs
MINE = ("Mine!", "MINE!", "Patent 4133152!", "...")


def motion(rng):
    s, k = Scene(g=4.5, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    top = [s.node((x, 5.9), 0.1) for x in (0.4, 4.1)]
    for q in top:
        s.drive[q] = _sway(rng, 0.12, 0.10, 0.3, 0.6)
    s.bar = [
        s.node((1.95 + 2.0 * np.cos(a), 1.6 + 2.0 * np.sin(a)), 0.3, 0.9)
        for a in (np.pi / 2, np.pi * 7 / 6, np.pi * 11 / 6)
    ]
    for i in range(3):
        s.edge(s.bar[i], s.bar[(i + 1) % 3], 90, "hide")
        _home(s, s.bar[i], 3.5)
        s.vel[s.bar[i]] = (rng.uniform(0.6, 1.1) * (-1) ** i, rng.uniform(-1.2, 1.2))
    s.edge(top[0], s.bar[0], 16 * k, "coil")
    s.edge(top[1], s.bar[0], 16 * k, "coil")
    s.hero = s.node((-3.1, -2.75), 0.4, 1.6)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(1.0, 1.5) * rng.choice((-1, 1)), 0.7)
    for x, a in ((-3.6, 1), (-1.3, -1)):  # what makes the wall swell
        p = s.node((x, 4.6), 0.1)
        s.drive[p] = _sway(rng, 0.2, 0.1, 0.3, 0.5)
        s.pendulum(p, 2.6, a * rng.uniform(1.0, 1.4), (0.2, 0.4), 0)
    return s


def _rhombs(n, size):
    """Penrose tiles by deflation: corners, whether thick, and one of five directions."""
    phi = (1 + 5**0.5) / 2
    tri = []
    for i in range(10):
        b, c = np.exp(1j * (2 * i - 1) * np.pi / 10), np.exp(1j * (2 * i + 1) * np.pi / 10)
        tri.append((0, 0j, c, b) if i % 2 == 0 else (0, 0j, b, c))
    for _ in range(n):
        new = []
        for kind, a, b, c in tri:
            if kind == 0:
                p = a + (b - a) / phi
                new += [(0, c, p, b), (1, p, c, a)]
            else:
                q, r = b + (a - b) / phi, b + (c - b) / phi
                new += [(1, r, c, a), (1, q, r, b), (0, r, q, a)]
        tri = new
    unit = abs(tri[0][2] - tri[0][1])
    seen, out = set(), []
    for kind, a, b, c in tri:
        d = b + c - a
        m = (b + c) / 2 / unit
        key = (round(m.real, 3), round(m.imag, 3))
        if key not in seen:
            seen.add(key)
            out.append(
                (
                    np.array([a, b, d, c]) * size / unit,
                    kind,
                    int(round(np.angle(d - a) / (np.pi / 5))) % 5,
                )
            )
    return out


def ground(st):
    st.wall = [
        r
        for r in _rhombs(6, 88)
        if np.all(np.abs(r[0].real) < 690) and np.all(np.abs(r[0].imag) < 690)
    ]
    st.print = [r for r in _rhombs(8, 36) if np.all(np.abs(r[0].imag) < 58)]
    return np.full((W, W, 3), _byte(INK[None, None])[0, 0], np.uint8)


def _tribar(c, size, s=1.15):
    """The three faces of the impossible triangle."""
    n = np.exp(1j * (np.pi / 2 + 2 * np.pi * np.arange(3) / 3 + np.pi))
    u = size / (2 * (s + 2))

    def at(i, a, j, b):
        k = 3 - i - j
        return c + u * 2 / 3 * (a * n[i] + b * n[j] - (a + b) * n[k])

    faces = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        faces.append(
            [
                at(k, s + 2, b, s + 1),
                at(k, s + 2, a, s + 1),
                at(k, s + 1, a, s + 2),
                at(k, s + 1, b, s),
                at(b, s, a, s),
                at(b, s + 1, a, s),
            ]
        )
    return [np.array(f) for f in faces]


def _tug(t):
    """How much paper is off the roll, and how hard the kitten pulls."""
    out, pull = 0.0, 0.0
    for p in PULLS:
        u = np.clip((t - p) / 0.8, 0, 1)
        out += 330 * u * u * (3 - 2 * u)
        pull += np.exp(-(((t - p - 0.35) / 0.35) ** 2))
    return out, float(pull)


def _kitten(sh, q, t, pull, look, size=78, lean=0.0):
    s = size / 78
    e = np.exp(1j * (lean + 0.10 * np.sin(2.3 * t) + 0.22 * pull))
    P = lambda *v: [q + size * e * complex(*p) for p in v]
    sh.line(
        curve(P((0.9, -0.9), (1.9, -1.0), (2.2, 0.1 + 0.4 * np.sin(6 * t)), (1.7, 0.9)), 24),
        26 * s,
        INK,
    )
    sh.fill(
        loop(
            P((-0.5, 0.2), (0.6, 0.3), (1.25, -0.7), (0.9, -1.45), (-0.7, -1.45), (-0.95, -0.6)), 50
        ),
        INK,
    )
    for k in range(3):
        sh.line(
            curve(
                P(
                    (0.25 + 0.3 * k, -0.05 - 0.2 * k),
                    (0.62 + 0.24 * k, -0.35 - 0.2 * k),
                    (0.72 + 0.2 * k, -0.75 - 0.15 * k),
                ),
                8,
            ),
            8 * s,
            LIT[0],
        )
    for m in (-1, 1):
        sh.fill(P((0.95 * m, 0.95), (0.98 * m, 2.05), (0.2 * m, 1.55)), INK)
        sh.fill(P((0.80 * m, 1.25), (0.84 * m, 1.80), (0.42 * m, 1.52)), LIT[2])
    sh.fill(
        loop(
            P(
                (0, 1.65),
                (0.8, 1.45),
                (1.12, 0.78),
                (0.6, 0.08),
                (0, -0.04),
                (-0.6, 0.08),
                (-1.12, 0.78),
                (-0.8, 1.45),
            ),
            50,
        ),
        INK,
    )
    for m in (-1, 1):
        o = q + size * e * complex(0.46 * m, 0.85)
        sh.dot(o, 25 * s, LIT[1])
        sh.dot(o + 9 * s * look, 14 * s, INK)
        sh.dot(o + s * (9 * look + 5 + 6j), 4 * s, PAPER)
        for k in (-1, 0, 1):
            sh.line(P((0.5 * m, 0.42 + 0.05 * k), (1.5 * m, 0.45 + 0.2 * k)), 3 * s, PAPER)
    sh.fill(P((-0.13, 0.55), (0.13, 0.55), (0, 0.40)), LIT[2])
    sh.line(
        curve(P((-0.26, 0.30), (-0.12, 0.22), (0, 0.38), (0.12, 0.22), (0.26, 0.30)), 14),
        5 * s,
        PAPER,
    )
    for m in (-1, 1):  # paws up on the paper
        paw = P((0.35 * m - 1.0 - 0.3 * pull, -0.25 + 0.35 * np.sin(9 * t + m) * (0.3 + pull)))[0]
        sh.line(curve(P((0.45 * m, -0.1)) + [paw], 6), 32 * s, INK)
        sh.dot(paw, 20 * s, PAPER, 1, 1, 0, INK, 5 * s)


def _streamer(sh, z, w=60):
    """A strip of the quilted paper, wherever it goes."""
    sh.tape(z, float(w + 12), INK)
    sh.tape(z, float(w), PAPER)
    d = np.gradient(z)
    n = 1j * d / (np.abs(d) + 1e-6) * w / 2
    for i in range(3, len(z) - 5, 7):
        for m in (-1, 1):
            c = z[i + 3 * (m > 0)] + 0.42 * m * n[i]
            g = d[i] / (abs(d[i]) + 1e-6) * 0.24 * w
            u = n[i] * 0.42
            sh.fill([c - 1.4 * g, c - u, c + 1.4 * g, c + u], LIT[4], 1, DEEP[1], 3)


def _penrose(sh, c, r, turn, t, look, cross, wound):
    """Cut out with the same scissors as the kitten: the eyes, the nose, the mouth, and even the stripes."""
    e = r * np.exp(1j * turn)
    P = lambda *v: [c + e * complex(*p) for p in v]
    body = P(
        (-0.55, -0.75),
        (0.55, -0.75),
        (1.40, -1.15),
        (1.75, -2.1),
        (1.7, -3.2),
        (-1.7, -3.2),
        (-1.75, -2.1),
        (-1.40, -1.15),
    )
    sh.fill(loop(body, 70), INK, 1, PAPER, 9)
    for m in (-1, 1):
        for k in range(3):
            y = -1.32 - 0.30 * k
            sh.line(
                curve(P((1.52 * m, y + 0.02), (1.1 * m, y - 0.10), (0.78 * m, y + 0.06)), 10),
                13,
                LIT[0],
            )
        sh.fill(
            P((0.02 * m, -1.18), (0.40 * m, -0.72), (0.72 * m, -1.02), (0.34 * m, -1.42)),
            PAPER,
            1,
            INK,
            6,
        )
    # hair: a ruff of his own thin and thick rhombs, two of them pricked up like ears
    for k in range(17):
        a = np.pi * (-0.10 + 1.20 * k / 16) + 0.03 * np.sin(4 * t + k)
        d = np.exp(1j * a)
        tall = 0.52 + 0.10 * np.sin(3 * t + 1.9 * k) + 0.20 * cross
        if k in (4, 12):
            tall += 0.38
        o = 0.18j + 0.86 * d * (1.0 + 0.12 * d.imag)
        w = 0.24 if k % 2 else 0.17
        z = [
            o - 0.25 * d,
            o + d * tall * 0.45 - 1j * w * d,
            o + d * tall,
            o + d * tall * 0.45 + 1j * w * d,
        ]
        sh.fill([c + e * v for v in z], PAPER if k % 2 else LIT[4], 1, INK, 7)
        if k in (4, 12):
            m = sum(z) / 4
            sh.fill([c + e * (m + 0.45 * (v - m)) for v in z], LIT[2])
    for m in (-1, 1):
        sh.fill(
            loop(P((0.84 * m, 0.22), (1.16 * m, 0.30), (1.10 * m, -0.18), (0.82 * m, -0.24)), 20),
            PAPER,
            1,
            INK,
            8,
        )
        sh.dot(P((0.98 * m, 0.03))[0], 0.09 * r, LIT[2])
    face = P(
        (0, 0.98),
        (0.70, 0.84),
        (0.94, 0.30),
        (0.84, -0.30),
        (0.46, -0.84),
        (0, -0.98),
        (-0.46, -0.84),
        (-0.84, -0.30),
        (-0.94, 0.30),
        (-0.70, 0.84),
    )
    sh.fill(loop(face, 60), PAPER, 1, INK, 10)
    for m in (-1, 1):
        o = P((0.40 * m, 0.24))[0]
        sh.dot(o, 0.325 * r, INK), sh.dot(o, 0.27 * r, LIT[1])
        if t % 3.4 < 0.12:
            sh.line([o - 0.27 * e, o + 0.27 * e], 9, INK)
        else:
            p = o + 0.10 * r * look
            sh.dot(p, 0.155 * r, INK), sh.dot(p + r * (0.055 + 0.065j), 0.045 * r, PAPER)
        brow = curve(
            P(
                (0.10 * m, 0.62 - 0.12 * cross),
                (0.42 * m, 0.72 + 0.04 * cross),
                (0.76 * m, 0.56 + 0.10 * cross),
            ),
            10,
        )
        sh.tape(brow, np.linspace(24, 10, 10), INK)
        for k in (-1, 0, 1):  # whiskers, or the lines of a man who smiles a lot
            sh.line(P((0.52 * m, -0.24 + 0.07 * k), (0.84 * m, -0.22 + 0.17 * k)), 5, INK)
        sh.dot(P((0.62 * m, -0.42))[0], 0.10 * r, LIT[2], 0.9)
    sh.fill(P((-0.15, 0.0), (0.15, 0.0), (0, -0.20)), LIT[2], 1, INK, 6)
    if cross > 0.25:
        sh.fill(oval(P((0, -0.56))[0], 0.24 * r, 0.24 * r * cross, turn), INK)
        sh.fill(oval(P((0, -0.63))[0], 0.13 * r, 0.10 * r * cross, turn), LIT[2])
    else:
        sh.line(
            curve(P((-0.36, -0.40), (-0.18, -0.54), (0, -0.30), (0.18, -0.54), (0.36, -0.40)), 18),
            9,
            INK,
        )
    for k in range(7):  # and now he is rolled up himself
        g = float(np.clip(wound * 7 - k, 0, 1))
        if g > 0:
            y = (-1.75, -1.15, -0.72, 0.86, -2.3, 1.25, -0.38)[k]
            half = (1.75, 1.5, 0.98, 1.05, 1.85, 0.85, 1.05)[k]
            tilt = 0.16 * (-1) ** k
            x = np.linspace(-half, -half + 2 * half * g, 26)
            z = c + e * (
                x
                + 1j
                * (y + tilt * x - 0.10 * np.cos(np.pi * x / half / 2) + 0.02 * np.sin(5 * t + k))
            )
            _streamer(sh, z, 40)


def paint(sh, st, f, t):
    s = st.s
    hubs = [joints[-1] for joints, _, _ in bobs(st, f)] + [830 + 190j + 60 * np.exp(1j * t)]
    turn = 0.05 * np.sin(0.5 * t) + 0.1

    def bulge(z):
        z = z * np.exp(1j * turn) + 540 + 540j
        for k, h in enumerate(hubs):
            d = z - h
            z = z + d * (0.62 - 0.30 * (k == 2)) * np.exp(-((abs(d) / (215 + 45 * k)) ** 2))
        return z

    for tile, thin, way in st.wall:
        z = bulge(tile)
        if z.real.max() < -5 or z.real.min() > W + 5 or z.imag.max() < -5 or z.imag.min() > W + 5:
            continue
        m = z.mean()
        wide = (
            np.sqrt(abs(np.sum(z.real * np.roll(z.imag, -1) - z.imag * np.roll(z.real, -1)) / 2))
            / 88
        )
        sh.fill(z, DEEP[way] if not thin else INK)
        k = np.clip(0.18 + 0.52 * wide + 0.10 * np.sin(2 * t + 0.01 * m.real), 0.12, 0.9)
        sh.fill(m + (z - m) * k, LIT[way] if not thin else PAPER)
        if not thin and wide > 0.95:
            sh.fill(m + (z - m) * k * 0.45, DEEP[way])
    # the impossible triangle, with the roll upon one corner
    bar = st.Z(st.node[s.bar, f])
    c = bar.mean()
    spin = np.angle(
        (bar[0] - c) * np.exp(-0.5j * np.pi)
        + (bar[1] - c) * np.exp(-7j * np.pi / 6)
        + (bar[2] - c) * np.exp(-11j * np.pi / 6)
    )
    for p, q, _ in springs(st, f, "coil"):
        z = helix(p, q, 7, 20)
        sh.line(z, 15, INK)
        sh.line(z, 7, PAPER)
    faces = [c + (z - c) * np.exp(1j * spin) for z in _tribar(c, 470)]
    for z in faces:
        sh.fill(z + 12 - 14j, INK, 0.45)
    for z, tint in zip(faces, (PAPER, LIT[1], LIT[2])):
        sh.fill(z, tint, 1, INK, 9)
    run = (t * 0.16) % 1  # a ball that always rolls uphill
    mid = np.array([(z[1] + z[2]) / 2 for z in faces])
    u = run * 3
    i = int(u) % 3
    a, b = mid[i], mid[(i + 1) % 3]
    ball = c + 0.80 * (a + (b - a) * (u % 1) - c)
    sh.dot(ball, 23, DEEP[3], 1, 1, 0, INK, 7)
    sh.dot(ball + 7 * np.exp(1j * (0.6 - 9 * t)), 6, PAPER)
    # paper
    out, pull = _tug(t)
    roll = c + (faces[1][1] - c) * 0.5 - 30 + 0j
    kit = 905 + 195j
    grab = kit + 78 * complex(-1.05 - 0.3 * pull, -0.1)
    slack = 1 - 0.8 * pull
    r = 88 - 34 * np.clip(out / 1320, 0, 1)
    x = np.linspace(0, 1, 90)
    swing = (45 + 25 * np.sin(2.6 * t)) * slack
    bend = [roll, roll - 230j - swing, grab + 190j - 0.6 * swing, grab]
    fall = sum(
        c * p * x**k * (1 - x) ** (3 - k) for k, (c, p) in enumerate(zip((1, 3, 3, 1), bend))
    )
    way = np.concatenate([fall, fall[-1] + np.linspace(0, 1, 12)[1:] * (14 - 84j)])
    amount = float(np.clip(out / 1320, 0, 1))
    for m in (-1, 1):  # the roll hangs across, so that one can read the print
        sh.fill(oval(roll + 82 * m, 24, r + 8), PAPER, 1, INK, 8)
        sh.fill(oval(roll + 88 * m, 9, 22), LIT[0], 1, INK, 6)
    for k in range(int(12 * amount + 0.5)):  # and what lies about on the floor
        q = kit + (-250 + 47 * (k * 5 % 9)) + (-128 + 13 * (k % 4) + 4 * np.sin(2 * t + k)) * 1j
        z = oval(q, 78, 30, 0.35 * np.sin(2.4 * k), True, 40)
        sh.line(z, 40, INK)
        sh.line(z, 28, PAPER if k % 3 else LIT[4])
    mid_line = way
    step = np.concatenate([[0], np.cumsum(abs(np.diff(mid_line)))])
    normal = 1j * np.gradient(mid_line)
    normal /= np.abs(normal) + 1e-9
    sh.tape(mid_line, 134.0, INK)
    sh.tape(mid_line, 122.0, PAPER)

    def on(z):
        """From the print on the paper to the sheet."""
        l = z.real
        at = np.interp(l, step, mid_line.real) + 1j * np.interp(l, step, mid_line.imag)
        nn = np.interp(l, step, normal.real) + 1j * np.interp(l, step, normal.imag)
        return at + nn * z.imag

    sh.fill(roll + np.array([-66 - 12j, -66 + 1j * r, 66 + 1j * r, 66 - 12j]), PAPER)
    sh.line(roll + np.array([-66 - 12j, -66 + 1j * r, 66 + 1j * r, 66 - 12j]), 7, INK)
    first = -900 + 0.45 * out
    for tile, thin, way_ in st.print:
        z = tile - first
        if z.real.min() < 70 or z.real.max() > step[-1]:
            continue
        w = on(z)
        sh.fill(w, LIT[4] if thin else PAPER, 1, DEEP[1], 3)
    # friends of the kitten: along the bars, always uphill
    for k, (born, off) in enumerate(((4.7, 0.0), (7.6, 1.2), (8.1, 2.1))):
        g = float(np.clip((t - born) * 2.5, 0, 1))
        if g > 0:
            u = (t * 0.34 + off) % 3
            i = int(u) % 3
            a, b = mid[i], mid[(i + 1) % 3]
            way = b - a
            up = 1j * way / abs(way)
            up = up if ((mid[i] - c) * np.conj(up)).real > 0 else -up
            q = c + 1.02 * (a + way * (u % 1) - c) + up * (52 + 16 * abs(np.sin(9 * t + k)))
            _kitten(sh, q, 1.6 * t + k, 0.5, 0.8 * way / abs(way), 38 * g, np.angle(up) - np.pi / 2)
    d = roll - kit
    _kitten(sh, kit, t, pull, d / (abs(d) + 40))
    # the owner of the design
    h = st.Z(st.node[s.hero, f]) + 1j * 26 * pull
    a = _tilt(st, s.hero, f) + 0.05 * np.sin(2 * t)
    d = grab - h
    _penrose(sh, h, 142, a, t, d / (abs(d) + 70), pull, float(np.clip((t - 10.4) / 3.4, 0, 1)))
    # and two more bring streamers through the whole room
    for k, (born, y0, way, high) in enumerate(
        ((5.0, 560, 1, 90), (8.6, 830, -1, 70), (11.0, 965, 1, 60))
    ):
        since = t - born
        if since > 0:
            x = 1300 * min(1.0, since / 2.6) - 90
            l = np.linspace(-90, x, max(8, int((x + 90) / 13)))
            y = (
                y0
                + high * np.sin(l / 130 - 2.4 * t * (since < 2.6) + k)
                + 26 * np.sin(l / 47 + 5 * t)
            )
            sag = 60 * min(1.0, max(0.0, since - 2.6))
            z = (l if way > 0 else W - l) + 1j * (y - sag * np.sin(np.pi * l / W))
            _streamer(sh, z, 52)
            if since < 2.7:
                _kitten(
                    sh, z[-1] + 34j, 2 * t + k, 0.9, 0.8 * way + 0.3j, 56, 0.25 * np.sin(14 * t)
                )
    if t > 9.0:  # the best seat in the house
        g = float(np.clip((t - 9.0) / 0.5, 0, 1))
        _kitten(
            sh,
            h + 142 * np.exp(1j * a) * 1.62j + 300j * (1 - g) ** 2 + 5 * np.sin(8 * t),
            t,
            0.2,
            0.8 * np.exp(1j * t),
            52,
            -a,
        )
    for k, p in enumerate(PULLS):
        if p + 0.35 < t < p + 2.1:
            g = min(1.0, (t - p - 0.35) * 6)
            words = MINE[k]
            q = h + 190 + 262j + 4j * np.sin(8 * t)
            half = 46 + 15.5 * len(words)
            z = oval(q, half * g, 56 * g, 0, True, 60)
            sh.fill(np.concatenate([z[43:], z[:38], [h + 95 + 165j]]), PAPER, 1, INK, 9)
            if g == 1:
                sh.text(words, q - 17j, 48, INK)
