"""Cat Day in much of Europe, 17 February: cats on springs, drawn. A black and white one keeps a paw on a
physics book, a tortoiseshell lies in a washing-up bowl, two kittens hang on. Soft pastel, hair by hair.
"""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

WHITE, SHADE, DARK, TABBY = col("#f7f1e8"), col("#cfc0b2"), col("#2e2623"), col("#6b594c")
ORANGE, GREY, ROSE, BOWL = col("#d98a45"), col("#8f847c"), col("#e8a09a"), col("#f0d3b0")
PAGE, INK = col("#f3e2b4"), col("#4a3f36")


def kittens(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.book, s.bowl = [], []
    for ends, places, y, m, pull in (
        (s.book, (-4.5, -0.3), 0.9, 1.3, 26),
        (s.bowl, (0.7, 4.8), -1.7, 1.6, 22),
    ):
        for x in places:
            top = s.node((x, 5.7), 0.1)
            s.drive[top] = _sway(rng, 0.04, 0.10, 0.4, 0.7)
            q = s.node((x, y), 0.3, m)
            s.edge(top, q, pull * k, "coil")
            _home(s, q, 2.5)
            s.vel[q] = (
                rng.uniform(0.5, 0.9) * rng.choice((-1, 1)),
                rng.uniform(1.6, 2.4) * rng.choice((-1, 1)),
            )
            ends.append(q)
        s.edge(*ends, 160, "hide")
    s.heads = []
    for ends, p in ((s.book, (-1.35, 2.55)), (s.bowl, (1.85, -1.75))):  # heads nod on soft necks
        q = s.node(p, 0.3, 0.7)
        for e in ends:
            s.edge(e, q, 16, "hide")
        _home(s, q, 5)
        s.vel[q] = tuple(rng.normal(0, 1.2, 2))
        s.heads.append(q)
    s.tail = [s.book[1]]
    for i in range(1, 7):
        q = s.node((-0.3 + 0.18 * i, 0.9 - 0.42 * i), 0.1, 0.12)
        s.edge(s.tail[-1], q, 90, "hide")
        s.vel[q] = (0.6 * i * rng.uniform(0.6, 1.0), 0)
        s.tail.append(q)
    s.pendulum(s.book[0], 0.95, rng.uniform(0.6, 1.0), (0.14, 0.26), 0)
    top = s.node((2.75, 5.2), 0.1)
    s.drive[top] = _sway(rng, 0.2, 0.05, 0.3, 0.5)
    s.pendulum(top, 1.0, rng.uniform(0.7, 1.2) * rng.choice((-1, 1)), (0.14, 0.26), 0)
    return s


def kittens_ground(st):
    y = _ROWS / W
    im = np.stack([np.interp(y, (0, 1), c) for c in ((0.33, 0.58), (0.50, 0.66), (0.52, 0.60))], -1)
    im = im * (1 + 0.05 * noise(3, 6, 60))[..., None]
    sh = Sheet(_byte(im))
    for j in range(8):  # wallpaper with fish and paws
        for i in range(8):
            q = 70 + 140 * i + 70 * (j % 2) + 1j * (60 + 138 * j)
            c = im[min(W - 1, int(W - 1 - q.imag)), min(W - 1, int(q.real))] * 1.16
            if (i + j) % 2:
                sh.fill(loop([q - 24, q - 4 + 12j, q + 18, q - 4 - 12j], 24), c)
                sh.fill([q + 14, q + 32 + 12j, q + 32 - 12j], c)
            else:
                sh.fill(oval(q - 5j, 13, 10), c)
                for d in (-15 + 7j, -6 + 16j, 6 + 16j, 15 + 7j):
                    sh.dot(q + d, 5, c)
    return sh.image


def _fur(sh, z, c, seed, n=90, long=20, flow=None, inner=60, spread=0.10):
    """A shape with hair along its edge and shorter hair all over."""
    z = np.asarray(z, complex)
    sh.fill(z, c)
    r = np.random.default_rng(seed)
    mid, m = z.mean(), len(z)
    turn = np.sign(np.sum((z.conj() * np.roll(z, -1)).imag)) or 1
    tangent = np.roll(z, -1) - np.roll(z, 1)
    tangent = tangent / (abs(tangent) + 1e-6)
    pick = r.integers(0, m, n)
    lean, size, tone = r.normal(0, 0.35, n), long * r.uniform(0.45, 1.0, n), r.normal(0, spread, n)
    for i, a, l, g in zip(pick, lean, size, tone):
        out = -1j * turn * tangent[i]
        d = out * np.exp(1j * a) if flow is None else 0.55 * out + 0.75 * flow * np.exp(1j * a)
        p = z[i] - 0.35 * l * out
        w = 0.16 * l * tangent[i] + 1.2 * tangent[i]
        sh.fill([p - w, p + w, p + 1.35 * l * d], np.clip(c * (1 + g), 0, 1))
    pick, s = r.integers(0, m, inner), np.sqrt(r.uniform(0.02, 0.85, inner))
    lean, tone = r.normal(0, 0.3, inner), r.normal(0, 1.1 * spread, inner)
    for i, u, a, g in zip(pick, s, lean, tone):
        p = mid + u * (z[i] - mid)
        d = (tangent[i] if flow is None else flow) * np.exp(1j * a) * long * 0.8
        sh.line([p, p + d], 2.6, np.clip(c * (1 + 1.4 * g), 0, 1), 0.75)


def _limb(sh, pts, w0, w1, c, seed, long=13):
    z = curve(pts, 24)
    d = np.gradient(z)
    e = 0.5j * d / (abs(d) + 1e-6) * np.linspace(w0, w1, 24)
    _fur(sh, np.concatenate([z + e, (z - e)[::-1]]), c, seed, 60, long, None, 26, 0.06)
    return z


def _paw(sh, q, r, rot, seed):
    X = lambda x, y: q + r * np.exp(1j * rot) * (x + 1j * y)
    _fur(
        sh,
        loop([X(-1, 0), X(-0.6, 0.7), X(0.5, 0.7), X(1, 0), X(0.6, -0.65), X(-0.7, -0.65)], 40),
        WHITE,
        seed,
        40,
        9,
        None,
        12,
        0.04,
    )
    for y in (-0.22, 0.22):
        sh.line(curve([X(-1.0, y), X(-0.72, y * 1.1), X(-0.5, y * 0.8)], 8), 3.5, TABBY, 0.8)


def _head(sh, q, r, rot, kind, look, t, swing, sleepy, seed):
    """kind: "book", "bowl", "black" or "ginger"; ``swing`` bends ears and whiskers."""
    X = lambda x, y: q + r * np.exp(1j * rot) * (x + 1j * y)
    P = lambda *v: [X(x, y) for x, y in v]
    base = {"book": WHITE, "bowl": WHITE, "black": DARK, "ginger": ORANGE}[kind]
    ears = {
        "book": (DARK, WHITE),
        "bowl": (TABBY, TABBY),
        "black": (DARK, DARK),
        "ginger": (ORANGE, ORANGE),
    }[kind]
    b = 0.10 * swing
    for m, c in zip((-1, 1), ears):
        tip = (1.00 * m + b, 1.38 - 0.05 * m * b)
        _fur(
            sh,
            loop(
                P((0.18 * m, 0.72), (0.52 * m, 1.10), tip, (1.02 * m, 0.75), (0.92 * m, 0.20)), 40
            ),
            c,
            seed + 1,
            46,
            0.13 * r,
            None,
            16,
        )
        sh.fill(
            loop(
                P(
                    (0.42 * m, 0.72),
                    (0.62 * m, 0.98),
                    (0.92 * m + b, 1.20),
                    (0.92 * m, 0.72),
                    (0.80 * m, 0.42),
                ),
                30,
            ),
            ROSE,
        )
        for k in range(6):
            sh.line(
                [X((0.46 + 0.06 * k) * m, 0.55), X((0.52 + 0.07 * k) * m + b, 0.86 + 0.03 * k)],
                3,
                base if kind != "black" else GREY,
                0.8,
            )
    face = loop(
        P(
            (0, 0.92),
            (0.58, 0.84),
            (0.98, 0.38),
            (1.02, -0.12),
            (0.70, -0.58),
            (0.30, -0.80),
            (0, -0.86),
            (-0.30, -0.80),
            (-0.70, -0.58),
            (-1.02, -0.12),
            (-0.98, 0.38),
            (-0.58, 0.84),
        ),
        90,
    )
    down = -1j * np.exp(1j * rot)
    _fur(
        sh,
        face,
        base,
        seed + 2,
        130,
        0.17 * r,
        None,
        60,
        0.05 if kind in ("book", "bowl") else 0.12,
    )
    short = 0.11 * r
    if kind == "book":  # a cap parted by white, and a smudge down the nose
        for m in (-1, 1):
            cap = loop(
                P(
                    (0.13 * m, 0.90),
                    (0.10 * m, 0.60),
                    (0.28 * m, 0.38),
                    (0.62 * m, 0.30),
                    (0.93 * m, 0.42),
                    (0.64 * m, 0.84),
                ),
                50,
            )
            _fur(sh, cap, DARK, seed + 5, 50, short, down, 40, 0.35)
        _fur(
            sh,
            loop(
                P(
                    (0.12, 0.26),
                    (0.27, 0.05),
                    (0.22, -0.25),
                    (0.0, -0.36),
                    (-0.16, -0.24),
                    (-0.02, 0.02),
                ),
                40,
            ),
            TABBY * 0.75,
            seed + 7,
            34,
            0.6 * short,
            down,
            20,
            0.2,
        )
    elif kind == "bowl":
        for m in (-1, 1):
            cap = loop(
                P(
                    (0.08 * m, 0.92),
                    (0.12 * m, 0.42),
                    (0.30 * m, 0.16),
                    (0.60 * m, -0.14),
                    (1.00 * m, -0.18),
                    (0.96 * m, 0.38),
                    (0.58 * m, 0.84),
                ),
                60,
            )
            _fur(sh, cap, TABBY, seed + 5, 60, short, down, 60, 0.3)
            for k in range(3):
                sh.line(
                    curve(
                        P(
                            (0.18 * m + 0.17 * k * m, 0.86 - 0.05 * k),
                            (0.22 * m + 0.17 * k * m, 0.66),
                            (0.20 * m + 0.2 * k * m, 0.46),
                        ),
                        9,
                    ),
                    0.055 * r,
                    DARK,
                    0.9,
                )
        _fur(
            sh,
            loop(
                P(
                    (0, 0.84),
                    (0.14, 0.45),
                    (0.24, 0.14),
                    (0.02, 0.02),
                    (-0.22, 0.14),
                    (-0.12, 0.45),
                ),
                40,
            ),
            ORANGE,
            seed + 8,
            40,
            short,
            down,
            24,
            0.16,
        )
        _fur(
            sh,
            loop(P((0.24, -0.14), (0.52, -0.06), (0.72, -0.26), (0.46, -0.42)), 30),
            ORANGE * 1.1,
            seed + 9,
            26,
            0.7 * short,
            down,
            10,
            0.12,
        )
    else:
        for k in range(5):
            x = -0.4 + 0.2 * k
            sh.line(
                curve(P((x, 0.84 - 0.25 * abs(x)), (x * 0.9, 0.62), (x * 0.8, 0.46)), 8),
                0.06 * r,
                base * 0.62,
                0.8,
            )
    for m in (-1, 1):  # eyes
        c, e = X(0.40 * m, 0.06), np.exp(1j * (rot + 0.10 * m))
        blink = 0.08 if (t * 0.31 + 0.13 * seed) % 1 > 0.955 else 1.0
        h = 0.19 * r * sleepy * blink
        rim = loop(
            [c - 0.23 * r * e, c - 0.02 * r * e + 1j * h * e, c + 0.23 * r * e, c - 1j * h * e], 30
        )
        sh.fill(rim, col("#a9b05a") if kind != "black" else col("#e8b830"), 1, K, 0.045 * r)
        if h > 0.05 * r:
            g = c + 0.06 * r * look
            sh.fill(oval(g, min(0.10 * r, h), 0.92 * h, rot), K)
            sh.dot(g + 0.05 * r * (1j - 1), 0.035 * r, SNOW)
    for m in (-1, 1):
        _fur(
            sh,
            oval(X(0.17 * m, -0.44), 0.24 * r, 0.18 * r, rot),
            base if kind != "black" else GREY * 0.6,
            seed + 11,
            24,
            0.6 * short,
            None,
            8,
            0.03,
        )
    nose = ROSE if kind != "book" else TABBY * 0.6
    sh.fill(
        loop(P((-0.12, -0.22), (0.12, -0.22), (0.05, -0.33), (0, -0.37), (-0.05, -0.33)), 24),
        nose,
        1,
        INK,
        2,
    )
    for m in (-1, 1):
        sh.line(
            curve(P((0, -0.37), (0.02 * m, -0.52), (0.14 * m, -0.58), (0.25 * m, -0.50)), 12),
            0.035 * r,
            INK,
        )
        for k in range(4):  # whiskers tremble
            a = 0.20 - 0.17 * k
            x = 0.05 * np.sin(19 * t + k + seed) * abs(swing)
            sh.line(
                curve(
                    P(
                        (0.28 * m, -0.38 - 0.05 * k),
                        (0.80 * m, -0.34 + 0.7 * a + b),
                        (1.38 * m, -0.44 + 1.3 * a + 2 * b + x),
                    ),
                    12,
                ),
                2.6,
                SNOW if kind != "black" else GREY,
                0.95,
            )


def _kitten(sh, joints, up, kind, look, t, swing, seed):
    """Hangs from a woollen thread by the front paws."""
    c = {"black": DARK, "ginger": ORANGE}[kind]
    q = joints[-1]
    X = lambda x, y: q + 58 * up * (y - 1j * x)
    s = 0.35 * swing
    tail = curve([X(0, -2.0), X(0.35 + s, -2.6), X(-0.15 + 2 * s, -3.0), X(0.3 + 3 * s, -3.5)], 24)
    sh.tape(tail, np.linspace(24, 12, 24), c * 0.9)
    for m in (-1, 1):
        _limb(
            sh,
            [
                X(0.35 * m, -1.7),
                X((0.55 + 0.1 * np.sin(5 * t + m)) * m + s, -2.2),
                X(0.5 * m + 1.6 * s, -2.6),
            ],
            30,
            22,
            c,
            seed + m,
            8,
        )
        _paw(sh, X(0.5 * m + 1.6 * s, -2.7), 15, np.angle(up), seed)
    _fur(
        sh,
        loop(
            [
                X(-0.42, 0.1),
                X(0.42, 0.1),
                X(0.72, -1.2),
                X(0.5, -2.05),
                X(-0.5, -2.05),
                X(-0.72, -1.2),
            ],
            60,
        ),
        c,
        seed + 4,
        80,
        13,
        None,
        60,
        0.12,
    )
    _fur(
        sh,
        loop([X(-0.2, -0.3), X(0.2, -0.3), X(0.34, -1.2), X(0, -1.7), X(-0.34, -1.2)], 40),
        WHITE,
        seed + 5,
        40,
        9,
        None,
        16,
        0.04,
    )
    for m in (-1, 1):
        _limb(
            sh,
            [X(0.4 * m, -0.25), X(0.62 * m, 0.45), X(0.12 * m, 1.05)],
            29,
            22,
            c,
            seed + 7 + m,
            8,
        )
        _paw(sh, X(0.10 * m, 1.12), 15, np.angle(up), seed + 9)
    _head(sh, X(0, 0.05), 50, np.angle(up) - np.pi / 2, kind, look, t, swing, 1.0, seed)


def _speed(st, n, f):
    a, b = max(0, f - 2), min(st.T - 1, f + 2)
    return float(np.clip(((st.node[n, b] - st.node[n, a]) * 24 / max(1, b - a)).real, -3, 3)) / 3


def _on_book(sh, st, f, t):
    s = st.s
    a, b = st.Z(st.node[s.book, f])
    e = (b - a) / abs(b - a)
    X = lambda x, y: (a + b) / 2 + 100 * e * (x + 1j * y)
    tail = curve(st.Z(st.node[s.tail, f]), 40)
    body = loop(
        [
            X(-0.15, 0.35),
            X(-0.1, 1.5),
            X(0.9, 2.0),
            X(2.0, 1.75),
            X(2.75, 1.0),
            X(2.75, 0.3),
            X(1.4, 0.05),
        ],
        90,
    )
    d = 0.5j * np.gradient(tail) / (abs(np.gradient(tail)) + 1e-6) * np.linspace(44, 26, 40)
    tail = tail + X(2.45, 0.45) - b
    _fur(sh, np.concatenate([tail + d, (tail - d)[::-1]]), DARK, 70, 110, 20, None, 60, 0.35)
    _fur(
        sh,
        np.concatenate([tail[30:] + d[30:], (tail[30:] - d[30:])[::-1]]),
        WHITE,
        71,
        40,
        15,
        None,
        12,
        0.05,
    )
    # the book, open on the theory of oscillations
    sh.fill([X(-2.45, -0.42), X(2.2, -0.42), X(2.2, 0.0), X(-2.45, 0.0)], col("#a8403a"), 1, INK, 5)
    for k in range(5):
        sh.line(
            [X(-2.36, -0.34 + 0.07 * k), X(2.12, -0.34 + 0.07 * k)], 3, PAGE if k % 2 else SHADE
        )
    top = [X(-2.4, 0.02), X(2.15, 0.02), X(1.75, 1.05), X(-2.0, 1.05)]
    sh.fill(top, PAGE, 1, INK, 4)
    sh.line([X(-0.12, 0.02), X(-0.12, 1.05)], 4, TABBY, 0.7)
    for x0, w in ((-2.1, 1.75), (0.15, 1.6)):
        for j in range(6):
            y = 0.17 + 0.14 * j
            sh.line(
                [X(x0 + 0.05 * j, y), X(x0 + w * (0.6 if j == 2 else 1) - 0.03 * j, y)],
                4.5,
                INK,
                0.55,
            )
    sh.text("ẍ + ω²x = 0", X(-1.35, 0.42), 27, INK, 0.9, np.angle(e), "DejaVu Serif")
    _fur(sh, body, WHITE, 60, 170, 24, None, 110, 0.05)
    flow = -1j * e * np.exp(0.5j)
    for k, z in enumerate(
        (
            [(0.75, 1.75), (1.6, 1.75), (1.75, 1.2), (1.1, 0.95), (0.7, 1.25)],
            [(1.95, 1.6), (2.6, 1.05), (2.6, 0.45), (2.05, 0.75)],
        )
    ):
        _fur(
            sh, loop([X(*p) for p in z], 50), (DARK, TABBY * 0.8)[k], 62 + k, 70, 22, flow, 80, 0.35
        )
    # paws: one marks the formula
    press = 0.05 * np.sin(2.6 * t)
    _limb(sh, [X(0.0, 0.75), X(0.35, 0.3), X(-0.2, 0.2)], 62, 48, WHITE, 64)
    _paw(sh, X(-0.35, 0.18), 30, np.angle(e), 65)
    arm = _limb(sh, [X(-0.05, 1.05), X(-0.75, 0.62), X(-1.65, 0.62 + press)], 80, 54, WHITE, 66)
    c, d = arm[13], (arm[14] - arm[12]) / abs(arm[14] - arm[12])
    _fur(
        sh,
        loop(
            [c + d * v for v in (-34 + 2j, -20 + 30j, 24 + 28j, 34 - 4j, 14 - 30j, -26 - 28j)], 40
        ),
        DARK,
        67,
        40,
        13,
        d,
        34,
        0.35,
    )
    _paw(sh, X(-1.82, 0.62 + press), 36, np.angle(e), 68)
    h = st.Z(st.node[s.heads[0], f])
    v = _speed(st, s.heads[0], f)
    look = st.look(st.node[s.heads[0], f], f)
    _fur(
        sh,
        loop([X(-0.45, 1.0), h - 62 - 20j, h + 72 - 20j, X(0.75, 1.1), X(0.1, 0.65)], 50),
        WHITE,
        69,
        60,
        18,
        None,
        30,
        0.05,
    )
    _head(sh, h, 104, np.angle(e) - 0.10 - 0.16 * v, "book", look, t, v, 0.42, 3)


def _in_bowl(sh, st, f, t):
    s = st.s
    a, b = st.Z(st.node[s.bowl, f])
    e = (b - a) / abs(b - a)
    m = (a + b) / 2 - 60j * e
    X = lambda x, y: m + 100 * e * (x + 1j * y)
    turn = np.angle(e)
    sh.glow(oval(X(0, -0.7), 236, 176, turn), K, 16, 0.35)
    sh.volume(oval(X(0, -0.35), 236, 196, turn), BOWL * 0.86, 0.5, BOWL * 0.45)
    sh.volume(oval(m, 262, 206, turn), BOWL, 0.25, BOWL * 0.6)
    sh.fill(oval(X(0, -0.04), 232, 178, turn), BOWL * 0.80)
    sh.glow(oval(X(0.1, -0.4), 170, 100, turn), BOWL * 1.05, 24, 0.8)
    body = loop(
        [
            X(-0.45, 0.6),
            X(0.2, 1.25),
            X(1.1, 1.1),
            X(1.75, 0.35),
            X(1.8, -0.55),
            X(1.2, -1.15),
            X(0.3, -1.1),
            X(-0.25, -0.35),
        ],
        100,
    )
    _fur(sh, body, GREY, 80, 190, 28, None, 130, 0.22)
    flow = np.exp(1j * (turn - 1.0))
    patches = (
        ([(0.05, 0.95), (0.75, 1.1), (0.9, 0.7), (0.25, 0.6)], ORANGE),
        ([(0.9, 1.05), (1.5, 0.6), (1.4, 0.15), (0.85, 0.55)], DARK),
        ([(-0.2, 0.35), (0.35, 0.5), (0.5, 0.0), (0.0, -0.3)], TABBY),
        ([(0.55, 0.15), (1.2, 0.0), (1.1, -0.35), (0.5, -0.2)], DARK),
        ([(0.2, -0.35), (1.0, -0.45), (1.45, -0.75), (0.9, -1.0), (0.25, -0.8)], ORANGE),
        ([(1.4, 0.05), (1.75, -0.1), (1.7, -0.6), (1.35, -0.45)], TABBY),
    )
    for k, (z, c) in enumerate(patches):
        _fur(sh, loop([X(*p) for p in z], 40), c, 81 + k, 60, 26, flow, 60, 0.22)
    w = 0.22 * np.sin(2.1 * t) + 0.35 * _speed(st, s.bowl[0], f)
    tail = curve(
        [X(1.6, -0.6), X(1.15, -1.25), X(0.3, -1.5), X(-0.5, -1.35 + 0.3 * w), X(-1.0, -0.95 + w)],
        40,
    )
    d = (
        0.5j
        * np.gradient(tail)
        / (abs(np.gradient(tail)) + 1e-6)
        * np.interp(np.linspace(0, 1, 40), (0, 0.7, 1), (62, 76, 34))
    )
    _fur(sh, np.concatenate([tail + d, (tail - d)[::-1]]), GREY * 0.85, 90, 150, 30, None, 90, 0.25)
    for u in (8, 18, 28):
        z = tail[u] + 26 * np.exp(1j * np.linspace(0, 2 * np.pi, 20, endpoint=False))
        _fur(
            sh,
            z,
            ORANGE if u == 18 else TABBY,
            91 + u,
            30,
            22,
            -np.gradient(tail)[u] / abs(np.gradient(tail)[u]),
            16,
            0.2,
        )
    h = st.Z(st.node[s.heads[1], f])
    v = _speed(st, s.heads[1], f)
    chest = loop([h - 62 - 40j, h + 58 - 40j, X(-0.1, -0.75), X(-0.75, -0.85), X(-1.3, -0.55)], 50)
    _fur(sh, chest, WHITE, 95, 80, 22, None, 40, 0.05)
    _paw(sh, X(-1.15, -0.78), 33, turn, 96)
    _paw(sh, X(-0.45, -0.95), 33, turn + 0.1, 97)
    look = st.look(st.node[s.heads[1], f], f)
    _head(sh, h, 98, turn - 0.05 - 0.16 * v, "bowl", look, t, v, 0.85, 5)
    rim = oval(m, 249, 193, turn, True)
    n = len(rim)
    front = np.roll(rim[:-1], -int(0.56 * n))[: int(0.38 * n)]
    sh.line(front, 30, BOWL * 0.82)
    sh.line(front, 22, BOWL)
    sh.line(front + 5j, 5, SNOW, 0.7)


def paint_kittens(sh, st, f, t):
    for a, b, u in springs(st, f, "coil"):
        z = helix(a, b, max(8, int(abs(st.Z(st.node[0, 0]) - st.Z(st.node[1, 0])) / 26)), 17)
        sh.line(z, 10, INK)
        sh.line(z, 5, col("#d9dde0"))
    hang = list(bobs(st, f))
    for (joints, up, k), kind in zip(hang, ("black", "ginger")):
        wool = curve([joints[0], joints[1] + 5, joints[-1] + 66 * up], 24)
        sh.line(wool, 9, INK)
        sh.line(wool, 5.5, (col("#d4483b"), col("#4f8fb0"))[k])
        sh.dot(joints[1], 12, (col("#d4483b"), col("#4f8fb0"))[k], 1, 1, 0, INK, 3)
    _in_bowl(sh, st, f, t)
    _on_book(sh, st, f, t)
    for (joints, up, k), kind in zip(hang, ("black", "ginger")):
        n = st.pend[k]
        g, h = max(0, f - 2), min(st.T - 1, f + 2)
        v = float(np.clip((st.J[n][-1, h] - st.J[n][-1, g]).real * 3, -1, 1))
        _kitten(sh, joints, up, kind, 0.7 * np.exp(1j * (0.7 * t + 2 * k)), t, -v, 20 + 20 * k)


def kittens_finish():
    chalk = (0.040 * noise(6, 0.8) + 0.022 * noise(7, 2.2))[..., None].astype(np.float32)
    return lambda im: _byte(im / 255.0 * (1 + chalk) + 0.3 * chalk)
