"""A pinball machine with two halves that cannot touch each other. Whatever the ball on the left does, the other
one does too, and if this one is pink then that one is not, like the odd socks of Dr Bertlmann. Chance and plans
made at home may bring the score to 2 and no further, says the rule on the glass. It goes to 2.83: TILT. The big
bell is Bell, he is his own clapper. Playfield art of the sixties, all points and corners."""

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

from artists import Sheet, bobs, helix, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

INK, PAPER, PINK, TEAL, YELLOW, ORANGE, NAVY, CREAM = (
    col(c)
    for c in (
        "#17131f",
        "#fff8e6",
        "#ff4f9a",
        "#12a7a0",
        "#ffd23a",
        "#f4702a",
        "#23265e",
        "#ffe7b0",
    )
)
SOCKS = (TEAL, YELLOW, ORANGE, col("#7ed957"), col("#5ab0ff"))  # all of them not pink
FONT = FontProperties(family="DejaVu Sans", weight="bold", style="oblique")
STOP, TILT = 7.6, 9.2
R = 21  # of a ball
LEFT, RIGHT, LOW, HIGH = 50, 462, 150, 850
MIRROR = lambda z: 1080 - np.conj(z)


def motion(rng):
    s = Scene(g=9.0, d=0.004, half=5.4)
    s.pin = []
    for x, y, k in ((-4.1, 1.9, 30), (-2.5, 0.35, 24), (-4.0, -1.1, 26), (-2.35, -2.25, 30)):
        q = s.node((x, y), 0.3, 0.6)  # the bumpers stand on springs
        _home(s, q, k / 4)
        s.vel[q] = tuple(rng.uniform(1.2, 2.4, 2) * rng.choice((-1, 1), 2))
        s.pin.append(q)
    for a, b in zip(s.pin, s.pin[1:]):
        s.edge(a, b, 14, "coil")
    top = s.node((0, 3.05), 0.1)
    s.drive[top] = _sway(rng, 0.10, 0.04, 0.5, 0.9)
    s.pendulum(
        top, 1.35, rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), (0.35, 0.35), rng.uniform(-1, 1)
    )
    peg = s.node((-3.2, 3.3), 0.1)  # one of the socks
    s.drive[peg] = _sway(rng, 0.10, 0.06, 0.6, 1.0)
    s.pendulum(
        peg, 0.55, rng.uniform(1.5, 2.6) * rng.choice((-1, 1)), (0.12, 0.2), rng.uniform(-4, 4)
    )
    return s


def _roll(st, q, v, start, seed):
    """One ball: gravity, walls, bumpers that hit back, flippers that never miss."""
    r = np.random.default_rng(seed)
    n = 10
    dt = 1 / 24 / n
    out, hits = np.full(st.T, np.nan + 0j), []
    pins = np.array([st.Z(st.node[p]) for p in st.s.pin])
    rad = np.array((66, 60, 64, 58)) + R
    last = -1.0
    for f in range(start, st.T):
        out[f] = q
        a, b = pins[:, f], pins[:, min(f + 1, st.T - 1)]
        for i in range(n):
            t = (f + i / n) / 24
            v = v - 760j * dt
            q = q + v * dt
            d = q - (a + (b - a) * i / n)
            near = np.flatnonzero(abs(d) < rad)
            for k in near:
                e = d[k] / (abs(d[k]) + 1e-6)
                q = q + e * (rad[k] - abs(d[k]))
                along = (v * e.conjugate()).real
                if along < 0:
                    v = v - 2 * along * e + 330 * e
                    if t - last > 0.05:
                        hits.append((t, int(k)))
                        last = t
            if q.real < LEFT + R and v.real < 0 or q.real > RIGHT - R and v.real > 0:
                v = complex(-0.9 * v.real, v.imag)
                q = complex(np.clip(q.real, LEFT + R, RIGHT - R), q.imag)
            if q.imag > HIGH - R and v.imag > 0:
                v = complex(v.real, -0.8 * v.imag)
            if q.imag < LOW + R and v.imag < 0:
                v = complex(r.uniform(-420, 420), r.uniform(960, 1180))
                hits.append((t, 9 if q.real < 256 else 10))
            if abs(v) > 1150:
                v = v * 1150 / abs(v)
    return out, hits


def ground(st):
    st.balls = [_roll(st, 256 + 780j, 260 - 100j, 0, 3)]
    first = min(st.T - 1, int(24 * TILT))
    for k in range(5):  # when it goes, it goes
        a = 2.2 + 0.5 * k
        st.balls.append(
            _roll(st, 256 + 800j, 700 * np.exp(1j * a), min(st.T - 1, first + 3 * k), 11 + k)
        )
    sh = Sheet(_byte(np.ones((W, W, 3)) * NAVY))
    r = np.random.default_rng(5)
    for m in (0, 1):
        side = (lambda z: z) if m == 0 else MIRROR
        one, two = (TEAL, CREAM) if m == 0 else (ORANGE, CREAM)
        field = np.array([40 + 40j, 474 + 40j, 474 + 640j, 400 + 868j, 40 + 868j])
        sh.fill(side(field), two)
        c = 256 + 470j
        for k in range(11):  # rays, none of them the same
            a = 2 * np.pi * k / 11 + r.uniform(-0.1, 0.1)
            z = np.array(
                [c, c + 760 * np.exp(1j * a), c + 760 * np.exp(1j * (a + r.uniform(0.16, 0.34)))]
            )
            x = np.clip(z.real, 44, 470) + 1j * np.clip(z.imag, 44, 864)
            sh.fill(side(x), one)
        for k in range(16):  # splinters
            q = r.uniform(70, 440) + 1j * r.uniform(170, 830)
            e = r.uniform(16, 44) * np.exp(1j * r.uniform(0, 6))
            sh.fill(
                side(np.array([q + e, q + 0.3j * e, q - 0.9 * e, q - 0.25j * e])),
                (YELLOW, PINK, NAVY, PAPER)[k % 4],
            )
        rail = np.array([40 + 40j, 40 + 868j, 474 + 868j, 474 + 40j])
        sh.line(side(rail), 26, INK)
        sh.line(side(rail), 13, PAPER)
    sh.fill([478 + 0j, 602 + 0j, 602 + 700j, 478 + 700j], INK)
    sh.fill([0, W, W + 44j, 44j], INK)
    sh.fill([888j, W + 888j, W + 1j * W, 1j * W], INK)
    return sh.image


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _words(sh, words, q, size, c, rot=0.0, edge=None, w=0.0, wide=0.9):
    p = TextPath((0, 0), words, size=size, prop=FONT)
    v = p.vertices[:, 0] * wide + 1j * p.vertices[:, 1]
    v = q + (v - v.real.max() / 2) * np.exp(1j * rot)
    path = Path(np.column_stack([v.real, v.imag]), p.codes)
    if edge is not None:
        sh._draw(path, edge, edge, w, 1)
    sh._draw(path, c, None, 0, 1)


def _count(t):
    """The score climbs by jolts, sticks at 2, and then does not."""
    up = 2 * min(1, t / 6.2)
    v = np.floor(up * 9) / 9 + _ease((up * 9) % 1 * 3) / 9
    v = min(v, 2.0)
    if t > TILT:
        u = t - TILT
        v += 0.828 * (1 - np.exp(-3.0 * u) * np.cos(8 * u))
    return min(v, 3.0)


def _sock(sh, q, e, r, kind, w):
    X = lambda x, y: q + r * e * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    z = P(
        (-0.35, 0.85),
        (0.30, 0.85),
        (0.30, 0.0),
        (0.95, -0.35),
        (0.98, -0.72),
        (0.1, -0.78),
        (-0.40, -0.40),
    )
    c = PINK if kind is None else SOCKS[kind]
    sh.fill(z, c, 1, INK, w)
    if kind is not None:
        for y in (0.45, 0.1):
            sh.line(P((-0.34, y), (0.29, y)), 0.17 * r, INK if kind % 2 else PAPER, 1, "butt")
        sh.line(P((0.5, -0.12), (0.42, -0.74)), 0.17 * r, INK if kind % 2 else PAPER, 1, "butt")
    sh.fill(P((-0.42, 0.72), (0.37, 0.72), (0.37, 1.0), (-0.42, 1.0)), PAPER, 1, INK, 0.7 * w)


def _bumper(sh, q, r, hit, kind, t, flip):
    """Skirt, ring, cap, and a sock on the cap."""
    k = 1 + 0.22 * hit * np.cos(30 * t)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    if hit > 0.05:
        sh.glow(oval(q, 1.7 * r, 1.7 * r), YELLOW, 22, 0.9 * hit)
        star = q + r * (1.35 + 0.75 * hit) * np.where(np.arange(24) % 2, 0.72, 1.0) * np.exp(
            1j * (a + 3 * t)
        )
        sh.fill(star, YELLOW, 1, INK, 7)
    sh.fill(
        q + r * 1.10 * k * np.where(np.arange(24) % 2, 0.88, 1.0) * np.exp(1j * (a + 0.2 * t)),
        ORANGE if flip else TEAL,
        1,
        INK,
        8,
    )
    sh.dot(q, 0.80 * r * k, PAPER if hit < 0.3 else YELLOW, edge=INK, w=6)
    _sock(
        sh,
        q - 0.10 * r,
        (
            np.exp(1j * (0.25 * np.sin(4 * t) + 0.6 * hit))
            if not flip
            else np.exp(-0.25j * np.sin(4 * t))
        ),
        0.62 * r * k,
        kind,
        5,
    )


def _lamp(sh, q, r, on, c):
    sh.dot(q, r, c if on else c * 0.38 + 0.05, edge=INK, w=5)
    if on:
        sh.glow(oval(q, 1.5 * r, 1.5 * r), c * 0.5 + 0.5, 9, 0.6)
        sh.dot(q - 0.3 * r + 0.3j * r, 0.25 * r, PAPER)


def _flipper(sh, q, m, lift):
    e = m * np.exp(1j * m * (-0.46 + 0.95 * lift))
    z = [q + e * p for p in (24j, 118 + 10j, 128, 118 - 10j, -24j, -20 - 14j, -20 + 14j)]
    sh.fill(z, PINK if m > 0 else YELLOW, 1, INK, 8)
    sh.dot(q, 11, PAPER, edge=INK, w=6)


def _bell_head(sh, X, k, t, look, wild):
    """Pointed like everybody on a playfield: red hair, red beard, steel glasses."""
    P = lambda *v: [X(*p) for p in v]
    red, dark, skin = col("#e4571b"), col("#a5310f"), col("#ffc9a0")
    j = lambda i: 0.07 * np.sin(11 * t + 1.7 * i) * (0.4 + wild)
    hair = [
        (-0.80, -0.1),
        (-1.02, 0.35),
        (-0.90, 0.60 + j(1)),
        (-1.18, 0.95 + j(2)),
        (-0.76, 1.10),
        (-0.72, 1.55 + j(3)),
        (-0.34, 1.34),
        (-0.05, 1.78 + j(4)),
        (0.20, 1.38),
        (0.62, 1.66 + j(5)),
        (0.68, 1.22),
        (1.14, 1.18 + j(6)),
        (0.92, 0.72),
        (1.10, 0.38),
        (0.80, -0.1),
    ]
    sh.fill(P(*hair), red, 1, INK, 9 * k)
    for m in (-1, 1):
        sh.fill(
            P((0.76 * m, 0.22), (1.02 * m, 0.30), (0.96 * m, -0.16), (0.76 * m, -0.24)),
            skin,
            1,
            INK,
            7 * k,
        )
    sh.fill(
        P(
            (-0.78, 0.40),
            (-0.52, 0.92),
            (0.44, 0.96),
            (0.78, 0.44),
            (0.80, -0.30),
            (0.40, -0.95),
            (-0.40, -0.95),
            (-0.80, -0.30),
        ),
        skin,
        1,
        INK,
        8 * k,
    )
    sh.fill(
        P(
            (-0.78, 0.40),
            (-0.52, 0.92),
            (-0.30, 0.62),
            (-0.04, 0.95),
            (0.16, 0.66),
            (0.46, 0.95),
            (0.78, 0.44),
            (0.66, 1.10),
            (-0.60, 1.10),
        ),
        red,
    )
    sh.fill(P((0.44, 0.44), (0.76, 0.40), (0.78, -0.30), (0.52, -0.50)), col("#f29a6c"))
    drop = 0.10 + 0.22 * wild * abs(np.sin(9 * t))
    beard = [
        (-0.84, -0.02),
        (-0.66, -0.20),
        (-0.40, -0.34),
        (-0.16, -0.24),
        (0, -0.32),
        (0.16, -0.24),
        (0.40, -0.34),
        (0.66, -0.20),
        (0.84, -0.02),
        (0.88, -0.60 + j(7)),
        (0.60, -0.92),
        (0.52, -1.30 + j(8) - drop),
        (0.22, -1.12 - drop),
        (0.02, -1.62 + j(9) - drop),
        (-0.20, -1.14 - drop),
        (-0.50, -1.34 + j(10) - drop),
        (-0.60, -0.92),
        (-0.90, -0.62 + j(11)),
    ]
    sh.fill(P(*beard), red, 1, INK, 8 * k)
    for x in (-0.5, -0.2, 0.12, 0.42):
        sh.fill(P((x, -0.78), (x + 0.12, -0.82), (0.9 * x + 0.02, -1.14 - drop)), dark)
    sh.fill(P((-0.34, -0.47), (0.36, -0.47), (0.24, -0.58 - drop), (-0.20, -0.58 - drop)), INK)
    sh.fill(P((-0.30, -0.485), (0.32, -0.485), (0.26, -0.555), (-0.24, -0.555)), PAPER)
    sh.fill(
        P((-0.06, 0.22), (0.10, 0.22), (0.24, -0.20), (-0.02, -0.26), (-0.14, -0.16)),
        skin * 0.93,
        1,
        INK,
        6 * k,
    )
    for m in (-1, 1):
        q = X(0.37 * m, 0.16)
        glass = P((0.10 * m, 0.38), (0.66 * m, 0.40), (0.62 * m, -0.06), (0.16 * m, -0.08))
        sh.fill(glass, PAPER, 1, INK, 8 * k)
        sh.dot(q + 11 * k * look, 12 * k, TEAL)
        sh.dot(q + 11 * k * look, 6 * k, INK)
        sh.fill(
            P(
                (0.10 * m, 0.52 + 0.1 * wild),
                (0.70 * m, 0.64 + 0.1 * wild),
                (0.66 * m, 0.50 + 0.1 * wild),
            ),
            dark,
            1,
            INK,
            4 * k,
        )
    sh.line(P((-0.10, 0.24), (0.10, 0.24)), 7 * k, INK)


def paint(sh, st, f, t):
    s = st.s
    tilt = max(0.0, t - TILT)
    wild = float(t > TILT)
    quake = (13 * np.exp(-1.1 * tilt) + 3) * wild
    pins = [st.Z(st.node[p, f]) for p in s.pin]
    hits = [h for _, hs in st.balls for h in hs if h[0] <= t]
    main = [h for h in st.balls[0][1] if h[0] <= t]
    turns = len(main)
    kind = (turns * 2 + 1) % len(SOCKS)
    pink_left = (turns * turns + turns // 2) % 3 != 1
    force = np.zeros(11)
    for when, k in hits[-60:]:
        force[k] = max(force[k], np.exp(-6 * (t - when)))
    B = list(bobs(st, f))
    sides = ((lambda z: z), MIRROR)
    # inserts in the wood: arrows and lamps that run
    for m, side in enumerate(sides):
        for k in range(9):
            a = 0.55 + 0.26 * k
            q = 256 + 232j + 150 * np.exp(1j * a) * (1 + 0.1j)
            on = (int(9 * t) + k) % (3 if wild else 5) == 0
            _lamp(sh, complex(side(q)), 12, on, (PINK, YELLOW, TEAL)[k % 3])
        for k in range(7):
            q = 72 + 1j * (250 + 82 * k)
            on = (int(12 * t) - k) % (2 if wild else 4) == 0
            z = side(np.array([q - 15 - 14j, q + 15 - 14j, q + 22j]))
            sh.fill(z, YELLOW if on else ORANGE * 0.6, 1, INK, 5)
        # springs between the bumpers
        for a, b in zip(pins, pins[1:]):
            z = side(helix(a, b, 8, 17))
            sh.line(z, 13, INK)
            sh.line(z, 6, PAPER)
        joints = B[1][0]
        z = side(joints)
        sh.line(z, 11, INK)
        sh.line(z, 4, PAPER)
        up = B[1][1] * -1j
        here = pink_left if m == 0 else not pink_left
        _sock(sh, complex(z[-1]), up if m == 0 else np.conj(up), 52, None if here else kind, 7)
    for m, side in enumerate(sides):
        here = pink_left if m == 0 else not pink_left
        for k, q in enumerate(pins):
            _bumper(
                sh,
                complex(side(q)),
                (66, 60, 64, 58)[k],
                force[k],
                None if here else (kind + k) % 5,
                t,
                m == 1,
            )
        for w, x in ((9, 122), (10, 392)):
            _flipper(
                sh,
                complex(side(x + 138j)),
                (1 if w == 9 else -1) * (1 if m == 0 else -1),
                min(1, 1.6 * force[w]),
            )
    # the balls, two by two
    for n, (path, _) in enumerate(st.balls):
        if not np.isfinite(path[f]):
            continue
        for m, side in enumerate(sides):
            here = (pink_left if m == 0 else not pink_left) ^ (n % 2 == 1)
            c = PINK if here else SOCKS[(kind + n) % 5]
            tail = path[max(0, f - 13) : f + 1]
            tail = side(tail[np.isfinite(tail)])
            if len(tail) > 2:
                sh.tape(tail, np.linspace(0, 34, len(tail)) + 7, INK)
                sh.tape(tail, np.linspace(0, 34, len(tail)), c)
            q = complex(side(path[f]))
            sh.dot(q, R + 3, c, edge=INK, w=7)
            sh.dot(q, 0.62 * R, PAPER)
            sh.dot(q + 4 - 4j, 0.40 * R, c)
    # what one half says and the other half cannot have heard
    if main and not wild:
        when = main[-1][0]
        u = t - when
        if u < 0.85:
            q = st.balls[0][0][min(st.T - 1, int(24 * when))]
            q = complex(np.clip(q.real, 150, 370), min(q.imag + 70 + 40 * u, 815))
            for m, side in enumerate(sides):
                here = pink_left if m == 0 else not pink_left
                pop = 1 + 0.5 * np.exp(-14 * u)
                _words(
                    sh,
                    "PINK!" if here else "NOT PINK!",
                    complex(side(q)),
                    (46 if here else 40) * pop,
                    PINK if here else SOCKS[kind],
                    0.10 * (1 - 2 * m),
                    INK,
                    15,
                )
    # the column between them: the score
    v = _count(t)
    y = lambda x: 70 + 490 * x / 3
    for k in range(28):
        x = 3 * (k + 0.5) / 28
        on = x < v
        c = TEAL if x < 1 else YELLOW if x < 2 else PINK
        shake = 5 * wild * np.sin(40 * t + k)
        z = [
            505 + shake + 1j * (y(x) - 7),
            575 + shake + 1j * (y(x) - 7),
            575 + shake + 1j * (y(x) + 7),
            505 + shake + 1j * (y(x) + 7),
        ]
        sh.fill(z, c if on else c * 0.25)
    for m in (-1, 1):  # the bar that ought to hold
        hinge = 540 + 60 * m + 1j * (y(2) + 4 + (6 * np.sin(50 * t) if STOP < t < TILT else 0))
        swing = np.exp(-1.25j * m * (1 - np.exp(-7 * tilt) * np.cos(15 * tilt)) * wild)
        sh.line([hinge, hinge - 60 * m * swing], 24, INK)
        sh.line([hinge, hinge - 60 * m * swing], 14, PAPER)
    # Bell: the bell swings, and he in it
    joints, up, _ = B[0]
    piv, mid, end = joints
    d = (piv - mid) / abs(piv - mid)
    end = mid + (end - mid) * 0.95
    X = lambda x, y_: piv - 42 * d + 100 * d * (y_ - 1j * x)
    rope = helix(540 + 900j, piv, 4, 12)
    sh.line(rope, 13, INK)
    sh.line(rope, 6, YELLOW)
    body = curve([X(-0.30, 0.2), X(-0.62, -0.35), X(-0.78, -1.0), X(-1.35, -1.45)], 24)
    other = curve([X(1.35, -1.45), X(0.78, -1.0), X(0.62, -0.35), X(0.30, 0.2)], 24)
    sh.fill([*body, *other], YELLOW, 1, INK, 11)
    sh.fill(
        [
            X(-0.05, 0.12),
            X(0.12, 0.12),
            X(0.34, -0.45),
            X(0.62, -1.28),
            X(0.30, -1.30),
            X(0.12, -0.5),
        ],
        ORANGE,
    )
    sh.fill([X(-0.36, -0.1), X(-0.24, -0.1), X(-0.56, -1.05), X(-0.80, -1.15)], PAPER)
    sh.fill([X(-1.40, -1.40), X(1.40, -1.40), X(1.30, -1.66), X(-1.30, -1.66)], ORANGE, 1, INK, 10)
    sh.dot(X(0, 0.28), 21, ORANGE, edge=INK, w=9)
    sh.line([mid, end], 24, INK)
    sh.line([mid, end], 11, PAPER)
    ball = st.balls[0][0][f]
    left = np.sin(3.2 * t) > 0
    goal = ball if left else MIRROR(ball)
    look = (goal - end) / (abs(goal - end) + 1)
    e = np.exp(1j * 0.55 * np.angle((end - mid) * 1j))
    _bell_head(sh, lambda x, y_: end + 88 * e * complex(x, y_), 0.88, t, look, 0.35 + 0.65 * wild)
    ring = abs(np.angle((end - mid) / (mid - piv)))
    if ring > 0.75:
        for m in (-1, 1):
            for k in range(3):
                q = mid + 60 * d
                sh.line(
                    q
                    + (175 + 26 * k) * np.exp(1j * (np.pi * (m < 0) + np.linspace(-0.22, 0.22, 8))),
                    8,
                    INK,
                )
        _words(
            sh,
            "DING!" if (end - mid).real > 0 else "DONG!",
            mid + (230 if (end - mid).real > 0 else -230) + 70j,
            50,
            YELLOW,
            0.1,
            INK,
            16,
        )
    # the glass above
    sh.fill([892j, W + 892j, W + 1j * W, 1j * W], NAVY)
    for k in range(24):
        a = -3 + 47 * k
        sh.fill(
            [a + 1j * W, a + 26 + 1j * W, a + 13 + 1j * (W - 26)],
            (PINK, YELLOW)[(k + int(4 * t)) % 2],
        )
    sh.line([892j, W + 892j], 18, INK)
    sh.line([892j, W + 892j], 7, YELLOW)
    if wild:
        u = min(1, tilt / 0.12)
        for k, ch in enumerate("TILT!"):
            q = 540 + 118 * (k - 2) + 1j * (934 + 16 * np.sin(14 * t + k))
            _words(
                sh,
                ch,
                q,
                116 * u + 1,
                (PINK, YELLOW)[(k + int(3 * t)) % 2],
                0.16 * np.sin(11 * t + 2 * k),
                INK,
                24,
            )
    elif t > STOP:
        _words(sh, "MAXIMUM IS 2", 540 + 938j, 84 + 5 * np.sin(9 * t), YELLOW, 0, INK, 20)
    else:
        _words(sh, "BELL'S THEOREM", 540 + 938j, 82, PAPER, 0, INK, 20)
        _words(sh, "BELL'S THEOREM", 536 + 942j, 82, PINK, 0)
    # reels
    for m in (-1, 1):
        q = 540 + 408 * m + 82j - 30j
        sh.fill([q - 96 - 36j, q + 96 - 36j, q + 96 + 38j, q - 96 + 38j], INK, 1, YELLOW, 7)
        _words(sh, f"{v:.2f}", q - 21j, 60, PAPER if not wild else YELLOW, 0)
    if wild:  # nobody has carried a message, and yet
        k = _ease((tilt - 0.8) / 0.3)
        if k > 0:
            for m, w in ((-1, "NOT"), (1, "LOCAL!")):
                _words(
                    sh,
                    w,
                    540 + 285 * m + 1j * (190 + 18 * np.sin(7 * t + m)),
                    86 * k,
                    PAPER,
                    0.08 * np.sin(6 * t),
                    INK,
                    26,
                )
        r = np.random.default_rng(4)
        c = 540 + 1j * y(2)
        for k in range(11):  # the glass has cracked
            a = 2 * np.pi * k / 11 + r.uniform(-0.2, 0.2)
            far = min(1, tilt / 0.25) * r.uniform(260, 760)
            x = np.linspace(0, 1, 8)
            z = c + far * x * np.exp(1j * (a + 0.25 * r.normal(size=8) * x))
            sh.line(z, 5, PAPER, 0.75)
            sh.line(z + 2 - 2j, 1.6, INK, 0.7)
        dx, dy = int(quake * np.sin(43 * t)), int(quake * np.sin(51 * t))
        sh.im[..., :3] = np.roll(sh.im[..., :3], (dy, dx), (0, 1))
