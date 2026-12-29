"""The night before the duel: "I have no time". The five roots change places as often as they like and the
equation does not notice; that they may do it in so many ways is why no formula can solve it. A penny
print from Épinal, coloured through stencils in a hurry."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, oval, _byte
from bouncing import spun, tumble
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt, _width

INK, PAPER = col("#211a18"), col("#f4ead2")
RED, BLUE, YEL = col("#d8412f"), col("#3b6ea8"), col("#edc046")
GREEN, ROSE, SKIN = col("#5d9a68"), col("#e79aa0"), col("#f3cfae")
COATS = (BLUE, RED, GREEN, YEL, ROSE)
OFF = 5 - 4j  # the stencil never lies where the block was
PLACE = 168 + 186 * np.arange(5) + 292j
# in turn: a swap, a cycle of three, two swaps, a cycle of five, ...
MOVES = (
    (1, 0, 2, 3, 4),
    (0, 1, 3, 4, 2),
    (4, 3, 2, 1, 0),
    (1, 2, 3, 4, 0),
    (0, 4, 2, 3, 1),
    (2, 1, 0, 4, 3),
    (3, 0, 4, 2, 1),
)

# they hurry more and more: the time at which each move begins
CUE = np.cumsum([0.0] + [max(0.62, 1.9 * 0.87**k) for k in range(40)])


def motion(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.men = []
    for i in range(5):
        q = s.node((-3.7 + 1.86 * i, -2.4), 0.3, 0.6)
        _home(s, q, 5)
        s.vel[q] = (rng.uniform(-0.8, 0.8), rng.uniform(1.4, 2.2) * rng.choice((-1, 1)))
        s.men.append(q)
    for a, b in zip(s.men, s.men[1:]):
        s.edge(a, b, 4 * k, "hide")
    s.hero = s.node((-2.75, 2.35), 0.4, 2.0)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(1.1, 1.5) * rng.choice((-1, 1)), 1.2)
    s.sheet = [s.node((0.0 + 0.55 * i, 3.3), 0.1, 0.12) for i in range(9)]
    for i, q in enumerate(s.sheet):
        if i in (0, 8):
            s.drive[q] = ((0, 0.04), (1, 0.7), (0, i))
        else:
            _home(s, q, 1.4)
            s.vel[q] = (0, rng.uniform(1.8, 2.8) * np.sin(3 * np.pi * i / 8))
    for a, b in zip(s.sheet, s.sheet[1:]):
        s.edge(a, b, 24 * k, "hide")
    for x, long in ((-0.35, 0.6), (4.35, 0.6), (2.0, 0.42)):
        top = s.node((x, 4.3), 0.1)
        s.drive[top] = _sway(rng, 0.22, 0.05, 0.6, 1.0)
        s.pendulum(top, long, rng.uniform(1.3, 2.4) * rng.choice((-1, 1)), (0.12, 0.28), 1.0)
    s.seed = int(rng.integers(1 << 30))
    return s


def _turned(k, t):
    """How much of its somersault the root ``k`` has done; only every third move has one."""
    turn = int(np.searchsorted(CUE, t, "right")) - 1
    beat = CUE[turn + 1] - CUE[turn]
    u = float(np.clip((t - CUE[turn] - 0.42 * beat) / (0.5 * beat), 0, 1))
    return u * u * (3 - 2 * u) if (k + turn) % 3 == 0 else 0.0


def _cut(sh, z, c, w=5):
    """Colour through a stencil, then the black line of the block."""
    z = np.asarray(z, complex)
    if c is not None:
        sh.fill(z + OFF, c, 0.92)
    sh.line(np.append(z, z[:2]), w, INK)


def ground(st):
    sh = Sheet(_byte(PAPER * (1 + 0.022 * noise(3, 0.9) + 0.025 * noise(4, 40))[..., None]))
    for d, w in ((26, 9), (44, 3)):
        sh.line(
            [
                d + 1j * d,
                W - d + 1j * d,
                W - d + 1j * (W - d),
                d + 1j * (W - d),
                d + 1j * d,
                2 * d + 1j * d,
            ],
            w,
            INK,
        )
    # a meadow, a wall and the first light
    _cut(sh, [48 + 118j, 1032 + 118j, 1032 + 238j, 48 + 238j], GREEN * 1.12)
    for k in range(60):
        q = 62 + 16.2 * k + 1j * (132 + 41 * ((k * 7) % 5) / 2)
        sh.line([q, q + 3 + 14j], 3, INK)
    for k in range(15):  # a wood in the manner of toys
        x = 82 + 66 * k
        h = 62 + 24 * ((k * 5) % 3)
        sh.line([x + 238j, x + 1j * (238 + h)], 6, INK)
        _cut(sh, oval(x + 1j * (238 + h), 31, 41), (GREEN, YEL, GREEN)[k % 3], 4)
        for j in range(3):
            sh.line([x - 14 + 9 * j + 1j * (222 + h), x - 6 + 9 * j + 1j * (252 + h)], 2.5, INK)
    sh.fill([48 + 48j, 1032 + 48j, 1032 + 116j, 48 + 116j], PAPER)
    sh.line([48 + 118j, 1032 + 118j], 5, INK)
    sh.text("LES CINQ RACINES", 540 + 66j, 46, INK, 1, 0, "DejaVu Serif")
    r = np.random.default_rng(st.s.seed)
    st.size = r.uniform(17, 30, 11)
    st.born = 0.8 + 1.15 * np.arange(11)  # what he crumples up joins the dance
    st.ball, st.turn = tumble(
        r, 420 + 20 * np.arange(11) + 700j, st.size, (50, 1030, 122, 1030), st.T, hop=(700, 1250)
    )
    return sh.image


def _crumpled(sh, q, r, turn, k):
    e = np.exp(1j * turn) * r
    a = np.arange(9) * 2 * np.pi / 9
    rim = q + e * (1 + 0.16 * np.sin(4 * a + k)) * np.exp(1j * a)
    _cut(sh, rim, PAPER, 4)
    for i in (0, 3, 6):
        sh.line([rim[i], q + 0.25 * e * np.exp(1j * i), rim[(i + 4) % 9]], 2.5, INK)
    sh.line([q - 0.5 * e, q + 0.4 * e], 4, BLUE)


def _seat(k, t):
    """Where the root ``k`` stands, and how far it is on its way."""
    now, turn = np.arange(5), int(np.searchsorted(CUE, t, "right")) - 1
    beat = CUE[turn + 1] - CUE[turn]
    for j in range(turn):
        now = np.array(MOVES[j % len(MOVES)])[now]
    then = np.array(MOVES[turn % len(MOVES)])[now]
    u = np.clip((t - CUE[turn] - 0.42 * beat) / (0.5 * beat), 0, 1)
    u = u * u * (3 - 2 * u)
    a, b = PLACE[now[k]], PLACE[then[k]]
    side = np.sign((b - a).real)
    return (
        a
        + (b - a) * u
        + 1j * np.sin(np.pi * u) * side * (45 + 0.26 * abs(b - a))
        + (1j * 150 * np.sin(np.pi * u) if (k + turn) % 3 == 0 and a != b else 0),
        (np.sin(np.pi * u) if a != b else 0.0),
        side,
    )


def _soldier(sh, q, k, run, side, t):
    c = COATS[k]
    P = lambda x, y: q + x + 1j * y
    for m in (-1, 1):  # they march on the spot, and run when called
        a = (0.10 + 0.55 * run) * np.sin((6 + 12 * (run > 0)) * t + (m > 0) * np.pi + k)
        hip = P(17 * m, -52)
        foot = hip + 78 * np.exp(1j * (a - np.pi / 2))
        for w, ink in ((25, INK), (15, PAPER)):
            sh.line([hip, foot], w, ink)
        sh.line([foot, foot + 17 * (side or m)], 17, INK)
    coat = [
        P(-40, 40),
        P(40, 40),
        P(46, -26),
        P(58, -74),
        P(16, -58),
        P(0, -52),
        P(-16, -58),
        P(-58, -74),
        P(-46, -26),
    ]
    _cut(sh, coat, c)
    sh.line([P(-38, 38), P(38, -40)], 13, INK)
    sh.line([P(-38, 38), P(38, -40)], 7, PAPER)
    sh.line([P(38, 38), P(-38, -40)], 13, INK)
    sh.line([P(38, 38), P(-38, -40)], 7, PAPER)
    sh.dot(P(0, -2), 26, PAPER, 1, 1, 0, INK, 4)
    sh.text("x" + "₁₂₃₄₅"[k], P(-1, -11), 34, INK, 1, 0, "DejaVu Serif")
    for m in (-1, 1):
        a = 0.35 * np.sin(6 * t + k + m) + 0.9 * run
        hand = P(46 * m, 28) + 62 * np.exp(1j * (-np.pi / 2 + m * (0.35 + a)))
        for w, ink in ((24, INK), (14, c)):
            sh.line([P(43 * m, 28), hand], w, ink)
        sh.dot(hand, 10, SKIN, 1, 1, 0, INK, 4)
    h = P(0, 74)
    z = helix(P(0, 40), h - 26j, 3, 9, 14)
    sh.line(z, 7, INK)
    _cut(sh, oval(h, 31, 34), SKIN)
    e = 7 * side * (run > 0.02)
    for m in (-1, 1):
        sh.dot(h + 11 * m + e + 5j, 4.5, INK)
        sh.line([h + 11 * m + e - 7 + 15j, h + 11 * m + e + 7 + 1j * (15 + 5 * run)], 3.5, INK)
        sh.dot(h + 18 * m - 6j, 6.5, RED, 0.75)
    style = k % 5  # each root has its own moustache
    if style == 0:
        sh.line(h - 9j + 16 * np.exp(1j * np.linspace(3.5, 5.9, 9)) + 9j, 5, INK)
    elif style == 1:
        for m in (-1, 1):
            sh.tape(
                curve([h - 10j, h + 13 * m - 13j, h + 27 * m - 3j], 9), np.linspace(9, 2, 9), INK
            )
    elif style == 2:
        sh.line([h - 9 - 11j, h + 9 - 11j], 8, INK)
    elif style == 3:
        sh.fill([h - 13 - 18j, h + 13 - 18j, h - 40j], INK)
    sh.fill(oval(h - 17j, 6 + 3 * run, 2 + 7 * run), INK)
    hat = h + 26j + 1j * (15 * run + 2 * abs(np.sin(6 * t + k)))
    _cut(
        sh,
        [
            hat - 58,
            *curve([hat - 58, hat - 34 + 31j, hat + 44j, hat + 34 + 31j, hat + 58], 18),
            hat + 58,
            hat - 5j,
        ],
        (INK, BLUE, INK, RED, INK)[k],
        5,
    )
    plume = curve([hat + 34j, hat + 10 + 70j, hat - side * 16 * run + 30 + 78j], 12)
    sh.tape(plume, np.linspace(8, 20, 12), INK)
    sh.tape(plume, np.linspace(3, 12, 12), COATS[(k + 2) % 5])


def paint(sh, st, f, t):
    s = st.s
    # the equation, on a ribbon; it is the same after every move
    z = curve(st.Z(st.node[s.sheet, f]), 90)
    top, low = z + 28j, z - 165j
    _cut(sh, [*top, *low[::-1]], PAPER * 1.02)
    for k, line in enumerate(("x⁵ − x − 1 = 0", "S₅ : 120")):
        q = z[45] - 1j * (56 + 74 * k)
        a = np.angle(z[60] - z[30])
        sh.text(line, q, 51 if k == 0 else 44, INK if k == 0 else RED, 1, a, "DejaVu Serif")
    # the margin of his manuscript
    for i in range(3):
        words = "je n'ai pas le temps"
        u = np.clip((t - 1.0 - 4.2 * i) / 2.6, 0, 1)
        n = int(u * len(words))
        at = [
            578 + 0.36 * (_width(words[: j + 1]) - 0.5 * _width(ch)) if ch != " " else 0
            for j, ch in enumerate(words)
        ]
        y = 588 - 47 * i
        sh.line([560 + 1j * (y - 8), 1010 + 1j * (y - 8)], 2, col("#b9a98c"))
        for j, ch in enumerate(words[:n]):
            if ch != " ":
                sh.text(
                    ch,
                    at[j] + 1j * (y + 2 * np.sin(3 * j + i)),
                    36,
                    BLUE if i % 2 else INK,
                    1,
                    0.05 * np.sin(2 * j),
                )
        if 0 < u < 1:
            q = max(at[: n + 1]) + 12 + 1j * (y + 4)
            e = np.exp(1j * (0.95 + 0.14 * np.sin(26 * t)))
            _cut(
                sh,
                loop(
                    [
                        q + 34 * e,
                        q + e * (70 + 20j),
                        q + e * (150 + 14j),
                        q + e * (182 + 0j),
                        q + e * (140 - 16j),
                        q + e * (70 - 14j),
                    ],
                    40,
                ),
                YEL,
                4,
            )
            sh.line([q, q + 172 * e], 5, INK)
    # the candle burns down like a fuse
    left = np.clip(1 - t / 15.6, 0, 1)
    base = 452 + 524j
    tall = 30 + 235 * left
    _cut(sh, [base - 48, base + 48, base + 30 - 22j, base - 30 - 22j], YEL)
    wax = helix(base + 4j, base + 1j * tall, 9, 15)
    sh.line(wax, 27, INK)
    sh.line(wax, 17, PAPER)
    tip = base + 1j * (tall + 8)
    sh.line([tip - 6j, tip + 14j], 5, INK)
    fl = 1 + 0.16 * np.sin(19 * t) + 0.08 * np.sin(31 * t)
    w = 5 * np.sin(7 * t)
    for r, c in ((1.0, RED), (0.62, YEL)):
        flame = loop(
            [
                tip + 6j,
                tip + r * (20 + 26j),
                tip + w * r + r * 78j * fl + 6j,
                tip + r * (-20 + 26j),
            ],
            40,
        )
        if r == 1.0:
            _cut(sh, flame, c, 4)
        else:
            sh.fill(flame, c)
    for k in range(12):
        a = 2 * np.pi * k / 12 + 0.3 * t
        d = 62 + 8 * np.sin(8 * t + 2 * k)
        sh.line(
            [tip + 34j + d * np.exp(1j * a), tip + 34j + (d + 20) * np.exp(1j * a)], 4, YEL * 0.9
        )
    # he does not look up
    c = st.Z(st.node[s.hero, f])
    tone = lambda v: (
        SKIN
        if (v[0] - v[2] > 0.10 and np.mean(v) > 0.5)
        else (
            INK
            if np.mean(v) < 0.30 and v[2] - v[0] < 0.1
            else (BLUE if v[2] - v[0] > 0.05 else (PAPER if np.mean(v) > 0.72 else col("#6b4a3a")))
        )
    )
    look = 0.9 - 0.55j if (t % 4.2) < 3.3 else 1 + 0.3j
    _sit(
        sh, st, c, 126, _tilt(st, s.hero, f) - 0.04 + 0.02 * np.sin(5 * t), t, look, True, tone, 1.6
    )
    for m in (-1, 1):
        sh.dot(c + 58 * m - 36j + OFF, 21, RED, 0.45)
    # the roots
    order = sorted(range(5), key=lambda k: -_seat(k, t)[0].imag)
    where = {}
    for k in order:
        q, run, side = _seat(k, t)
        hop = 0.45 * (st.Z(st.node[s.men[k], f]) - st.Z(st.node[s.men[k], 0]))
        where[k] = (q + hop + 26j * abs(np.sin(9 * t)) * run, run, side)
    line = sorted(where, key=lambda k: where[k][0].real)
    for a, b in zip(line, line[1:]):  # hand in hand, on springs
        p, q = where[a][0] + 58 - 18j, where[b][0] - 58 - 18j
        if (q - p).real > 12:
            z = helix(p, q, 4, 12)
            sh.line(z, 8, INK)
            sh.line(z, 3.5, YEL)
    for k in order:
        q, run, side = where[k]
        jump = np.clip(q.imag - PLACE[0].imag - 60, 0, 170) / 170
        over = -side * 2 * np.pi * _turned(k, t) if jump > 0 else 0.0  # head over heels
        _soldier(spun(sh, q, over), q, k, run, side, t)
    for k, r in enumerate(st.size):
        if t > st.born[k]:
            _crumpled(sh, st.ball[f, k], r * min(1, 5 * (t - st.born[k])), st.turn[f, k], k)
    for joints, up, k in bobs(st, f):  # pistols that nobody should need
        sh.line(joints, 4, INK)
        q = joints[-1]
        d = -1 if k == 1 else 1
        X = lambda x, y: q + 36 * up * (y - 1j * x * d)
        _cut(
            sh,
            [
                X(-0.3, 0.5),
                X(2.0, 0.5),
                X(2.0, 0.12),
                X(0.35, 0.05),
                X(0.0, -0.4),
                X(-0.35, -1.4),
                X(-0.95, -1.2),
                X(-0.7, -0.1),
            ],
            (YEL, RED, GREEN)[k],
            4,
        )
        sh.line(X(0.35, -0.2) + 11 * np.exp(1j * np.linspace(0, 2 * np.pi, 16)), 4, INK)
        bang = (t + 1.3 * k) % 3.6  # they shoot flowers
        far = 1 + 3.2 * np.exp(-2.2 * bang) * (1 - np.exp(-40 * bang)) * (
            1 + 0.3 * np.sin(22 * bang)
        )
        if bang < 0.35:
            for j in range(7):
                puff = X(2.3 + 2 * bang, 0.3) + 60 * bang * np.exp(0.9j * j)
                sh.dot(puff, 26 * (1 - 2.4 * bang) + 2, PAPER, 1, 1, 0, INK, 3)
        stem = curve([X(2.0, 0.3), X(2 + 0.5 * far, 0.35), X(2 + 0.9 * far, 0.3 + 0.4 / far)], 8)
        sh.line(stem, 5, GREEN * 0.8)
        for j in range(5):
            sh.dot(stem[-1] + 11 * np.exp(1.2566j * j), 8, (ROSE, BLUE, RED)[k], 1, 1, 0, INK, 3)
        sh.dot(stem[-1], 5, YEL)
