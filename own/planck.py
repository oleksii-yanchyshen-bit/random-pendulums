"""The ultraviolet catastrophe as a comic strip. By the old theory every stove should blaze with endless
violet light. In "an act of desperation" he cuts the light into pieces; the curve bends down, the
stove purrs, and so does the cat. Flat inks and Ben-Day dots, after Lichtenstein."""

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

from artists import Sheet, bobs, helix, loop, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

BLACK, WHITE, RED = col("#111114"), col("#fffdf6"), col("#e4002b")
YELLOW, BLUE, VIOLET, SKIN = col("#ffd500"), col("#0a5cc2"), col("#7c2ae0"), col("#ff9d96")
PANELS = (
    (30, 566, 1050, 1050),
    (30, 30, 500, 526),
    (540, 30, 1050, 526),
)  # left, bottom, right, top
SNIPS = 5.0 + 0.62 * np.arange(15)
BOLD = FontProperties(family="DejaVu Sans", weight="bold", style="oblique")


def motion(rng):
    s, k = Scene(g=5.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.panel = []
    for x0, y0, x1, y1 in PANELS:
        q = s.node(((x0 + x1) / 200 - 5.4, (y0 + y1) / 200 - 5.4), 0.3, 1.0)
        _home(s, q, 14)
        s.vel[q] = tuple(rng.uniform(0.7, 1.1, 2) * rng.choice((-1, 1), 2))
        s.panel.append(q)
    s.edge(s.panel[0], s.panel[1], 12 * k, "hide")
    s.edge(s.panel[0], s.panel[2], 12 * k, "hide")
    s.edge(s.panel[1], s.panel[2], 12 * k, "hide")
    s.light = [
        s.node((-1.9 + 0.55 * i, 1.0), 0.1, 0.15) for i in range(13)
    ]  # the spectrum is a string
    for i, q in enumerate(s.light):
        if i in (0, 12):
            s.drive[q] = ((0, 0), (1, 1), (0, 0))
        else:
            _home(s, q, 0.8)
            s.vel[q] = (0, rng.uniform(1.4, 2.0) * np.sin(np.pi * i * 3 / 12) + rng.normal(0, 0.5))
    for a, b in zip(s.light, s.light[1:]):
        s.edge(a, b, 26 * k, "light")
    top = s.node((4.45, -0.45), 0.1)  # a price tag
    s.drive[top] = _sway(rng, 0.10, 0.03, 0.5, 0.8)
    s.pendulum(top, 0.5, rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), (0.1, 0.24), 0)
    return s


def _loud(sh, words, q, size, c, rot=0.0, edge=BLACK, w=0.0):
    p = TextPath((0, 0), words, size=size, prop=BOLD)
    v = p.vertices[:, 0] + 1j * p.vertices[:, 1]
    v = q + (v - v.real.max() / 2) * np.exp(1j * rot)
    path = Path(np.column_stack([v.real, v.imag]), p.codes)
    if w:
        sh._draw(path, edge, edge, w, 1)
    sh._draw(path, c, None, 0, 1)


def _star(q, r, n, t, deep=0.62, flat=1.0):
    a = np.pi * np.arange(2 * n) / n
    rad = r * np.where(np.arange(2 * n) % 2, deep, 1 + 0.10 * np.sin(17 * t + 5 * np.arange(2 * n)))
    return q + rad * (np.cos(a) + 1j * flat * np.sin(a))


def ground(st):
    x, y = _COLS, _ROWS
    u, v = (x + y) / 11.0, (x - y) / 11.0
    st.dots = np.hypot(u - np.round(u), v - np.round(v)).astype(np.float32)  # distance to a dot
    return _byte(np.ones((W, W, 3)) * WHITE)


def _dotted(st, im, key, ink, paper, size):
    """Print the areas of the colour ``key`` with dots."""
    v = im.astype(np.float32) / 255
    here = np.clip(1.25 - 5 * abs(v - key.astype(np.float32)).max(-1), 0, 1)[..., None]
    dot = np.clip((size - st.dots) * 9 + 0.5, 0, 1)[..., None]
    return _byte(v + (paper + (ink - paper) * dot - v) * here)


def _calm(t):
    """How far the scissors have tamed the light, 0 to 1; every snip gives it a jerk."""
    since = t - SNIPS[:7]
    done = np.clip(since / 0.16, 0, 1)
    spring = 1 - np.exp(-7 * np.clip(since, 0, 9)) * np.cos(16 * np.clip(since, 0, 9))
    return float(np.sum(done * spring) / 7)


def _balloon(sh, q, w, h, tail, lines, size, wild):
    if wild:
        z = _star(q, 1.0, 13, 0, 0.82)
        z = q + (z - q).real * w * 1.12 + 1j * (z - q).imag * h * 1.18
    else:
        z = oval(q, w, h)
    e = 1j * (tail - q) / abs(tail - q)
    for grow in (7, 0):
        ink = BLACK if grow else WHITE
        sh.fill(q + (z - q) * (1 + grow / 90), ink)
        sh.fill(
            [q + (26 + grow) * e, tail + grow * (tail - q) / abs(tail - q), q - (26 + grow) * e],
            ink,
        )
    for i, words in enumerate(lines):
        _loud(
            sh,
            words,
            q + 1j * (size * 1.18 * ((len(lines) - 1) / 2 - i) - 0.36 * size),
            size,
            BLACK,
        )


def _cat(sh, q, calm, t):
    """Asleep on the stove, when it lets him."""
    if calm > 0.8:
        b = 1 + 0.035 * np.sin(2.2 * t)
        sh.fill(
            loop([q - 78, q - 62 + 48j * b, q + 62j * b, q + 62 + 46j * b, q + 80, q], 50), BLACK
        )
        h = q - 58 + 32j
        sh.line(curve([q + 70 + 8j, q + 96 + 4j, q + 60 - 6j, q + 10 - 2j], 20), 17, BLACK)
        for k in range(3):
            u = (0.35 * t + k / 3) % 1
            _loud(sh, "z", h + 20 + 60 * u + 1j * (60 + 95 * u), 24 + 22 * u, BLACK)
    else:
        q = q + 1j * (46 * abs(np.sin(7 * t)) + 8)
        arch = [
            q - 66 - 10j,
            q - 62 + 42j,
            q - 10 + 100j,
            q + 48 + 60j,
            q + 66 - 10j,
            q + 34 + 20j,
            q - 30 + 26j,
        ]
        z = loop(arch, 72)
        z = z + 11 * (np.arange(72) % 2) * (z - z.mean()) / abs(z - z.mean())  # every hair on end
        sh.fill(z, BLACK)
        tail = curve([q + 50 + 40j, q + 78 + 90j, q + 66 + 150j], 14)
        sh.line(tail, 15, BLACK)
        for k in range(1, 14, 2):
            sh.line([tail[k] - 17, tail[k] + 17], 5, BLACK)
        for x in (-60, -36, 34, 60):
            sh.line([q + x + 6j, q + x * 1.12 - 30j], 13, BLACK)
        h = q - 72 + 62j
    sh.dot(h, 31, BLACK, 1, 0.9)
    for m in (-1, 1):
        sh.fill([h + 27 * m + 6j, h + 24 * m + 45j, h + 5 * m + 24j], BLACK)
        e = h + 12 * m + 3j
        if calm > 0.8:
            sh.line(e + 8 * np.exp(1j * np.linspace(np.pi, 2 * np.pi, 8)), 3.5, YELLOW)
        else:
            sh.dot(e, 10.5, YELLOW)
            sh.dot(e, 3.5, BLACK)


def _stove(sh, st, f, t, calm):
    """Panel one: theory against stove."""
    sh.fill([0, W, W + 1j * W, 1j * W], YELLOW if calm < 0.8 else col("#8fd0f5"))
    burst = 1 - calm
    if burst > 0.03:
        q = 885 + 850j
        for r, c in ((1.0, BLACK), (0.965, VIOLET), (0.70, WHITE), (0.5, RED)):
            sh.fill(
                _star(
                    q, 320 * r * (0.25 + 0.75 * min(1, 0.35 + t / 2.2)) * burst**0.6, 17, t, 0.66
                ),
                c,
            )
    sh.fill([0, W, W + 640j, 640j], WHITE)
    sh.line([640j, W + 640j], 7, BLACK)
    shake = 7 * burst * np.sin(47 * t) + 1j * 5 * burst * np.sin(39 * t)
    q = 175 + 640j + shake
    P = lambda x, y: q + x + 0.74j * y
    for x in (-88, 88):
        sh.fill([P(x - 15, 0), P(x + 15, 0), P(x + 12, 36), P(x - 12, 36)], BLACK)
    sh.fill([P(-118, 30), P(118, 30), P(118, 262), P(-118, 262)], RED, 1, BLACK, 9)
    sh.fill([P(-132, 252), P(132, 252), P(132, 286), P(-132, 286)], RED * 0.8, 1, BLACK, 8)
    sh.fill([P(-80, 70), P(80, 70), P(80, 204), P(-80, 204)], BLACK)
    for k, c in enumerate((col("#ff7a00"), YELLOW) if calm > 0.5 else (VIOLET, WHITE)):
        z = [P(-66 + 34 * k, 74)]
        for i in range(7):
            x = -66 + 22 * i
            tall = (
                (58 if i % 2 else 104) * (1 - 0.42 * k) * (0.72 + 0.28 * np.sin(8 * t + 2 * i + k))
            )
            z.append(P(x * (1 - 0.35 * k), 78 + tall))
        sh.fill([*z, P(66 - 34 * k, 74)], c)
    _cat(sh, q + 216j, calm, t)
    for k, words in enumerate(("1900.",)):
        sh.fill([700 + 578j, 870 + 578j, 870 + 628j, 700 + 628j], YELLOW, 1, BLACK, 5)
        _loud(sh, words, 785 + 590j, 34, BLACK)


def _spectrum(sh, st, f, t, calm, shift):
    """The curve does not care for the frame of its panel until it is tamed."""
    x = np.linspace(0, 1, 13)
    v = 9.5 * x + 1e-6
    good = v**3 / np.expm1(v) / 1.4214
    bad = 2.3 * x**2 * min(1.0, 0.30 + t / 2.6)
    wave = st.Z(st.node[st.s.light, f]).imag - st.Z(st.node[st.s.light, 0]).imag
    y = 655 + 305 * (calm * good + (1 - calm) * bad) + 0.55 * wave
    y = np.maximum(y, 657)
    z = curve(345 + 705 * x + 1j * y + shift, 700)
    sh.fill(
        [*z, z[-1].real + 1j * (642 + shift.imag), z[0].real + 1j * (642 + shift.imag)], WHITE, 0.82
    )
    inks = [col(c) for c in ("#e4002b", "#ff7a00", "#ffd500", "#19a24a", "#0a5cc2", "#7c2ae0")]
    for i in range(6):  # a rainbow below the curve
        a, b = int(700 * i / 6), min(699, int(700 * (i + 1) / 6))
        sh.fill(
            [
                *z[a : b + 1],
                z[b].real + 1j * (642 + shift.imag),
                z[a].real + 1j * (642 + shift.imag),
            ],
            inks[i],
            1,
        )
    e = np.gradient(z)
    e /= abs(e)
    coil = z + 13 * np.exp(1j * np.linspace(0, 84 * np.pi, 700)) * e
    sh.line(coil, 11, BLACK)
    sh.line(coil, 4.5, WHITE)
    if calm < 0.75:
        r = 1.0 + 0.07 * np.sin(13 * t)
        _loud(
            sh,
            "BOOOM!",
            735 + 925j + shift,
            104 * r * min(1, 0.4 + t / 1.6),
            YELLOW,
            0.13,
            BLACK,
            20,
        )
    elif calm > 0.9:
        _loud(sh, "purrr…", 700 + 965j + shift + 5j * np.sin(6 * t), 62, WHITE, 0.05, BLACK, 12)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if v[0] - v[2] > 0.12 and g > 0.42:
        return SKIN
    return BLACK if g < 0.36 else (BLUE if g < 0.55 else WHITE)


def _hero(sh, st, f, t, calm):
    """Panel two: despair, resolve, relief."""
    sh.fill([0, W, W + 1j * W, 1j * W], BLUE if calm < 0.8 else YELLOW)
    c = 255 + 200j
    for k in range(26):  # speed lines
        a = 2 * np.pi * k / 26 + 0.05 * np.sin(3 * t)
        sh.fill(
            [
                c + 210 * np.exp(1j * a),
                c + 640 * np.exp(1j * (a - 0.05)),
                c + 640 * np.exp(1j * (a + 0.05)),
            ],
            WHITE,
        )
    snip = t - SNIPS[SNIPS <= t][-1] if t >= SNIPS[0] else 9.0
    fear = 1 - calm
    c = c + 6 * fear * np.sin(43 * t) + 1j * (10 * np.exp(-6 * snip) + 4 * np.sin(2 * t))
    look = (
        np.exp(1j * (1.2 + 0.5 * np.sin(5 * t)))
        if t < SNIPS[0]
        else (1 - 0.1j if calm < 0.85 else 0.2 - 0.4j)
    )
    _sit(
        sh, st, c, 132, 0.06 * np.sin(2.4 * t) - 0.10 * np.exp(-6 * snip), t, look, True, _tone, 2.0
    )
    if calm < 0.5:  # eyes like saucers
        for d in (-42 + 10j, 37 + 13j):
            sh.dot(c + d, 31 * (1 - calm) ** 0.3, WHITE, 1, 1, 0, BLACK, 6)
            sh.dot(c + d + 11 * look / abs(look), 7, BLACK)
    for k in range(5):  # sweat, as big as in the comics
        u = (0.75 * t + 0.21 * k) % 1
        m = 1 if k % 2 else -1
        q = c + m * (125 + 80 * u) + 1j * (120 + 30 * (k % 3) - 150 * u * u)
        r = 15 * np.clip(1.25 * fear, 0, 1) * (1 - 0.5 * u)
        if r > 3:
            sh.fill(loop([q + 2.3j * r, q + r, q - 1j * r, q - r], 24), WHITE, 1, BLACK, 4)
    if t < 2.6:
        lines, size = ("INFINITE", "HEAT?!"), 40
    elif t < SNIPS[0]:
        lines, size = ("I'M", "DESPERATE!"), 38
    elif calm < 0.9:
        lines, size = ("CUT IT", "TO PIECES!"), 38
    else:
        lines, size = ("PHEW.",), 46
    _balloon(
        sh,
        275 + 456j,
        168,
        54 if len(lines) > 1 else 40,
        c + 135 + 50j if calm > 0.9 else c + 128 + 125j,
        lines,
        size,
        calm < 0.9,
    )


def _piece(sh, q, rot, c, t):
    e = np.exp(1j * rot)
    x = np.linspace(-1, 1, 24)
    sh.fill([q + e * p for p in (-46 - 27j, 46 - 27j, 46 + 27j, -46 + 27j)], c, 1, BLACK, 6)
    sh.line(q + e * (37 * x + 13j * np.sin(np.pi * x)), 7, WHITE)


def _cutting(sh, st, f, t):
    """Panel three: the light comes in one piece and leaves in many."""
    sh.fill([0, W, W + 1j * W, 1j * W], SKIN)
    sh.fill([0, W, W + 62j, 62j], WHITE)
    sh.line([62j, W + 62j], 6, BLACK)
    past = SNIPS[SNIPS <= t]
    snip = t - past[-1] if len(past) else 9.0
    cut = 740 + 330j
    x = np.linspace(cut.real, W + 40, 160)
    wild = 1.0 if not len(past) else 0.55
    z = x + 1j * (
        cut.imag
        + 30 * wild * np.sin((x - cut.real) / 19.0 + 11 * t) * np.clip((x - cut.real) / 60, 0, 1)
    )
    if not len(past):  # still whole
        x = np.linspace(560, W + 40, 220)
        z = x + 1j * (cut.imag + 36 * np.sin(x / 19.0 + 11 * t))
    sh.line(z, 46, BLACK)
    sh.line(z, 33, VIOLET)
    sh.line(z, 8, WHITE)
    inks = (RED, BLUE, col("#19a24a"), VIOLET, col("#ff7a00"))
    for k, start in enumerate(past):  # the pieces fall and pile up
        u = t - start
        i, j = k % 5, k // 5
        end = 592 + 98 * i + 46 * (j % 2) * (1 if i < 4 else -1) + 1j * (93 + 56 * j)
        fall = min(1.0, u / 0.42)
        q = cut - 20 + (end - cut + 20) * fall + 1j * (150 * fall * (1 - fall)) * 1.2
        hop = 16 * abs(np.sin(11 * (u - 0.42))) * np.exp(-5 * (u - 0.42)) if u > 0.42 else 0
        q = (
            complex(
                q.real, cut.imag + (end.imag - cut.imag) * fall**2 + 260 * fall * (1 - fall) * 0.3
            )
            + 1j * hop
        )
        _piece(sh, q, (1 - fall) * 5, inks[(2 * k + j) % 5], t)
    # his arm, and the largest scissors he could find
    wide = 0.42 * (1 - np.exp(-9 * snip)) if len(past) else 0.42 + 0.08 * np.sin(6 * t)
    pin = cut - 62 + 14j * np.sin(3 * t) - (70 if not len(past) else 0) + 10j
    for m in (-1, 1):
        e = np.exp(1j * m * wide)
        sh.fill(
            [pin - 14j * m * e, pin + 128 * e, pin + 14j * m * e * 0.6, pin - 26 * e],
            WHITE,
            1,
            BLACK,
            6,
        )
        sh.line([pin, pin - 48 * e], 17, BLACK)
        sh.line(oval(pin - 78 * e, 34, 24, m * wide, True), 17, BLACK)
        sh.line(oval(pin - 78 * e, 34, 24, m * wide, True), 7, YELLOW)
    sh.dot(pin, 9, YELLOW, 1, 1, 0, BLACK, 4)
    if snip < 0.36:
        q = cut + 92 + 118j
        sh.fill(_star(q, 150, 11, t, 0.66, 0.62), BLACK)
        sh.fill(_star(q, 136, 11, t, 0.66, 0.62), YELLOW)
        _loud(sh, "SNIP!", q - 17j, 56, RED, 0.12, BLACK, 9)
    for joints, up, _ in bobs(st, f):  # what one piece costs
        sh.line(joints, 5, BLACK)
        q = joints[-1]
        X = lambda x, y: q + 34 * up * (y - 1j * x)
        tag = [
            X(-1.25, 0.6),
            X(-0.5, 1.2),
            X(0.5, 1.2),
            X(1.25, 0.6),
            X(1.25, -1.2),
            X(-1.25, -1.2),
        ]
        sh.fill(tag, WHITE, 1, BLACK, 6)
        sh.dot(X(0, 0.8), 5, BLACK)
        _loud(sh, "hν", X(0, -0.75), 44, RED, np.angle(up) - np.pi / 2)


def paint(sh, st, f, t):
    s, calm = st.s, _calm(t)
    move = [1.3 * (st.Z(st.node[n, f]) - st.Z(st.node[n].mean())) for n in s.panel]
    jolt = (1 - calm) * min(1, t / 1.5)
    move[0] += 5 * jolt * np.sin(51 * t) + 4j * jolt * np.sin(44 * t)
    move = [complex(np.clip(m.real, -13, 13), np.clip(m.imag, -13, 13)) for m in move]
    for a, b in (
        (190 + 540j, 190 + 556j),
        (420 + 540j, 420 + 556j),
        (650 + 540j, 650 + 556j),
        (930 + 540j, 930 + 556j),
    ):
        k = 1 if a.real < 520 else 2  # the panels hang on one another
        z = helix(a + move[k] - 26j, b + move[0] + 26j, 3, 15)
        sh.line(z, 11, BLACK)
        sh.line(z, 5, WHITE)
    for y in (150, 400):
        z = helix(480 + 1j * y + move[1], 560 + 1j * y + move[2], 3, 15)
        sh.line(z, 11, BLACK)
        sh.line(z, 5, WHITE)
    print_ = ((None,), (SKIN, RED, WHITE, 0.33), (SKIN, RED, WHITE, 0.22))
    for k, (draw, m) in enumerate(
        zip(
            (
                lambda p: _stove(p, st, f, t, calm),
                lambda p: _hero(p, st, f, t, calm),
                lambda p: _cutting(p, st, f, t),
            ),
            move,
        )
    ):
        page = Sheet(255)
        draw(page)
        im = page.image
        if k:
            im = _dotted(st, im, *print_[k])
        elif calm < 0.8:
            im = _dotted(st, im, YELLOW, col("#ff8a00"), YELLOW, 0.24)
        else:
            im = _dotted(st, im, col("#8fd0f5"), BLUE, WHITE, 0.26)
        x0, y0, x1, y1 = PANELS[k]
        dx, dy = int(round(m.real)), int(round(m.imag))
        a0, a1, b0, b1 = max(0, x0 + dx), min(W, x1 + dx), max(0, y0 + dy), min(W, y1 + dy)
        sh.im[W - b1 : W - b0, a0:a1, :3] = im[W - b1 + dy : W - b0 + dy, a0 - dx : a1 - dx]
        z = np.array([x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1]) + m
        if k == 0:
            _spectrum(sh, st, f, t, calm, m)
        sh.line([*z, z[0], z[1]], 11, BLACK)
