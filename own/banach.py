"""One goose is taken apart into five sets of dust, and the sets are put together as two. On a
marble table of the Scottish Café, in pencil; the goose is the prize Mazur promised there."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

LEAD, ROSE = col("#34343c"), col("#b8443a")
SETS = [col(c) for c in ("#34343c", "#b8443a", "#2f5f9a", "#4a7a3a", "#b07a1c")]
GOOSE = [  # one line round a goose that looks to the right
    (0.62, 1.18),
    (0.80, 1.10),
    (1.12, 0.98),
    (0.80, 0.92),
    (0.66, 0.84),
    (0.60, 0.50),
    (0.56, 0.20),
    (0.60, -0.15),
    (0.45, -0.52),
    (0.05, -0.70),
    (-0.45, -0.62),
    (-0.85, -0.30),
    (-1.25, -0.02),
    (-0.95, 0.06),
    (-0.60, 0.12),
    (-0.15, 0.10),
    (0.18, 0.12),
    (0.28, 0.45),
    (0.30, 0.85),
    (0.42, 1.12),
]


def motion(rng):
    s, k = Scene(g=2.5, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.sets = []
    for i in range(5):  # the shiver of each set
        q = s.node((-3.6 + 1.8 * i, 1.9), 0.2, 0.5)
        _home(s, q, 8)
        s.vel[q] = rng.normal(0, 1.8, 2)
        s.sets.append(q)
    s.pair = []
    for m in (-1, 1):
        q = s.node((2.5 * m, 1.7), 0.3, 1.0)
        _home(s, q, 7)
        s.vel[q] = (rng.uniform(0.8, 1.4) * m, rng.uniform(1, 2))
        s.pair.append(q)
    s.edge(*s.pair, 5 * k, "coil")
    s.hero = s.node((0, -2.95), 0.4, 2.0)
    _home(s, s.hero, 18)
    s.vel[s.hero] = (rng.uniform(0.8, 1.4), 0)
    for x in (-3.7, 3.7):
        a = s.node((x, -1.3), 0.1)
        s.drive[a] = _sway(rng, 0.2, 0.15, 0.3, 0.6)
        s.bob(a, rng, 0.8, 2)
    return s


def ground(st):
    n = noise(3, 60, 20)
    v = np.abs(np.sin(_COLS / 150 + _ROWS / 210 + 1.7 * n))
    w = np.abs(np.sin(_COLS / 90 - _ROWS / 130 + 2.1 * noise(4, 45, 14)))
    vein = np.exp(-v * 16) * 0.5 + np.exp(-w * 26) * 0.35
    im = col("#efece6") * (1 + 0.022 * n)[..., None]
    im = im + (col("#8d8f98") - im) * np.clip(vein, 0, 1)[..., None] * 0.65
    sh = Sheet(_byte(im))
    for q, a in ((905 + 905j, 70), (930 + 880j, 70), (130 + 560j, 58)):
        sh.line(oval(q, a, a, 0, True), 6, col("#8a5a30"), 0.28)
    g = loop([x + 1j * y for x, y in GOOSE], 240)
    from matplotlib.path import Path

    r = np.random.default_rng(5)
    P = r.uniform(-1.3, 1.2, 9000) + 1j * r.uniform(-0.75, 1.25, 9000)
    inside = Path(np.column_stack([g.real, g.imag])).contains_points(
        np.column_stack([P.real, P.imag])
    )
    st.goose, st.dust = g, P[inside][:2600]
    st.which = r.integers(0, 5, len(st.dust))  # so finely mixed that no set has a volume
    old = np.random.default_rng(1)
    for text, q, size, a in (
        ("‖x + y‖ ≤ ‖x‖ + ‖y‖", 255 + 985j, 34, 0.06),
        ("‖Tx‖ ≤ C‖x‖", 860 + 975j, 34, -0.07),
        ("153.", 90 + 420j, 34, 0.1),
    ):
        for _ in range(3):
            sh.text(text, q + complex(*old.normal(0, 1.0, 2)), size, LEAD, 0.35, a, "DejaVu Serif")
    return sh.image


def _ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _dots(sh, z, c, r=1):
    x, y = z.real.astype(int), (W - z.imag).astype(int)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if abs(dx) + abs(dy) <= r + (r > 1):
                X, Y = x + dx, y + dy
                ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < W)
                sh.im[Y[ok], X[ok], :3] = (0.25 * sh.im[Y[ok], X[ok], :3] + 0.75 * 255 * c).astype(
                    np.uint8
                )


def _pencil(sh, z, w, c, seed, a=0.75):
    r = np.random.default_rng(seed)
    n = len(z)
    for _ in range(2):
        d = np.interp(np.arange(n), np.linspace(0, n, 9), r.normal(0, 1.9, 9)) + 1j * np.interp(
            np.arange(n), np.linspace(0, n, 9), r.normal(0, 1.9, 9)
        )
        sh.line(z + d, w, c, a)


def _face(sh, q, r, flip, t, seed, a):
    X = lambda x, y: q + r * (flip * x + 1j * y)
    sh.dot(X(0.56, 1.02), 7, LEAD, a)
    beak = 0.05 * (np.sin(7 * t + seed) > 0.4)
    sh.fill([X(0.76, 1.08), X(1.14, 0.98 + beak), X(0.78, 0.99)], ROSE, 0.8 * a, LEAD, 3)
    sh.fill([X(0.76, 0.98), X(1.08, 0.95 - beak), X(0.76, 0.91)], ROSE, 0.8 * a, LEAD, 3)
    _pencil(sh, curve([X(0.2, -0.05), X(-0.2, -0.35), X(-0.7, -0.12)], 20), 4, LEAD, seed, a)
    for m in (-0.1, 0.15):
        step = 0.08 * np.sin(6 * t + 20 * m)
        _pencil(sh, np.linspace(X(m, -0.66), X(m + step, -0.98), 9), 5, ROSE, seed, a)
        _pencil(sh, np.array([X(m + step, -0.98), X(m + step + 0.16, -1.0)]), 5, ROSE, seed, a)


def paint(sh, st, f, t):
    s, r = st.s, 205
    split, join = _ease((t - 2.6) / 2.6), _ease((t - 6.4) / 3.0)
    pair = st.Z(st.node[s.pair, f])
    home = 540 + 735j + (pair[1] - (790 + 710j)) * 0.5
    seed = f // 5  # the pencil goes over it again
    if split < 0.05:
        c = home
        _pencil(sh, c + r * np.append(st.goose, st.goose[0]), 4, LEAD, seed)
        _face(sh, c, r, 1, t, seed, 1)
    rest = st.Z(np.array([complex(*s.pts[q]) for q in s.sets]))
    shiver = st.Z(st.node[s.sets, f]) - rest
    turn = np.array([1.9, -2.4, 3.1, -1.6, 2.6])
    for i in range(5):
        P = st.dust[st.which == i]
        away = home + 250 * np.exp(1j * (np.pi / 2 + 2 * np.pi * i / 5 + 0.4 * (t - 2.6)))
        away = 540 + (away - 540).real * 1.35 + 1j * (home.imag - 10 + (away - home).imag * 0.62)
        for k, m in enumerate((-1, 1)):  # the same set serves twice, only turned
            q0 = home
            q1 = away + shiver[i] + 14 * m
            q2 = pair[k]
            q = q0 + (q1 - q0) * split
            q = q + (q2 - q) * join
            a = turn[i] * split * (1 - join) * m
            body = P * (1 - 0.35 * split * (1 - join)) * np.exp(1j * a)
            body = (1 - join) * body + join * (P if m < 0 else -P.conj())
            _dots(
                sh,
                q + r * body,
                SETS[i] if split * (1 - join) > 0.02 else LEAD * 0.4 + SETS[i] * 0.6,
            )
    if join > 0.9:
        a = np.clip((join - 0.9) * 10, 0, 1)
        for a0, b0, u in springs(st, f, "coil"):
            sh.line(helix(a0 + 150, b0 - 150, 7, 13), 4, LEAD, a)
        for k, flip in enumerate((1, -1)):
            g = st.goose if flip > 0 else -st.goose.conj()
            _pencil(sh, pair[k] + r * np.append(g, g[0]), 4, LEAD, seed + k, 0.75 * a)
            _face(sh, pair[k], r, flip, t, seed + 7 * k, a)
    words = ("1 = 1", "1 = ?", "1 = 1 + 1")[int(split > 0.5) + int(join > 0.9)]
    for _ in range(2):
        sh.text(
            words,
            540 + 474j + complex(*np.random.default_rng(seed + _).normal(0, 1.2, 2)),
            54,
            LEAD,
            0.6,
            0.02,
            "DejaVu Serif",
        )
    c = st.Z(st.node[s.hero, f])

    def tone(v):
        g = np.dot(v, (0.35, 0.5, 0.15))
        return LEAD + (col("#f2efe9") - LEAD) * np.clip(1.12 * g, 0, 1) ** 0.9 * 1.0

    _sit(sh, st, c, 134, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), True, tone, 0.7)
    for j in range(16):  # shading with the side of the lead
        p = c + 134 * (0.42 + 0.02 * j) + 1j * 134 * (-0.8 + 0.09 * j)
        sh.line([p, p + 30 + 34j], 2.2, LEAD, 0.35)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, LEAD, 0.8)
        X = lambda x, y: joints[-1] + 48 * up * (y - 1j * x)
        if k:  # a pencil
            sh.fill(
                [X(-0.17, 1.3), X(0.17, 1.3), X(0.17, -0.8), X(-0.17, -0.8)],
                col("#d9a02c"),
                1,
                LEAD,
                3,
            )
            sh.fill([X(-0.17, -0.8), X(0.17, -0.8), X(0, -1.4)], col("#ecd0a0"), 1, LEAD, 3)
            sh.fill([X(-0.06, -1.18), X(0.06, -1.18), X(0, -1.4)], LEAD)
        else:  # a small coffee
            sh.fill([X(-0.75, 0.6), X(0.75, 0.6), X(0.45, -0.7), X(-0.45, -0.7)], SNOW, 1, LEAD, 4)
            sh.fill([X(-0.66, 0.5), X(0.66, 0.5), X(0.6, 0.2), X(-0.6, 0.2)], col("#5a3218"))
            sh.line(X(0.8, 0.05) + 15 * np.exp(1j * np.linspace(0, 6.3, 20)), 5, LEAD)


def finish():
    tooth = np.clip(1 + 0.05 * noise(8, 0.8), 0.8, 1.2)[..., None]
    R = np.hypot(_COLS - 539.5, _ROWS - 539.5)
    table = np.clip((R - 742) / 2, 0, 1)[..., None]  # brass round the table
    brass = col("#b98a3c") * (0.8 + 0.4 * np.cos(R / 9))[..., None]

    def go(im):
        v = im.astype(np.float32) / 255
        v = 1 - (1 - v) * tooth
        return _byte(v + (brass - v) * table)

    return go
