"""Wheeler rings Feynman: he knows why all electrons are alike. They are one and the same, running to and fro
in time, and we count its crossings; on the way back it is a positron. Below, space is not smooth but foam,
full of wormholes, and he falls into one himself: soon every hole has a Wheeler in it, and all of them are
the same Wheeler. After the Hourloupe, which Dubuffet doodled with ball pens while he was on the phone.
"""

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from scipy.spatial import Voronoi

from artists import bobs, helix, loop, oval
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

BLACK, WHITE, RED, BLUE = (col(c) for c in ("#0d0d12", "#fdfcf7", "#e0252b", "#1f4fb4"))
PINK, SKY = col("#f6b9b2"), col("#a9c4ee")
FONT = FontProperties(family="DejaVu Sans", weight="bold")
PICK, TELL, FALL, ALL = 1.7, 3.3, 7.2, 11.6
# where he comes up, and when
HOLES = (
    (760 + 720j, 7.9),
    (270 + 800j, 8.7),
    (860 + 330j, 9.4),
    (510 + 610j, 10.0),
    (170 + 380j, 10.5),
    (560 + 890j, 10.9),
    (900 + 900j, 11.2),
    (520 + 130j, 11.5),
)


def motion(rng):
    s = Scene(g=9.8, d=0.003, half=5.4)
    s.foam = {}
    for i in range(8):
        for j in range(8):
            p = np.array((-6.3 + 1.8 * i, -6.3 + 1.8 * j)) + rng.uniform(-0.45, 0.45, 2)
            q = s.node(p, 0.1, 0.3)
            if i in (0, 7) or j in (0, 7):
                s.drive[q] = _sway(rng, 0.25, 0.25, 0.4, 0.9)
            else:
                s.vel[q] = tuple(rng.normal(0, 3.2, 2))
            s.foam[i, j] = q
    for (i, j), q in s.foam.items():
        for d in ((1, 0), (0, 1), (1, 1)):
            b = s.foam.get((i + d[0], j + d[1]))
            if b is not None:
                s.edge(q, b, 7 if sum(d) == 1 else 2.5, "foam")
    world = s.node((0.4, 0.6), 0.1)  # one electron, and a long time to run about in
    s.drive[world] = _sway(rng, 0.5, 0.4, 0.3, 0.5)
    s.pendulum(
        world, 2.1, rng.uniform(1.9, 2.8) * rng.choice((-1, 1)), (0.2, 0.2), rng.uniform(-2, 2)
    )
    hook = s.node((-1.0, 5.6), 0.1)
    s.drive[hook] = ((0, 0), (1, 1), (0, 0))
    q = s.node((-1.0, 3.9), 0.1, 0.3)  # the telephone on its cord
    s.edge(hook, q, 16, "cord")
    _home(s, q, 1.5)
    s.vel[q] = (rng.uniform(-2, 2), 3.0)
    s.pendulum(q, 0.75, rng.uniform(1.0, 2.0) * rng.choice((-1, 1)), (0.12, 0.3), 3)
    s.hero = s.node((-2.6, -1.6), 0.4, 1.5)
    _home(s, s.hero, 9)
    s.vel[s.hero] = (rng.uniform(1.4, 2.0) * rng.choice((-1, 1)), 1.8)
    return s


def ground(st):
    r = np.random.default_rng(3)
    s = st.s
    n = len(s.foam)
    st.kind = r.permutation(np.arange(4 * n) % 9)
    st.slant = r.uniform(0, np.pi, 4 * n)
    keys = list(s.foam)
    st.mids = [
        (s.foam[k], s.foam[k[0] + 1, k[1] + 1], r.uniform(0.3, 0.7))
        for k in keys
        if (k[0] + 1, k[1] + 1) in s.foam
    ]
    st.mids += [
        (s.foam[k], s.foam[k[0] + 1, k[1]], r.uniform(0.35, 0.65))
        for k in keys
        if (k[0] + 1, k[1]) in s.foam and sum(k) % 2
    ]
    return _solid(BLACK)


def _solid(c):
    return (np.ones((W, W, 3)) * c * 255).astype(np.uint8)


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _hatch(sh, z, a, gap, w, c):
    """Ball pen lines across any shape."""
    q = np.asarray(z, complex) * np.exp(-1j * a)
    p = np.roll(q, -1)
    for y in np.arange(q.imag.min() + 0.6 * gap, q.imag.max(), gap):
        hit = (q.imag > y) != (p.imag > y)
        if hit.sum() < 2:
            continue
        x = q.real[hit] + (y - q.imag[hit]) / (p.imag[hit] - q.imag[hit]) * (p.real - q.real)[hit]
        x.sort()
        for u, v in zip(x[::2], x[1::2]):
            if v - u > w:
                sh.line(
                    np.array([u + 0.4 * w, v - 0.4 * w]) * np.exp(1j * a) + 1j * y * np.exp(1j * a),
                    w,
                    c,
                    1,
                    "butt",
                )


def _cell(sh, z, kind, a, w=9, line=True):
    """White, red and blue, plain or striped: there is nothing else in this world."""
    fill = (WHITE, WHITE, WHITE, RED, BLUE, WHITE, WHITE, SKY, PINK)[kind]
    sh.fill(z, fill)
    if kind in (1, 5):
        _hatch(sh, z, a, 13, 4.5, RED)
    elif kind in (2, 6):
        _hatch(sh, z, a, 13, 4.5, BLUE)
    if line:
        sh.line(np.append(z, z[0]), w, BLACK)


def _round(z):
    for _ in range(2):  # corners cut twice, by a hand that is busy listening
        n = np.roll(z, -1)
        z = np.column_stack([0.75 * z + 0.25 * n, 0.25 * z + 0.75 * n]).ravel()
    return z


def _foam(sh, st, f, t, boil):
    s = st.s
    P = st.Z(st.node[list(s.foam.values()), f])
    M = [st.Z(st.node[a, f] * (1 - u) + st.node[b, f] * u) for a, b, u in st.mids]
    k = np.arange(len(P) + len(M))
    z = np.concatenate([P, M]) + 46 * boil * np.exp(1j * (k * 2.4 + (1.5 + k % 3) * 1.7 * t))
    v = Voronoi(np.column_stack([z.real, z.imag]))
    for i, reg in enumerate(v.point_region):
        reg = v.regions[reg]
        if -1 in reg or not reg:
            continue
        q = v.vertices[reg] @ (1, 1j)
        if q.real.min() > W or q.real.max() < 0 or q.imag.min() > W or q.imag.max() < 0:
            continue
        if abs(q - z[i]).max() > 900:
            continue
        breathe = 0.96 - 0.10 * boil * (0.5 + 0.5 * np.sin(3 * t + 2 * i))
        _cell(
            sh,
            z[i] + (_round(q) - z[i]) * breathe,
            st.kind[i],
            st.slant[i] + 0.4 * np.sin(t + i),
            6,
        )


def _say(sh, q, words, size, tail, t):
    """A bubble is one more cell."""
    paths = [TextPath((0, 0), w, size=size, prop=FONT) for w in words]
    wide = max(p.vertices[:, 0].max() for p in paths) / 2 + 0.7 * size
    high = 0.62 * size * len(words) + 0.45 * size
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    wob = 1 + 0.045 * np.sin(5 * a + 4 * t)
    z = (
        q
        + np.sign(np.cos(a)) * abs(np.cos(a)) ** 0.6 * wide * wob
        + 1j * np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.6 * high * wob
    )
    if tail is not None:
        e = 26j * (tail - q) / abs(tail - q)
        for c, w in ((BLACK, 13), (WHITE, 0)):
            sh.fill([q + e, tail, q - e], c, 1, BLACK if w else None, w)
            if w:
                sh.line(np.append(z, z[0]), w + 8, BLACK)
        sh.fill(z, WHITE)
        sh.fill([q + e, q + 0.93 * (tail - q), q - e], WHITE)
    else:
        sh.fill(z, WHITE, 1, BLACK, 11)
    for k, (w, p) in enumerate(zip(words, paths)):
        v = (
            p.vertices
            - (p.vertices[:, 0].max() / 2, 0)
            + (q.real, q.imag + size * (1.18 * ((len(words) - 1) / 2 - k) - 0.36))
        )
        v = v + np.column_stack([0 * v[:, 0], 3 * np.sin(v[:, 0] / 40 + 5 * t)])
        sh._draw(Path(v, p.codes), (BLACK, RED)[k % 2], None, 0, 1)


def _handset(sh, q, e, r):
    X = lambda x, y: q + r * e * complex(x, y)
    P = lambda *v: [X(*p) for p in v]
    z = curve(
        P(
            (-1.0, -0.65),
            (-1.15, 0.2),
            (-0.5, 0.62),
            (0.5, 0.62),
            (1.15, 0.2),
            (1.0, -0.65),
            (0.45, -0.6),
            (0.5, 0.0),
            (0, 0.16),
            (-0.5, 0.0),
            (-0.45, -0.6),
            (-1.0, -0.65),
        ),
        60,
    )
    sh.fill(z, RED, 1, BLACK, 0.17 * r)
    for m in (-1, 1):
        _cell(
            sh,
            oval(X(0.72 * m, -0.68), 0.36 * r, 0.20 * r, np.angle(e)),
            2,
            np.angle(e) + 1.2,
            0.14 * r,
        )


def _wheeler(sh, X, k, t, look, mouth, body=True, phone=0.0, seed=0):
    """A bald top, a broad face, small eyes in many wrinkles, and an enormous grin."""
    P = lambda *v: [X(*p) for p in v]
    w = 11 * k
    a0 = np.angle(X(1, 0) - X(0, 0))
    if body:
        suit = curve(
            P(
                (-1.0, -2.6),
                (-1.75, -2.0),
                (-1.45, -1.28),
                (-0.5, -1.0),
                (0.5, -1.0),
                (1.45, -1.28),
                (1.75, -2.0),
                (1.0, -2.6),
            ),
            60,
        )
        _cell(sh, suit, 4, 0, w)
        for m in (-1, 1):
            _cell(
                sh,
                _round(
                    np.array(
                        P(
                            (0.62 * m, -1.06),
                            (1.32 * m, -1.32),
                            (1.52 * m, -2.0),
                            (0.9 * m, -2.3),
                            (0.5 * m, -1.7),
                        )
                    )
                ),
                2,
                a0 + 0.7 * m,
                0.8 * w,
            )
        _cell(sh, P((-0.52, -1.0), (0.52, -1.0), (0.16, -2.3), (-0.16, -2.3)), 0, 0, 0.8 * w)
        _cell(
            sh,
            P((-0.13, -1.12), (0.13, -1.12), (0.24, -2.2), (0, -2.45), (-0.24, -2.2)),
            3,
            0,
            0.8 * w,
        )
    for m in (-1, 1):
        _cell(sh, oval(X(1.02 * m, 0.0), 0.20 * 100 * k, 0.31 * 100 * k, a0), 8, 0, w)
    head = loop(
        P(
            (-0.92, 0.35),
            (-0.72, 0.92),
            (0, 1.22),
            (0.72, 0.92),
            (0.92, 0.35),
            (0.98, -0.30),
            (0.74, -0.86),
            (0.26, -1.14),
            (-0.26, -1.14),
            (-0.74, -0.86),
            (-0.98, -0.30),
        ),
        90,
    )
    sh.fill(head, WHITE)
    # the face is laid out in cells as everything is
    for z, c, a in (
        (((-0.80, 0.40), (-0.60, 0.88), (-0.05, 1.10), (-0.10, 0.66), (-0.45, 0.42)), 1, 0.5),
        (((0.10, 0.70), (0.08, 1.12), (0.62, 0.90), (0.80, 0.42), (0.46, 0.44)), 0, 0),
        (((-0.86, -0.18), (-0.50, -0.14), (-0.36, -0.42), (-0.60, -0.68), (-0.84, -0.50)), 8, 0),
        (((0.86, -0.18), (0.50, -0.14), (0.36, -0.42), (0.60, -0.68), (0.84, -0.50)), 8, 0),
        (((-0.55, -0.92), (0, -0.86), (0.55, -0.92), (0.24, -1.10), (-0.24, -1.10)), 2, 0.1),
    ):
        _cell(sh, loop(P(*z), 40), c, a0 + a, 0.55 * w)
    sh.line(np.append(head, head[0]), 1.25 * w, BLACK)
    for m in (-1, 1):  # what is left of the hair
        z = loop(
            P(
                (0.98 * m, 0.04),
                (1.16 * m, 0.22),
                (1.12 * m, 0.62),
                (0.88 * m, 0.92),
                (0.66 * m, 0.98),
                (0.80 * m, 0.62),
                (0.86 * m, 0.30),
            ),
            40,
        )
        _cell(sh, z, 6, a0 + 1.2 * m, 0.8 * w)
        eye = X(0.37 * m, 0.12)
        shut = (t + 0.7 * seed) % 2.7 < 0.1
        sh.dot(eye, 17 * k, WHITE, 1, 0.12 if shut else 0.72, a0, BLACK, 0.6 * w)
        if not shut:
            sh.dot(eye + 6 * k * look, 7.5 * k, BLUE if seed % 2 == 0 else BLACK)
        sh.tape(
            curve(P((0.16 * m, 0.42), (0.38 * m, 0.53), (0.62 * m, 0.38)), 14),
            13 * k * np.sin(np.linspace(0.5, 2.7, 14)),
            BLACK,
        )
        for j in range(3):  # he laughed a lot
            sh.line(P((0.62 * m, 0.10 - 0.06 * j), (0.80 * m, 0.18 - 0.11 * j)), 0.42 * w, BLACK)
    nose = loop(
        P(
            (-0.10, 0.18),
            (0.10, 0.18),
            (0.17, -0.16),
            (0.24, -0.36),
            (0, -0.44),
            (-0.24, -0.36),
            (-0.15, -0.16),
        ),
        40,
    )
    _cell(sh, nose, 1 if seed % 2 == 0 else 5, a0 + 1.4, 0.7 * w)
    drop = 0.10 + 0.30 * mouth
    lips = np.concatenate(
        [
            curve(P((-0.56, -0.50), (-0.2, -0.60), (0.2, -0.60), (0.56, -0.50)), 20),
            curve(
                P((0.56, -0.50), (0.26, -0.68 - drop), (-0.26, -0.68 - drop), (-0.56, -0.50)), 20
            ),
        ]
    )
    sh.fill(lips, BLACK, 1, BLACK, 0.7 * w)
    sh.fill(oval(X(0, -0.70 - 0.6 * drop), 20 * k, 30 * k * drop, a0), RED)
    teeth = np.concatenate(
        [
            curve(P((-0.46, -0.545), (0, -0.62), (0.46, -0.545)), 14),
            curve(P((0.40, -0.63), (0, -0.72), (-0.40, -0.63)), 14),
        ]
    )
    sh.fill(teeth, WHITE, 1, BLACK, 0.3 * w)
    if phone > 0:
        q = X(1.05, -0.32)
        _handset(sh, q, np.exp(1j * (a0 - 1.45 + 0.10 * np.sin(17 * t))), 56 * k * phone)


def _electron(sh, q, back, r, t, n):
    """Whichever way it runs, it is the same one."""
    c = RED if back else BLUE
    for m in (-1, 1):
        kick = np.sin(15 * t + 2 * n) * m
        sh.line(
            [q + 0.5 * m * r - 0.6j * r, q + (0.6 * m + 0.4 * kick) * r - 1.5j * r], 0.32 * r, BLACK
        )
    sh.dot(q, r, c, 1, 1, 0, BLACK, 0.3 * r)
    for m in (-1, 1):
        sh.dot(q + r * (0.36 * m + 0.34j), 0.28 * r, WHITE)
        sh.dot(q + r * (0.36 * m + (0.1 if not back else -0.1) + 0.34j), 0.13 * r, BLACK)
    sh.line([q - 0.42 * r - 0.36j * r, q + 0.42 * r - 0.36j * r], 0.24 * r, WHITE)
    if back:
        sh.line([q - 0.74j * r, q + 0.02j * r], 0.24 * r, WHITE)


def _pit(sh, q, r, t, seed):
    """The mouth of a wormhole."""
    if r < 2:
        return
    a = np.linspace(0, 2 * np.pi, 44, endpoint=False)
    z = lambda k: q + r * k * (np.cos(a) + 0.42j * np.sin(a)) * (
        1 + 0.06 * np.sin(5 * a + 3 * t + seed)
    )
    sh.fill(z(1.34), WHITE, 1, BLACK, 9)
    for g in np.arange(0, 2 * np.pi, np.pi / 13):
        e = np.cos(g) + 0.42j * np.sin(g)
        sh.line([q + 1.10 * r * e, q + 1.28 * r * e], 6, (RED, BLUE)[seed % 2])
    sh.fill(z(1.0), BLACK)


def _pop(sh, st, q, r, u, t, seed, phone, talk):
    """He comes up: the part below the rim of the hole stays in it."""
    _pit(sh, q, r * min(1, 3 * u), t, seed)
    rise = _ease((u - 0.2) / 0.5)
    if rise <= 0:
        return
    k = r / 125
    hop = 0.12 * np.sin(6 * t + 2 * seed)
    c = q + 1j * r * (-1.5 + 2.5 * rise + hop)
    e = np.exp(1j * (0.16 * np.sin(4 * t + seed)))
    keep = sh.image
    _wheeler(
        sh,
        lambda x, y: c + 100 * k * e * complex(x, y),
        k,
        t,
        np.exp(1j * (3 * t + seed)),
        talk,
        False,
        phone,
        seed,
    )
    y, x = np.ogrid[0:W, 0:W]
    y = W - y
    under = (y < q.imag) & (((x - q.real) / r) ** 2 + ((y - q.imag) / (0.42 * r)) ** 2 > 1)
    sh.im[..., :3][under] = keep[under]


def paint(sh, st, f, t):
    s = st.s
    boil = 0.25 + 0.75 * _ease((t - 1.0) / 5) + 0.5 * _ease((t - FALL) / 1)
    _foam(sh, st, f, t, boil)
    B = list(bobs(st, f))
    fall = _ease((t - FALL) / 0.6)
    # the one world line; it goes on being drawn to the end
    past = st.Z(st.fine[0][: 4 * f + 1])
    start = 4 * int(24 * (TELL - 0.9))
    past = past[start:] if len(past) > start else past[-1:]
    if len(past) > 8:
        z = past[max(0, len(past) - 1300) :: 2]
        d = np.gradient(z).imag
        sh.line(z, 17, BLACK)
        sh.line(z, 10, WHITE)
        cut = np.flatnonzero(np.diff(np.sign(d)))
        for a, b in zip([0, *cut], [*cut, len(z) - 1]):
            sh.line(z[a : b + 2], 5, BLUE if d[(a + b) // 2] > 0 else RED)
        many = 1 + int(11 * _ease((t - TELL) / 3.2))
        gap = min(46, (len(z) - 1) // max(1, many))
        for n in range(many):
            i = len(z) - 1 - n * gap
            if i > 0:
                _electron(sh, z[i], d[i] < 0, 25 - 0.5 * n, t, n)
    # the telephone: nobody has hung up since
    a, b = next((a, b) for (a, b), l in zip(s.edges, s.look) if l == "cord")
    a, b = st.Z(st.node[a, f]), st.Z(st.node[b, f])
    held = _ease((t - PICK) / 0.3)
    joints, up, _ = B[1]
    hero = st.Z(st.node[s.hero, f]) + 30j
    size = 1.45
    lean = np.exp(1j * 0.09 * np.sin(2.7 * t))
    X = (
        lambda x, y: hero
        + 100 * size * lean * complex(x, y) * (1 - 0.8 * fall)
        + fall * (-40 - 260j)
    )
    ear = X(1.05, -0.32)
    if held < 1:
        for z in (helix(a, b, 9, 16),):
            sh.line(z, 13, BLACK)
            sh.line(z, 6, BLUE)
        sh.line(joints, 13, BLACK)
        sh.line(joints, 5, WHITE)
        end = joints[-1] + (ear - joints[-1]) * held
        ring = 8 * np.sin(60 * t) * (t % 1.0 < 0.6)
        _handset(sh, end + ring, -1j * up * np.exp(1j * held), 74)
        if t % 1.0 < 0.6 and t < PICK:
            _say(
                sh,
                joints[-1] + (230 if joints[-1].real < 540 else -230) + 40j,
                ["RRRING!"],
                46 + 4 * np.sin(50 * t),
                None,
                9 * t,
            )
    elif fall < 1:
        z = helix(a, ear, 22, 15)
        sh.line(z, 13, BLACK)
        sh.line(z, 6, BLUE)
    talk = abs(np.sin(9 * t)) * (t > PICK + 0.3)
    if t > FALL - 0.3 and t < ALL + 2:
        _pit(
            sh,
            hero - 40 - 170j,
            250 * _ease((t - FALL + 0.3) / 0.3) * (1 - _ease((t - FALL - 0.9) / 0.3)),
            t,
            0,
        )
    if fall < 1:
        aim = B[0][0][-1] - hero if t > TELL else joints[-1] - hero
        _wheeler(
            sh,
            X,
            size * (1 - 0.8 * fall),
            t,
            aim / abs(aim),
            max(talk, fall),
            True,
            held * (held >= 1),
        )
    # and now he is in several places
    for i, (q, when) in enumerate(HOLES):
        u = t - when
        if u <= 0:
            continue
        stay = 1.0
        if when < 10.6 and t < ALL:  # at first he pops up and is gone again
            stay = 1 - _ease((u - 1.15) / 0.25)
            again = _ease((t - ALL + 0.7) / 0.3)
            stay = max(stay, again)
        z = q + 0.6 * (
            st.Z(st.node[list(s.foam.values())[9 + 5 * i], f])
            - st.Z(st.node[list(s.foam.values())[9 + 5 * i], 0])
        )
        r = (112, 104, 116, 100, 106, 98, 96, 104)[i]
        _pop(
            sh,
            st,
            z,
            r,
            min(u / 0.35, 1.0) * stay,
            t,
            i,
            1.0 if t > ALL - 0.5 else 0.0,
            abs(np.sin(8 * t + i)),
        )
    # what he has to say
    if PICK + 0.4 < t < TELL:
        _say(sh, 640 + 900j, ["FEYNMAN!"], 74, X(0.7, -0.4), t)
    elif TELL <= t < 5.1:
        _say(sh, 640 + 900j, ["ALL ELECTRONS", "ARE ALIKE!"], 58, X(0.7, -0.4), t)
    elif 5.1 <= t < FALL - 0.1:
        _say(sh, 640 + 900j, ["BECAUSE THERE", "IS ONLY ONE!"], 58, X(0.7, -0.4), t)
    elif 7.9 < t < ALL - 0.4:
        n = sum(w < t for _, w in HOLES)
        _say(sh, 150 + 1000j, [f"× {n}"], 62, None, 2 * t)
    elif t >= ALL + 0.3:
        words = (["WHO IS THIS?"], ["IT IS ME!"])[int((t - ALL - 0.3) / 1.1) % 2]
        _say(sh, 530 + 440j + 20j * np.sin(2 * t), words, 58, None, t)
