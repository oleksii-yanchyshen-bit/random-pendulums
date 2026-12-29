"""Who was first with the calculus, he or Newton? They are the two heads of one butter biscuit, a loose rotor
with double pendulums in its hands, so nobody can say who will be upright next. The sugar keeps the score, and
every change costs a bite. In Hanover, where he lived, they really bake a Leibniz. Royal icing."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, _COLS, _ROWS, _byte
from painting import col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit
from .planck import _loud

CREAM, BLACK, RED, BLUE, GOLD = (  # icing: vanilla, chocolate, raspberry, bilberry, lemon
    col(c) for c in ("#fff6e3", "#4a2415", "#e2506c", "#5a8fd0", "#ffd65a")
)
SHADE, SILVER = col("#f8d9b8"), col("#cfd9e6")
DOUGH, CRUST = col("#e9b668"), col("#b8742f")
INKS = np.array([CREAM, BLACK, RED, BLUE, GOLD, SHADE, SILVER])
LOOK = np.array(
    [(0.94, 0.78, 0.64), BLACK, RED, BLUE, GOLD, (0.80, 0.60, 0.48), (0.72, 0.71, 0.69)]
)
WIDE, HIGH = 306, 410  # half the biscuit
BITES = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.mid = s.node((0, 0), 0.3, 2.0)
    _home(s, s.mid, 60)
    s.frame = [s.node(p, 0.3, 1.0) for p in ((2.6, 3.9), (-2.6, 3.9), (-2.6, -3.9), (2.6, -3.9))]
    hands = [s.node(p, 0.2, 0.3) for p in ((1.95, 1.25), (-1.95, -1.25))]
    ring = [s.mid, *s.frame, *hands]
    for i, a in enumerate(ring):  # a stiff lattice under the card
        for b in ring[i + 1 :]:
            s.edge(a, b, 260, "hide")
    turn = rng.uniform(0.85, 1.1) * rng.choice((-1, 1))
    for n in ring:
        x, y = s.pts[n]
        s.vel[n] = (-turn * y, turn * x)
    for n in hands:
        s.pendulum(n, 0.62, rng.uniform(-0.8, 0.8), (0.22, 0.30), rng.uniform(-1, 1))
    return s


def _angle(st, f):
    s = st.s
    rest = np.array([complex(*s.pts[n]) for n in s.frame])
    now = st.node[s.frame, f] - st.node[s.mid, f]
    return np.angle((now * rest.conj()).sum())


def ground(st):
    turn = np.unwrap([_angle(st, f) for f in range(st.T)])
    st.turn = turn
    st.s.cy = float(st.node[st.s.mid].imag.mean())  # it sags a little
    # who is upright: 0 for him, 1 for the other; a new round counts once it is well on its way
    side, score = 0, [[], []]
    st.score = []
    for a in turn:
        up = np.cos(a)
        now = 0 if up > 0.5 else 1 if up < -0.5 else side
        if now != side or not (score[0] or score[1]):
            score[now].append(0)
        side = now
        st.score.append((len(score[0]), len(score[1]), side))
    st.changes = [f for f in range(1, st.T) if sum(st.score[f][:2]) > sum(st.score[f - 1][:2])]
    # a checked tablecloth
    u, v = (_COLS // 45) % 2, (_ROWS // 45) % 2
    im = np.where(
        (u + v)[..., None] == 2,
        col("#4f9a8c"),
        np.where((u + v)[..., None] == 1, col("#93c7bb"), col("#e8f2ea")),
    )
    weave = 1 + 0.03 * np.sin(_COLS * 2.1) * np.sin(_ROWS * 2.1) + 0.02 * noise(3, 1)
    st.bake = (1 + 0.05 * noise(5, 3, 30) + 0.02 * noise(6, 1)).astype(np.float32)
    st.edge = _teeth()
    return _byte(im * weave[..., None])


def _teeth():
    """The famous outline: ears at the corners, scallops between them."""
    out = []
    for (x0, y0, x1, y1), n in (
        ((WIDE, -HIGH, WIDE, HIGH), 14),
        ((WIDE, HIGH, -WIDE, HIGH), 10),
        ((-WIDE, HIGH, -WIDE, -HIGH), 14),
        ((-WIDE, -HIGH, WIDE, -HIGH), 10),
    ):
        a, b = x0 + 1j * y0, x1 + 1j * y1
        d = (b - a) / abs(b - a)
        out.append(a + 26 * np.exp(1j * (np.angle(-1j * d) + np.linspace(-1.9, 0.5, 9))))
        for k in range(n):
            q = a + (b - a) * (k + 1) / (n + 1)
            r = abs(b - a) / (n + 1) / 2
            out.append(q - 1j * d * 4 + r * np.exp(1j * (np.angle(d) + np.linspace(-np.pi, 0, 9))))
    return np.concatenate(out)


def _tone(v):
    return INKS[np.abs(LOOK - np.clip(v, 0, 1)).sum(1).argmin()]


def _tally(sh, q, n, way):
    """Lumps of sugar."""
    for k in range(n):
        z = q + way * (22 + 46 * (k % 5)) - 1j * (22 + 48 * (k // 5))
        e = 17 * np.exp(1j * (0.25 * np.sin(5 * k + way)))
        box = [z + e * p for p in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j)]
        sh.fill(np.array(box) + 5 - 6j, BLACK, 0.25)
        sh.fill(box, np.ones(3), 1, col("#b9c9d6"), 4)


def _letter(sh, kind, X, h, c, edge=None):
    """The two notations: a long S, or an x with a dot."""
    P = lambda *v: [X(h * x, h * y) for x, y in v]
    wide = lambda z, w: [
        sh.line(z, w * h + (9 if e is not None else 0), e if e is not None else c)
        for e in ((edge, None) if edge is not None else (None,))
    ]
    if kind == 0:
        wide(
            curve(
                P(
                    (0.42, 0.78),
                    (0.26, 1.0),
                    (0.07, 0.72),
                    (-0.07, -0.72),
                    (-0.26, -1),
                    (-0.42, -0.78),
                ),
                40,
            ),
            0.17,
        )
    else:
        wide(curve(P((-0.45, 0.42), (-0.1, 0.1), (0.1, -0.5), (0.48, -0.72)), 20), 0.17)
        wide(curve(P((0.45, 0.42), (0.12, 0.05), (-0.14, -0.4), (-0.48, -0.72)), 20), 0.12)
        for e, w in ((edge, 0.19 * h + 5), (c, 0.19 * h)):
            if e is not None:
                sh.dot(X(0, 0.95 * h), w, e)


def _half(sh, st, X, who, t, up, swing):
    """One of the two gentlemen, with everything he owns, above the middle of the card."""
    P = lambda *v: [X(*p) for p in v]
    main, other = (RED, BLUE) if who == 0 else (BLUE, RED)
    # the robe: from the shoulders to the frame
    robe = P(
        (-262, 6), (-262, 78), (-190, 118), (-70, 150), (70, 150), (190, 118), (262, 78), (262, 6)
    )
    sh.fill(robe, main, 1, BLACK, 6)
    for m in (-1, 1):
        sh.fill(P((m * 262, 6), (m * 262, 78), (m * 205, 112), (m * 168, 6)), GOLD, 1, BLACK, 5)
        for k in range(4):
            y = 18 + 22 * k
            sh.fill(
                P(
                    (m * 258, y),
                    (m * (178 + 11 * k), y),
                    (m * (180 + 11 * k), y + 10),
                    (m * 258, y + 10),
                ),
                BLACK,
            )
        for k in range(3):  # his own suit on the cloth
            a, b = 74 + 34 * (k % 2) - 4 * k, 24 + 38 * k
            _letter(sh, who, lambda x, y: X(m * a + x, b + y), 17, GOLD)
    sh.fill(P((-46, 6), (-56, 140), (56, 140), (46, 6)), CREAM, 1, BLACK, 5)
    for k in range(5):
        y = 22 + 26 * k
        sh.fill(
            P((-46, y), (0, y + 13), (46, y), (0, y - 13)), other if k % 2 else GOLD, 1, BLACK, 3
        )
    c = X(0, 236)
    turn = np.angle(up)
    _sit(
        sh,
        st,
        c,
        88,
        turn - np.pi / 2 + 0.06 * np.sin(2 * t + 2 * who),
        t + 1.7 * who,
        swing,
        False,
        _tone,
        1.1,
    )
    for m in (-1, 1):  # a stiff collar
        sh.fill(P((0, 146), (m * 74, 158), (m * 84, 128), (m * 20, 112)), CREAM, 1, BLACK, 5)
    # the crown sits on two springs, and gravity knows which way is down
    loose = 24 + 20 * (1 - up.imag) + 6 * np.sin(7 * t + who)
    slip = -34 * up.real
    foot = [X(-40, 340), X(40, 340)]
    head = [X(-40 + slip, 340 + loose), X(40 + slip, 340 + loose)]
    for a, b in zip(foot, head):
        sh.line(helix(a, b, 4, 9), 5, BLACK)
    K = lambda x, y: X(slip + x, 340 + loose + y)
    pts = [(-62, 0), (-78, 52), (-40, 24), (0, 66), (40, 24), (78, 52), (62, 0)]
    sh.fill([K(*p) for p in pts], GOLD, 1, BLACK, 5)
    for x, y in ((-78, 52), (0, 66), (78, 52)):
        sh.dot(K(x, y), 9, main, edge=BLACK, w=4)
    sh.fill([K(-62, 0), K(62, 0), K(64, 14), K(-64, 14)], other, 1, BLACK, 4)
    # the hand that holds the pendulum
    arm = curve(P((232, 60), (238, 104), (205, 122)), 14)
    sh.line(arm, 44, BLACK)
    sh.line(arm, 34, main)
    sh.dot(X(196, 124), 21, CREAM, edge=BLACK, w=5)
    # and the other one, with the badge of his office
    arm = curve(P((-232, 60), (-226, 120), (-205, 150)), 14)
    sh.line(arm, 44, BLACK)
    sh.line(arm, 34, main)
    if who == 0:
        _letter(sh, 0, lambda x, y: X(-204 + x, 196 + y), 104, RED, BLACK)
    else:  # an apple on a stick
        sh.line(P((-206, 70), (-206, 270)), 16, BLACK)
        sh.line(P((-206, 70), (-206, 270)), 7, GOLD)
        ap = loop(
            P(
                (-206, 330),
                (-176, 342),
                (-160, 306),
                (-186, 268),
                (-206, 274),
                (-226, 268),
                (-252, 306),
                (-236, 342),
            ),
            50,
        )
        sh.fill(ap, RED, 1, BLACK, 5)
        sh.line(curve(P((-206, 328), (-202, 346), (-190, 358)), 10), 6, BLACK)
        sh.fill(
            loop(P((-200, 346), (-178, 366), (-156, 362), (-176, 346)), 24),
            col("#3a8a4a"),
            1,
            BLACK,
            3,
        )
    sh.dot(X(-206, 150), 21, CREAM, edge=BLACK, w=5)
    # the index in the corner
    _letter(sh, who, lambda x, y: X(246 + x, 352 + y), 30, main)


def paint(sh, st, f, t):
    s = st.s
    a = st.turn[f]
    c = st.Z(st.node[s.mid, f])
    e = np.exp(1j * a)
    one, two, side = st.score[f]
    cloth = sh.image
    for who, (x, way) in enumerate(((50, 1), (1030, -1))):
        big = 1.0 + 0.10 * np.sin(8 * t) * (side == who)
        z = x + 1j * 1026
        _letter(sh, who, lambda u, v: z + big * (u + 1j * v), 36, (RED, BLUE)[who], CREAM)
        _tally(sh, x + way * 34 + 1052j, (one, two)[who], way)
        _loud(
            sh, ("1684!", "1666!")[who], x + way * 58 + 30j, 46 * big, (RED, BLUE)[who], 0, CREAM, 9
        )
    sh.fill(c + e * st.edge + 13 - 16j, BLACK, 0.28)
    sh.fill(c + e * st.edge, CRUST)
    sh.fill(c + e * st.edge * 0.972, DOUGH)
    for i in range(9):  # the holes that let the steam out
        for j in range(12):
            x, y = -240 + 60 * i, -330 + 60 * j
            sh.dot(c + e * (x + 1j * y), 5.5, CRUST)
    look = 0.8 * np.exp(-1j * np.pi / 2)
    for who, m in ((1, -1), (0, 1)):
        X = lambda x, y: c + m * e * (x + 1j * y)
        st_name, st.person = st.person, ("leibniz", "newton")[who]
        up = 1j * m * e
        -1j / (up / 1j)  # where the other one is, in his own frame
        _half(sh, st, X, who, t, up, look * 0.9)
        st.person = st_name
    seam = [c + e * v for v in (-266 - 12j, 266 - 12j, 266 + 12j, -266 + 12j)]
    sh.fill(seam, GOLD, 1, BLACK, 5)
    for k in range(11):
        q = c + e * (-240 + 48 * k)
        sh.fill([q + e * v for v in (-13, 11j, 13, -11j)], RED if k % 2 else BLUE, 1, BLACK, 3)
    for k, (when, (x, y)) in enumerate(zip(st.changes[1:], BITES)):  # somebody is hungry
        u = (f - when) / 24
        if u <= 0:
            continue
        q = c + e * (x * (WIDE + 14) + 1j * y * (HIGH + 14))
        d = -(q - c) / abs(q - c)
        mouth = [q + 86 * d * 1j, q - 86 * d * 1j, q]
        hole = Sheet(0)
        for j, m in enumerate(mouth):
            hole.dot(m, (52, 52, 78)[j] * min(1, u / 0.08), np.ones(3))
        bare = hole.im[..., :1] > 127
        sh.im[..., :3] = np.where(bare, cloth, sh.im[..., :3])
        for j in range(9):  # crumbs
            a0 = 2.4 * j + k
            z = (
                q
                + 60 * d
                + (60 + 190 * min(u, 0.7)) * np.exp(1j * a0) * (0.5 + 0.06 * j)
                - 420j * min(u, 0.7) ** 2
            )
            if u < 6:
                sh.dot(z, 9 - 0.6 * j, DOUGH, 1, 0.8, a0, CRUST, 3)
    for joints, up, k in bobs(st, f):
        for p, q in zip(joints, joints[1:]):
            sh.line([p, q], 12, BLACK)
            sh.line([p, q], 5, GOLD)
        for j, z in enumerate(joints[1:]):
            r = (30, 44)[j]
            sh.dot(z, r, CREAM, edge=BLACK, w=6)
            sh.ring(z, r - 7, 3, (RED, BLUE)[k])
            _letter(sh, k, lambda x, y: z + x + 1j * y, 0.62 * r, (RED, BLUE)[k])
