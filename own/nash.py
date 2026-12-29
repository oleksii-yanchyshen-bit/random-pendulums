"""Eighty prisoners with one rule for all: who gets more than three years does the other thing next time. In the
crowd that never comes to rest, every betrayal starts a new one. In threes it heals: the one who tells has his
partners against him at the next round, and all go back to silence. Eighty is not divisible by three; two are
left over, and Nash himself makes the third; by then his board has long been turned to the side for three.
"""

import numpy as np

from artists import _byte
from oscillators import FPS, hang, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home

ORANGE, BLACK, WHITE, PURPLE = col("#ee4f1d"), col("#120f10"), col("#f7f1e3"), col("#7a2a55")
BLUE, GREY, YELLOW = col("#8fb9c4"), col("#b9b2a6"), col("#ffb22e")
SIDE = 108
GANGS = [YELLOW] + [col(c) for c in ("#3f9b72", "#f29bb0", "#1d6a86", "#c9d65a")]
ROOM = (3, 7, 2, 7)  # columns and rows of the big cell in the middle


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 0.55), 0.3, 1.6)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), 0.4)
    return s


def _torn(pts, seed, rough=5.0):
    """A shape cut quickly with big scissors."""
    r = np.random.default_rng(seed)
    out = []
    for a, b in zip(pts, list(pts[1:]) + [pts[0]]):
        n = max(2, int(abs(b - a) / 70))
        for k in range(n):
            out.append(a + (b - a) * k / n + rough * complex(r.normal(), r.normal()))
    return out


def _years(told):
    """The sentences of a few who play each with each; the board says how they are reckoned."""
    m = len(told) - 1
    quiet = np.sum(~told) - ~told
    return np.where(told, 6 * (m - quiet), 2 * quiet + 10 * (m - quiet)) / m


def _threes(cells, r):
    """Divide the prison into threes of neighbours."""
    free, out, tries = set(cells), [], [0]

    def put():
        tries[0] += 1
        if not free or tries[0] > 4000:
            return not free
        i, j = min(free, key=lambda q: (q[1], q[0]))
        ways = []
        for a in ((1, 0), (0, 1)):
            for b in ((1, 0), (0, 1), (-1, 1), (1, 1), (2, 0), (0, 2)):
                p, q = (i + a[0], j + a[1]), (i + b[0], j + b[1])
                near = [abs(u[0] - w[0]) + abs(u[1] - w[1]) for u, w in ((p, q), ((i, j), q))]
                if p != q and p in free and q in free and 1 in near:
                    ways.append((p, q))
        for k in r.permutation(len(ways)):
            free.difference_update(((i, j), *ways[k]))
            out.append(((i, j), *ways[k]))
            if put():
                return True
            free.update(out.pop())
        return False

    while not put():
        free, out, tries[0] = set(cells), [], 0
    return out


def _story(near, gangs, frames, r):
    """Who tells, who sits how long and since when each has been one of three. The last of all is Nash."""
    n = len(near)
    told, years = np.zeros(n + 1, bool), np.full(n + 1, 2.0)
    T, Y = np.zeros((frames, n + 1), bool), np.ones((frames, n + 1))
    since = np.full(n + 1, frames)
    # they find each other here and there, the two left over at the very end
    at = np.sort(r.uniform(0.2, 0.7, len(gangs))) * frames
    at[-1] = 0.77 * frames
    clock = r.uniform(0.02, 0.07, n) * frames
    turn = at + 0.02 * frames
    tempted = [
        list(np.sort(r.uniform(a + 0.05 * frames, 0.84 * frames, int(r.integers(1, 3)))))
        for a in at[:-1]
    ] + [[]]
    first = set(r.choice(n, 4, False))
    for f in range(frames):
        for g, gang in enumerate(gangs):
            who = list(gang)
            if at[g] <= f and since[who[0]] == frames:
                since[who] = f
            if turn[g] > f:
                continue
            turn[g] += 0.028 * frames
            years[who] = _years(told[who])
            told[who] ^= years[who] > 3
            if tempted[g] and tempted[g][0] <= f and not told[who].any():
                tempted[g].pop(0)
                told[r.choice(who)] = True
            years[who] = _years(told[who])
        for k in np.flatnonzero(clock <= f):
            clock[k] += r.uniform(0.02, 0.045) * frames
            if since[k] <= f:
                continue
            others = [q for q in near[k] if since[q] > f]
            if others:
                years[k] = np.mean([_years(told[[k, q]])[0] for q in others])
                told[k] ^= years[k] > 3
            if k in first:
                first.remove(k)
                told[k] = True
        T[f], Y[f] = told, years
    return T, Y, since


def ground(st):
    r = np.random.default_rng(st.s.seed)
    a, b, c, d = ROOM
    spots = [(i, j) for j in range(10) for i in range(10) if not (a <= i < b and c <= j < d)]
    st.spots = spots
    n = len(spots)
    where = {q: k for k, q in enumerate(spots)}
    st.links = [
        (where[i, j], where[q]) for i, j in spots for q in ((i + 1, j), (i, j + 1)) if q in where
    ]
    near = [
        [where[q] for q in where if 0 < max(abs(q[0] - i), abs(q[1] - j)) < 2] for i, j in spots
    ]
    y = int(r.integers(c, d))
    two = [(a - 1, y), (b, y)]  # to the left and to the right of him
    gangs = [
        tuple(where[q] for q in three) for three in _threes([q for q in spots if q not in two], r)
    ]
    r.shuffle(gangs)
    gangs = [tuple(int(k) for k in gang) for gang in gangs] + [(where[two[0]], where[two[1]], n)]
    st.told, st.years, st.since = _story(near, gangs, st.T, r)
    st.over = int(np.sort(st.since[:n])[n // 2])
    st.gang = np.zeros(n + 1, int)
    for g, gang in enumerate(gangs):
        st.gang[list(gang)] = g
    st.gangs = gangs
    # no three have the colour of the three next to them
    st.hue = np.zeros(len(gangs), int)
    for g, gang in enumerate(gangs):
        taken = [st.hue[st.gang[q]] for k in gang[:3] if k < n for q in near[k] if st.gang[q] < g]
        st.hue[g] = min(r.permutation(len(GANGS)), key=taken.count)
    # each head sits in a double well, silent or telling, on springs to the neighbours it plays with
    P, Q = np.array(st.links).T
    same = st.gang[P] == st.gang[Q]
    st.mid = np.array([SIDE * (i + 0.5) + 1j * (W - SIDE * (j + 0.5)) for i, j in spots])
    G = st.gang[:n]
    size = np.bincount(G)
    heart = (np.bincount(G, st.mid.real) + 1j * np.bincount(G, st.mid.imag)) / size
    lean = heart[G] - st.mid
    lean[np.abs(lean) > 60] = 0
    x, v = -np.ones(n), r.uniform(-0.5, 0.5, n)
    z, w = np.zeros(n, complex), np.zeros(n, complex)
    st.x, off, h = np.zeros((st.T, n)), np.zeros((st.T, n), complex), 1 / FPS / 20
    st.held = np.zeros((st.T, len(P)))
    for f in range(st.T):
        st.x[f], off[f] = x, z
        want = np.where(st.told[f, :n], 1.0, -1.0)
        joined = st.since[:n] <= f
        held = np.where(same, 1 + 2.0 * joined[P], ~joined[P] & ~joined[Q])
        st.held[f] = held
        if f:  # a change of mind is felt in the whole body
            w += 150 * (st.told[f, :n] != st.told[f - 1, :n]) * np.exp(2j * np.pi * r.random(n))
        for _ in range(20):
            F = -60 * x * (x * x - 1) + 120 * want * (np.sign(x) != want)
            pull = 2.2 * held * (x[Q] - x[P])
            F += np.bincount(P, pull, n) - np.bincount(Q, pull, n)
            v = (v + h * F) / (1 + 2.5 * h)
            x = x + h * v
            goal = 0.2 * lean * joined
            tug = 16 * held * (z[Q] - z[P])
            K = -38 * (z - goal) - 0.02 * np.abs(z) ** 2 * z
            K += np.bincount(P, tug.real, n) - np.bincount(Q, tug.real, n)
            K += 1j * (np.bincount(P, tug.imag, n) - np.bincount(Q, tug.imag, n))
            # three together begin to dance of themselves
            K += w * np.where(joined, 2.6 * (1 - np.abs(z - goal) ** 2 / 90), -0.9)
            w = w + h * K
            z = z + h * w
    st.head = st.mid + 15 * st.x + 14j + off
    st.glow = np.zeros((st.T, n))  # the light in the cell follows at once
    for f in range(1, st.T):
        step = np.clip(st.told[f, :n] - st.glow[f - 1], -0.25, 0.25)
        st.glow[f] = st.glow[f - 1] + step
    # and on every one a ball and chain
    acc = (
        np.gradient(np.gradient(st.head, axis=0), axis=0) * FPS**2 / 100
        if st.T > 2
        else 0 * st.head
    )
    ang = swarm(st.T, r.uniform(-0.6, 0.6, (2, n)), 0.0, (0.2, 0.2), 7.0, 0.12, 1.6, acc)
    st.link, st.ball = hang(st.head - 26j, ang, 17, 17)
    return _byte(np.ones((W, W, 3)) * BLACK)


def _small(sh, st, k, f, t, cell):
    """One of the eighty."""
    m, q, told = st.mid[k], st.head[f, k], st.told[f, k]
    x = st.x[f, k]
    u = st.glow[f, k]
    paper = (BLUE, PURPLE)[sum(st.spots[k]) % 2]
    grown = float(np.clip((f - st.since[k]) / 7, 0, 1))
    paper = paper + (GANGS[st.hue[st.gang[k]]] - paper) * grown
    if cell or u > 0.02:
        tile = _torn([m + 50 * z for z in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j)], k, 2.0)
        sh.fill(tile, paper + (ORANGE - paper) * float(u > 0.5))
        if 0.02 < u < 0.98:  # the light goes on from one side
            w = m - 50 + 100 * u
            sh.fill([m - 50 - 50j, w - 50j, w + 50j, m - 50 + 50j], ORANGE)
    if cell:
        return
    sh.line([st.link[f, k], q - 24j], 4, BLACK)
    sh.line([st.ball[f, k], st.link[f, k]], 4, BLACK)
    sh.dot(st.ball[f, k], 9.5, BLACK)
    e = 1 if x > 0 else -1
    for i in range(2):
        y = -26 - 9 * i
        sh.fill(
            [q - 24 + 1j * y, q + 24 + 1j * y, q + 26 + 1j * (y - 6), q - 26 + 1j * (y - 6)], WHITE
        )
    sh.fill(
        [q - 17 + 18j, q + 16 + 19j, q + 19 + 1j, q + 11 - 21j, q - 12 - 22j, q - 20 + 0j], WHITE
    )
    sh.fill([q + 3 * e - 2 + 4j, q + 3 * e + 3 + 4j, q + 9 * e - 5j], ORANGE)
    sh.fill([q - 20 + 15j, q - 16 + 32j, q + 16 + 33j, q + 20 + 16j], BLACK)
    for i in (-1, 1):
        sh.dot(q + 7 * i + 3 * e + 5j, 3.6, BLACK, 1, 0.2 if (0.7 * t + 0.37 * k) % 3 < 0.1 else 1)
    if told:
        sh.dot(q + 3 * e - 10j, 4.5 + 3 * abs(np.sin(9 * t + k)), BLACK, 1, 0.9)
        sh.line([q + 18 * e - 22j, q + 44 * e - 16j], 7, WHITE)
    else:
        if grown == 1:
            smile = q + 9 * np.linspace(-1, 1, 7) + 1j * (6 * np.linspace(-1, 1, 7) ** 2 - 14)
            sh.line(smile, 4, BLACK)
            return
        sh.line([q - 7 - 10j, q + 8 - 10j], 3.4, BLACK)
        for i in (-4, 1, 6):
            sh.line([q + i - 13j, q + i - 7j], 2, BLACK)


def _nash(sh, c, t, tilt, eyes, won):
    """He is cut from the same paper as the others."""
    e = np.exp(1j * tilt)
    X = lambda x, y: c + e * (x + 1j * y)
    P = lambda seed, *pts: _torn([X(*p) for p in pts], seed, 2.2)
    for k in range(6):  # stripes
        w = 150 + 7 * k
        y = -138 - 32 * k
        sh.fill(
            P(
                50 + k,
                (-w, y - 14),
                (-0.5 * w, y + 6),
                (0.5 * w, y + 6),
                (w, y - 14),
                (w, y - 34),
                (-w, y - 34),
            ),
            (WHITE, BLACK)[k % 2],
        )
    sh.fill(P(60, (-42, -92), (44, -92), (52, -150), (0, -172), (-50, -150)), GREY)
    for m in (-1, 1):
        sh.fill(P(61 + m, (96 * m, 34), (122 * m, 40), (120 * m, -16), (92 * m, -30)), WHITE)
    # long face, broad jaw, one side in the shade
    sh.fill(
        P(
            64,
            (-90, 96),
            (-98, 10),
            (-88, -58),
            (-52, -112),
            (-14, -126),
            (30, -124),
            (62, -100),
            (92, -50),
            (98, 14),
            (90, 96),
        ),
        WHITE,
    )
    sh.fill(
        P(65, (52, 96), (90, 96), (98, 14), (92, -50), (62, -100), (34, -122), (54, -56), (62, 10)),
        GREY,
    )
    for m in (-1, 1):  # grey hair, combed back at the temples
        sh.fill(
            P(66 + m, (76 * m, 104), (104 * m, 92), (112 * m, 44), (98 * m, 14), (88 * m, 56)),
            GREY * 0.62,
        )
    sh.fill(P(68, (-104, 98), (-96, 168), (90, 172), (104, 100), (0, 86)), BLUE)
    sh.fill(P(69, (-100, 134), (99, 137), (102, 118), (-103, 114)), BLACK)
    for m in (-1, 1):  # heavy brows, deep-set eyes and the bags under them
        sh.fill(
            P(
                70 + m,
                (18 * m, 44),
                (42 * m, 60),
                (78 * m, 46),
                (74 * m, 36),
                (42 * m, 46),
                (20 * m, 32),
            ),
            BLACK,
        )
        lid = 0.14 if t % 3.1 < 0.12 else 1
        sh.fill(
            [
                X(44 * m + 24 * np.cos(a), 20 + 12 * lid * np.sin(a))
                for a in np.linspace(0, 6.28, 16)
            ],
            BLUE if m < 0 else WHITE,
        )
        sh.dot(X(44 * m, 20) + 9 * eyes.real + 4j * eyes.imag, 9, BLACK, 1, lid)
        sh.line([X(24 * m, 24), X(44 * m, 34), X(68 * m, 24)], 6, BLACK)
        sh.line([X(28 * m, 0), X(46 * m, -6), X(66 * m, 2)], 5, BLACK)
    sh.fill(P(73, (-6, 34), (8, 34), (24, -28), (16, -42), (-14, -40), (-20, -28)), ORANGE)
    sh.line([X(-26, -44), X(-46, -62), X(-50, -78)], 5, BLACK)
    sh.line([X(28, -44), X(46, -62), X(50, -78)], 5, BLACK)
    lip = -8 + 24 * won
    sh.line([X(-32, -74 + lip), X(-12, -68), X(12, -69), X(34, -77 + lip)], 8, BLACK)
    sh.line([X(-14, -88), X(16, -88)], 4, BLACK)


def _placard(sh, q, share, t, s):
    """The board of a mugshot: what each choice is worth, for me and for him. ``s`` is its width as it is turned."""
    e = np.exp(0.03j * np.sin(2 * t))
    X = lambda x, y: q + e * (s * x + 1j * y)
    sh.fill([X(-104, -104), X(104, -104), X(104, 104), X(-104, 104)], BLACK, 1, WHITE, 6)
    pay = (("2", "2"), ("10", "0")), (("0", "10"), ("6", "6"))
    on = 0 if share < 0.03 else 3 if share > 0.97 else -1
    for i in range(2):
        for j in range(2):
            z = X(-49 + 98 * j, 49 - 98 * i)
            lit = 2 * i + j == on or (on == -1 and i != j and int(3 * t) % 2 == i)
            sh.fill(
                [z + 45 * e * w for w in (-s - 1j, s - 1j, s + 1j, -s + 1j)],
                ORANGE if lit else (WHITE, BLUE)[(i + j) % 2],
            )
            sh.line([z + 43 * e * (-s + 1j), z + 43 * e * (s - 1j)], 3, BLACK)
            if s < 0.7:
                continue
            sh.text(pay[i][j][0], z + e * (-21 - 33j), 32, BLACK, 1, np.angle(e), "poster")
            sh.text(pay[i][j][1], z + e * (20 + 9j), 32, BLACK, 1, np.angle(e), "poster")


def _placard3(sh, q, told, t, s):
    """Its other side is for three: my years, if I keep silent or tell, and none, one or both of the others tell."""
    e = np.exp(0.03j * np.sin(2 * t))
    X = lambda x, y: q + e * (s * x + 1j * y)
    box = lambda x, y, a, b: [X(x - a, y - b), X(x + a, y - b), X(x + a, y + b), X(x - a, y + b)]

    def face(x, y, tells):
        sh.fill(box(x, y, 12.2, 18), ORANGE if tells else BLUE)
        sh.dot(X(x, y - 2), 9.5, WHITE, 1, 1.25)
        sh.fill(box(x, y + 11, 9, 4), BLACK)
        for m in (-4, 4):
            sh.dot(X(x + m, y), 2, BLACK)
        if tells:
            sh.dot(X(x, y - 8), 3.4, BLACK)
        else:
            sh.line([X(x - 5, y - 8), X(x + 5, y - 8)], 2.6, BLACK)

    sh.fill(box(0, 0, 126, 104), BLACK, 1, WHITE, 6)
    if s < 0.7:
        return
    me, others = int(told[0]), int(told[1:].sum())
    for j in range(3):
        for m in range(2):
            face(-34 + 57 * j + 25 * (m - 0.5), 76, m >= 2 - j)
    for i, row in enumerate((("2", "6", "10"), ("0", "3", "6"))):
        face(-82, 16 - 72 * i, i == 1)
        for j in range(3):
            on = (i, j) == (me, others)
            x, y = -34 + 57 * j, 16 - 72 * i
            sh.fill(box(x, y, 25, 33), YELLOW if on else WHITE)
            sh.text(row[j], X(x, y - 13), 38, BLACK, 1, np.angle(e), "poster")


def _number(sh, st, f, k):
    """His number is his sentence."""
    y = st.head[f, k] - 31j
    sh.fill([y - 15 - 13j, y + 15 - 13j, y + 15 + 9j, y - 15 + 9j], WHITE, 1, BLACK, 3)
    sh.text(str(int(round(st.years[f, k]))), y - 9.5j, 22, BLACK, 1, 0, "poster")


def _bridge(sh, a, b, c):
    """The wall between two cells is gone."""
    d = 46 * (b - a) / abs(b - a)
    sh.fill([a - 1j * d, b - 1j * d, b + 1j * d, a + 1j * d], c)


def _spring(sh, a, b, w, c, high=7):
    d = b - a
    z = a + d * np.arange(10) / 9
    z[1:-1] += 1j * d / abs(d) * high * (-1.0) ** np.arange(1, 9)
    sh.line(z, w, c)


def paint(sh, st, f, t):
    n = len(st.spots)
    for k in range(n):
        _small(sh, st, k, f, t, True)
    for k, (p, q) in enumerate(st.links):
        if st.gang[p] == st.gang[q] and st.since[p] < f - 2:
            _bridge(sh, st.mid[p], st.mid[q], GANGS[st.hue[st.gang[p]]])
    for k in range(n):
        _small(sh, st, k, f, t, False)
    for k, (p, q) in enumerate(st.links):
        if st.held[f, k] == 0:
            continue
        a, b = st.head[f, p], st.head[f, q]
        d = b - a
        if st.since[p] <= f:  # partners hold on to each other
            _spring(sh, a + 0.22 * d - 12j, b - 0.22 * d - 12j, 9, BLACK, 9)
            _spring(sh, a + 0.22 * d - 12j, b - 0.22 * d - 12j, 5, WHITE, 9)
        else:
            _spring(sh, a + 0.24 * d, b - 0.24 * d, 3.2, YELLOW)
    for k in range(len(st.spots)):
        _number(sh, st, f, k)
    a, b, c, d = ROOM
    L, R, D, U = SIDE * a, SIDE * b, W - SIDE * d, W - SIDE * c
    share = float(st.told[f, :n].mean())
    won = float(np.clip((f - st.since[n]) / 9, 0, 1))
    wall = YELLOW + (GANGS[st.hue[-1]] - YELLOW) * won
    sh.fill(
        _torn(
            [
                L + 4 + 1j * (D + 4),
                R - 4 + 1j * (D + 4),
                R - 4 + 1j * (U - 4),
                L + 4 + 1j * (U - 4),
            ],
            7,
            3,
        ),
        wall,
    )
    for k in range(9):  # the lines for his height
        y = D + 60 * k + 30
        sh.line([L + 14 + 1j * y, L + (70 if k % 2 else 44) + 1j * y], 5, BLACK)
        sh.line([R - 14 + 1j * y, R - (70 if k % 2 else 44) + 1j * y], 5, BLACK)
    q = st.Z(st.node[st.s.hero, f])
    # he watches whoever changed his mind last
    turned = np.abs(np.gradient(st.x, axis=0)[f]) if st.T > 2 else np.ones(len(st.mid))
    eyes = st.mid[int(turned.argmax())] - q
    eyes = eyes / abs(eyes)
    keep = sh.im.copy()
    _nash(
        sh,
        540
        + 0.6 * (q - 540).real
        + 1j * (D + 344 + 0.35 * (q.imag - st.Z(st.node[st.s.hero, 0]).imag)),
        t,
        0.05 * np.sin(1.4 * t),
        eyes,
        won,
    )
    y0, y1 = int(W - U), int(W - D)
    fresh = sh.im[y0:y1, L:R].copy()
    sh.im[:] = keep
    sh.im[y0:y1, L:R] = fresh
    for k in range(5):  # his bars ring as well
        x = L + SIDE * k
        y = np.linspace(D, U, 24)
        bend = (
            9
            * np.sin(np.pi * (y - D) / (U - D))
            * np.sin(9 * t + 1.7 * k)
            * float(turned.max() > 0.02)
        )
        if k in (0, 4):
            bend = 0 * y
        sh.line(x + bend + 1j * y, 12, BLACK)
    for y in (D, U):
        sh.line([L + 1j * y, R + 1j * y], 14, BLACK)
    p = 540 + 0.6 * (q - st.Z(st.node[st.s.hero, 0])).real + 1j * (D + 116)
    # he holds it out through the bars; when most of them are in threes he turns the board over
    side = np.cos(np.pi * np.clip((f - st.over) / 12, 0, 1))
    if side > 0:
        _placard(sh, p, share, t, max(side, 0.04))
    else:  # and shows what has just happened to the one he looks at
        k = int(turned[:n][st.since[:n] <= f].argmax())
        k = int(np.flatnonzero(st.since[:n] <= f)[k])
        others = [q for q in st.gangs[st.gang[k]] if q != k]
        _placard3(sh, p, st.told[f, [k, *others]], t, max(-side, 0.04))
    edge = 104 * side if side > 0 else -126 * side
    for m in (-1, 1):
        for k in range(3):
            finger = p + m * (edge + np.array([1, -19])) - 1j * (18 * k - 30)
            sh.line(finger, 18, BLACK)
            sh.line(finger, 13, WHITE)
    if won > 0:  # the two whom nobody wanted get him for their third
        for m, k in zip((-1, 1), st.gangs[-1]):
            wrist = p + 134 * m + 22j
            side = (L if m < 0 else R) + 1j * st.mid[k].imag
            _bridge(sh, st.mid[k] - 30 * m, side - 14 * m, wall)
            _small(sh, st, k, f, t, False)
            _number(sh, st, f, k)
            a = st.head[f, k] - 26 * m - 12j
            _spring(sh, a, a + (wrist - a) * won, 12, BLACK, 11)
            _spring(sh, a, a + (wrist - a) * won, 7, WHITE, 11)
