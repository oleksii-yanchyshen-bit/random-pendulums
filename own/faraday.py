"""At one of his lectures for young people Faraday threw a coal-scuttle full of coals, a poker and a pair of tongs at the great electromagnet, and
the house roared when they stuck. Here the magnet hangs from the ceiling, a double pendulum, and everything he throws
clings to it; six hundred compass needles turn to its field, each with an inertia of its own; at last the current is
switched off. Cut out of black paper, as portraits were then."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

BLACK, PAPER, RED, BLUE = col("#16151a"), col("#efe2c8"), col("#b8322a"), col("#33608c")
GREY = col("#6f675e")
OFF = 12.6
THINGS = 30
TOP = 540 + 1110j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    n = THINGS
    st.throw = np.sort(np.r_[1.3, dice.uniform(2.2, 11.2, n - 1)])
    st.kind = np.r_[0, dice.integers(0, 9, n - 1)]
    # the magnet: a double pendulum with blows from what hits it, by hand, since the hits come from the flight
    l1, l2 = 190.0, 215.0
    a, b, u, v = 0.5, -0.4, 0.0, 0.0
    z = np.full(n, -300 + 0j)
    w = np.zeros(n, complex)
    turn, spin = dice.uniform(0, 6, n), dice.uniform(-9, 9, n)
    state = np.zeros(n, int)  # waiting, flying, stuck, fallen
    hold = np.zeros(n, complex)
    held = np.zeros(n)
    st.z, st.turn, st.state = np.zeros((T, n), complex), np.zeros((T, n)), np.zeros((T, n), int)
    st.elbow, st.mag, st.ang = np.zeros(T, complex), np.zeros(T, complex), np.zeros(T)
    st.side = dice.choice([-1, 1], n)
    g, sub = 1500.0, 16
    h = 1 / 24 / sub
    ring = 0
    for f in range(T):
        s = f / 24
        p = TOP - 1j * l1 * np.exp(1j * a)
        m = p - 1j * l2 * np.exp(1j * b)
        st.elbow[f], st.mag[f], st.ang[f] = p, m, b
        st.z[f], st.turn[f], st.state[f] = z, turn, state
        new = (state == 0) & (st.throw <= s)
        z = np.where(new, 540 + 112 * st.side + 372j, z)
        aim = m - 60j - z
        w = np.where(new, aim / 0.62 + 0.5j * 900 * 0.62 + dice.normal(0, 50, n), w)
        state = np.where(new, 1, state)
        if s >= OFF:
            w = np.where(
                state == 2,
                (v * l2 * np.exp(1j * b)) + dice.normal(0, 90, n) + 1j * dice.normal(0, 60, n),
                w,
            )
            state = np.where(state == 2, 3, state)
        for _ in range(sub):
            p = TOP - 1j * l1 * np.exp(1j * a)
            m = p - 1j * l2 * np.exp(1j * b)
            c, d = np.cos(a - b), np.sin(a - b)
            mu = 0.72
            f1 = -mu * l2 * v * v * d - g * np.sin(a)
            f2 = l1 * u * u * d - g * np.sin(b)
            det = 1 - mu * c * c
            ua, va = (f1 - mu * c * f2) / (l1 * det), (f2 - c * f1) / (l2 * det)
            u, v = u + h * (ua - 0.10 * u), v + h * (va - 0.10 * v)
            a, b = a + h * u, b + h * v
            pull = m - 50j * np.exp(1j * b) - z
            r = np.maximum(abs(pull), 1)
            F = np.where(state == 1, pull / r * 5.2e7 / (r + 90) ** 2 - 900j - 0.6 * w, -1300j)
            fly = (state == 1) | (state == 3)
            w = np.where(fly, w + h * F, w)
            z = np.where(fly, z + h * w, z)
            turn = np.where(fly, turn + h * spin, turn)
            hit = (state == 1) & (r < 62 + 4.2 * ring)
            for k in np.where(hit)[0]:
                side = np.exp(1j * b)
                hold[k] = (z[k] - m) / side
                held[k] = turn[k] - b
                push = (w[k] * np.conj(side)).real
                v += 0.0016 * push
                u += 0.0006 * push
                state[k] = 2
                ring += 1
            on = state == 2
            z = np.where(on, m + hold * np.exp(1j * b), z)
            turn = np.where(on, held + b, turn)
    # needles
    i, j = np.meshgrid(np.arange(25), np.arange(20))
    st.at = ((i + 0.5 * (j % 2)) * 44 + 4 + 1j * (330 + 40 * j)).ravel()
    e = np.angle(dice.normal(size=st.at.shape) + 1j * dice.normal(size=st.at.shape))
    ev = np.zeros(len(e))
    st.e, st.much = np.zeros((T, len(e))), np.zeros((T, len(e)))
    for f in range(T):
        st.e[f] = e
        d = np.exp(1j * st.ang[f])
        north, south = st.mag[f] - 62 * d - 60j * d, st.mag[f] + 62 * d - 60j * d
        r1, r2 = st.at - north, st.at - south
        B = r1 / (abs(r1) + 14) ** 3 - r2 / (abs(r2) + 14) ** 3
        B = B * 3e6 * (t[f] < OFF) + 2.2
        much = np.minimum(abs(B), 420)
        st.much[f] = much
        for _ in range(8):
            ev = ev + (np.sqrt(much) * 16 * np.sin(np.angle(B) - e) - 1.5 * ev) / 192
            e = e + ev / 192
    # the children in front: their hair and ribbons
    k = 9
    st.kid = np.linspace(45, 1035, k) + 1j * dice.uniform(58, 100, k)
    st.big = dice.uniform(0.9, 1.15, k)
    root = (
        st.kid[:, None] + np.array([-44, -30, 30, 44]) + 1j * np.array([10, 40, 40, 10])
    ).ravel()
    cheer = np.zeros(T)
    for q in np.r_[st.throw + 0.6, OFF + 0.4]:
        cheer += np.where(t >= q, np.exp(-2.2 * np.maximum(t - q, 0)), 0)
    st.cheer = np.minimum(cheer, 1.5)
    st.jump = 1j * 26 * st.cheer[:, None] * abs(np.sin(9 * t[:, None] + np.arange(k)))
    st.hair = dangle(
        root[None] + np.repeat(st.jump, 4, 1),
        dice.uniform(-1, 1, (2, 4 * k)),
        (32, 30),
        0.0,
        g=9.0,
        drag=0.05,
        px=60,
    )
    sh = Sheet(
        _byte(np.clip(np.ones((W, W, 3)) * PAPER * (1 + 0.03 * noise(3, 90))[..., None], 0, 1))
    )
    a = np.linspace(0, 2 * np.pi, 90)
    sh.line(540 + 540j + 700 * np.cos(a) + 1j * 700 * np.sin(a), 330, BLACK, 0.06)
    return sh.image


def _thing(sh, q, a, kind):
    d = np.exp(1j * a)
    P = lambda *v: np.array([q + (x + 1j * y) * d for x, y in v])
    cut = lambda z, w=3: sh.line(z, w, PAPER)
    if kind == 0:  # the coal-scuttle
        sh.fill(P((-28, 18), (34, 26), (20, -22), (-18, -22)), BLACK), sh.line(
            curve(P((-26, 18), (2, 50), (30, 24)), 14), 5, BLACK
        ), cut(P((-20, 8), (24, 12))), cut(P((-16, -12), (18, -12)))
    elif kind == 1:  # a poker
        sh.line(P((-48, 0), (44, 0)), 8, BLACK), sh.ring(P((-54, 0))[0], 8, 6, BLACK), sh.line(
            P((42, 0), (46, 12)), 7, BLACK
        )
    elif kind == 2:  # tongs
        for s in (-1, 1):
            sh.line(curve(P((-34, 0), (0, 15 * s), (38, 4 * s)), 12), 7, BLACK)
        sh.dot(P((-36, 0))[0], 8, BLACK)
    elif kind == 3:  # a spoon
        sh.line(P((-34, 0), (14, 0)), 6, BLACK), sh.fill(
            oval(P((25, 0))[0], 15, 10, a), BLACK
        ), cut(curve(P((16, 3), (25, 6), (33, 2)), 8), 2)
    elif kind == 4:  # a key
        sh.ring(P((-20, 0))[0], 12, 7, BLACK), sh.line(P((-9, 0), (32, 0)), 7, BLACK), sh.line(
            P((30, 0), (30, -14)), 7, BLACK
        ), sh.line(P((20, 0), (20, -11)), 6, BLACK)
    elif kind == 5:  # a kettle
        sh.dot(q, 23, BLACK), sh.line(P((16, 2), (38, 16)), 9, BLACK), sh.line(
            curve(P((-15, 16), (0, 42), (15, 16)), 12), 5, BLACK
        ), cut(curve(P((-14, 6), (-10, -10), (2, -16)), 8))
    elif kind == 6:  # a horseshoe
        sh.line(
            P(*[(20 * np.cos(u), 22 * np.sin(u)) for u in np.linspace(-0.9, 4.0, 18)]),
            11,
            BLACK,
            cap="butt",
        )
        for u in np.linspace(-0.4, 3.5, 6):
            sh.dot(P((20 * np.cos(u), 22 * np.sin(u)))[0], 1.8, PAPER)
    elif kind == 7:  # scissors
        for s in (-1, 1):
            sh.line(P((-14, 6 * s), (34, -8 * s)), 7, BLACK), sh.ring(
                P((-24, 11 * s))[0], 9, 6, BLACK
            )
        sh.dot(q + 6 * d, 2.4, PAPER)
    else:  # a lump of coal, which should not stick, and a nail in it
        sh.fill(P((-16, -10), (-4, -17), (14, -11), (18, 6), (4, 16), (-14, 10)), BLACK), cut(
            P((-8, 4), (4, -4), (10, 6)), 2.4
        ), sh.line(P((4, 0), (28, 16)), 5, BLACK)


def _magnet(sh, st, f, t):
    p, m = st.elbow[f], st.mag[f]
    d = np.exp(1j * st.ang[f])
    sh.line([TOP, p, m + 40j * d], 11, BLACK), sh.line(
        [TOP, p, m + 40j * d], 3, RED if t < OFF else GREY
    ), sh.dot(p, 11, BLACK), sh.dot(p, 4, PAPER)
    a = np.linspace(0, np.pi, 26)
    z = m + d * (62 * np.cos(a) + 1j * (62 * np.sin(a) - 4))
    z = np.r_[m + d * (62 - 62j), z, m + d * (-62 - 62j)]
    sh.line(z, 46, BLACK, cap="butt")
    for i in range(3, len(z) - 3, 1):  # the winding
        n = z[i + 1] - z[i - 1]
        n = 1j * n / abs(n)
        sh.line([z[i] - 21 * n, z[i] + 21 * n + 3 * d], 3.4, RED if t < OFF else GREY)
    for s, c in ((-1, RED), (1, BLUE)):
        sh.line([m + d * (62 * s - 44j), m + d * (62 * s - 62j)], 46, c, cap="butt")


def _faraday(sh, st, f, t):
    """Long white hair parted in the middle, a broad mouth, high cheeks and lively eyes; tail coat, black bow. White on black."""
    q = 540 + 330j + 2j * np.sin(1.7 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    late = t - st.throw
    late = np.where(late >= -0.3, late, 99)
    k = int(np.argmin(abs(late)))
    sh.fill(
        loop(
            P(
                (-150, -330),
                (-168, -160),
                (-134, -76),
                (-50, -50),
                (50, -50),
                (134, -76),
                (168, -160),
                (150, -330),
            ),
            60,
        ),
        BLACK,
    )
    for s in (-1, 1):
        sh.line(P((26 * s, -58), (74 * s, -100), (34 * s, -210)), 3.5, PAPER)
    sh.fill(P((-30, -54), (30, -54), (24, -190), (0, -210), (-24, -190)), PAPER)
    for i in range(3):
        sh.dot(P((0, -112 - 30 * i))[0], 3.5, BLACK)
    for s in (-1, 1):
        sh.fill(loop(P((0, -64), (34 * s, -46), (40 * s, -78), (6 * s, -70)), 18), BLACK)
        u = np.exp(-5 * abs(late[k])) if late[k] < 90 and st.side[k] == s else 0
        h = (
            P((112 * s + 24 * s * u, 42 + 76 * u + 6 * np.sin(2 * t + s)))[0]
            if u > 0.05
            else P((150 * s, -34 + 7 * np.sin(2.2 * t + s)))[0]
        )
        z = curve([P((112 * s, -96))[0], P((186 * s, -126 + 50 * u))[0], h], 14)
        sh.tape(z, np.linspace(62, 34, 14), PAPER), sh.tape(
            z, np.linspace(54, 28, 14), BLACK
        ), sh.line(z[-3:-1], 32, PAPER)
        v = (h - z[-4]) / abs(h - z[-4])
        sh.dot(h, 15, BLACK)
        for c in (-0.5, -0.15, 0.2, 0.6):
            sh.line([h, h + 27 * v * np.exp(1j * c)], 7, BLACK)
    c = q + 40j
    H = lambda *v: np.array([c + x + 1j * y for x, y in v])
    back = loop(
        H(
            (-74, -40),
            (-96, 0),
            (-90, 62),
            (-50, 106),
            (0, 112),
            (50, 106),
            (90, 62),
            (96, 0),
            (74, -40),
            (0, -20),
        ),
        70,
    )
    sh.fill(back, BLACK), sh.fill(c + (back - c) * 0.955, PAPER)
    for s in (-1, 1):  # the hair, cut in strands
        for i in range(8):
            sh.line(
                curve(
                    H(
                        (3 * s, 104 - 2 * i),
                        ((40 + 4 * i) * s, 92 - 9 * i),
                        ((74 + 2.4 * i) * s, 40 - 7 * i),
                        ((62 + 3 * i) * s, -34 + 2 * i),
                    ),
                    16,
                ),
                3,
                BLACK,
            )
    face = loop(
        H(
            (-62, 34),
            (-64, -14),
            (-50, -60),
            (-22, -88),
            (22, -88),
            (50, -60),
            (64, -14),
            (62, 34),
            (36, 72),
            (0, 84),
            (-36, 72),
        ),
        70,
    )
    sh.fill(face, PAPER, 1, BLACK, 4)
    sh.fill(
        loop(H((62, 34), (64, -14), (50, -60), (22, -88), (34, -54), (44, -20), (46, 20)), 40),
        BLACK,
    )
    m = st.mag[f] - c
    look = m / abs(m)
    grin = min(st.cheer[f], 1)
    for s in (-1, 1):
        e = c + 26 * s + 14j
        sh.fill(loop([e - 16, e + 8j, e + 16, e - 7j], 24), PAPER, 1, BLACK, 4), sh.dot(
            e + 5 * look.real + 3j * look.imag, 5.5, BLACK
        )
        sh.tape(
            curve(
                [
                    e - 20 + (17 + 5 * grin) * 1j,
                    e + (25 + 5 * grin) * 1j,
                    e + 20 + (16 + 5 * grin) * 1j,
                ],
                12,
            ),
            9 * np.sin(np.linspace(0.6, 2.6, 12)),
            BLACK,
        )
        sh.line(curve(H((16 * s, -24), (34 * s, -42), (29 * s, -62)), 10), 3.5, BLACK)
    sh.line(curve(H((-5, 14), (-13, -18), (0, -26), (12, -18)), 14), 4.5, BLACK)
    sh.fill(
        loop(H((-25, -44), (0, -47), (25, -44), (12, -50 - 13 * grin), (-12, -50 - 13 * grin)), 24),
        BLACK,
    )
    # the table, and what is still on it
    sh.fill([190 + 196j, 890 + 196j, 890 + 172j, 190 + 172j], BLACK), sh.line(
        [196 + 189j, 884 + 189j], 2.5, PAPER
    )
    wait = [i for i in range(THINGS) if st.throw[i] > t + 0.05]
    for n, i in enumerate(wait[:14]):
        s = -1 if n % 2 else 1
        _thing(sh, 540 + s * (170 + 26 * (n // 2)) + 1j * (216 + 11 * (n % 3)), 0.4 * n, st.kind[i])


def _kid(sh, st, f, t, k):
    s = st.big[k]
    q = st.kid[k] + st.jump[f, k]
    P = lambda *v: np.array([q + s * (x + 1j * y) for x, y in v])
    sh.fill(
        loop(P((-74, -190), (-66, -66), (-24, -42), (24, -42), (66, -66), (74, -190)), 40), BLACK
    )
    sh.fill(oval(q + 6j, 43 * s, 48 * s), BLACK)
    girl = k % 2
    for i in range(4):
        z = curve(st.hair[:, f, 4 * k + i], 10)
        if girl or i in (1, 2):
            sh.tape(z, np.linspace(22, 6, 10) if girl else np.linspace(14, 3, 10), BLACK)
        if girl and i in (0, 3):
            sh.fill([z[2], z[2] + 15 + 10j, z[2] + 15 - 10j], RED), sh.fill(
                [z[2], z[2] - 15 + 10j, z[2] - 15 - 10j], RED
            )
    if k % 3 == 0:  # a cap flies up when they shout
        lift = 74 * max(st.cheer[f] - 0.35, 0)
        c = q + 1j * (38 * s + lift)
        sh.fill(
            loop(
                [
                    c - 44 * s,
                    c - 34 * s + 26j,
                    c + 34 * s + 26j,
                    c + 44 * s,
                    c + 62 * s - 4j,
                    c - 6j,
                ],
                26,
            ),
            BLACK,
        ), sh.line([c - 40 * s + 3j, c + 40 * s + 3j], 3, PAPER)
    sh.line(curve(P((-34, -52), (0, -40), (34, -52)), 10), 3, PAPER)
    if st.cheer[f] > 0.3:
        for m in (-1, 1):
            z = curve(
                P((56 * m, -70), (82 * m, 10), (68 * m, 66 + 12 * np.sin(14 * t + k + m))), 10
            )
            sh.tape(z, np.linspace(28, 13, 10), BLACK), sh.dot(z[-1], 10, BLACK)


def paint(sh, st, f, t):
    c = 0.34 + 0.66 * np.clip(np.log(st.much[f] / 2) / 4.2, 0, 1)
    d = np.exp(1j * st.e[f])
    for k in range(len(st.at)):
        q, u = st.at[k], d[k] * (9 + 9 * c[k])
        n = 4.0j * d[k]
        sh.fill([q + n, q + u, q - n], RED, c[k]), sh.fill([q + n, q - u, q - n], BLUE, c[k])
    _faraday(sh, st, f, t)
    for k in np.where(st.state[f] == 2)[0]:
        _thing(sh, st.z[f, k], st.turn[f, k], st.kind[k])
    _magnet(sh, st, f, t)
    for k in np.where((st.state[f] == 1) | (st.state[f] == 3))[0]:
        _thing(sh, st.z[f, k], st.turn[f, k], st.kind[k])
    for k in range(len(st.kid)):
        _kid(sh, st, f, t, k)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 14)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n + 0.01, 0, 1))
