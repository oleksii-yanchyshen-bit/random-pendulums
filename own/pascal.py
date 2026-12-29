"""If God exists, one wins everything; if not, one loses nothing: so bet, he says, for you are already on
board. Above the bar the coins fall down, below it they fall up; so they fly for ever and not one
of them comes to rest. A playing card that is the same man in Heaven and in the other place."""

import numpy as np

from artists import Sheet, loop, oval, _byte, _COLS, _ROWS
from oscillators import FPS, hang, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

RED, BLUE, YELLOW, BLACK, CREAM = (
    col("#d11f2a"),
    col("#1f3f94"),
    col("#f4bf1e"),
    col("#121015"),
    col("#fdf6e3"),
)
SLOPE = 0.30
BAR = np.exp(1j * np.arctan(SLOPE)).conjugate()  # the bar between the halves
COINS, SIZE = 34, 21.0
LOCKS, MEDALS = 7, 9


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 2.15), 0.3, 1.6)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), 0.5)
    return s


def _card(d):
    x0, y0, r = 118 + d, 22 + d, 40 - 0.5 * d
    out = []
    for cx, cy, a in (
        (W - x0 - r, W - y0 - r, 0),
        (x0 + r, W - y0 - r, 1),
        (x0 + r, y0 + r, 2),
        (W - x0 - r, y0 + r, 3),
    ):
        out += [
            complex(cx, cy) + r * np.exp(1j * (a * np.pi / 2 + v))
            for v in np.linspace(0, np.pi / 2, 9)
        ]
    return out


def ground(st):
    r = np.random.default_rng(st.s.seed)
    sh = Sheet(_byte(np.ones((W, W, 3)) * col("#17513a")))
    for k in range(-14, 15):
        for m in (-1, 1):
            sh.line([540 + 80 * k - 900 * m, 540 + 80 * k + 900 * m + 1j * W], 2, col("#2a6f51"))
    z = _card(0)
    sh.fill([p + 10 - 12j for p in z], BLACK, 0.45)
    sh.fill(z, CREAM, 1, BLACK, 5)
    st.edge = np.clip((_COLS * SLOPE + (W - 1 - _ROWS) - 540 * (1 + SLOPE)) / 1.5 + 0.5, 0, 1)[
        ..., None
    ]
    # the coins: they fall towards the bar from either side, and through it; and they collide
    q = (r.uniform(-300, 300, COINS) + 1j * r.uniform(-260, 260, COINS)) * BAR
    v = r.normal(0, 130, COINS) + 1j * r.normal(0, 130, COINS)
    spin, turn = r.uniform(5, 12, COINS) * r.choice((-1, 1), COINS), r.uniform(0, 6.28, COINS)
    st.coin, st.turn = np.zeros((st.T, COINS), complex), np.zeros((st.T, COINS))
    a, b = np.triu_indices(COINS, 1)
    h = 1 / FPS / 10
    for f in range(st.T):
        st.coin[f], st.turn[f] = q, turn
        for _ in range(10):
            side = (q / BAR).imag
            v = v - h * 470 * np.tanh(side / 14) * 1j * BAR
            d = q[b] - q[a]
            for k in np.flatnonzero(abs(d) < 2 * SIZE):
                i, j = a[k], b[k]
                e = q[j] - q[i]
                e = e / (abs(e) + 1e-9)
                push = ((v[i] - v[j]) * e.conjugate()).real
                if push > 0:
                    v[i] -= push * e
                    v[j] += push * e
                    spin[i], spin[j] = spin[j], spin[i]
            for m in (-1, 1):  # nobody throws money in his face
                z = q - m * 215j
                near = abs(z.real / 118 + 1j * z.imag / 150)
                e = z / (abs(z) + 1e-9)
                v = np.where(
                    (near < 1) & ((v * e.conjugate()).real < 0),
                    v - 2 * (v * e.conjugate()).real * e,
                    v,
                )
                q = np.where(near < 1, q + 1.5 * e, q)
            x, y = q.real, q.imag
            v = np.where((abs(x) > 322) & (x * v.real > 0), -v.conj(), v)
            v = np.where((abs(y) > 420) & (y * v.imag > 0), v.conj(), v)
            q, turn = q + h * v, turn + h * spin
    st.coin += 540 + 540j
    # his locks and the medals on his robe, once for each half of the card
    c = st.Z(st.node[st.s.hero])
    st.hair, st.medal = [], []
    for hell in (0, 1):
        n = c[::-1] if hell else c
        shake = lambda z: (
            np.gradient(np.gradient(z, axis=0), axis=0) * FPS**2 / 100 if st.T > 2 else 0 * z
        )
        x = np.concatenate([-np.linspace(76, 128, LOCKS), np.linspace(76, 128, LOCKS)])
        top = n[:, None] + x + 1j * (70 - 0.5 * abs(x))
        wild = 2.0 if hell else 0.9
        ang = swarm(
            st.T,
            r.uniform(-wild, wild, (2, 2 * LOCKS)),
            0.0,
            (0.75, 0.75),
            9.0,
            0.05,
            0.8,
            shake(top),
        )
        st.hair.append((top, *hang(top, ang, 78, 72)))
        x = np.concatenate([-np.linspace(300, 130, 5), np.linspace(130, 300, MEDALS - 5)])
        top = 540 + 0.7 * (n[:, None] - 540).real + x + 1j * (706 - 0.0004 * x * x)
        ang = swarm(
            st.T, r.uniform(-2.4, 2.4, (2, MEDALS)), 0.0, (0.3, 0.3), 9.0, 0.02, 1.5, shake(top)
        )
        st.medal.append((top, *hang(top, ang, 27, 27)))
    return sh.image


def _wave(sh, z, w, c):
    """A lock of hair as on the cards: stripes side by side, a curl at the end."""
    z = curve(z, 26)
    d = np.gradient(z)
    n = 1j * d / (abs(d) + 1e-9)
    s = np.linspace(0, 1, 26)
    z = z + 6 * n * np.sin(3 * np.pi * s)
    a = np.linspace(0, 4.6, 12)
    end = z[-1] + 0.45 * w * (np.exp(1j * (np.angle(-n[-1]) + a)) + n[-1])
    z = np.concatenate([z, end])
    sh.line(z, w + 6, BLACK)
    sh.line(z, w, c)
    for k in (-0.22, 0.22):
        sh.line(z[:26] + k * w * n, 2.6, BLACK)


def _pascal(sh, c, t, hell):
    """The face of a court card: white, a thin line, almond eyes that look past you."""
    X = lambda x, y: c + x + 1j * y
    L = lambda *p, w=4.5, n=16: sh.line(curve([X(*q) for q in p], n), w, BLACK)
    sh.fill(loop([X(-30, -88), X(-34, -150), X(34, -150), X(30, -88)], 24), CREAM, 1, BLACK, 5)
    sh.fill(
        loop(
            [
                X(0, 116),
                X(66, 98),
                X(84, 26),
                X(74, -52),
                X(36, -104),
                X(0, -116),
                X(-36, -104),
                X(-74, -52),
                X(-84, 26),
                X(-66, 98),
            ],
            70,
        ),
        CREAM,
        1,
        BLACK,
        5,
    )
    hair = (YELLOW, BLACK)[hell]
    cap = [
        X(-90, 34),
        X(-104, 92),
        X(-62, 146),
        X(0, 158),
        X(62, 146),
        X(104, 92),
        X(90, 34),
        X(70, 82),
        X(30, 98),
        X(3, 112),
        X(-30, 98),
        X(-70, 82),
    ]
    sh.fill(loop(cap, 80), hair, 1, BLACK, 5)
    for k in range(7):
        m = (k - 3) / 3
        sh.line(
            curve(
                [X(4 * m, 118), X(46 * m, 132 - 10 * m * m), X(82 * m, 70 + 8 * (1 - abs(m)))], 14
            ),
            2.8,
            RED if hell else BLACK,
        )
    for m in (-1, 1):
        L((16 * m, 40), (38 * m, 50), (64 * m, 38), w=6)
        L((14 * m, 14), (38 * m, 29), (64 * m, 12))
        L((14 * m, 14), (38 * m, 5), (64 * m, 12))
        lid = 0.15 if (t + 0.9 * hell) % 3 < 0.12 else 1
        sh.dot(
            X(38 * m + 9 * np.sin(1.1 * t + hell), 16), 9, (BLUE, RED)[hell], 1, lid, 0, BLACK, 3
        )
        L((24 * m, -3), (40 * m, -7), (54 * m, -2), w=3)
        L((38 * m, -34), (50 * m, -46), (50 * m, -62), w=3)
    # the great hooked nose
    L((-9, 36), (-10, 6), (-17, -22), (-8, -34), (4, -32), (13, -24), w=5, n=24)
    for m in (-1, 1):  # a moustache of two strokes
        sh.fill(
            loop(
                [X(3 * m, -44), X(20 * m, -46), X(38 * m, -52 + 3 * np.sin(4 * t)), X(18 * m, -54)],
                20,
            ),
            hair,
            1,
            BLACK,
            3,
        )
    sh.fill(
        loop([X(-17, -64), X(-6, -58), X(0, -61), X(6, -58), X(17, -64), X(0, -74)], 24),
        RED,
        1,
        BLACK,
        3,
    )
    L((-9, -88), (0, -92), (9, -88), w=3)
    sh.fill([X(-4, -78), X(4, -78), X(0, -88)], hair)


def _robe(sh, c, t, hell):
    """Bands, chequers and stripes, as the woodcutters of Rouen made them."""
    x0, x1 = 184, 896
    P = lambda *z: list(z)
    sh.fill(
        P(
            c - 74 - 118j,
            250 + 742j,
            x0 + 640j,
            x0 + 380j,
            x1 + 380j,
            x1 + 640j,
            830 + 742j,
            c + 74 - 118j,
        ),
        (BLUE, RED)[hell],
        1,
        BLACK,
        6,
    )
    for m in (-1, 1):
        for k in range(5):  # slashed sleeves
            a = 540 + m * (178 + 42 * k)
            sh.fill(
                P(
                    a + 1j * (730 - 12 * k),
                    a + 22 * m + 1j * (727 - 12 * k),
                    a + 40 * m + 380j,
                    a + 14 * m + 380j,
                ),
                (YELLOW, CREAM)[k % 2],
                1,
                BLACK,
                4,
            )
        sh.fill(
            P(c + 52 * m - 104j, c + 112 * m - 128j, 540 + 164 * m + 380j, 540 + 60 * m + 380j),
            YELLOW,
            1,
            BLACK,
            5,
        )
        for k in range(8):  # lozenges
            q = c + (84 + 9 * k) * m - 1j * (150 + 40 * k)
            sh.fill([q - 19, q + 19j, q + 19, q - 19j], (RED, BLUE)[(k + hell) % 2], 1, BLACK, 3)
            sh.dot(q, 5, CREAM)
    for k in range(9):  # the breast
        y = c.imag - 146 - 34 * k
        sh.fill(
            P(
                c.real - 48 + 1j * y,
                c.real + 48 + 1j * y,
                c.real + 48 + 1j * (y - 17),
                c.real - 48 + 1j * (y - 17),
            ),
            (CREAM, BLACK)[k % 2],
            1,
            BLACK,
            3,
        )
    collar = [
        c + (66 * np.cos(a)) * (1 + 0.1 * (k % 2)) + 1j * (-112 + (24 + 10 * (k % 2)) * np.sin(a))
        for k, a in enumerate(np.linspace(np.pi, 2 * np.pi, 17))
    ]
    sh.fill([c - 66 - 108j, *collar, c + 66 - 108j], CREAM, 1, BLACK, 4)


def _half(sh, st, f, t, hell):
    """The upper half of the card."""
    n = st.T - 1 - f if hell else f  # the other one moves the other way
    c = st.Z(st.node[st.s.hero, n])
    sh.fill(_card(66), (CREAM, col("#26101a"))[hell])
    if hell:
        for i in range(19):
            x = 172 + 41 * i
            h = 300 + 110 * abs(np.sin(1.9 * i)) + 46 * np.sin(6 * t + 2 * i)
            for k, z in ((1.0, RED), (0.62, YELLOW)):
                w = 15 * np.sin(5 * t + i)
                sh.fill(
                    loop(
                        [
                            x - 38 * k + 500j,
                            x - 28 * k + 500j + 0.4j * h * k,
                            x + w + 500j + 1j * h * k,
                            x + 28 * k + 500j + 0.4j * h * k,
                            x + 38 * k + 500j,
                        ],
                        24,
                    ),
                    z,
                    1,
                    BLACK,
                    3,
                )
    else:
        for i in range(32):
            e = np.exp(1j * (0.15 * t + i * np.pi / 16))
            r = 300 + 40 * (i % 2)
            sh.fill(
                [c + 140 * e * np.exp(-0.09j), c + r * e, c + 140 * e * np.exp(0.09j)],
                (YELLOW, RED)[i % 2],
                1,
                BLACK,
                3,
            )
    if not hell:
        z = c + 176j + 4j * np.sin(3 * t)
        sh.line(oval(z, 96, 20, 0, True), 18, BLACK)
        sh.line(oval(z, 96, 20, 0, True), 10, YELLOW)
    _robe(sh, c, t, hell)
    top, one, two = (v[f] for v in st.hair[hell])
    order = np.argsort(-abs(top.real - c.real))
    for k in order:
        _wave(
            sh,
            [top[k], one[k], two[k]],
            19,
            ((YELLOW, col("#f9dc7a")), (BLACK, col("#7a1420")))[hell][k % 2],
        )
    _pascal(sh, c, t, hell)
    if hell:
        for m in (-1, 1):
            q = c + 62 * m + 128j
            a, b = curve([q - 22 * m, q + 26 * m + 40j, q + 20 * m + 96j], 12), curve(
                [q + 20 * m + 96j, q + 50 * m + 38j, q + 24 * m - 14j], 12
            )
            sh.fill(np.concatenate([a, b]), RED, 1, BLACK, 5)
    else:  # a crown under the halo
        q = c + 128j
        sh.fill(
            [
                q - 74 - 8j,
                q - 84 + 44j,
                q - 46 + 20j,
                q - 26 + 56j,
                q + 22j,
                q + 26 + 56j,
                q + 46 + 20j,
                q + 84 + 44j,
                q + 74 - 8j,
            ],
            YELLOW,
            1,
            BLACK,
            5,
        )
        for k in (-1, 0, 1):
            sh.dot(q + 44 * k + 8j, 8, (RED, BLUE)[k == 0], 1, 1, 0, BLACK, 3)
    top, one, two = (v[f] for v in st.medal[hell])
    for k in range(MEDALS):
        sh.line([top[k], one[k], two[k]], 5, BLACK if not hell else CREAM)
        q = two[k]
        if k % 3 == 0:
            sh.dot(q, 17, YELLOW, 1, 1, 0, BLACK, 4)
        elif k % 3 == 1:
            sh.fill([q - 17, q + 21j, q + 17, q - 21j], (RED, YELLOW)[hell], 1, BLACK, 4)
        else:
            for j in range(3):
                sh.dot(
                    q + 9 * np.exp(1j * (np.pi / 2 + 2.094 * j)),
                    9,
                    (BLUE, CREAM)[hell],
                    1,
                    1,
                    0,
                    BLACK,
                    3,
                )


def paint(sh, st, f, t):
    a, b = Sheet(sh.image), Sheet(sh.image)
    _half(a, st, f, t, 0)
    _half(b, st, f, t, 1)
    up, down = a.image.astype(np.float32), b.image[::-1, ::-1].astype(np.float32)
    inner = _card(66)
    sh.texture(inner, (up * st.edge + down * (1 - st.edge)) / 255)
    L = 362 / BAR.real
    for w, c in ((22, BLACK), (13, YELLOW)):
        sh.line([540 + 540j - L * BAR, 540 + 540j + L * BAR], w, c, 1, "butt")
    for k in np.arange(-13, 14):
        sh.dot(540 + 540j + 27 * k * BAR, 4, (RED, BLUE)[k % 2])
    for k in range(COINS):
        q, spin = st.coin[f, k], st.turn[f, k]
        g = max(abs(np.cos(spin)), 0.12)
        e = np.exp(1j * (0.6 * k))
        disc = (
            SIZE
            * (
                np.cos(np.linspace(0, 2 * np.pi, 28))
                + 1j * g * np.sin(np.linspace(0, 2 * np.pi, 28))
            )
            * e
        )
        sh.fill(q + disc - 3j * (1 - g), YELLOW * 0.7, 1, BLACK, 4)
        sh.fill(q + disc, YELLOW, 1, BLACK, 3.5)
        if g > 0.4:
            Y = lambda x, y: q + SIZE * e * (x + 1j * g * y)
            if np.cos(spin) > 0:  # a cross on one side, a trident on the other
                sh.line([Y(0, -0.55), Y(0, 0.6)], 5, BLUE)
                sh.line([Y(-0.4, 0.2), Y(0.4, 0.2)], 5, BLUE)
            else:
                sh.line([Y(0, -0.6), Y(0, 0.55)], 4, RED)
                sh.line([Y(-0.4, 0.55), Y(-0.36, 0), Y(0.36, 0), Y(0.4, 0.55)], 4, RED)
    sh.line(inner + inner[:1], 6, BLUE)
    for turn, c in ((1, BLACK), (-1, RED)):  # the index of the card
        at = lambda x, y: 540 + 540j + turn * (x + 1j * y)
        sh.text("P", at(-386, 420), 58, c, 1, 0 if turn > 0 else np.pi, "DejaVu Serif")
        for i in range(4):  # his triangle for a suit
            for j in range(i + 1):
                sh.dot(at(-386 + 15 * (j - i / 2), 396 - 15 * i), 6.4, c)
