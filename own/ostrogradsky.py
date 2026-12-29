"""He studied in Kharkiv and was refused his diploma; now the city has hung him over the park in lamps, in a
track suit, among fountains that change colour, with a big wheel whose cabins are all double pendulums. What
the jets give is what runs over the rim. The current goes off, as it does; and comes back."""

import numpy as np
from PIL import Image

from artists import Sheet, loop, oval, _blur, _byte, _ROWS
from oscillators import FPS, hang, network, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

NIGHT, LAND = col("#0c0a24"), col("#070614")
PINK, CYAN, GOLD, LIME = col("#ff3d9a"), col("#29e0ff"), col("#ffc53a"), col("#7dff5a")
VIOLET, WHITE, RED, BLUE = col("#a05bff"), col("#fff6e0"), col("#ff4030"), col("#3a7dff")
SHOW = (PINK, CYAN, GOLD, LIME, VIOLET, RED)
CABINS, WHEEL, HUB = 16, 178, 842 + 470j
JETS, DROPS = 9, 130
WIRES, BULBS = 4, 27
DARK = (7.4, 9.5)  # no current


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((-2.25, 1.45), 0.4, 1.8)
    _home(s, s.hero, 11)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), 0.9)
    return s


def _power(t):
    """The current: 1 on, 0 off, with a stutter before and after."""
    if t < DARK[0] - 0.5 or t > DARK[1] + 0.7:
        return 1.0
    if DARK[0] < t < DARK[1]:
        return 0.0
    return float(np.sin(37 * t) + 0.8 * np.sin(61 * t) > 0)


def ground(st):
    r = np.random.default_rng(st.s.seed)
    t = np.arange(st.T) / FPS
    # the wheel goes faster than it should, and backwards after the cut
    speed = 0.5 + 0.35 * np.sin(0.9 * t) + 0.9 * np.exp(-(((t - 11.5) / 1.6) ** 2))
    st.turn = np.cumsum(speed) / FPS
    rim = HUB + WHEEL * np.exp(1j * (st.turn[:, None] + 2 * np.pi * np.arange(CABINS) / CABINS))
    acc = np.gradient(np.gradient(rim, axis=0), axis=0) * FPS**2 / 60 if st.T > 2 else 0 * rim
    a = r.uniform(0.6, 2.2, (2, CABINS)) * r.choice((-1, 1), CABINS)
    ang = swarm(st.T, a, r.uniform(-2, 2, (2, CABINS)), (0.55, 0.5), 8.0, 0.01, 1.0, 1.6 * acc)
    st.rim = rim
    st.one, st.two = hang(rim, ang, 34, 31)
    # wires of coloured lamps in the wind
    z, edges, held = [], [], []
    ends = (
        (-20 + 1040j, 560 + 1090j),
        (380 + 1100j, 1100 + 985j),
        (-20 + 770j, 330 + 1100j),
        (640 + 1100j, 1100 + 800j),
    )
    for a_, b_ in ends:
        m = len(z)
        s = np.linspace(0, 1, BULBS)
        z += list(a_ + (b_ - a_) * s - 95j * np.sin(np.pi * s))
        edges += [(m + i, m + i + 1) for i in range(BULBS - 1)]
        held += [m, m + BULBS - 1]
    z = np.array(z)
    p = r.uniform(0, 6.28, len(z))
    place = np.tile(np.linspace(0, 1, BULBS), WIRES)

    def wind(t, q, v):
        w = 0.6 + 0.6 * np.sin(0.8 * t) ** 2
        return w * (
            2600 * np.sin(2.9 * t + 7 * place + 0.4 * p)
            + 2900j * np.sin(3.7 * t - 9 * place + 0.4 * p)
        )

    st.wire = network(st.T, z, edges, 1300.0, None, 1.0, 0, 60.0, 0.35, held, wind, 22)
    st.fun = r.uniform(0, 1, (4, JETS, DROPS))
    st.tall = np.array([0.62, 0.5, 0.5, 0.5, 0.6, 0.85, 1.1, 1.35, 1.5])
    # the neon man is bent of tubes that sit on springs
    st.jig = r.uniform(0, 6.28, (2, 40))
    st.stars = r.uniform(0, W, 160) + 1j * r.uniform(330, W, 160)
    # the city: a dark row of houses, the towers of Derzhprom in the middle
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT))
    st.panes = []
    x = -10
    while x < W:
        w, h = r.integers(60, 120), r.integers(60, 150)
        sh.fill([x + 250j, x + w + 250j, x + w + 1j * (250 + h), x + 1j * (250 + h)], LAND * 1.6)
        for q in range(int(w // 20)):
            for k in range(int(h // 24)):
                if r.random() < 0.5:
                    st.panes.append(x + 12 + 20 * q + 1j * (264 + 24 * k))
        x += w
    for x0, w, h in (
        (470, 52, 250),
        (530, 60, 330),
        (598, 44, 215),
        (650, 60, 330),
        (718, 52, 250),
    ):
        sh.fill(
            [x0 + 250j, x0 + w + 250j, x0 + w + 1j * (250 + h), x0 + 1j * (250 + h)], LAND * 2.6
        )
        for q in range(int(w // 14)):
            for k in range(int(h // 17)):
                if r.random() < 0.72:
                    st.panes.append(x0 + 8 + 14 * q + 1j * (262 + 17 * k))
    for y in (400, 455):  # its bridges
        sh.fill([510 + 1j * y, 720 + 1j * y, 720 + 1j * (y + 20), 510 + 1j * (y + 20)], LAND * 2.6)
    st.pane = r.integers(0, 9, len(st.panes))
    sh.fill([0, W, W + 262j, 262j], LAND)
    return sh.image


def _tubes(c, t, jig, power):
    """His portrait: (colour, width, line) of every tube. Broad, stern, one eye half shut, in a track suit."""
    r = 188
    n = [0]

    def P(points, m=40, closed=False):
        k = n[0] % jig.shape[1]
        n[0] += 1
        z = c + r * np.array(points, complex)
        z = loop(z, m) if closed else curve(z, m)
        s = np.linspace(0, 1, len(z))
        d = np.gradient(z)
        d = d / (abs(d) + 1e-6)
        e = (
            2.6
            * np.sin(2 * np.pi * s * (1 + k % 3) + jig[0, k])
            * np.sin((5 + k % 4) * t + jig[1, k])
        )
        return z + 1j * d * e + 3 * np.exp(1j * (2.2 * t + jig[0, k]))

    talk = 0.05 + 0.05 * np.sin(5 * t) * power
    out = []
    add = lambda colour, w, z: out.append((colour, w, z))
    face = [
        -0.92 + 0.55j,
        -0.98 + 0.05j,
        -1.05 - 0.40j,
        -0.88 - 0.78j,
        -0.45 - 0.98j,
        0.05 - 1.02j,
        0.52 - 0.95j,
        0.92 - 0.72j,
        1.05 - 0.35j,
        0.97 + 0.08j,
        0.90 + 0.55j,
    ]
    add(GOLD, 9, P(face, 80))
    add(GOLD, 7, P([-0.98 + 0.12j, -1.20 + 0.22j, -1.22 - 0.05j, -1.08 - 0.28j, -1.02 - 0.22j]))
    add(GOLD, 7, P([0.98 + 0.12j, 1.20 + 0.22j, 1.22 - 0.05j, 1.08 - 0.28j, 1.02 - 0.22j]))
    # hair combed over
    add(
        PINK,
        9,
        P(
            [
                -0.95 + 0.42j,
                -1.02 + 0.80j,
                -0.72 + 1.15j,
                -0.10 + 1.30j,
                0.52 + 1.22j,
                0.92 + 0.92j,
                0.95 + 0.42j,
            ],
            70,
        ),
    )
    for k in range(6):
        x = -0.62 + 0.27 * k
        add(
            PINK,
            6,
            P([x - 0.18 + 0.72j - 0.03j * k, x + 0.02 + 0.95j, x + 0.26 + (1.16 - 0.03 * k) * 1j]),
        )
    # brows, a whole eye and a half shut one
    add(WHITE, 10, P([-0.66 + 0.30j, -0.42 + 0.44j, -0.16 + 0.30j]))
    add(WHITE, 10, P([0.18 + 0.30j, 0.44 + 0.42j, 0.70 + 0.26j]))
    look = 0.05 * np.exp(1j * 1.3 * t)
    add(CYAN, 6, P([-0.60 + 0.12j, -0.40 + 0.22j, -0.20 + 0.11j, -0.40 + 0.03j], 40, True))
    add(
        CYAN,
        12,
        P([-0.40 + 0.12j + look + 0.045 * np.exp(1j * a) for a in np.linspace(0, 6, 6)], 14),
    )
    add(CYAN, 6, P([0.24 + 0.09j, 0.44 + 0.13j, 0.64 + 0.07j]))
    add(CYAN, 5, P([0.30 + 0.02j, 0.45 - 0.02j, 0.60 + 0.02j]))
    # a nose of consequence, a mouth, two chins
    add(
        RED,
        8,
        P(
            [
                -0.06 + 0.24j,
                -0.04 + 0.0j,
                -0.16 - 0.20j,
                -0.20 - 0.33j,
                -0.04 - 0.38j,
                0.10 - 0.36j,
                0.22 - 0.30j,
                0.18 - 0.18j,
            ]
        ),
    )
    add(
        RED,
        9,
        P([-0.36 - 0.60j, -0.12 - 0.54j + 0.3j * talk, 0.14 - 0.54j + 0.3j * talk, 0.40 - 0.62j]),
    )
    add(
        RED, 7, P([-0.24 - 0.64j - 1j * talk, 0.02 - 0.70j - 1.4j * talk, 0.28 - 0.65j - 1j * talk])
    )
    for m in (-1, 1):
        add(GOLD, 5, P([0.30 * m - 0.22j, 0.52 * m - 0.42j, 0.52 * m - 0.62j]))
    add(GOLD, 6, P([-0.62 - 1.02j, -0.2 - 1.22j, 0.25 - 1.22j, 0.68 - 1.0j]))
    # the track suit
    for m in (-1, 1):
        add(BLUE, 10, P([0.62 * m - 0.98j, 1.15 * m - 1.28j, 1.75 * m - 1.55j, 2.02 * m - 2.25j]))
        for k in range(3):
            add(
                WHITE,
                6,
                P(
                    [
                        (0.98 + 0.13 * k) * m - (1.22 + 0.05 * k) * 1j,
                        (1.34 + 0.13 * k) * m - (1.62 + 0.05 * k) * 1j,
                        (1.50 + 0.13 * k) * m - 2.25j,
                    ]
                ),
            )
        add(BLUE, 8, P([0.55 * m - 1.05j, 0.36 * m - 1.45j, 0.03 * m - 1.62j]))
    add(WHITE, 5, P([-1.62j, -1.95j, -2.25j]))
    add(GOLD, 8, P([-0.52 - 1.2j, -0.3 - 1.58j, -1.78j, 0.3 - 1.58j, 0.52 - 1.2j]))
    return out


def paint(sh, st, f, t):
    on = _power(t)
    base = sh.im[..., :3].astype(np.float32) / 255
    light = Sheet(0)
    light.im[..., :3] = 0
    k0 = 1 - on
    for i, q in enumerate(st.stars):  # one sees the stars at last
        a = (0.10 + 0.9 * k0) * (0.6 + 0.4 * np.sin(3 * t + i))
        light.dot(q, 1.4 + 1.2 * k0 * (i % 3 == 0), WHITE, a)
    if on:
        for q, n in zip(st.panes, st.pane):
            if (n + int(0.6 * t + 0.3 * n)) % 9 > 2:
                light.fill(
                    [q - 4 - 5j, q + 4 - 5j, q + 4 + 5j, q - 4 + 5j],
                    GOLD * 0.75 if n % 4 else CYAN * 0.7,
                )
    else:
        for q, n in zip(st.panes, st.pane):  # candles and torches
            if n == 0:
                light.dot(q + 2 * np.sin(5 * t + q.real), 3, GOLD, 0.8)
    # the wheel
    rim, one, two = st.rim[f], st.one[f], st.two[f]
    for m in (-1, 1):
        light.line([HUB, HUB + 95 * m - 215j], 9, VIOLET * (0.12 + 0.8 * on))
    for k in range(CABINS):
        c = SHOW[(k + int(4 * t)) % 6]
        light.line([HUB, rim[k]], 3.5, c * (0.08 + 0.8 * on))
        light.line(
            [rim[k], rim[(k + 1) % CABINS]], 7, SHOW[(k // 2 + int(7 * t)) % 6] * (0.1 + 0.9 * on)
        )
        if on:
            for u in (0.3, 0.5, 0.7, 0.9):
                light.dot(HUB + u * (rim[k] - HUB), 4, c)
    for k in range(CABINS):
        c = SHOW[k % 6]
        light.line([rim[k], one[k], two[k]], 4, WHITE * (0.2 + 0.7 * on))
        light.dot(one[k], 6, WHITE * (0.2 + 0.8 * on))
        q, e = two[k], (one[k] - two[k]) / (abs(one[k] - two[k]) + 1e-6)
        z = [q + 17 * e * v for v in (0.8 - 0.9j, 0.8 + 0.9j, -0.8 + 0.8j, -0.8 - 0.8j)]
        light.fill(z, c * (0.15 + 0.35 * on), 1, c * (0.25 + 0.75 * on), 5)
    light.dot(HUB, 24, GOLD * (0.15 + 0.85 * on))
    # wires of lamps
    for n in range(WIRES):
        z = st.wire[f, n * BULBS : (n + 1) * BULBS]
        light.line(z, 2, WHITE * 0.25)
        for k, q in enumerate(z[1:-1]):
            if on and (k + int(5 * t) + n) % 4:
                light.dot(q - 7j, 9, SHOW[(k + n) % 6])
            else:
                light.dot(q - 7j, 8, SHOW[(k + n) % 6] * 0.16)
    # him
    c = st.Z(st.node[st.s.hero, f])
    dark = Sheet(0)
    dark.im[..., :3] = 0
    dark.fill(oval(c + 12j, 188, 222), np.ones(3))
    shade = _blur(dark.im[::4, ::4, 0].astype(np.float32) / 255, 9)
    shade = np.asarray(Image.fromarray(shade).resize((W, W), Image.BILINEAR))[..., None]
    keep = light.im[..., :3].astype(np.float32) / 255 * (1 - 0.90 * shade)
    base = base * (1 - 0.72 * shade) + shade * col("#3a1030").astype(np.float32) * 0.42
    light.im[..., :3] = _byte(keep)
    weak = 0.62 + 0.38 * on  # he has a generator
    for n, (colour, w, z) in enumerate(_tubes(c, t, st.jig, on)):
        buzz = (
            0.35
            if (np.sin(23 * t + 3 * n) > 0.985 or (not on and np.sin(31 * t + n) > 0.8))
            else 1.0
        )
        light.line(z, w + 3, colour * weak * buzz)
        light.line(z, 0.42 * w, (0.35 * colour + 0.65) * weak * buzz)
    # the fountain: drops thrown up and falling back; the basin runs over
    pool = 540 + 112j
    phase = 0.9 * t
    for j in range(JETS):
        x = pool + 95 * (j - (JETS - 1) / 2)
        colour = SHOW[(j + int(1.1 * t)) % 6]
        high = (0.55 + 0.45 * np.sin(phase * 2 + 0.8 * j)) * (1 if on else 0.0)
        a, b, d, e = st.fun[:, j]
        u = (a + 0.62 * t) % 1
        vy = 1120 * st.tall[j] * (0.45 + 0.55 * high) * (0.85 + 0.15 * b)
        vx = 150 * (d - 0.5) + 60 * np.sin(1.7 * t + j)
        z = x + vx * u * 1.3 + 1j * (vy * u - 760 * 0.98 * u * u)
        alive = (z.imag > pool.imag - 20) & ((st.fun[3, j] < 0.15 + high) if on else False)
        for q, s in zip(z[alive], e[alive]):
            light.dot(q, 3.0 + 3.0 * s, colour, 0.95, 1.5)
    ripple = [
        oval(pool - 14j, 455 * s, 58 * s, 0, True)
        for s in ((0.35 * t + k / 4) % 1 for k in range(4))
    ]
    for k, z in enumerate(ripple):
        light.line(z, 3, SHOW[(k + int(t)) % 6] * (0.1 + 0.6 * on))
    light.line(oval(pool - 14j, 470, 62, 0, True), 9, CYAN * (0.12 + 0.88 * on))
    for k in range(34):  # what goes over the rim
        a = -np.pi * (k + 0.5) / 34
        q = pool - 14j + 470 * np.cos(a) + 62j * np.sin(a)
        s = (1.3 * t + 0.37 * k) % 1
        if on or s > 0.6:
            light.line([q - 34j * s, q - 34j * s - 13j], 4, CYAN * (0.25 + 0.6 * on))
    lit = light.im[..., :3].astype(np.float32) / 255
    small = lit[::4, ::4]
    bloom = np.stack(
        [_blur(small[..., i], 3.0) + 0.9 * _blur(small[..., i], 11.0) for i in range(3)], -1
    )
    bloom = np.stack(
        [
            np.asarray(
                Image.fromarray(bloom[..., i].astype(np.float32)).resize((W, W), Image.BILINEAR)
            )
            for i in range(3)
        ],
        -1,
    )
    out = base + lit + 0.95 * bloom
    low = np.clip((215 - (W - 1 - _ROWS)) / 215, 0, 1)[..., None]  # wet paving gives it all back
    back = np.roll(bloom[::-1], 0, 0)
    out = out + 0.28 * low * np.roll(back, -int(W - 430), 0)
    sh.im[..., :3] = _byte(1 - np.exp(-1.55 * out))
