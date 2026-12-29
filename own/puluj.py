"""Puluj's lamp shines through everybody. In the dark there is a dance, but where the beam of his tube falls, the dancers are bones:
forty arms and legs, every one a double pendulum, and in the stomachs the spoon, the ring and the clock which nobody has
owned up to. The lamp hangs on a double pendulum as well, so nobody knows who comes next."""

import numpy as np
from scipy.ndimage import gaussian_filter

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

NIGHT, FLOOR, GLASS = col("#1c1630"), col("#3a2440"), col("#06201f")
BONE, GLOW, FLESH = col("#eafff2"), col("#7dffc4"), col("#1f6a5c")
INK, CREAM, RED, GOLD = col("#120d1c"), col("#f4e6cc"), col("#b8323a"), col("#d8993a")
BLUE, GREEN, SKIN = col("#3c5a9a"), col("#3d7a55"), col("#d9a078")
N = 10
PLACE = np.array(
    [
        150 + 700j,
        345 + 735j,
        540 + 700j,
        735 + 735j,
        930 + 700j,
        90 + 420j,
        285 + 455j,
        480 + 420j,
        690 + 455j,
        900 + 420j,
    ]
)
LAMP = 540 + 1010j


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
    beat = 2 * np.pi * 1.6
    ph = dice.uniform(0, 1.6, N)
    edges = [(k, k + 1) for k in range(4)] + [(k, k + 1) for k in range(5, 9)]

    def force(t, z, v):
        F = 14 * (PLACE - z) + 260 * np.sin(1.1 * t + 3 * ph)
        return F + 1500j * np.maximum(np.sin(beat * t + ph), 0) ** 3 - 560j

    v = 150 * np.exp(1j * dice.uniform(0, 6.28, N))
    st.z = network(T, PLACE, edges, 10.0, None, 1.0, v, 0.0, 1.2, force=force, steps=20)
    t = np.arange(T)[:, None] / 24
    st.lean = 0.22 * np.sin(beat / 2 * t + dice.uniform(0, 6, N)) + 0.12 * np.sin(1.7 * t + ph * 4)
    e = np.exp(1j * st.lean)
    st.e = e
    hook = np.concatenate([st.z + e * r for r in (-34 + 46j, 34 + 46j, -19 - 46j, 19 - 46j)], 1)
    b = np.stack([dice.uniform(-2.4, 2.4, 4 * N), dice.uniform(-2.8, 2.8, 4 * N)])
    kick = 15 * np.sin(beat / 2 * t + np.repeat([0, np.pi, np.pi, 0], N) + np.tile(ph, 4))
    st.limb = dangle(
        hook, b, (56, 54), dice.uniform(-5, 5, b.shape), g=8.0, drag=0.05, px=88, extra=kick
    )
    b = np.array([[0.75], [0.8]]) * dice.choice((-1, 1))
    push = 1.05 * np.sin(1.95 * t)
    st.lamp = dangle(
        np.full((T, 1), LAMP),
        b,
        (74, 60),
        0.0,
        g=5.0,
        drag=0.10,
        px=95,
        extra=push,
    )[:, :, 0]
    st.dark = _byte(
        np.ones((W, W, 3)) * GLASS * (1 + 0.10 * noise(6, 2.0) + 0.12 * noise(7, 50))[..., None]
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * NIGHT * (1 + 0.06 * noise(4, 1.5))[..., None]))
    for k in range(10):  # carpets on the wall
        x = 54 + 108 * k
        sh.fill(
            [x - 54 + 840j, x + 54 + 840j, x + 54 + 1080j, x - 54 + 1080j],
            (col("#2a1f45"), col("#332046"))[k % 2],
        )
        for y in (880, 940, 1000):
            c = (RED, GOLD, GREEN)[(k + y // 60) % 3] * 0.55
            sh.fill(
                [x - 26 + 1j * y, x + 1j * (y + 26), x + 26 + 1j * y, x + 1j * (y - 26)],
                c,
                1,
                INK,
                4,
            )
            sh.fill(
                [x - 11 + 1j * y, x + 1j * (y + 11), x + 11 + 1j * y, x + 1j * (y - 11)],
                CREAM * 0.55,
            )
    sh.fill([0, W, W + 300j, 300j], FLOOR)
    for k in range(9):
        sh.line([540 + (k - 4) * 60 + 300j, 540 + (k - 4) * 200 + 0j], 4, INK)
    return sh.image


def _flesh(sh, st, f, t, k):
    """As they would like to be seen."""
    q, e, j = st.z[f, k], st.e[f, k], st.limb[:, f]
    P = lambda *v: q + e * np.array([x + 1j * y for x, y in v])
    lady = k % 2 == 0
    coat = (RED, BLUE, GREEN, GOLD, col("#7a4a8a"))[k % 5]
    for i in (2, 3, 0, 1):
        z = curve(j[:, i * N + k], 14)
        sh.line(z, 32, INK), sh.line(
            z, 22, CREAM if i < 2 else (SKIN if lady else (RED, BLUE)[k % 3 == 1])
        )
        if i < 2:
            sh.dot(z[-1], 13, SKIN, 1, 1, 0, INK, 5)
            sh.line(z[8:10], 22, coat)
        else:
            d = 1 if i == 3 else -1
            sh.fill(
                loop(
                    [
                        z[-1] - 10 * d,
                        z[-1] + 16j,
                        z[-1] + 30 * d,
                        z[-1] + 26 * d - 14j,
                        z[-1] - 10 * d - 14j,
                    ],
                    24,
                ),
                RED if lady else INK,
                1,
                INK,
                5,
            )
    if lady:
        flare = 1 + 0.12 * np.sin(6 * t + k)
        sh.fill(
            loop(
                P(
                    (-38, 58),
                    (0, 66),
                    (38, 58),
                    (30, 2),
                    (86 * flare, -78),
                    (0, -92),
                    (-86 * flare, -78),
                    (-30, 2),
                ),
                70,
            ),
            coat,
            1,
            INK,
            7,
        )
        sh.line(curve(P((-74 * flare, -66), (0, -78), (74 * flare, -66)), 14), 9, CREAM)
        for x in (-22, 0, 22):
            sh.line(
                curve(P((x - 14, 50), (x * 0.8, 30), (x + 14, 50)), 8),
                5,
                RED if coat is not RED else GOLD,
            )
    else:
        sh.fill(
            loop(
                P(
                    (-42, 58),
                    (0, 66),
                    (42, 58),
                    (44, -10),
                    (54, -62),
                    (0, -70),
                    (-54, -62),
                    (-44, -10),
                ),
                70,
            ),
            coat,
            1,
            INK,
            7,
        )
        sh.fill(P((-14, 62), (14, 62), (10, 0), (-10, 0)), CREAM, 1, INK, 4)
        sh.line(P((-45, -12), (45, -12)), 13, GOLD if coat is not GOLD else RED)
    h = P((0, 100))[0]
    sh.fill(oval(h, 35, 40, np.angle(e)), SKIN, 1, INK, 6)
    for m in (-1, 1):
        sh.dot(h + e * (13 * m + 6j), 5, INK), sh.dot(h + e * (21 * m - 9j), 8, RED, 0.5)
    sh.fill(oval(h - 18j * e, 9, 4 + 5 * abs(np.sin(5 * t + k))), RED, 1, INK, 3)
    if lady:
        sh.fill(
            loop(
                h
                + e * np.array([-38 - 2j, -40 + 34j, 50j, 40 + 34j, 38 - 2j, 26 + 24j, -26 + 24j]),
                40,
            ),
            INK,
        )
        for i in range(-2, 3):
            sh.dot(
                h + e * (15 * i + (46 - 3 * i * i) * 1j),
                11,
                (RED, GOLD, CREAM)[i % 3],
                1,
                1,
                0,
                INK,
                3,
            )
    else:
        sh.fill(
            loop(h + e * np.array([-40 + 14j, -34 + 62j, 72j, 34 + 62j, 40 + 14j, 26j]), 40),
            col("#5a4a48"),
            1,
            INK,
            5,
        )
        sh.line(curve(h + e * np.array([-22 - 14j, -6j, 22 - 14j]), 10), 8, INK)


def _bone(sh, a, b, w=9):
    d = (b - a) / max(abs(b - a), 1e-6)
    for z, s in ((a, 1), (b, -1)):
        for m in (-1, 1):
            sh.dot(z + 0.55 * w * (m * 1j * d) + s * 2 * d, 0.62 * w, BONE)
    sh.line([a, b], 0.75 * w, BONE)


def _bones(sh, st, f, t, k):
    """As they are."""
    q, e, j = st.z[f, k], st.e[f, k], st.limb[:, f]
    P = lambda *v: q + e * np.array([x + 1j * y for x, y in v])
    sh.fill(
        loop(
            P((-40, 58), (0, 68), (40, 58), (40, -10), (56, -66), (0, -76), (-56, -66), (-40, -10)),
            60,
        ),
        FLESH,
        0.55,
    )
    for i in range(4):
        z = j[:, i * N + k]
        sh.line(curve(z, 14), 24, FLESH, 0.55)
        _bone(sh, z[0], z[1], 11)
        d = (z[2] - z[1]) / max(abs(z[2] - z[1]), 1e-6)
        for m in (-1, 1):
            sh.line([z[1] + 4 * m * 1j * d + 5 * d, z[2] + 3 * m * 1j * d], 4.5, BONE)
        for m in (-0.7, -0.35, 0, 0.35, 0.7):  # fingers and toes
            r = d * np.exp(1j * m)
            sh.line([z[2] + 5 * r, z[2] + 13 * r], 4, BONE), sh.line(
                [z[2] + 16 * r, z[2] + 23 * r], 3.5, BONE
            )
    for i in range(9):
        sh.fill(oval(P((0, 62 - 14 * i))[0], 7, 5, st.lean[f, k]), BONE)
    for i in range(5):
        w = 34 - 2.5 * abs(i - 1.5)
        for m in (-1, 1):
            sh.line(
                curve(
                    P(
                        (4 * m, 54 - 13 * i),
                        (0.8 * w * m, 52 - 13 * i),
                        (w * m, 40 - 13 * i),
                        (0.55 * w * m, 32 - 13 * i),
                    ),
                    14,
                ),
                5,
                BONE,
            )
    for m in (-1, 1):
        sh.fill(
            loop(P((4 * m, -50), (30 * m, -40), (34 * m, -58), (16 * m, -74), (5 * m, -66)), 24),
            BONE,
        )
        sh.dot(P((17 * m, -56))[0], 5, GLASS)
    # what they have swallowed
    c = P((0, -24))[0]
    a = np.exp(1j * (0.9 * t + k)) * 1.0
    thing = k % 5
    if thing == 0:
        sh.dot(c - 15 * a, 9, GOLD, 1, 0.7, np.angle(a)), sh.line([c - 8 * a, c + 24 * a], 5, GOLD)
    elif thing == 1:
        sh.dot(c, 16, GOLD), sh.dot(c, 12, GLASS), sh.line([c, c + 9 * a], 3, GOLD), sh.line(
            [c, c + 6 * a**5], 3, GOLD
        )
    elif thing == 2:
        sh.ring(c - 12 * a, 8, 5, GOLD), sh.line([c - 4 * a, c + 22 * a], 5, GOLD), sh.line(
            [c + 20 * a, c + 20 * a + 8j * a], 5, GOLD
        ), sh.line([c + 13 * a, c + 13 * a + 7j * a], 5, GOLD)
    elif thing == 3:  # a fish, whole
        x = np.linspace(-20, 16, 7)
        sh.line([c - 24 * a, c + 22 * a], 4, GOLD)
        for u in x:
            sh.line([c + u * a - 7j * a, c + u * a + 7j * a], 3, GOLD)
        sh.dot(c + 22 * a, 7, GOLD), sh.fill(
            [c - 22 * a, c + (-33 + 10j) * a, c + (-33 - 10j) * a], GOLD
        )
    else:
        sh.ring(c, 12, 5, GOLD), sh.fill(
            c + a * np.array([-7 + 13j, 7 + 13j, 11 + 22j, 26j, -11 + 22j]), GOLD
        )
    h = P((0, 100))[0]
    sh.fill(oval(h, 35, 40, np.angle(e)), FLESH, 0.55)
    jaw = 9 * abs(np.sin(5 * t + k))
    sh.fill(
        loop(
            h
            + e
            * np.array(
                [
                    -21 - (16 + jaw) * 1j,
                    -13 - (35 + jaw) * 1j,
                    13 - (35 + jaw) * 1j,
                    21 - (16 + jaw) * 1j,
                    -(25 + jaw) * 1j,
                ]
            ),
            24,
        ),
        BONE,
    )
    sh.fill(
        loop(
            h + e * np.array([-31 + 8j, -26 + 33j, 38j, 26 + 33j, 31 + 8j, 18 - 13j, -18 - 13j]), 40
        ),
        BONE,
    )
    for m in (-1, 1):
        sh.dot(h + e * (13 * m + 5j), 8.5, GLASS)
    sh.fill(h + e * np.array([-4 - 6j, 4 - 6j, 2j]), GLASS)
    for i in range(-2, 3):
        sh.line([h + e * (5 * i - 10j), h + e * (5 * i - 17j)], 2.5, GLASS)


def _him(sh, t, look):
    q = 540 + 70j + 5j * np.sin(3 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    sh.fill(
        loop(P((-190, -80), (-150, 20), (-60, 58), (60, 58), (150, 20), (190, -80)), 60),
        INK,
        1,
        GLOW * 0.55,
        6,
    )
    sh.fill(P((-34, 58), (34, 58), (0, -30)), CREAM, 1, INK, 5)
    for m in (-1, 1):
        sh.fill(loop(P((4 * m, 36), (40 * m, 54), (44 * m, 22)), 16), INK, 1, CREAM * 0.6, 3)
    h = q + 134j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    for m in (-1, 1):
        sh.fill(oval(h + 62 * m - 4j, 12, 20), SKIN, 1, INK, 5)
    sh.fill(
        loop(
            H((-60, 40), (-62, -10), (-44, -62), (0, -88), (44, -62), (62, -10), (60, 40), (0, 84)),
            60,
        ),
        SKIN,
        1,
        INK,
        7,
    )
    # a high quiff brushed to the side, straight brows, a moustache with points
    sh.fill(
        loop(
            H(
                (-64, 18),
                (-70, 72),
                (-30, 112),
                (34, 116),
                (74, 84),
                (66, 18),
                (54, 52),
                (10, 62),
                (-30, 76),
                (-52, 48),
            ),
            80,
        ),
        col("#4a2f22"),
        1,
        INK,
        6,
    )
    for i in range(6):
        sh.line(
            curve(H((-40 + 10 * i, 76), (-14 + 11 * i, 100), (24 + 8 * i, 98 - 5 * i)), 10),
            4,
            col("#7a5036"),
        )
    for m in (-1, 1):
        sh.line(curve(H((26 * m - 19, 27), (26 * m, 33), (26 * m + 19, 26)), 8), 10, col("#3a241a"))
        z = h + 26 * m + 8j
        sh.fill(oval(z, 14, 10), CREAM, 1, INK, 4), sh.dot(z + 6 * look, 6.5, INK)
        w = H((0, -36), (24 * m, -30), (46 * m, -38), (58 * m, -28))
        sh.tape(curve(w, 20), np.linspace(22, 4, 20), col("#3a241a"))
    sh.line(curve(H((-3, 8), (-11, -16), (8, -20)), 12), 6, INK)
    sh.line(H((-12, -52), (12, -52)), 6, RED)


def paint(sh, st, f, t):
    order = np.argsort(-st.z[f].imag)
    for k in order:
        _flesh(sh, st, f, t, int(k))
    inside = Sheet(st.dark)
    for k in order:
        _bones(inside, st, f, t, int(k))
    a, b, c = st.lamp[:, f]
    way = (c - b) / max(abs(c - b), 1e-6)
    side = 0.47
    mask = Sheet(_byte(np.zeros((W, W, 3))))
    far = [c + 1700 * way * np.exp(1j * s) for s in np.linspace(-side, side, 9)]
    mask.fill([c, *far], np.ones(3))
    m = (
        gaussian_filter(mask.image[::2, ::2, 0].astype(np.float32) / 255, 2.0)
        .repeat(2, 0)
        .repeat(2, 1)[..., None]
    )
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    r = np.hypot(x - c.real, (W - y) - c.imag)[..., None] / 1000
    lit = inside.image.astype(np.float32) * (1.12 - 0.25 * r) + 255 * GLOW.astype(
        np.float32
    ) * 0.13 * np.exp(-2.2 * r)
    under = sh.image.astype(np.float32) * 0.92
    sh.im[..., :3] = np.clip(under + (lit - under) * m, 0, 255).astype(np.uint8)
    for s in (-side, side):
        sh.line([c, c + 1700 * way * np.exp(1j * s)], 4, GLOW, 0.8)
    # the tube
    sh.line([a, b], 7, GOLD), sh.line([b, b + 0.35 * (c - b)], 7, GOLD)
    sh.glow(oval(c, 52, 34, np.angle(way)), GLOW, 16, 0.6)
    body = c - 14 * way
    P = lambda *v: body + way * np.array([p + 1j * s for p, s in v])
    sh.fill(
        loop(
            P((-52, 0), (-34, 18), (0, 30), (32, 22), (42, 0), (32, -22), (0, -30), (-34, -18)), 50
        ),
        GLOW,
        0.45,
        BONE,
        6,
    )
    sh.fill(P((-8, -18), (4, -18), (4, 18), (-8, 18)), BONE), sh.line(P((-52, 0), (-8, 0)), 6, GOLD)
    sh.dot(b, 8, GOLD, 1, 1, 0, INK, 3)
    _him(sh, t, np.exp(1j * (np.pi / 2 + 0.7 * np.sin(1.3 * t))))


def finish():
    n = (0.035 * noise(8, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * (1 + n), 0, 1))
