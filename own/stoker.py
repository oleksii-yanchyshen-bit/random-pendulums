"""Stoker managed the Lyceum Theatre for twenty-seven years, and in the evenings wrote about a count. In this film he sits at his
desk, a big orderly man with a beard; only his shadow does not keep to what he does. It has other hands, on double
pendulums, it drinks from his glass, and the bats that hang from the ceiling, seventy more pendulums, are on its side. A silent
film of 1920, sets by the painters of Caligari, tinted blue for the night and pink for the dawn, when all this is over.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W
from scenes.base import Scene
from scenes.techniques import _sway

BLACK, DARK, MID, LIGHT, WHITE = [np.ones(3) * v for v in (0.03, 0.17, 0.38, 0.70, 0.96)]
DAWN = 12.4
N = 72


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
    st.x = np.sort(dice.uniform(20, 1060, N))
    st.y = 1052 - 60 * dice.random(N) - 46 * abs(np.sin(st.x / 150))
    st.size = dice.uniform(0.75, 1.35, N)
    gust = 9 * np.sin(1.7 * t[:, None] + st.x / 170) * np.clip(t[:, None] / 6, 0.15, 1.4)
    st.bat = dangle(
        np.repeat((st.x + 1j * st.y)[None], T, 0),
        dice.uniform(-0.3, 0.3, (2, N)),
        (30 * st.size, 34 * st.size),
        0.0,
        g=9.0,
        drag=0.03,
        px=70,
        extra=gust,
    )
    # some let go and fly: noisy circles round the lamp
    st.go = np.where(dice.random(N) < 0.42, dice.uniform(4.5, 11.0, N), 99.0)
    st.turn = dice.uniform(1.6, 3.2, N) * dice.choice([-1, 1], N)
    st.wide = dice.uniform(150, 460, N)
    st.phase = dice.uniform(0, 6, N)
    # the hands of the shadow
    grow = np.clip((t - 1.2) / 6.5, 0, 1)
    st.grow = grow * grow * (3 - 2 * grow)
    st.head = 650 + 1j * (560 + 235 * st.grow) + 34 * np.sin(0.8 * t) * st.grow
    sh_ = (
        st.head[:, None]
        + np.array([-128, 128])[None] * (0.8 + 0.75 * st.grow[:, None])
        - 1j * (150 + 50 * st.grow[:, None])
    )
    push = (
        np.stack(
            [
                22 * np.sin(1.9 * t) + 12 * np.sin(4.3 * t),
                22 * np.sin(2.3 * t + 1) + 12 * np.sin(3.7 * t),
            ],
            1,
        )
        * st.grow[:, None]
    )
    st.arm = dangle(
        sh_,
        np.array([[-2.3, 2.3], [-2.9, 2.9]]),
        (190, 190),
        0.0,
        g=-3.2,
        drag=0.07,
        px=170,
        extra=push,
    )
    tip = np.concatenate([st.arm[2]] * 5, 1)
    st.claw = dangle(
        tip,
        np.angle(np.exp(1j * dice.uniform(-0.9, 0.9, (2, 10)))),
        (52, 56),
        0.0,
        g=5.0,
        drag=0.09,
        px=60,
        extra=9 * np.sin(3 * t[:, None] + np.arange(10)),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * MID))
    _set(sh)
    return sh.image


def _set(sh):
    """Nothing here is at a right angle to anything else."""
    sh.fill([0 + 250j, 1080 + 180j, 1080 + 1080j, 1080j], LIGHT)
    for z, c in (
        ([0 + 250j, 0 + 1080j, 210 + 1080j, 130 + 300j], DARK),
        ([1080 + 200j, 1080 + 1080j, 930 + 1080j, 1000 + 250j], DARK),
        ([0j, 1080 + 0j, 1080 + 200j, 640 + 236j, 130 + 300j, 0 + 250j], BLACK),
        (
            [0 + 1080j, 0 + 960j, 260 + 1000j, 520 + 950j, 800 + 1010j, 1080 + 940j, 1080 + 1080j],
            BLACK,
        ),
    ):
        sh.fill(z, c)
    for k in range(9):  # light painted on the floor
        x = 90 + 120 * k
        sh.fill([x + 0j, x + 46, x + 90 + 200j - 5j * k, x + 72 + 204j - 5j * k], DARK * 1.4)
    # a window which has been leaned on
    P = np.array([26 + 560j, 128 + 520j, 178 + 860j, 60 + 900j])
    sh.fill(P + np.array([-14 - 16j, 14 - 12j, 14 + 14j, -14 + 16j]), BLACK), sh.fill(P, WHITE)
    sh.line([0.5 * (P[0] + P[1]), 0.5 * (P[2] + P[3])], 9, BLACK), sh.line(
        [0.6 * P[0] + 0.4 * P[3], 0.35 * P[1] + 0.65 * P[2]], 9, BLACK
    ), sh.line([0.25 * P[0] + 0.75 * P[3], 0.7 * P[1] + 0.3 * P[2]], 6, BLACK)
    for z in (
        [940 + 250j, 1052 + 236j, 1040 + 640j, 966 + 720j],
        [952 + 262j, 1040 + 252j, 1030 + 626j, 974 + 690j],
    ):  # a door for somebody else
        sh.fill(z, BLACK if z[0].real < 950 else MID, 1)
    sh.dot(972 + 440j, 7, WHITE)
    for z in ([210 + 1000j, 236 + 330j], [930 + 990j, 912 + 262j]):
        sh.line(z, 5, MID)
    for k in range(7):  # painted cobwebs of shadow in the corners
        sh.fill([210 + 1000j, 214 + 940j - 40j * k, 330 - 22 * k + 1000j], DARK, 0.25), sh.fill(
            [930 + 1000j, 926 + 940j - 40j * k, 800 + 22 * k + 1000j], DARK, 0.25
        )


def _bat(sh, q, d, r, t, k, open_=0.0, c=BLACK):
    """Head at q, feet towards -d; wings folded, or beating."""
    n = 1j * d
    if open_ < 0.05:
        sh.fill(
            loop(
                [
                    q - 58 * r * d,
                    q - 34 * r * d + 15 * r * n,
                    q - 4 * r * d + 13 * r * n,
                    q + 3 * r * d,
                    q - 4 * r * d - 13 * r * n,
                    q - 34 * r * d - 15 * r * n,
                ],
                26,
            ),
            c,
        )
        sh.line([q - 50 * r * d, q - 8 * r * d], 2, MID)
    else:
        b = np.sin(13 * t + k)
        for s in (-1, 1):
            w = [
                q - 16 * r * d,
                q + (44 * s * n + (12 + 26 * b) * d * -1) * r,
                q + (92 * s * n + (-6 + 40 * b) * d * -1) * r,
                q + (70 * s * n - (22 - 30 * b) * d) * r,
                q + (48 * s * n - (12 - 20 * b) * d) * r,
                q + (30 * s * n - (30 - 10 * b) * d) * r,
                q + (10 * s * n - 26 * d) * r,
            ]
            sh.fill(w, c)
        sh.fill(oval(q - 14 * r * d, 9 * r, 20 * r, np.angle(d) - np.pi / 2), c)
    sh.dot(q, 10.5 * r, c)
    for s in (-1, 1):
        sh.fill(
            [
                q + 3 * r * d + 2 * s * r * n,
                q + 17 * r * d + 10 * s * r * n,
                q + 1 * r * d + 11 * s * r * n,
            ],
            c,
        ), sh.dot(q + 3 * s * r * n + 1 * r * d, 2.2 * r, WHITE)


def _shadow(sh, st, f, t):
    """It started as his."""
    g = st.grow[f] * (1 if t < DAWN else max(1 - (t - DAWN) / 0.8, 0))
    fade = 0.93 if t < DAWN else 0.93 * max(1 - (t - DAWN) / 1.1, 0)
    h = st.head[f]
    s = 1.1 + 0.5 * g
    P = lambda *v: np.array([h + s * (x + 1j * y) for x, y in v])
    sh.fill(
        loop(
            P(
                (-74, -70),
                (-118 - 30 * g, -110 + 30 * g),
                (-150, -330),
                (150, -330),
                (118 + 30 * g, -110 + 30 * g),
                (74, -70),
            ),
            50,
        ),
        DARK * 0.5,
        fade,
    )
    if g > 0.02:  # a collar, and what grows out of a head
        for m in (-1, 1):
            sh.fill(
                P(
                    (30 * m, -110),
                    (70 * m, -78),
                    ((92 + 50 * g) * m, -64 + 100 * g),
                    ((112 + 30 * g) * m, -120),
                ),
                DARK * 0.5,
                fade,
            )
            sh.fill(
                P((52 * m, 10), ((66 + 42 * g) * m, 26 + 70 * g), (62 * m, -30)), DARK * 0.5, fade
            )
    sh.fill(
        loop(
            P(
                (-64, 40),
                (-66, -20),
                (-50 + 14 * g, -70),
                (0, -96 - 10 * g),
                (50 - 14 * g, -70),
                (66, -20),
                (64, 40),
                (34, 78 + 14 * g),
                (-34, 78 + 14 * g),
            ),
            60,
        ),
        DARK * 0.5,
        fade,
    )
    if g > 0.45:
        for m in (-1, 1):
            e = P((25 * m, 8))[0]
            sh.fill(
                [e - 17 * m + 10j, e + 19 * m + 17j, e + 6 * m - 9j],
                WHITE,
                min(1, 3 * (g - 0.45)) * fade,
            )
        z = P((-32, -40), (0, -50 - 5 * np.sin(2 * t)), (32, -40), (0, -62 - 9 * np.sin(2 * t)))
        sh.fill(loop(z, 24), WHITE, fade)
        for m in (-1, 1):
            sh.fill(P((10 * m, -47), (19 * m, -44), (14 * m, -68)), WHITE, fade)
    for m in (0, 1):
        a = curve(st.arm[:, f, m], 18)
        a = a[0] + (0.35 + 0.65 * g) * (a - a[0])
        sh.tape(a, np.linspace(78, 26, 18), DARK * 0.5, fade)
        shift = a[-1] - st.arm[2, f, m]
        for i in range(5):
            z = curve(st.claw[:, f, m + 2 * i] + shift, 10)
            z = z[0] + (0.5 + 0.9 * g) * (z - z[0])
            sh.tape(z, np.linspace(19, 1.5, 10), DARK * 0.5, fade)


def _stoker(sh, st, f, t):
    """Broad and square: short hair brushed to the side, grave light eyes, a full beard with the moustache drooping into it."""
    q = 330 + 296j + 2j * np.sin(1.5 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    lamp = 566 + 380j
    sh.glow(oval(lamp, 90, 80), WHITE, 60, 0.6)
    sh.fill(
        loop(P((-190, -200), (-170, -50), (-100, 8), (100, 8), (170, -50), (190, -200)), 50), BLACK
    ), sh.line(
        curve(P((-184, -170), (-166, -50), (-100, 6), (100, 6), (166, -50), (184, -170)), 40),
        5,
        LIGHT,
    )
    for s in (-1, 1):
        sh.fill(P((14 * s, 4), (62 * s, 10), (70 * s, -40), (10 * s, -170)), DARK, 1, LIGHT, 3)
    sh.fill(P((-22, 6), (22, 6), (8, -120), (-8, -120)), WHITE)
    wary = np.clip((t - 7.2) / 0.5, 0, 1) * (t < DAWN + 1)
    glance = wary * (np.sin(1.6 * t) > 0)
    c = q + 96j + 5 * glance
    H = lambda *v: np.array([c + 1.08 * (x + 1j * y) for x, y in v])
    for s in (-1, 1):
        sh.fill(
            loop(H((66 * s, 18), (82 * s, 24), (78 * s, -18), (66 * s, -26)), 20),
            LIGHT,
            1,
            BLACK,
            4,
        )
    sh.fill(
        loop(
            H(
                (-68, 46),
                (-70, -14),
                (-50, -70),
                (50, -70),
                (70, -14),
                (68, 46),
                (40, 90),
                (-40, 90),
            ),
            70,
        ),
        WHITE,
        1,
        BLACK,
        5,
    )
    sh.fill(
        loop(H((-70, 44), (-72, -14), (-52, -66), (-34, -60), (-46, 0), (-40, 60)), 40), MID, 0.8
    )
    sh.fill(
        loop(
            H(
                (-72, 34),
                (-76, 70),
                (-44, 104),
                (10, 112),
                (60, 98),
                (76, 66),
                (72, 32),
                (60, 58),
                (20, 74),
                (-30, 66),
                (-58, 52),
            ),
            60,
        ),
        DARK,
        1,
        BLACK,
        4,
    )
    for i in range(6):
        sh.line(
            curve(H((-52 + 14 * i, 68), (-30 + 14 * i, 88), (20 + 9 * i, 90 - 4 * i)), 10),
            2.4,
            LIGHT,
            0.7,
        )
    beard = loop(
        H(
            (-70, 8),
            (-78, -50),
            (-52, -112),
            (0, -134),
            (52, -112),
            (78, -50),
            (70, 8),
            (56, -22),
            (30, -36),
            (-30, -36),
            (-56, -22),
        ),
        80,
    )
    sh.fill(beard, DARK, 1, BLACK, 4)
    for i in range(-7, 8):
        sh.line(
            curve(H((7.5 * i, -52), (9 * i, -84), (6 * i, -118 + 0.7 * abs(i) * abs(i))), 10),
            2.4,
            LIGHT,
            0.65,
        )
    sh.fill(loop(H((-14, -58), (0, -54), (14, -58), (0, -66)), 16), LIGHT)
    for s in (-1, 1):
        sh.tape(
            curve(H((0, -34), (28 * s, -40), (56 * s, -62)), 12), np.linspace(24, 4, 12), BLACK
        ), sh.tape(
            curve(H((2 * s, -32), (28 * s, -38), (52 * s, -58)), 12), np.linspace(15, 2, 12), MID
        )
        e = H((28 * s, 14))[0]
        big = 1 + 0.35 * wary
        sh.fill(oval(e, 18, 10 * big), WHITE, 1, BLACK, 4), sh.dot(
            e + (9 * glance if wary else 4) - (3j if not wary else 0), 6.5, BLACK
        )
        sh.line(oval(e, 24, 18 * big, 0), 2, BLACK, 0.35)
        up = 14 * wary
        sh.tape(
            curve([e - 22 + (18 + up) * 1j, e + (27 + up) * 1j, e + 23 + (18 + up) * 1j], 10),
            11 * np.sin(np.linspace(0.6, 2.6, 10)),
            BLACK,
        )
        sh.line(curve(H((12 * s, 34 + 0.4 * up), (15 * s, 46 + 0.4 * up)), 5), 3, BLACK)
    sh.line(curve(H((-8, 14), (-14, -20), (0, -27), (14, -20)), 16), 5, BLACK)
    # the desk, the lamp, the glass, and a page
    sh.fill([60 + 168j, 780 + 196j, 830 + 150j, 20 + 118j], DARK, 1, LIGHT, 4), sh.fill(
        [20 + 118j, 830 + 150j, 800 + 0j, 60 + 0j], BLACK, 1, LIGHT, 4
    )
    sh.fill(
        [lamp - 24 - 206j, lamp + 26 - 204j, lamp + 8 - 60j, lamp - 6 - 60j], MID, 1, BLACK, 4
    ), sh.fill(
        [lamp - 62 - 64j, lamp + 70 - 52j, lamp + 26 + 30j, lamp - 26 + 26j], WHITE, 1, BLACK, 5
    )
    sh.fill([280 + 146j, 440 + 152j, 420 + 178j, 296 + 172j], WHITE, 1, BLACK, 3)
    n = int(min(t, DAWN) * 4.2)
    for i in range(min(n, 52)):
        x = 300 + 9 * (i % 13) + 1j * (171 - 6 * (i // 13))
        sh.line([x, x + 5], 2, BLACK)
    pen = 304 + 9 * (n % 13) + 1j * (173 - 6 * min(n // 13, 3)) + 2j * np.sin(30 * t) * (1 - wary)
    a = curve([P((120, -70))[0], P((176, -110))[0], pen + 30 - 4j], 12)
    sh.tape(a, np.linspace(72, 40, 12), LIGHT), sh.tape(a, np.linspace(64, 32, 12), BLACK), sh.dot(
        pen + 26 + 2j, 17, WHITE, 1, 0.8, 0, BLACK, 4
    ), sh.line([pen, pen + 44 + 74j], 4, WHITE), sh.fill(
        [pen + 26 + 42j, pen + 70 + 118j, pen + 30 + 96j], WHITE, 1, BLACK, 2.5
    )
    g = 716 + 176j  # the glass empties, though he has not touched it
    sh.fill([g - 25 + 66j, g + 25 + 66j, g + 16 + 4j, g - 16 + 4j], LIGHT, 0.5, WHITE, 3)
    fill = 1 - np.clip((t - 6.5) / 4.0, 0, 1)
    if fill > 0.02:
        y = 6 + 50 * fill
        sh.fill(
            [g - 16 - 0.14 * y + 1j * y, g + 16 + 0.14 * y + 1j * y, g + 16 + 5j, g - 16 + 5j],
            BLACK,
        )


def paint(sh, st, f, t):
    _shadow(sh, st, f, t)
    for k in range(N):
        a, b, c = st.bat[:, f, k]
        u = t - st.go[k]
        if u < 0:
            d = (c - b) / max(abs(c - b), 1e-6)
            sh.line([a, b, c - 40 * st.size[k] * d], 4, BLACK), _bat(sh, c, d, st.size[k], t, k)
        else:
            s = min(int(24 * st.go[k]), st.T - 1)
            w = min(u / 1.0, 1)
            a = st.turn[k] * u + st.phase[k]
            o = (
                540
                + 720j
                + st.wide[k] * np.cos(a)
                + 1j * (0.42 * st.wide[k] * np.sin(1.3 * a) + 40 * np.sin(5 * u))
            )
            if t > DAWN:
                o = o + (t - DAWN) ** 2 * 500 * np.exp(1j * (2.4 + 0.02 * k))
            q = st.bat[2, s, k] * (1 - w) + o * w
            _bat(sh, q, 1j * np.exp(0.3j * np.sin(a)), 0.62 * st.size[k], t, k, 1.0)
    _stoker(sh, st, f, t)
    rise = np.clip((t - DAWN) / 1.4, 0, 1)
    if rise > 0:  # another tint of the film
        tint = 1 + rise * np.array([0.0, -0.24, -0.40])
        sh.im[..., :3] = np.clip(
            sh.im[..., :3] * tint + rise * np.array([20, 8, 6]), 0, 255
        ).astype(np.uint8)


def finish():
    y, x = np.mgrid[0:W, 0:W] / W
    iris = np.clip(1.28 - 2.4 * np.hypot(x - 0.5, y - 0.52) ** 2.4, 0, 1).astype(np.float32)[
        ..., None
    ]
    grain = noise(8, 0.8).astype(np.float32)[..., None]
    a, b = np.array([[0.02, 0.05, 0.13], [0.86, 0.91, 0.96]], np.float32)

    def film(im):
        k = int(im[::40, ::40].astype(int).sum()) % W  # every frame has its own dust
        g = im.astype(np.float32) / 255 * iris * (1 + 0.03 * np.sin(k)) + 0.05 * np.roll(
            grain, k, 0
        )
        return _byte(a + (b - a) * np.clip(g, 0, 1.25))

    return film
