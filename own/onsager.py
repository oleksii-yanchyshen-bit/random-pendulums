"""Where Ising's single file could not agree, a square can: Onsager proved it in 1944. Two thousand people
in a stadium have a card each, one side the positive in blue and the other the negative in red, and
every card is a pendulum that goes by its four neighbours. The crowd is hot and nothing can be seen; it cools, patches of blue
and of red grow and fight, and suddenly it is he. Then the wave goes round. Printed in two inks, one of them out of place.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, BLUE, RED, BOTH = col("#f6f1e4"), col("#2a55c8"), col("#ff5648"), col("#2b1a58")
NX, NY = 60, 44
CELL, LOW = 18.0, 246.0
TALL = (W - LOW) / NY
WAVES = (10.6, 12.7)
FRONT = 8


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _cards(T, dice):
    """Angles (T, NY, NX): up is 0 and down is pi; neighbours pull, heat pushes."""
    a = dice.uniform(-np.pi, np.pi, (NY, NX))
    w = dice.normal(0, 8, (NY, NX))
    out, sub = np.zeros((T, NY, NX)), 10
    h = 1 / 24 / sub
    x = np.arange(NX)[None] + 0.25 * np.arange(NY)[:, None]
    st_heat = np.zeros(T)
    for f in range(T):
        t = f / 24
        out[f] = a
        heat = np.interp(t, (0, 1.6, 3.0, 6.0, 8.6, 15), (170, 130, 62, 30, 3, 2))
        st_heat[f] = heat
        side = 1.0  # which side they want when a wave has passed
        want = np.ones((NY, NX))
        for k, at in enumerate(WAVES):
            u = x if k == 0 else x.max() - x
            want = np.where(t > at + u / x.max() * 1.25, -want, want)
        bias = np.interp(t, (0, 5.0, 8.4, 9.4), (0, 1.0, 9, 26)) * side
        for _ in range(sub):
            q = np.pad(a, 1, mode="edge")
            F = (
                np.sin(q[2:, 1:-1] - a)
                + np.sin(q[:-2, 1:-1] - a)
                + np.sin(q[1:-1, 2:] - a)
                + np.sin(q[1:-1, :-2] - a)
            )
            F = 30 * F - 16 * np.sin(2 * a) - bias * want * np.sin(a) - 3.0 * w
            if t > WAVES[0]:
                F = F - 90 * want * np.sin(a) + 60 * ((want * np.cos(a)) < -0.5)
            w = w + h * F + np.sqrt(2 * 3.0 * heat * h) * dice.normal(size=a.shape)
            a = a + h * w
    return out, st_heat


def _portrait(t, glad):
    """Onsager from the side of his better ear, in greys: a bald dome lit from the left, white hair behind."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * 0.62))
    g = lambda v: np.array([v, v, v], float)
    C = 520 + 560j
    blink = abs((t + 1.0) % 3.1) < 0.14
    nod = np.exp(0.03j * np.sin(1.3 * t))
    P = lambda *v: C + nod * np.array([x + 1j * y for x, y in v]) * 1.06
    # suit, shirt, tie
    sh.fill(
        [20 + 0j, 40 + 60j, 210 + 190j, 330 + 270j, 760 + 330j, 960 + 210j, 1060 + 40j, 1070],
        g(0.13),
    )
    sh.fill([330 + 280j, 430 + 30j, 560 + 0j, 660 + 0j, 800 + 340j], g(0.97))
    sh.fill([505 + 140j, 570 + 150j, 640 + 0j, 520 + 0j], g(0.12))
    sh.fill([270 + 250j, 350 + 290j, 470 + 0j, 330 + 0j], g(0.07)), sh.fill(
        [800 + 360j, 850 + 300j, 740 + 0j, 660 + 0j], g(0.07)
    )
    # neck, head
    sh.fill(
        loop(P((-130, -250), (190, -90), (290, -190), (270, -330), (60, -400), (-120, -360)), 50),
        g(0.50),
    )
    sh.fill(
        loop(P((168, 235), (268, 190), (320, 70), (306, -60), (250, -130), (190, 0)), 60), g(0.90)
    )
    head = loop(
        P(
            (-190, 90),
            (-212, 190),
            (-160, 330),
            (-20, 408),
            (140, 380),
            (252, 262),
            (276, 90),
            (258, -90),
            (190, -230),
            (60, -318),
            (-70, -322),
            (-156, -248),
            (-196, -130),
            (-208, -20),
        ),
        110,
    )
    sh.fill(head, g(0.84))
    sh.glow(
        loop(P((-150, 190), (-120, 320), (0, 372), (110, 330), (60, 200), (-60, 150)), 50),
        g(1.0),
        34,
    )
    sh.glow(
        loop(
            P((250, 200), (276, 60), (250, -110), (180, -230), (120, -180), (160, 0), (180, 160)),
            60,
        ),
        g(0.55),
        30,
    )
    sh.glow(
        loop(P((-150, -240), (-40, -318), (90, -300), (180, -220), (60, -262), (-60, -276)), 50),
        g(0.50),
        20,
    )
    # white hair over the ear, and the ear
    sh.fill(
        loop(
            P((196, 250), (262, 230), (312, 120), (318, 10), (282, 10), (258, 96), (214, 150)), 50
        ),
        g(0.98),
    )
    for k in range(6):
        sh.line(
            curve(P((206 + 9 * k, 236 - 6 * k), (246 + 9 * k, 160 - 4 * k), (276 + 6 * k, 50)), 12),
            6,
            g(0.66),
        )
    sh.fill(
        loop(P((214, 60), (252, 84), (284, 40), (270, -40), (238, -92), (214, -50)), 40),
        g(0.80),
        1,
        g(0.30),
        10,
    )
    sh.line(curve(P((232, 40), (256, 30), (244, -30)), 12), 12, g(0.42))
    # brows and narrow, amused eyes
    for x, wide, y in ((-122, 66, 62), (62, 88, 56)):
        up = 16 * glad
        brow = curve(
            P((x - wide, y + 46 + up), (x - 0.1 * wide, y + 74 + up), (x + wide, y + 40 + up)), 24
        )
        sh.tape(brow, 16 * np.sin(np.linspace(0.5, 2.7, 24)) + 12, g(0.40))
        look = 16 * np.sin(1.1 * t)
        if blink:
            sh.line(
                curve(P((x - 0.7 * wide, y - 4), (x, y - 16), (x + 0.7 * wide, y - 6)), 12),
                16,
                g(0.14),
            )
        else:
            sh.fill(
                loop(
                    P((x - 0.80 * wide, y - 6), (x, y + 24), (x + 0.80 * wide, y - 6), (x, y - 26)),
                    30,
                ),
                g(1.0),
            )
            sh.dot(P((x - 6 + look, y + 1))[0], 24, g(0.06))
            sh.line(
                curve(P((x - 0.86 * wide, y - 4), (x, y + 28), (x + 0.88 * wide, y - 6)), 14),
                15,
                g(0.10),
            )
        sh.line(
            curve(P((x - 0.6 * wide, y - 50), (x, y - 62), (x + 0.7 * wide, y - 46)), 12),
            10,
            g(0.60),
        )
    for y in (150, 184):  # the forehead
        sh.line(curve(P((-130, y), (-30, y + 12), (90, y - 4)), 14), 7, g(0.66))
    # a broad nose
    sh.glow(loop(P((-44, 60), (-20, 60), (6, -60), (0, -100), (-30, -80)), 30), g(0.48), 10)
    sh.fill(
        loop(
            P(
                (-78, 60),
                (-112, -50),
                (-124, -86),
                (-96, -112),
                (-40, -106),
                (-14, -84),
                (-26, -40),
                (-52, 50),
            ),
            50,
        ),
        g(0.93),
    )
    sh.line(
        curve(P((-124, -84), (-100, -112), (-62, -106), (-36, -112), (-10, -82), (-20, -56)), 24),
        12,
        g(0.20),
    )
    # deep folds, a wide wry mouth, a square chin
    sh.line(curve(P((4, -62), (62, -118), (84, -186)), 16), 15, g(0.34)), sh.line(
        curve(P((-136, -80), (-160, -130), (-150, -176)), 14), 11, g(0.42)
    )
    s = 16 + 18 * glad
    sh.line(
        curve(P((-138, -168 + 0.4 * s), (-60, -184), (20, -176 + 0.2 * s), (74, -158 + s)), 24),
        15,
        g(0.10),
    )
    sh.glow(loop(P((-104, -192), (-40, -200), (30, -192), (10, -214), (-80, -214)), 30), g(0.58), 7)
    sh.line(curve(P((-84, -236), (-40, -244), (10, -234)), 12), 9, g(0.50))
    v = sh.image[..., 0].astype(np.float32) / 255
    # one number to a card
    ys = np.linspace(0, W, NY + 1).astype(int)
    c = np.add.reduceat(np.add.reduceat(v, ys[:-1], 0), np.arange(0, W, 18), 1)
    c = c / (np.diff(ys)[:, None] * 18)
    return c[::-1]  # rows from below


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    st.a, st.heat = _cards(T, dice)
    st.w = np.gradient(st.a, axis=0) * 24 if T > 1 else 0 * st.a
    x, y = np.meshgrid(np.arange(NX), np.arange(NY))
    st.home = (x + 0.5) * CELL + 1j * (LOW + (y + 0.5) * TALL)
    st.phase = dice.uniform(0, 6.28, (NY, NX))
    st.look = dice.integers(0, 4, (NY, NX))
    # the front row, close by: a bobble on every hat and two ends of a scarf, all double pendulums
    t = np.arange(T)[:, None] / 24
    ph = dice.uniform(0, 6.28, FRONT)
    hot = np.clip(st.heat / 130, 0.05, 1)[:, None]
    for at in WAVES:
        hot = np.maximum(hot, np.exp(-(((t - at - 0.6) / 0.55) ** 2)))
    st.hot = hot[:, 0]
    st.fx = np.linspace(66, W - 66, FRONT)
    st.jump = 74 * hot * abs(np.sin(7.4 * t + ph)) + 5 * np.sin(2 * t + ph)
    st.sway = 0.20 * hot * np.sin(7.4 * t + 2 * ph) + 0.04 * np.sin(1.7 * t + ph)
    q = st.fx + 1j * (92 + st.jump)
    e = np.exp(1j * st.sway)
    st.fq, st.fe = q, e
    hook = np.concatenate([q + e * r for r in (118j, -44 - 6j, 44 - 6j, -30 + 12j, 24 + 12j)], 1)
    m = hook.shape[1]
    b = np.stack([dice.uniform(-1.5, 1.5, m), dice.uniform(-2, 2, m)])
    lift = np.concatenate(
        [
            np.zeros((T, FRONT)),
            np.repeat(26j * -np.minimum(1, 1.5 * hot), 2 * FRONT, 1),
            np.zeros((T, 2 * FRONT)),
        ],
        1,
    )
    st.limb = dangle(
        hook, b, (36, 34), dice.uniform(-4, 4, b.shape), g=9.0, drag=0.06, px=70, extra=lift
    )
    st.who = dice.permutation(FRONT)
    return _byte(np.ones((W, W, 3)) * BOTH)


PALE = {id(BLUE): PAPER + (BLUE - PAPER) * 0.42, id(RED): PAPER + (RED - PAPER) * 0.45}


def _shade(v, ink):
    """Four tones out of blue ink and the paper; the darkest has red over it."""
    if v > 0.80:
        return PAPER
    if v > 0.58:
        return PALE[id(ink)]
    return ink if v > 0.27 else BOTH


def _negative(v):
    """The other side of the card: the light parts in red, the dark ones left as paper."""
    return RED if v > 0.80 else PALE[id(RED)] if v > 0.50 else PAPER


def _fan(sh, st, f, t, k):
    q, e = st.fq[f, k], st.fe[f, k]
    who = st.who[k]
    P = lambda *v: q + e * np.array([x + 1j * y for x, y in v])
    j = st.limb[:, f]
    coat = (RED, BLUE)[k % 2]
    other = (BLUE, RED)[k % 2]
    hot = st.hot[f]
    for i in (1, 2):
        z = curve(j[:, i * FRONT + k], 12)
        sh.line(z, 34, BOTH), sh.line(z, 24, coat)
        sh.dot(z[-1], 15, PAPER, 1, 1, 0, BOTH, 5)
    sh.fill(
        loop(P((-52, 4), (0, 18), (52, 4), (66, -110), (66, -220), (-66, -220), (-66, -110)), 60),
        coat,
        1,
        BOTH,
        7,
    )
    for i in (3, 4):
        z = curve(j[:, i * FRONT + k], 12)
        sh.line(z, 30, BOTH), sh.line(z, 20, other)
        for u in (4, 8):
            d = 9j * (z[u + 1] - z[u]) / max(abs(z[u + 1] - z[u]), 1e-6)
            sh.line([z[u] - d, z[u] + d], 7, PAPER)
    if who == 0:  # somebody of Ising's: wool all round, a long pale muzzle, ears to the sides
        th = np.linspace(0, 2 * np.pi, 70, endpoint=False)
        r = 54 + 8 * abs(np.sin(5 * th))
        sh.fill(P(*zip(r * np.cos(th), 58 + 0.9 * r * np.sin(th))), PAPER, 1, BOTH, 6)
        pale = PALE[id(BLUE)]
        for m in (-1, 1):
            ear = P((26 * m, 66), (74 * m, 66 + 9 * np.sin(7 * t)), (76 * m, 44), (30 * m, 46))
            sh.fill(loop(ear, 24), pale, 1, BOTH, 5)
        sh.fill(
            loop(P((-27, 80), (27, 80), (21, 30), (13, 6), (-13, 6), (-21, 30)), 50),
            pale,
            1,
            BOTH,
            5,
        )
        for m in (-1, 1):
            sh.dot(P((16 * m, 62))[0], 9, PAPER, 1, 1, 0, BOTH, 4)
            sh.dot(P((16 * m + 3 * np.sin(1.3 * t), 63))[0], 4, BOTH)
            sh.line(P((3 * m, 21), (8 * m, 27)), 5, BOTH)  # nostrils
        sh.line(P((0, 20), (0, 13)), 4, BOTH)
        sh.line(curve(P((-9, 14), (0, 10 - 3 * hot), (9, 14)), 8), 4, BOTH)
    else:
        sh.fill(
            loop(P((-40, 84), (-42, 44), (-22, 8), (22, 8), (42, 44), (40, 84), (0, 104)), 50),
            PAPER,
            1,
            BOTH,
            6,
        )
        for m in (-1, 1):
            sh.dot(P((26 * m, 40))[0], 10, RED, 0.55)
            if who == 3:  # this one came to sleep
                sh.line(curve(P((8 * m, 62), (17 * m, 56), (27 * m, 62)), 8), 6, BOTH)
            else:
                sh.dot(P((17 * m, 62))[0], 10, PAPER, 1, 1, 0, BOTH, 4)
                sh.dot(P((17 * m + 4 * np.sin(1.6 * t + k), 65))[0], 5, BOTH)
        if who == 5:
            sh.fill(
                loop(P((-32, 44), (0, 40), (32, 44), (24, 4), (0, -14), (-24, 4)), 40),
                other,
                1,
                BOTH,
                5,
            )
        if who == 6:
            sh.line(curve(P((-26, 40), (-12, 30), (0, 38), (12, 30), (26, 40)), 20), 9, BOTH)
        sh.fill(
            oval(P((0, 25))[0], 9 + 4 * hot, 3 + (0 if who == 3 else 12 * hot)), RED, 1, BOTH, 4
        )
    sh.line(curve(P((-40, 8), (0, -6), (40, 8)), 14), 32, BOTH), sh.line(
        curve(P((-40, 8), (0, -6), (40, 8)), 14), 22, other
    )
    z = j[:, k]
    sh.line(z, 6, BOTH), sh.dot(z[2], 17, coat, 1, 1, 0, BOTH, 5)
    sh.fill(
        loop(P((-46, 80), (-38, 112), (0, 128), (38, 112), (46, 80), (0, 90)), 40),
        other,
        1,
        BOTH,
        6,
    )
    sh.line(curve(P((-44, 82), (0, 92), (44, 82)), 12), 17, BOTH), sh.line(
        curve(P((-44, 82), (0, 92), (44, 82)), 12), 8, PAPER
    )


def paint(sh, st, f, t):
    glad = float(np.clip((t - 8.6) / 0.8, 0, 1))
    v = _portrait(t, glad)
    c = np.cos(st.a[f])
    hop = np.minimum(abs(st.w[f]) * 0.55, 8) * abs(np.sin(9 * t + st.phase))
    z = st.home + 1j * hop
    skins = (PAPER, PALE[id(RED)], PAPER, PALE[id(BLUE)])
    for y in range(NY - 1, -1, -1):  # from the back row to the front
        for x in range(NX):
            q, u = z[y, x], c[y, x]
            h = 0.5 * TALL * max(abs(u), 0.10)
            if abs(u) < 0.75:  # whoever turns the card can be seen
                sh.dot(q - 2j, 6.0, skins[st.look[y, x]])
                sh.dot(q - 9j, 6.5, (RED, BLUE)[st.look[y, x] % 2])
            ink = _shade(v[y, x], BLUE) if u > 0 else _negative(v[y, x])
            k = 0.46 * CELL
            tilt = 1.3 * np.sin(st.a[f, y, x])
            sh.fill(
                [q - k - 1j * h, q + k - 1j * h, q + k + tilt + 1j * h, q - k + tilt + 1j * h], ink
            )
    sh.fill([0, W, W + 150j, 150j], BOTH)
    for k in range(FRONT):
        _fan(sh, st, f, t, k)


def finish():
    grain = (0.05 * noise(8, 0.8) + 0.03 * noise(9, 30)).astype(np.float32)[..., None]
    paper = PAPER.astype(np.float32)

    def press(im):
        v = im.astype(np.float32) / 255
        out = v.copy()
        out[..., 1] = np.roll(v[..., 1], (2, -2), (0, 1))  # the red ink, a little to the side
        out[..., 2] = np.roll(v[..., 2], (2, -2), (0, 1))
        ink = np.clip(paper - out, 0, 1)
        return _byte(np.clip(out + grain * (ink.max(-1, keepdims=True) * 1.5 + 0.15), 0, 1))

    return press
