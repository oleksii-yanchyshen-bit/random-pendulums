"""Reich's "Pendulum Music" of 1968 is played by microphones: they are let go all at once and howl each time they pass over a loudspeaker, slowly
fall out of step, and come to rest over the loudspeakers in one long note; then the players pull out the plugs and leave.
Here twenty-one of them swing, double pendulums of slightly different length. The picture is made of
level lines, as his friend Sol LeWitt drew on walls; every howl runs along them, and his face too is nothing but lines.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _blur, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

BLACK, WHITE = col("#121216"), col("#f7f4ec")
HUES = [col(c) for c in ("#e63b2e", "#f39a1e", "#f2cf1d", "#3f9b57", "#2a63c0", "#7b3f9e")]
N = 21
ROWS = 90
FLOOR = 74.0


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
    t = np.arange(T)[:, None] / 24
    st.x = np.linspace(40, 1040, N)
    k = np.arange(N)
    # they lie in the players' hands until the first second; then each keeps its own time
    long = np.linspace(560, 400, N)
    top = np.repeat((st.x + 1j * (FLOOR + 58 + 1.62 * long))[None], T, 0)
    n = T - 24
    a = np.stack([np.full(N, 0.52), np.full(N, 0.62)]) + dice.normal(0, 0.015, (2, N))
    swing = (
        dangle(top[: max(n, 1)], a, (long, 0.62 * long), 0.0, g=8.8, drag=0.045, px=118)
        if n > 0
        else None
    )
    still = np.array([top[0], *_bobs(top[0], a, long)])
    st.p = np.repeat(still[:, None], T, 1)
    if n > 0:
        st.p[:, 24:] = swing[:, :n]
    # a howl, whenever a microphone is near its loudspeaker
    d = (st.p[2].real - st.x) / 30
    st.howl = np.exp(-d * d) * (t > 0.9)
    st.age = np.full((T, N), 9.0)
    st.past = []
    for i in k:
        peak = [
            f
            for f in range(25, T - 1)
            if st.howl[f, i] > 0.5
            and st.howl[f, i] >= st.howl[f - 1, i]
            and st.howl[f, i] > st.howl[f + 1, i]
        ]
        st.past.append(np.array(peak) / 24)
    # his portrait, in tones only; the lines will take their thickness from it
    sh = Sheet(_byte(np.ones((W, W, 3))))
    _tones(sh)
    st.tone = 1 - _blur(sh.image[..., 0].astype(np.float32) / 255, 3.0)
    cover = Sheet(_byte(np.ones((W, W, 3))))
    _tones(cover, True)
    st.in_him = 1 - _blur(cover.image[..., 0].astype(np.float32) / 255, 2.0)
    return _byte(np.ones((W, W, 3)) * WHITE)


def _bobs(top, a, long):
    one = top - 1j * long * np.exp(1j * a[0])
    return one, one - 0.62j * long * np.exp(1j * a[1])


def _tones(sh, flat=False):
    """A long face, a high bald forehead with dark hair to the sides and long whiskers, heavy dark eyes, an open shirt."""
    q = 540 + 560j
    g = lambda v: np.ones(3) * (0.0 if flat else 1 - v)
    P = lambda *v: np.array([q + x * 1.18 + 1.18j * y for x, y in v])
    sh.fill(
        loop(
            P((-330, -420), (-280, -262), (-120, -196), (120, -196), (280, -262), (330, -420)), 60
        ),
        g(0.44),
    )
    if flat:
        sh.fill(P((-330, -420), (330, -420), (330, -520), (-330, -520)), g(1))
    for s in (-1, 1):
        sh.fill(P((20 * s, -230), (84 * s, -170), (150 * s, -216), (70 * s, -330)), g(0.58))
    sh.fill(P((-66, -120), (66, -120), (84, -200), (0, -300), (-84, -200)), g(0.34)), sh.fill(
        P((-60, -130), (66, -120), (76, -190), (-20, -196)), g(0.52)
    )
    hair = loop(
        P(
            (-128, -96),
            (-160, -20),
            (-172, 70),
            (-150, 160),
            (-80, 214),
            (10, 226),
            (96, 206),
            (156, 150),
            (174, 60),
            (160, -30),
            (128, -100),
            (110, 40),
            (-110, 40),
        ),
        90,
    )
    sh.fill(hair, g(0.96))
    for s in (-1, 1):
        sh.fill(loop(P((112 * s, 34), (138 * s, 44), (134 * s, -30), (112 * s, -48)), 24), g(0.26))
    sh.fill(
        loop(
            P(
                (-116, 60),
                (-118, -30),
                (-96, -106),
                (-44, -164),
                (44, -164),
                (96, -106),
                (118, -30),
                (116, 60),
                (92, 140),
                (30, 182),
                (-40, 176),
                (-94, 136),
            ),
            90,
        ),
        g(0.13),
    )
    sh.fill(
        loop(
            P(
                (118, 60),
                (118, -30),
                (96, -106),
                (44, -164),
                (54, -110),
                (70, -60),
                (84, 20),
                (88, 90),
            ),
            50,
        ),
        g(0.42),
    )
    for s in (-1, 1):  # whiskers
        sh.fill(
            loop(
                P(
                    (124 * s, 70),
                    (92 * s, 66),
                    (98 * s, 0),
                    (80 * s, -78),
                    (104 * s, -92),
                    (126 * s, -20),
                ),
                40,
            ),
            g(0.95),
        )
    if flat:
        return
    for x0, y0, x1, y1 in ((-60, 168, -40, 128), (-24, 182, -10, 140), (16, 184, 26, 146)):
        sh.line(P((x0, y0 + 10), (x1, y1)), 8, g(0.8))
    for s in (-1, 1):
        e = P((49 * s, 26))[0]
        sh.fill(oval(e, 44, 27), g(0.40)), sh.fill(oval(e, 32, 14), g(0.02)), sh.dot(
            e + 3, 13, g(1.0)
        ), sh.dot(e + 8 + 5j, 3.5, g(0.0))
        sh.line(curve([e - 34 - 1j, e + 16j, e + 34 - 1j], 12), 8, g(1.0)), sh.line(
            curve([e - 26 - 24j, e - 31j, e + 27 - 22j], 10), 7, g(0.62)
        )
        sh.tape(
            curve([e - 50 * s + 33j, e + 47j, e + 50 * s + 31j], 14),
            24 * np.sin(np.linspace(0.6, 2.6, 14)),
            g(0.98),
        )
        sh.line(curve(P((30 * s, -48), (66 * s, -80), (58 * s, -118)), 12), 10, g(0.55))
    sh.fill(P((6, 34), (24, 30), (40, -46), (14, -62), (4, -40)), g(0.48)), sh.line(
        curve(P((-32, -40), (-24, -58), (0, -62), (26, -58), (36, -40)), 18), 10, g(0.85)
    )
    sh.fill(
        loop(
            P((-46, -98), (-14, -90), (0, -94), (14, -90), (46, -98), (16, -116), (-16, -116)), 34
        ),
        g(0.60),
    ), sh.line(curve(P((-50, -98), (0, -102), (50, -97)), 14), 8, g(1.0))
    sh.fill(oval(P((0, -136))[0], 34, 10), g(0.35))


def paint(sh, st, f, t):
    # the lines: their height is shaken by the howls, which spread as rings
    x = np.arange(0, W + 1, 6.0)
    y = FLOOR + 40 + (W - FLOOR - 46) * (np.arange(ROWS) + 0.5) / ROWS
    X, Y = np.meshgrid(x, y)
    lift = np.zeros_like(X)
    tint = np.zeros(X.shape)
    hue = np.zeros(X.shape, int)
    for k in range(N):
        for when in st.past[k][-400:]:
            u = t - when
            if 0 <= u < 2.6:
                r = np.hypot(X - st.x[k], Y - FLOOR - 40)
                w = np.exp(-(((r - 430 * u) / 34) ** 2)) * np.exp(-0.9 * u)
                lift += 11 * w * np.sin((r - 430 * u) / 11)
                more = w > tint
                hue = np.where(more, k % 6, hue)
                tint = np.maximum(tint, w)
        a = st.howl[f, k]
        near = np.exp(-(((X - st.x[k]) / 26) ** 2)) * np.exp(-(Y - FLOOR - 40) / 190)
        lift += 7 * a * near * np.sin(X / 3.0 + 40 * t)
    iy, ix = np.clip((W - Y).astype(int), 0, W - 1), np.clip(X.astype(int), 0, W - 1)
    tone, him = st.tone[iy, ix], st.in_him[iy, ix]
    gap = (W - FLOOR - 46) / ROWS
    for r in range(ROWS):
        z = x + 1j * (y[r] + lift[r])
        w = np.where(
            him[r] > 0.5, 0.6 + (gap - 0.5) * tone[r], 1.5 + 5.0 * np.minimum(tint[r], 1) ** 0.7
        )
        sh.tape(z, w, BLACK)
        for k in range(6):  # the colour of the ring that passes
            on = (tint[r] > 0.16) & (hue[r] == k)
            for part in np.split(np.arange(len(x)), np.where(np.diff(on.astype(int)) != 0)[0] + 1):
                if on[part[0]] and len(part) > 1:
                    keep = him[r, part].mean() > 0.5
                    sh.tape(z[part], np.maximum(w[part], 2.2) * (1.0 if keep else 1.15), HUES[k])
    # cables, microphones and loudspeakers
    sh.fill([0, W, W + 1j * (FLOOR + 34), 1j * (FLOOR + 34)], WHITE), sh.line(
        [1j * (FLOOR + 34), W + 1j * (FLOOR + 34)], 4, BLACK
    )
    for k in range(N):
        a, b, c = st.p[:, f, k]
        q = st.x[k]
        loud = st.howl[f, k]
        sh.fill(np.array([q - 21, q + 21, q + 21 + 60j, q - 21 + 60j]) + 12j, BLACK), sh.dot(
            q + 48j, 14 + 3 * loud, HUES[k % 6] if loud > 0.12 else WHITE
        ), sh.dot(q + 48j, 6, BLACK), sh.dot(q + 24j, 4.5, WHITE)
        z = curve([a, b, c], 24)
        sh.line(z, 6.5, WHITE), sh.line(z, 3, BLACK)
        d = (c - z[-4]) / abs(c - z[-4])
        sh.line([c - 34 * d, c], 19, WHITE), sh.line([c - 34 * d, c], 12, BLACK), sh.dot(
            c + 7 * d, 15, WHITE
        ), sh.dot(c + 7 * d, 12, HUES[k % 6], 1, 1, 0, BLACK, 3.5)
        for m in (-1, 0, 1):
            sh.line(
                [
                    c + 7 * d + 10 * d * np.exp(1j * (1.57 + 0.5 * m)),
                    c + 7 * d - 10 * d * np.exp(1j * (1.57 - 0.5 * m)),
                ],
                1.6,
                BLACK,
            )


def finish():
    n = (1 + 0.012 * noise(8, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
