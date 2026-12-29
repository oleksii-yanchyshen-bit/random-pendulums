"""He learned philosophy in a prison cell: a book bends the bars, and its letters leave as birds.
Whatever we use to remember is a poison and a remedy, so the bottle shows a skull or a heart. Stencils
on concrete, painted over and sprayed again for every picture, and the wall remembers them all."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _blur, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

BLACK, WHITE, RED = col("#191a1c"), col("#eceae4"), col("#d3202b")
HOLD = 3  # eight stencils a second


def motion(rng):
    s, k = Scene(g=8.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.bars = []
    for x, bow in ((-1.0, -0.35), (0.35, -1.0), (1.85, 1.0), (3.2, 0.35)):
        ends = [s.node((x, y), 0.1) for y in (0.7, 4.8)]
        for q in ends:
            s.drive[q] = ((0, 0), (1, 1), (0, 0))
        bar = [ends[0]]
        for u in np.linspace(0, 1, 9)[1:-1]:
            q = s.node((x + bow * np.sin(np.pi * u), 0.7 + 4.1 * u), 0.1, 0.12)
            _home(s, q, 1.6)
            s.vel[q] = (rng.choice((-1, 1)) * 2.6 * np.sin(np.pi * u * rng.integers(1, 3)), 0)
            bar.append(q)
        bar.append(ends[1])
        for a, b in zip(bar, bar[1:]):
            s.edge(a, b, 70 * k, "bar")
        s.bars.append(bar)
    s.edge(s.bars[1][4], s.bars[0][4], 6, "coil")  # what keeps the gap open
    s.edge(s.bars[2][4], s.bars[3][4], 6, "coil")
    s.hero = s.node((-2.2, -1.3), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(1.2, 1.8) * rng.choice((-1, 1)), 0.8)
    for x in (2.1, 4.3):
        top = s.node((x, -0.9), 0.1)
        s.drive[top] = ((0.10, 0.05), (0.4, 0.3), (0, 1))
        s.pendulum(top, 0.95, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.16, 0.3), 0)
    return s


def ground(st):
    x, y = _COLS, W - _ROWS
    im = (
        col("#a5a39c")
        * (1 + 0.035 * noise(3, 0.8) + 0.04 * noise(4, 6) + 0.07 * noise(5, 70))[..., None]
    )
    for v in (x - 70, x - 610 + 4 * np.sin(y / 60), y - 555):  # joints of the slabs
        im = (
            im
            * (1 - 0.40 * np.exp(-((v / 3.0) ** 2)) + 0.10 * np.exp(-(((v - 6) / 3.0) ** 2)))[
                ..., None
            ]
        )
    streak = np.clip(noise(6, 1)[:1].repeat(W, 0) + 0.0, -1, 1)
    im = im * (1 + 0.02 * streak * np.clip((_ROWS - 200) / 800, 0, 1))[..., None]
    sh = Sheet(_byte(im))
    for q in (150 + 905j, 150 + 420j, 700 + 60j, 1010 + 60j):  # holes left by the formwork
        sh.volume(oval(q, 13, 13), col("#6a6862"), 0.6)
        sh.dot(q - 2 + 2j, 8, col("#35342f"))
    win = [360 + 600j, 935 + 600j, 935 + 1035j, 360 + 1035j]
    sh.glow(np.array(win) - 10j, col("#3a3934"), 14, 0.6)
    sh.fill(win, col("#5c5a54"))
    hole = [384 + 632j, 911 + 632j, 911 + 1014j, 384 + 1014j]
    sky = np.stack(
        [np.interp(y, (632, 1014), c) for c in ((0.72, 0.26), (0.87, 0.58), (0.94, 0.86))], -1
    )
    cloud = np.clip(0.7 * noise(12, 22, 60) + 0.12 * noise(13, 5) - 0.35, 0, 1)[..., None]
    sh.texture(hole, sky + (0.98 - sky) * cloud)
    for k in range(50):  # five years, scratched into the wall
        i, j = k % 5, k // 5
        q = (46 if j < 5 else 192) + 23 * i + 1j * (840 - 58 * (j % 5))
        a, b = (q, q + 3 + 38j) if i < 4 else (q - 100 + 6j, q - 8 + 32j)
        sh.line([a + 2 - 2j, b + 2 - 2j], 4, col("#77756e"))
        sh.line([a, b], 3.5, col("#d8d6ce"))
    r = np.random.default_rng(9)
    speck = noise(20, 0.9)
    st.speck = np.clip(0.5 + 0.9 * speck, 0, 1).astype(np.float32)
    st.pit = np.clip(
        1.02 - 0.55 * np.clip(noise(21, 1.1) - 1.2, 0, 1) + 0.05 * noise(4, 6), 0, 1
    ).astype(np.float32)
    st.drips = [(r.uniform(0.02, 0.98), r.uniform(30, 120), r.uniform(3, 5)) for _ in range(9)]
    return sh.image


def _spray(st, im, cover, c, halo=0.45):
    """Paint through a stencil: crisp, but a little of it always gets out."""
    fog = _blur(cover, 9)
    a = np.clip(np.maximum(cover * st.pit, halo * fog * (fog > 0.02) * st.speck), 0, 1)[..., None]
    return im + (c - im) * a


def _bird(q, h, flap, rot):
    e = h * np.exp(1j * rot)
    P = lambda x, y: q + e * (x + 1j * y)
    y = 0.75 * np.sin(flap)
    return [
        P(1.0, 0.05),
        P(0.55, 0.18),
        P(0.25, 0.10),
        P(-0.05, 0.25 + 0.6 * y),
        P(-0.35, 0.30 + 1.3 * y),
        P(-0.15, 0.05),
        P(-1.0, 0.1),
        P(-0.75, -0.08),
        P(-0.2, -0.18),
        P(0.5, -0.12),
    ]


def paint(sh, st, f, t):
    s = st.s
    f -= f % HOLD
    t = f / 24
    im = sh.im[..., :3].astype(np.float32) / 255
    layer = {k: Sheet(0) for k in ("black", "white", "red")}
    draw = lambda k: layer[k]
    one, none = np.ones(3), np.zeros(3)

    def put(name, z):
        """A cut-out in one colour; it is masked in the others."""
        for k in layer:
            draw(k).fill(z, one if k == name else none)

    # grey blotches where the last pictures were painted over
    old = Sheet(0)
    for g in range(max(0, f - 60), f, 6):
        q = st.Z(st.node[s.hero, g]) + 20j
        old.fill(oval(q, 178, 215), one * 0.9)
        for n in st.pend:
            old.fill(oval(st.Z(st.J[n][-1, g]), 92, 92), one * 0.9)
    wash = _blur(old.image[..., 0].astype(np.float32) / 255, 3) * np.clip(
        0.62 + 0.25 * st.speck, 0, 1
    )
    im = im + (col("#bdbbb4") - im) * wash[..., None]
    way = curve([430 + 330j, 545 + 470j, 610 + 640j, 680 + 820j, 800 + 980j, 1040 + 1130j], 100)
    for k, ch in enumerate("ποιητέχνηγράμμαφάρμακονμνήμη"):
        u = (k / 28 + t / 8.0) % 1
        i = int(99 * u)
        q = way[i] + 62 * np.sin(2.3 * k + 1.4 * t) * u**0.7 * (1 - 1j) + 20j
        ink = "red" if k % 4 == 0 else "black"
        if u < 0.40:
            for name in layer:
                draw(name).text(
                    ch,
                    q,
                    40 + 40 * u,
                    one if name == ink else none,
                    1,
                    0.4 * np.sin(1.7 * k + 2 * t),
                    "DejaVu Serif",
                )
        else:
            put("red" if k % 4 == 0 else "black", loop(_bird(q, 26 + 22 * u, 9 * t + k, 0.55), 50))
    # the figure: a white coat of paint, then the black stencil
    c = st.Z(st.node[s.hero, f])
    turn = _tilt(st, s.hero, f)
    plate = Sheet(0)
    plate.im[..., 1] = 255
    _sit(
        plate,
        st,
        c + 70j,
        150,
        turn,
        t,
        0.4 * st.look(st.node[s.hero, f], f) + 0.3j,
        True,
        lambda v: np.ones(3) * float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15))),
        1.5,
    )
    raw = plate.im[..., :3].astype(np.float32) / 255
    body = np.clip(1 - 1.5 * np.clip(raw[..., 1] - raw[..., 0], 0, 1), 0, 1)
    grey = raw[..., 0]
    side = 0.10 * np.clip((_COLS - c.real) / 150, -1, 1)  # light from the window
    dark = np.clip((0.50 - _blur(grey, 1.0) - side) * 9 + 0.5, 0, 1) * body
    q = c - 150j
    flap = 0.12 * np.sin(2.3 * t)
    for m in (-1, 1):  # the open book, red
        cover = [
            q + v
            for v in (-46j, m * 222 + 1j * (8 + 60 * flap), m * 222 + 1j * (168 + 60 * flap), 112j)
        ]
        put("red", cover)
        page = np.concatenate(
            [
                curve([q - 24j, q + m * 80 + 6j, q + m * 206 + 1j * (24 + 60 * flap)], 14),
                curve([q + m * 206 + 1j * (164 + 60 * flap), q + m * 80 + 150j, q + 124j], 14),
            ]
        )
        put("white", page)
        for j in range(5):
            y = 20 + 24 * j
            put_line = curve(
                [
                    q + m * 26 + 1j * y,
                    q + m * 90 + 1j * (y + 13),
                    q + m * (190 - 40 * (j == 0)) + 1j * (y + 18),
                ],
                12,
            )
            for name in layer:
                draw(name).line(put_line, 8, one if name == "black" else none)
        put("black", oval(q + m * 222 + 1j * (62 + 60 * flap), 27, 40, -0.3 * m))
        put("white", oval(q + m * 222 + 1j * (62 + 60 * flap), 18, 31, -0.3 * m))
        for j in range(3):  # fingers
            y = q + m * 222 + 1j * (48 + 14 * j + 60 * flap)
            for name in layer:
                draw(name).line([y - 16 * m, y + 3 * m + 2j], 4.5, one if name == "black" else none)
    for joints, up, k in bobs(st, f):
        for name in layer:
            draw(name).line(joints, 7, one if name == "black" else none)
        z = joints[-1]
        X = lambda x, y: z + 84 * up * (y - 1j * x)
        if k:  # it remembers, so that nobody has to
            put("black", [X(-0.62, -1.1), X(0.62, -1.1), X(0.62, 1.1), X(-0.62, 1.1)])
            put("white", [X(-0.5, -0.85), X(0.5, -0.85), X(0.5, 0.9), X(-0.5, 0.9)])
            for j in range(5):
                y = (0.35 * j + 0.5 * t) % 1.6 - 0.75
                w = 0.76 * (0.5 + 0.5 * ((j * 7) % 5) / 4)
                put(
                    "red" if j % 2 else "black",
                    [X(-0.38, y), X(-0.38 + w, y), X(-0.38 + w, y + 0.13), X(-0.38, y + 0.13)],
                )
            continue
        side_ = np.cos(1.7 * t)
        w = max(0.1, abs(side_))
        P = lambda x, y: X(x * w, y)
        put(
            "red" if side_ > 0 else "black",
            [
                X(*p)
                for p in (
                    (-0.62, -1.0),
                    (0.62, -1.0),
                    (0.62, 0.35),
                    (0.24, 0.62),
                    (0.24, 1.2),
                    (-0.24, 1.2),
                    (-0.24, 0.62),
                    (-0.62, 0.35),
                )
            ],
        )
        put("white", [P(-0.5, -0.8), P(0.5, -0.8), P(0.5, 0.22), P(-0.5, 0.22)])
        if side_ > 0:
            put(
                "red",
                loop(
                    [
                        P(0, -0.62),
                        P(0.36, -0.2),
                        P(0.3, 0.08),
                        P(0.1, 0.08),
                        P(0, -0.08),
                        P(-0.1, 0.08),
                        P(-0.3, 0.08),
                        P(-0.36, -0.2),
                    ],
                    50,
                ),
            )
        else:
            put(
                "black",
                loop(
                    [
                        P(-0.3, -0.12),
                        P(-0.2, 0.12),
                        P(0.2, 0.12),
                        P(0.3, -0.12),
                        P(0.16, -0.38),
                        P(-0.16, -0.38),
                    ],
                    40,
                ),
            )
            put("black", [P(-0.16, -0.32), P(0.16, -0.32), P(0.14, -0.6), P(-0.14, -0.6)])
            for m in (-1, 1):
                put("white", oval(P(0.13 * m, -0.14), 9 * w + 1, 9))
    masks = {k: v.image[..., 0].astype(np.float32) / 255 for k, v in layer.items()}
    anything = np.maximum(np.maximum(masks["black"], masks["white"]), masks["red"])
    masks["white"] = np.maximum(masks["white"], body * (1 - anything))
    masks["black"] = np.maximum(masks["black"], dark * (1 - anything))
    im = _spray(st, im, masks["white"], WHITE, 0.30)
    run = Sheet(0)
    for u, long, wide in st.drips:  # too much paint runs down
        x = q.real + 440 * (u - 0.5)
        y = q.imag - 20 + abs(u - 0.5) * 60
        run.line([x + 1j * y, x + 1j * (y - long * (0.8 + 0.2 * np.sin(t + 9 * u)))], wide, one)
    im = _spray(st, im, run.image[..., 0].astype(np.float32) / 255, RED, 0)
    im = _spray(st, im, masks["red"], RED)
    im = _spray(st, im, masks["black"], BLACK)
    sh.im[..., :3] = _byte(im)
    rust, steel = col("#6b3a22"), col("#4a4a4c")
    for a, b, _ in springs(st, f, "coil"):  # the bars are the only real thing here
        sh.line(helix(a, b, 5, 15), 9, col("#2b2624"))
        sh.line(helix(a, b, 5, 15), 4, col("#b9bcc0"))
    for bar in s.bars:
        z = curve(st.Z(st.node[bar, f]), 40)
        sh.line(z + 9 - 9j, 24, np.zeros(3), 0.25)
        for w, d, ink in (
            (27, 0, rust * 0.45),
            (21, -2, steel),
            (11, -4, col("#8b8d90")),
            (4, -6, SNOW),
        ):
            sh.line(z + d, w, ink)
        for k in range(3, 40, 5):
            sh.line(z[k : k + 3] + 5, 6, rust, 0.8)
