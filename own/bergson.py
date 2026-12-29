"""To have sweetened water he must wait until the sugar has melted, and that time belongs to nobody's clock.
Watches race, fingers drum, the dog's tail is a fan; the sugar takes as long as it takes. Futurism, after
the dog of Giacomo Balla."""

import numpy as np

from artists import SNOW, Sheet, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

DARK, GOLD, WARM, COOL = col("#1c1a22"), col("#e2ae3a"), col("#e8dcc0"), col("#8fb0b5")
MELT = 12.2  # seconds
GLASS = 690 + 178j


def motion(rng):
    s, k = Scene(g=7.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.hero = s.node((-2.6, 0.9), 0.4, 2.0)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(1.3, 1.8) * rng.choice((-1, 1)), 0.9)
    s.leash = [
        s.node((-0.9 + 0.55 * i, -2.3 - 0.45 * np.sin(np.pi * i / 9)), 0.1, 0.1) for i in range(10)
    ]
    for i, q in enumerate(s.leash):
        if i in (0, 9):
            s.drive[q] = ((0.05, 0.06), (0.7 + 0.5 * (i > 0), 1.0), (0, i))
        else:
            s.vel[q] = (0, rng.uniform(1.8, 2.8) * np.sin(3 * np.pi * i / 9))
    for a, b in zip(s.leash, s.leash[1:]):
        s.edge(a, b, 26 * k, "leash")
    for x, long in ((0.75, 1.15), (3.9, 1.4)):
        top = s.node((x, 4.75), 0.1)
        s.drive[top] = _sway(rng, 0.16, 0.04, 0.5, 0.8)
        s.pendulum(top, long, rng.uniform(0.9, 1.25) * rng.choice((-1, 1)), (0.15, 0.32), 0)
    return s


def ground(st):
    r = np.random.default_rng(6)
    sh = Sheet(_byte(np.ones((W, W, 3)) * col("#c9b98f")))
    heart = GLASS + 120j
    inks = [
        col(c)
        for c in ("#d8c48c", "#c79a5a", "#a8b7a0", "#7f9ea6", "#e7d7a8", "#b67c55", "#9a8f9e")
    ]
    for k in range(20):  # planes of force around the glass
        a = 2 * np.pi * k / 20 + 0.1
        d = 0.10 + 0.05 * (k % 3)
        sh.fill(
            [heart, heart + 1500 * np.exp(1j * (a - d)), heart + 1500 * np.exp(1j * (a + d))],
            inks[k % 7],
            0.55,
        )
    for _ in range(2600):  # divided colour
        a, rad = r.uniform(0, 2 * np.pi), 90 + 1000 * np.sqrt(r.uniform())
        q = heart + rad * np.exp(1j * a)
        e = np.exp(1j * (a + np.pi / 2))
        sh.line([q - 15 * e, q + 15 * e], 6, inks[r.integers(7)] * r.uniform(0.9, 1.1), 0.75)
    table = [235j, W + 235j, W, 0]
    sh.fill(table, col("#7a3b2c"))
    for _ in range(620):
        q = r.uniform(0, W) + 1j * r.uniform(4, 228)
        sh.line(
            [q - 26, q + 26],
            7,
            (col("#8f4a35"), col("#66301f"), col("#a86447"), col("#5b3550"))[r.integers(4)],
            0.8,
        )
    sh.line([235j, W + 235j], 9, DARK)
    return sh.image


def _ghost(sh, draw, times, strength):
    """Several moments at once; the present one is firm."""
    for t, a in zip(times, strength):
        page = Sheet(sh.image)
        draw(page, t)
        old, new = sh.im[..., :3].astype(np.float32), page.im[..., :3].astype(np.float32)
        sh.im[..., :3] = np.clip(old + (new - old) * a + 0.5, 0, 255).astype(np.uint8)


def _dog(sh, t, joy):
    """A dachshund; every leg is a fan of legs."""
    hop = 60 * joy * abs(np.sin(7 * t))
    b = 905 + 96j + 1j * hop
    wag = 1.0 if joy else 0.75
    for j in range(9):  # the tail
        a = 1.25 + wag * np.sin(17 * (t - 0.018 * j)) * 0.75
        sh.tape(
            curve(
                [
                    b + 112 + 24j,
                    b + 112 + 24j + 62 * np.exp(1j * (a - 0.35)),
                    b + 112 + 24j + 118 * np.exp(1j * a),
                ],
                14,
            ),
            np.linspace(17, 4, 14),
            DARK,
            0.92 - 0.09 * j,
        )
    for x, ph in ((-74, 0), (-46, 1.7), (74, 0.9), (100, 2.6)):
        for j in range(8):
            a = -np.pi / 2 + (0.62 if joy else 0.34) * np.sin(15 * (t - 0.022 * j) + ph)
            q = b + x - 20j
            foot = q + 58 * np.exp(1j * a)
            sh.line([q, foot, foot - 15], 13, DARK, 0.85 - 0.09 * j)
    sh.fill(
        loop(
            [
                b - 112 + 22j,
                b - 60 + 40j,
                b + 60 + 38j,
                b + 128 + 22j,
                b + 120 - 26j,
                b + 40 - 34j,
                b - 60 - 32j,
                b - 110 - 16j,
            ],
            60,
        ),
        DARK,
    )
    for k in range(9):
        x = -86 + 22 * k
        sh.line([b + x + 24j, b + x + 16 + 26j], 5, col("#5b4a5a"))
    beg = 5 * np.sin(9 * t)
    h = b - 128 + 78j + 1j * beg
    sh.line([b - 96 + 10j, h + 8 - 8j], 46, DARK)
    sh.fill(
        loop(
            [
                h + 32 + 4j,
                h + 8 + 34j,
                h - 34 + 22j,
                h - 88 + 10j,
                h - 92 - 12j,
                h - 40 - 24j,
                h + 12 - 28j,
            ],
            50,
        ),
        DARK,
    )
    sh.dot(h - 90 + 3j, 10, col("#5b4a5a"))
    sh.dot(h - 26 + 10j, 9, SNOW)
    sh.dot(h - 30 + 11j, 5, DARK)
    ear = 0.35 * np.sin(12 * t) * (0.5 + joy)
    sh.fill(oval(h + 20 - 14j, 17, 40, ear), col("#5a3a2a"), 1, DARK, 4)
    tongue = curve([h - 66 - 16j, h - 74 - 34j + 1j * beg, h - 84 - 46j - 1j * beg], 10)
    sh.line(tongue, 12, col("#e2685c"))
    sh.line([h + 26 - 32j, h + 34 + 22j], 11, col("#c8392c"))
    return h


def _watch(sh, joints, up, k, t, a=1.0):
    q = joints[-1]
    sh.line(joints, 6, DARK, a)
    sh.dot(q, 54, GOLD, a, 1, 0, DARK, 6)
    sh.dot(q, 42, SNOW, a, 1, 0, DARK, 3)
    sh.dot(q + 60 * up, 9, GOLD, a, 1, 0, DARK, 4)
    for j in range(12):
        e = 1j * up * -1j * np.exp(1j * np.pi / 6 * j)
        sh.line([q + 33 * e, q + 39 * e], 4, DARK, a)


def _sugar(t):
    return float(np.clip(1 - (t / MELT), 0, 1)) ** 0.55


def _glass(sh, t):
    g = GLASS
    P = lambda x, y: g + x + 1j * y
    wide = lambda y: 78 + 22 * y / 330
    water = [
        P(-wide(12), 12),
        P(wide(12), 12),
        P(wide(262), 262 + 3 * np.sin(3 * t)),
        P(-wide(262), 262 - 3 * np.sin(3 * t)),
    ]
    sweet = 1 - _sugar(t)
    sh.fill(water, COOL * (1 - 0.35 * sweet) + GOLD * 0.35 * sweet + 0.10, 0.82)
    size = 62 * _sugar(t)
    r = np.random.default_rng(3)
    cube = P(4 * np.sin(1.1 * t), 18 + size)
    for k in range(26):  # what has already become sweet
        u = (0.10 * t * r.uniform(0.7, 1.3) + r.uniform()) % 1
        x = r.uniform(-60, 60)
        if t < MELT + 1.2:
            z = curve(
                [
                    cube + 0.5 * x,
                    cube + x + 1j * (40 + 60 * u),
                    P(x + 18 * np.sin(4 * u + k), 60 + 190 * u),
                ],
                14,
            )
            j = int(9 * u)
            sh.line(z[j : j + 5], 5, SNOW, 0.7 * (1 - u) + 0.1)
    if size > 5:
        e = size * np.exp(0.12j * np.sin(0.9 * t))
        round_ = 0.12 + 0.5 * sweet
        a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        p = 2 / (2 + 8 * (1 - round_) ** 2)
        z = np.sign(np.cos(a)) * abs(np.cos(a)) ** p + 1j * np.sign(np.sin(a)) * abs(np.sin(a)) ** p
        z = z * (1 + 0.05 * sweet * np.sin(7 * a))
        sh.fill(cube + e * z + 12 + 12j, col("#cfd6d2"), 1, DARK, 4)
        sh.fill(cube + e * z, SNOW, 1, DARK, 5)
        for k in range(12):
            sh.dot(cube + 0.72 * e * complex(*r.uniform(-1, 1, 2)), 3, col("#a9b6b4"))
    sh.line([P(-wide(330), 330), P(-wide(0), 0), P(wide(0), 0), P(wide(330), 330)], 9, DARK)
    sh.line(oval(P(0, 330), wide(330), 13, 0, True), 6, DARK)
    sh.line([P(-60, 40), P(-72, 300)], 7, SNOW, 0.8)
    spoon = [P(20, 60), P(128, 440)]
    sh.line(spoon, 13, DARK)
    sh.line(spoon, 7, SNOW)


def paint(sh, st, f, t):
    s = st.s
    joy = 1.0 if t > MELT + 0.15 else 0.0
    for k in range(16 if joy else 0):
        a = 2 * np.pi * k / 16 + 0.5 * t
        b = 250 + 40 * np.sin(11 * t + 2 * k)
        sh.line(GLASS + 170j + np.array([b, b + 260]) * np.exp(1j * a), 18, col("#ffe27a"))
    trail = [st.Z(st.node[s.hero, max(0, f - 5 * j)]) for j in (3, 2, 1, 0)]
    tone = lambda v: np.clip(np.round(np.clip(v, 0, 1) * 6) / 6 * (1.03, 0.98, 0.92), 0, 1)

    def him(page, j):
        c = trail[int(j)]
        nod = -0.10 + 0.05 * np.sin(5 * t - 0.7 * (3 - j))
        _sit(
            page,
            st,
            c,
            128,
            nod if not joy else 0.08 * np.sin(9 * t),
            t,
            1 - 0.75j,
            True,
            tone,
            1.1,
        )
        hat = c + 1j * (122 + (70 * abs(np.sin(6 * (t - MELT))) * joy))  # a bowler
        e = np.exp(1j * nod)
        sh_ = page
        sh_.fill(
            np.concatenate(
                [
                    curve(
                        [
                            hat - 92 * e,
                            hat - 84 * e + 86j * e,
                            hat + 104j * e,
                            hat + 84 * e + 86j * e,
                            hat + 92 * e,
                        ],
                        40,
                    ),
                    [hat],
                ]
            ),
            DARK,
        )
        sh_.line(curve([hat - 134 * e + 10j, hat - 4j, hat + 134 * e + 10j], 20), 20, DARK)
        sh_.line([hat - 88 * e + 16j, hat + 88 * e + 16j], 13, col("#6a2f3a"))

    _ghost(sh, him, (0, 1, 2, 3), (0.28, 0.36, 0.5, 1.0))
    # fingers that cannot wait
    palm = trail[-1] + 236 - 336j
    palm = 480 + 0.4 * (palm.real - 516) + 262j
    sh.line(curve([trail[-1] + 150 - 230j, palm - 90 + 16j, palm - 20 + 14j], 16), 62, DARK)
    skin = col("#e6b48f")
    sh.line([palm - 34 + 14j, palm - 26 + 13j], 58, SNOW)
    for g in range(4):
        for j in range(6, -1, -1):
            up = max(0.0, np.sin(13 * (t - 0.02 * j) - 0.9 * g)) * 40 * (1 - joy)
            y = 1j * (18 - 13 * g)
            sh.line(
                curve(
                    [
                        palm + y,
                        palm + 34 + y + 1j * (14 + 0.8 * up),
                        palm + 64 + 0.7 * y + 1j * (up - 14),
                    ],
                    9,
                ),
                15,
                skin * (1 - 0.05 * g),
                1.0 if j == 0 else 0.30,
            )
    sh.dot(palm, 29, skin)
    _glass(sh, t)
    # watches, each full of its own past
    for i, n in enumerate(st.pend):
        for back in (12, 9, 6, 3, 0):
            g = max(0, f - back)
            joints = st.Z(st.J[n][:, g])
            up = joints[-2] - joints[-1]
            _watch(
                sh,
                joints,
                up / (abs(up) + 1e-6),
                i,
                t,
                1.0 if back == 0 else 0.13 + 0.02 * (12 - back),
            )
        q = st.Z(st.J[n][-1, f])
        for j in range(9, -1, -1):  # and hands in a hurry
            a = np.pi / 2 - 7.0 * (1 + 0.35 * i) * (t - 0.02 * j)
            sh.line([q, q + 32 * np.exp(1j * a)], 5, DARK, 1.0 if j == 0 else 0.16)
        sh.line([q, q + 20 * np.exp(1j * (np.pi / 2 - 0.7 * t))], 7, DARK)
    # dog and leash
    page_h = _dog(sh, t, joy)
    for back in (6, 4, 2, 0):
        z = st.Z(st.node[s.leash, max(0, f - back)])
        z = (
            z
            + (page_h + 28 - 26j - z[-1]) * np.linspace(0, 1, 10) ** 2
            + (palm - 30 - 6j - z[0]) * np.linspace(1, 0, 10) ** 2
        )
        z = curve(z, 50)
        sh.line(z, 6, col("#c8392c"), 1.0 if back == 0 else 0.28)
        for q in z[::4]:
            sh.ring(q, 5, 3, col("#c8392c"), 1.0 if back == 0 else 0.22)


def finish():
    n = 1 + 0.045 * noise(8, 1.4)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * n)
