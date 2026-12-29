"""Carol singers. The goat dies and jumps up again, as it does at every door; Death with a scythe, the Devil, the
Bear, King Herod and the musicians dance round the star, hold one another by springy ribbons, and
each arm and leg is a double pendulum. Painted from behind on glass, as in the Carpathians."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from festive.base import dice_of, ease, motion  # noqa: F401
from oscillators import dangle, network
from painting import W, col

INK, MILK, RED, GOLD = col("#17120f"), col("#f6ecd2"), col("#c5281f"), col("#eba92a")
GREEN, BLUE, BROWN, SKIN = col("#2c7a45"), col("#28559a"), col("#7a4524"), col("#efbd93")
KIND = ("goat", "death", "drum", "bear", "herod", "devil", "fiddle", "angel")
PLACE = np.array(
    [265 + 660j, 190 + 330j, 400 + 215j, 680 + 215j, 900 + 330j, 890 + 660j, 700 + 420j, 380 + 420j]
)
N = len(PLACE)
STAR = 540 + 760j
BIG = 1.08


def ground(st):
    T, dice = st.T, dice_of(st)
    ring = [0, 1, 2, 3, 4, 5, 6, 7]
    edges = [(ring[i], ring[(i + 1) % N]) for i in range(N)]
    beat = 2 * np.pi * 1.9
    phase = dice.uniform(0, 1.2, N)

    def force(t, z, v):
        F = 15 * (PLACE - z)
        F += 1500j * np.maximum(np.sin(beat * t + phase * 2), 0) ** 3 - 560j
        F += 300 * np.sin(1.3 * t + phase * 5) + 210j * np.cos(1.05 * t + phase * 5)
        return F

    v = 190 * np.exp(1j * dice.uniform(0, 6.28, N))
    st.z = network(T, PLACE, edges, 8.0, None, 1.0, v, 0.0, 1.3, force=force, steps=20)
    t = np.arange(T) / 24
    st.lean = 0.24 * np.sin(beat / 2 * t[:, None] + dice.uniform(0, 6, N)) + 0.10 * np.sin(
        2.3 * t[:, None] + phase * 4
    )
    st.dead = 1.55 * (ease((t - 5.4) / 0.6) - ease((t - 8.2) / 0.35))  # the goat
    st.lean[:, 0] = st.lean[:, 0] * (1 - st.dead / 1.55) + st.dead
    turn = np.exp(1j * st.lean)
    st.roots = (-38 + 34j, 38 + 34j, -20 - 52j, 20 - 52j)
    hook = np.concatenate([st.z + BIG * turn * r for r in st.roots], 1)
    b = np.stack([dice.uniform(-2.4, 2.4, 4 * N), dice.uniform(-2.8, 2.8, 4 * N)])
    kick = 13 * np.sin(
        beat * t[:, None] / 2 + np.repeat([0, np.pi, np.pi, 0], N)[None] + np.tile(phase, 4)[None]
    )
    st.limb = dangle(
        hook, b, (58, 55), dice.uniform(-5, 5, b.shape), g=8.0, drag=0.06, px=90, extra=kick
    )
    # the star: sixteen rays, and a tassel swings on every second one
    a = 0.55 * t + 0.5 * np.sin(0.8 * t)
    st.spin = a
    tips = STAR + (196 + 13 * np.sin(5 * t[:, None] + np.arange(8))) * np.exp(
        1j * (a[:, None] + np.arange(8) * np.pi / 4)
    )
    b = np.stack([dice.uniform(-2, 2, 8), dice.uniform(-2.4, 2.4, 8)])
    st.tassel = dangle(tips, b, (36, 34), dice.uniform(-3, 3, b.shape), g=8.0, drag=0.03, px=70)
    top = np.repeat(
        (np.linspace(70, 1010, 19) + 1000j + 12j * np.cos(np.arange(19) * np.pi))[None], T, 0
    )
    b = np.stack([dice.uniform(-1.6, 1.6, 19), dice.uniform(-2, 2, 19)])
    st.bell = dangle(
        top,
        b,
        (34, 30),
        dice.uniform(-4, 4, b.shape),
        g=8.0,
        drag=0.006,
        px=60,
        extra=2.2 * np.sin(4.1 * t)[:, None],
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * MILK))
    old = np.random.default_rng(5)
    for k in range(60):  # little flowers fill what is empty
        q = old.uniform(70, 1010) + 1j * old.uniform(80, 960)
        c = (RED, GREEN, BLUE, GOLD)[k % 4]
        for m in range(5):
            sh.dot(q + 11 * np.exp(1j * (m * 1.2566 + k)), 7, c, 0.75)
        sh.dot(q, 5, INK, 0.8)
    for a in range(4):  # a frame of leaves and tulips
        e = 1j**a
        P = lambda z: 540 + 540j + e * (np.asarray(z) - 540 - 540j)
        sh.fill(P([0, W, W - 52 + 52j, 52 + 52j]), GREEN)
        sh.line(P([52 + 52j, W - 52 + 52j]), 9, INK)
        for x in range(78, W - 60, 66):
            sh.fill(
                P(loop([x - 24 + 24j, x + 46j, x + 24 + 24j, x + 5j], 24)),
                GOLD if (x // 66) % 2 else RED,
                1,
                INK,
                5,
            )
            sh.dot(P(x + 24j), 7, MILK)
    return sh.image


def _star(sh, st, f, t):
    a = st.spin[f]
    for i in range(8):
        z = st.tassel[:, f, i]
        sh.line(z, 9, INK), sh.line(z, 4, GOLD)
        d = (z[2] - z[1]) / max(abs(z[2] - z[1]), 1e-6)
        for m in (-0.5, -0.2, 0.2, 0.5):
            sh.line([z[2], z[2] + 38 * d * np.exp(1j * m)], 7, (RED, BLUE)[i % 2])
        sh.dot(z[2], 12, GOLD, 1, 1, 0, INK, 5)
    for k, (long, wide, shades) in enumerate(
        ((150, 0.20, (BLUE, GREEN)), (196, 0.24, (RED, GOLD)))
    ):
        for i in range(8):
            r = long + (13 * np.sin(5 * t + i) if k else 9 * np.sin(6 * t + 2 * i))
            e = np.exp(1j * (a + i * np.pi / 4 + (0 if k else np.pi / 8)))
            sh.fill(
                [
                    STAR + 78 * e * np.exp(-1j * wide * 1.5),
                    STAR + r * e,
                    STAR + 78 * e * np.exp(1j * wide * 1.5),
                ],
                shades[i % 2],
                1,
                INK,
                7,
            )
    sh.dot(STAR, 88, GOLD, 1, 1, 0, INK, 9)
    sh.dot(STAR, 70, BLUE, 1, 1, 0, INK, 6)
    for m in (-1, 1):  # a face of its own, cheeks and all
        sh.dot(STAR + 25 * m + 12j, 13, MILK, 1, 1, 0, INK, 5)
        sh.dot(STAR + 25 * m + 12j + 4 * np.exp(1j * (2 * t)), 6, INK)
        sh.dot(STAR + 38 * m - 14j, 11, RED, 0.8)
    sh.fill(oval(STAR - 27j, 17, 8 + 8 * abs(np.sin(6 * t))), RED, 1, INK, 5)


def _face(sh, P, k, t, skin, beard=None):
    sh.fill(
        loop(P(-36 + 96j, -34 + 62j, 0 + 44j, 34 + 62j, 36 + 96j, 0 + 128j), 50), skin, 1, INK, 6
    )
    for m in (-1, 1):
        sh.dot(P(14 * m + 94j)[0], 9, MILK, 1, 1, 0, INK, 4), sh.dot(
            P(14 * m + 2 * np.sin(2 * t + k) + 94j)[0], 4, INK
        )
        sh.line(curve(P(6 * m + 108j, 15 * m + 113j, 25 * m + 107j), 8), 5, INK)
        sh.dot(P(23 * m + 78j)[0], 7, RED, 0.6)
    if beard is not None:
        sh.fill(
            loop(P(-35 + 80j, -26 + 38j, 0 + 20j, 26 + 38j, 35 + 80j, 0 + 70j), 40),
            beard,
            1,
            INK,
            5,
        )
    sh.line(P(0 + 92j, 6 + 80j, -3 + 79j), 5, INK)
    sh.fill(oval(P(66j)[0], 11, 4 + 7 * abs(np.sin(6 * t + k))), RED, 1, INK, 4)  # singing


def _one(sh, st, f, t, k):
    kind = KIND[k]
    q, e = st.z[f, k], BIG * np.exp(1j * st.lean[f, k])
    P = lambda *v: q + e * np.array(v, complex)
    coat = dict(
        goat=MILK, death=MILK, drum=BLUE, bear=BROWN, herod=RED, devil=INK, fiddle=GREEN, angel=MILK
    )[kind]
    line = GOLD if kind == "devil" else INK
    leg = dict(
        goat=BROWN, death=INK, drum=RED, bear=BROWN, herod=GOLD, devil=INK, fiddle=RED, angel=BLUE
    )[kind]
    j = st.limb[:, f]
    if kind == "angel":
        flap = 0.35 * np.sin(8 * t)
        for m in (-1, 1):
            d = m * np.exp(1j * m * flap)
            sh.fill(
                P(*loop([30j, 60 * d + 92j, 128 * d + 66j, 104 * d + 10j, 60 * d - 10j], 40)),
                GOLD,
                1,
                INK,
                7,
            )
            for u in (0.4, 0.65, 0.88):
                sh.line(P(128 * u * d + (66 - 40 * (1 - u)) * 1j, 104 * u * d + 8j), 5, INK)
    for i in (2, 3, 0, 1):
        z = j[:, i * N + k]
        c = leg if i > 1 else coat
        w = curve(z, 16)
        sh.line(w, 33, INK if line is INK else GOLD), sh.line(w, 21, c)
        d = z[2] - z[1]
        d = d / max(abs(d), 1e-6)
        if i > 1:
            s = 1 if i == 3 else -1
            sh.fill(
                loop(
                    [
                        z[2] - 12 * s,
                        z[2] + 18j,
                        z[2] + 34 * s + 3j,
                        z[2] + 32 * s - 13j,
                        z[2] - 10 * s - 14j,
                    ],
                    30,
                ),
                BROWN if kind != "bear" else INK,
                1,
                INK,
                5,
            )
        else:
            sh.dot(
                z[2], 14, dict(bear=BROWN, devil=RED, death=MILK).get(kind, SKIN), 1, 1, 0, INK, 5
            )
    # long coats, embroidered down the middle
    sh.fill(
        loop(
            P(-40 + 50j, 0 + 60j, 40 + 50j, 42 - 10j, 58 - 74j, 0 - 84j, -58 - 74j, -42 - 10j), 70
        ),
        coat,
        1,
        line,
        8,
    )
    if kind == "death":
        for y in (34, 14, -6):
            sh.line(curve(P(-26 + 1j * y, 1j * (y - 8), 26 + 1j * y), 12), 7, INK)
        sh.line(P(48j, -44j), 7, INK)
    elif kind in ("bear", "goat"):
        for y in range(-60, 44, 21):
            for x in (-26, 0, 26):
                sh.line(P(x - 6 + 1j * y, x + 1j * (y - 9), x + 7 + 1j * y), 5, INK)
    else:
        trim = GOLD if kind != "herod" else MILK
        sh.line(P(50j, -78j), 19, trim)
        for y in range(-68, 46, 20):
            sh.dot(P(1j * y)[0], 6, RED if kind != "devil" else INK)
        sh.line(curve(P(-40 - 8j, -13j, 40 - 8j), 12), 13, RED if coat is not RED else GOLD)
    if kind == "goat":
        snap = 13 * abs(np.sin(7 * t)) * (st.dead[f] < 0.5)
        sh.fill(P(-26 + 56j, -30 + 118j, 0 + 142j, 28 + 116j, 24 + 56j), MILK, 1, INK, 7)
        sh.fill(P(6 + 106j, 84 + 84j, 82 + 70j, 10 + 76j), MILK, 1, INK, 6)
        sh.fill(P(6 + 74j, 76 + 1j * (64 - snap), 70 + 1j * (52 - snap), 8 + 58j), RED, 1, INK, 6)
        for m in (-1, 1):
            sh.line(
                curve(P(10 * m + 134j, 34 * m + 178j, 76 * m + 184j, 84 * m + 158j), 18), 19, INK
            )
            sh.line(
                curve(P(10 * m + 134j, 34 * m + 178j, 76 * m + 184j, 84 * m + 158j), 18), 9, GOLD
            )
        z = P(6 + 112j)[0]
        if st.dead[f] > 0.7:
            for a in (0.8, 2.4):
                sh.line([z - 11 * np.exp(1j * a), z + 11 * np.exp(1j * a)], 6, INK)
        else:
            sh.dot(z, 11, GOLD, 1, 1, 0, INK, 5), sh.dot(z + 2, 5, INK)
        for i in range(4):
            sh.line(
                curve(
                    P(
                        30 + 6 * i + 50j,
                        34 + 6 * i + 30j,
                        28 + 8 * i + (10 + 8 * np.sin(6 * t + i)) * 1j,
                    ),
                    8,
                ),
                6,
                (RED, BLUE, GREEN, GOLD)[i],
            )
    elif kind == "death":
        sh.fill(
            loop(P(-34 + 100j, -20 + 62j, -14 + 44j, 14 + 44j, 20 + 62j, 34 + 100j, 0 + 134j), 50),
            MILK,
            1,
            INK,
            7,
        )
        for m in (-1, 1):
            sh.dot(P(14 * m + 94j)[0], 12, INK), sh.dot(P(14 * m + 94j)[0], 4, RED)
        for x in (-8, 0, 8):
            sh.line(P(x + 62j, x + 48j), 4, INK)
        sh.fill(P(-6 + 78j, 6 + 78j, 84j), INK)
        hand = j[2, 0 * N + k]
        d = np.exp(1j * (np.pi / 2 + st.lean[f, k] + 0.25 * np.sin(3 * t)))
        sh.line([hand - 90 * d, hand + 120 * d], 15, INK), sh.line(
            [hand - 88 * d, hand + 118 * d], 7, BROWN
        )
        tip = hand + 118 * d
        sh.fill(
            curve(
                [
                    tip,
                    tip + 50j * d + 20 * d,
                    tip + 112j * d - 30 * d,
                    tip + 56j * d - 4 * d,
                    tip - 16 * d,
                ],
                30,
            ),
            col("#b9c6cc"),
            1,
            INK,
            6,
        )
        sh.fill(loop(P(-40 + 96j, -34 + 140j, 34 + 140j, 40 + 96j, 0 + 118j), 40), RED, 1, INK, 6)
    elif kind == "bear":
        for m in (-1, 1):
            sh.dot(P(34 * m + 126j)[0], 17, BROWN, 1, 1, 0, INK, 6)
        sh.dot(P(94j)[0], 48, BROWN, 1, 1, 0, INK, 7)
        sh.fill(oval(P(78j)[0], 24, 18), MILK, 1, INK, 5), sh.dot(P(86j)[0], 9, INK)
        for m in (-1, 1):
            sh.dot(P(18 * m + 106j)[0], 8, MILK, 1, 1, 0, INK, 4), sh.dot(
                P(18 * m + 106j)[0], 4, INK
            )
        sh.line(curve(P(-12 + 72j, 0 + 66j, 12 + 72j), 8), 5, INK)
        sh.line(curve(P(-40 + 52j, 44j, 40 + 52j), 12), 13, RED)
    elif kind == "devil":
        w = (
            P(-20 - 60j)[0]
            + np.linspace(0, 1, 24) * (-90 - 30j)
            + 26j * np.sin(np.linspace(0, 7, 24) - 6 * t) * np.linspace(0, 1, 24)
        )
        sh.line(w, 13, INK), sh.fill([w[-1] - 26, w[-1] + 18j, w[-1] - 18j], RED, 1, INK, 5)
        for m in (-1, 1):
            sh.line(curve(P(18 * m + 118j, 34 * m + 144j, 26 * m + 170j), 12), 15, INK), sh.line(
                curve(P(18 * m + 118j, 34 * m + 144j, 26 * m + 170j), 12), 7, GOLD
            )
        sh.fill(
            loop(P(-34 + 96j, -32 + 66j, 0 + 46j, 32 + 66j, 34 + 96j, 0 + 128j), 50),
            INK,
            1,
            GOLD,
            5,
        )
        for m in (-1, 1):
            sh.dot(P(14 * m + 96j)[0], 10, GOLD), sh.dot(P(14 * m + 96j)[0], 4, INK)
        sh.fill(oval(P(80j)[0], 14, 10), RED), sh.dot(P(-5 + 80j)[0], 3, INK), sh.dot(
            P(5 + 80j)[0], 3, INK
        )
        tongue = curve(P(62j, 6 + 46j, (10 + 9 * np.sin(9 * t)) + 26j), 10)
        sh.line(tongue, 11, RED)
    else:
        _face(sh, P, k, t, SKIN, dict(herod=INK, drum=None, fiddle=BROWN).get(kind))
        if kind == "herod":
            sh.fill(
                P(-42 + 114j, -52 + 172j, -24 + 144j, 0 + 184j, 24 + 144j, 52 + 172j, 42 + 114j),
                GOLD,
                1,
                INK,
                7,
            )
            for x in (-26, 0, 26):
                sh.dot(P(x + 126j)[0], 7, (RED, BLUE)[x == 0])
        elif kind == "angel":
            sh.fill(
                loop(
                    P(-40 + 70j, -44 + 120j, 0 + 144j, 44 + 120j, 40 + 70j, 26 + 112j, -26 + 112j),
                    50,
                ),
                GOLD,
                1,
                INK,
                6,
            )
            sh.line(oval(P(166j)[0], 38, 12, st.lean[f, k], True), 9, GOLD)
        else:  # tall hats of lambskin
            sh.fill(
                loop(P(-42 + 108j, -36 + 168j, 0 + 180j, 36 + 168j, 42 + 108j, 0 + 116j), 50),
                INK if kind == "drum" else col("#8f8c88"),
                1,
                INK,
                6,
            )
        if kind == "drum":
            z = P(-14j)[0]
            sh.dot(z, 52, GOLD, 1, 1, 0, INK, 8), sh.dot(z, 40, MILK, 1, 1, 0, INK, 5)
            for m in range(6):
                sh.line(
                    [z + 42 * np.exp(1j * m * 1.047), z + 52 * np.exp(1j * (m * 1.047 + 0.3))],
                    5,
                    RED,
                )
        elif kind == "fiddle":
            a, b = P(-10 + 30j)[0], P(-104 + 58j)[0]
            sh.line([a, b], 13, INK)
            sh.fill(
                loop(
                    P(
                        20 + 40j,
                        -6 + 48j,
                        -26 + 34j,
                        -50 + 46j,
                        -58 + 22j,
                        -34 + 14j,
                        -14 + 8j,
                        14 + 12j,
                    ),
                    40,
                ),
                BROWN,
                1,
                INK,
                6,
            )
            s = 40 * np.sin(13 * t)
            sh.line(P(-30 + s * 0.4 + (74 + s) * 1j, -26 + s * 0.4 - (14 - s) * 1j), 6, INK)


def paint(sh, st, f, t):
    x = np.linspace(40, 1040, 60)
    sh.line(x + 1j * (1000 + 9 * np.cos((x - 70) / 52.2 * np.pi)), 9, INK)
    for i in range(st.bell.shape[2]):
        z = st.bell[:, f, i]
        d = (z[2] - z[1]) / max(abs(z[2] - z[1]), 1e-6)
        sh.line(z, 5, INK)
        sh.fill(
            z[2] + d * np.array([-6 - 10j, 18 - 14j, 28 - 23j, 28 + 23j, 18 + 14j, -6 + 10j]),
            (GOLD, RED, BLUE)[i % 3],
            1,
            INK,
            5,
        )
        sh.dot(z[2] + 34 * d, 6, INK)
    _star(sh, st, f, t)
    for i in range(N):  # ribbons
        a, b = st.limb[2, f, N + i], st.limb[2, f, (i + 1) % N]
        if abs(a - b) < 470:
            u = np.linspace(0, 1, 40)
            n = 1j * (b - a) / max(abs(b - a), 1)
            z = (
                a
                + (b - a) * u
                - 60j * u * (1 - u)
                + 15 * n * np.sin(9 * u * np.pi + 5 * t) * np.sin(np.pi * u)
            )
            sh.line(z, 15, INK), sh.line(z, 8, (RED, BLUE, GOLD, GREEN)[i % 4])
    for k in np.argsort(-st.z[f].imag):
        _one(sh, st, f, t, int(k))


def finish():
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    brush = 1 + 0.025 * noise(4, 3.5) + 0.03 * noise(5, 60) + 0.025 * noise(6, 1.0)
    shine = 0.10 * np.exp(-(((x + 0.8 * y - 620) / 46) ** 2)) + 0.07 * np.exp(
        -(((x + 0.8 * y - 740) / 22) ** 2)
    )
    brush, shine = brush.astype(np.float32)[..., None], shine.astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * brush + shine, 0, 1))
