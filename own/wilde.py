"""Wilde comes to the ball as Lord Goring does in the third act of An Ideal Husband: a silk hat, an Inverness cape, white gloves, a flower
in the buttonhole and a Louis Seize cane. The ladies on both floors throw their fans at him. A fan is nine ribs on springs
that open and close in the air, and it falls as a sheet of paper does, chaotically; none of a hundred and twenty hits him, and
one he catches without looking. The cape is cloth of springs too. After Beardsley and the Yellow Book.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

YELLOW, INK, WHITE = col("#ecb92e"), col("#14110f"), col("#fbf5e4")
GREEN, TEAL, BRICK, ROSE, GOLD = (
    col("#4fae5a"),
    col("#1f6f6a"),
    col("#c8402c"),
    col("#e08f80"),
    col("#d99a2b"),
)
SKIN, HAIR, PALE = col("#f6dcc0"), col("#4a2a1c"), col("#fbf5e4")
SPEED = 130.0
ROWS, COLS = 9, 13  # of the cloth of his cape
FANS, RIBS = 120, 9
STEP = 230.0  # from one lady to the next
CATCH = 8.0
HERE = 500.0
HOLD = HERE + 232 + 668j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _ladies(st):
    """Two rows of them, each with two arms that are double pendulums."""
    T, dice = st.T, np.random.default_rng(st.s.seed + 1)
    t = np.arange(T) / 24
    n = int((SPEED * t[-1] + 2400) / STEP) + 2
    st.row = [STEP * np.arange(n) - 1100 + 110 * r for r in (0, 1)]
    st.scale = (0.80, 0.72)
    st.foot = (238j, 676j)
    st.bob = [5 * abs(np.sin(2.6 * t[:, None] + dice.uniform(0, 6, n))) for _ in (0, 1)]
    st.arms = []
    for r in (0, 1):
        x = 540 + (st.row[r][None] - st.cam[:, None]) * st.scale[r]
        q = x + st.foot[r] + 1j * (st.bob[r] + (192 if r == 0 else 92))
        hooks = np.concatenate([q - 24, q + 24], 1)
        push = 17 * np.sin(np.outer(t, dice.uniform(3.2, 5.2, 2 * n)) + dice.uniform(0, 6, 2 * n))
        out = np.repeat([-1.0, 1.0], n) * dice.uniform(1.4, 2.6, 2 * n)
        st.arms.append(
            dangle(
                hooks,
                np.stack([out, out]),
                (40, 38),
                dice.normal(0, 2, (2, 2 * n)),
                g=-2.5,
                drag=0.05,
                px=60,
                extra=push,
            )
        )


def _fans(st):
    """Falling plates: hard to push flat on, easy to push edge on, and so they swing, glide and tumble."""
    T, dice = st.T, np.random.default_rng(st.s.seed + 2)
    n = FANS
    late = 1.0 + 12.6 * np.sort(dice.random(n)) ** 0.72
    late[0] = CATCH - 1.35
    st.late = late
    st.front = dice.random(n) < 0.24
    st.front[0] = True
    st.land = np.where(st.front, dice.uniform(14, 84, n), dice.uniform(150, 226, n))
    st.depth = (640 - st.land) / 520
    st.size = np.where(st.front, 74, 58) * dice.uniform(0.9, 1.15, n)
    st.dye = dice.integers(0, 6, n)
    st.z = np.zeros((T, n), complex)
    st.turn = np.zeros((T, n))
    st.rib = np.zeros((T, n, RIBS))
    z, v = np.zeros(n, complex), np.zeros(n, complex)
    a, w = dice.uniform(0, 6.28, n), dice.uniform(-7, 7, n)
    rib = np.linspace(-0.12, 0.12, RIBS) * np.ones((n, 1))
    dr = np.zeros((n, RIBS))
    beat, phase = dice.uniform(5, 9, n), dice.uniform(0, 6.28, n)
    gone = np.zeros(n, bool)
    down = np.zeros(n, bool)
    h = 1 / 24 / 8
    for f in range(T):
        t = f / 24
        for k in np.flatnonzero(~gone & (late <= t)):
            r = int(k == 0 or dice.random() < 0.55)
            hand = st.arms[r][2, f]
            seen = np.flatnonzero((hand.real > (740 if k == 0 else 20)) & (hand.real < 1060))
            m = seen[dice.integers(len(seen))] if len(seen) else 0
            z[k] = hand[m]
            aim = HERE + 60 + dice.uniform(-400, 460) + 1j * dice.uniform(380, 900)
            u = dice.uniform(0.8, 1.2)
            v[k] = (aim - z[k]) / u + SPEED * st.depth[k] + 1j * (240 * u + 120)
            gone[k] = True
        fly = gone & ~down
        for _ in range(8):
            d = np.exp(1j * a)
            along, across = (v * d.conj()).real, (v * d.conj()).imag
            age = np.clip((t - late - 0.25) / 0.5, 0, 1)
            F = -480j - 0.5 * along * d - (0.5 + 1.7 * age) * across * 1j * d
            off = z - (HERE + 690j)  # nobody would dare
            F = F + np.where(st.front, 1, 0.0) * 2600 * off / np.maximum(abs(off), 1) * np.exp(
                -((abs(off) / 150) ** 2)
            )
            v = v + h * F * fly
            z = z + h * v * fly
            w = w + h * fly * (-1.1 * w - along * across / 2400 * age + 5 * np.cos(a) * age)
            a = a + h * w * fly
            gap = 0.03 + (0.215 + 0.085 * np.sin(beat * t + phase)) * age
            gap = np.where(down, 0.2, gap)
            e = np.diff(rib, axis=1) - gap[:, None]
            G = np.zeros_like(rib)
            G[:, :-1] += 420 * e
            G[:, 1:] -= 420 * e
            dr = dr + h * (G - 5 * dr - 0.25 * w[:, None] * (np.arange(RIBS) - 4) * age[:, None])
            rib = rib + h * dr
        now = fly & (z.imag < st.land)
        z = np.where(now, z.real + 1j * st.land, z)
        down = down | now
        z = z - np.where(gone, SPEED * st.pace[f] / 24 * st.depth, 0)  # we walk on
        st.z[f], st.turn[f], st.rib[f] = z, a, rib - rib.mean(1, keepdims=True)
    # one of them is meant for his hand
    a0, a1 = int(late[0] * 24) + 1, int(CATCH * 24)
    if a1 < T:
        u = np.linspace(0, 1, a1 - a0 + 1)
        p, q = st.z[a0, 0], HOLD
        st.z[a0 : a1 + 1, 0] = p + (q - p) * u + 1j * 340 * u * (1 - u)
        st.turn[a0 : a1 + 1, 0] = np.linspace(9.2, np.pi / 2, len(u))
    st.gone = np.arange(T)[:, None] / 24 > late


def _cape(st):
    """Cloth of springs behind him, and two sides of it which hang from his arms and rise with them."""
    T, dice = st.T, np.random.default_rng(st.s.seed + 3)
    t = np.arange(T) / 24
    i, j = np.meshgrid(np.arange(ROWS), np.linspace(-1, 1, COLS), indexing="ij")
    z = j * (88 + 19 * i) + 1j * (196 - 47 * i - 8 * j * j)
    n = np.arange(ROWS * COLS).reshape(ROWS, COLS)
    pairs = [
        (n[1:], n[:-1]),
        (n[:, 1:], n[:, :-1]),
        (n[1:, 1:], n[:-1, :-1]),
        (n[1:, :-1], n[:-1, 1:]),
    ]
    edges = np.concatenate([np.stack([a.ravel(), b.ravel()], 1) for a, b in pairs])
    x, y = j.ravel(), i.ravel()
    p = dice.uniform(0, 6.28, 3)

    def wind(s, z, v):
        gust = 1 + 0.45 * np.sin(1.3 * s + p[0]) + 0.3 * np.sin(2.9 * s + p[1])
        wave = np.sin(5.2 * s - 0.9 * y + 2.6 * x + p[2])
        return -620 * gust + 520 * wave * y / ROWS + 1j * (-760 + 330 * wave * np.cos(3 * x))

    st.cape = network(
        T, z.ravel(), edges, 900.0, drag=1.6, held=range(COLS), force=wind, steps=16
    ).reshape(T, ROWS, COLS)
    pose = [_pose(s) for s in t]
    hips = np.array([v[0] for v in pose])
    st.front_, st.cape2 = [], []
    for m, sg in ((7, 1), (8, -1)):
        a, e = (np.array([v[m][k] for v in pose]) for k in (0, 1))
        neck = hips + 26 * sg + 206j
        u = np.linspace(0, 1, 5)
        top = neck[:, None] + (62 * sg - 22j) * u
        st.front_.append(_cloth(top, 9, 40, 0.10 * sg, p[0] + m, 0.7))
        out = a + 26 * sg + 8j
        arm = [out + w * (e - a) + (-12 * sg + 12j) * w for w in (0.0, 0.24, 0.48, 0.72)]
        top = np.stack(
            [neck + w * (out - neck) + 10j * np.sin(np.pi * w) for w in (0, 0.25, 0.5, 0.75)] + arm,
            1,
        )
        st.cape2.append(_cloth(top, 6, 33, 0.34 * sg, p[1] + m, 0.8))


def _cloth(top, rows, step, flare, phase, light):
    """Cloth on springs, whose upper edge ``top`` (T, n) is carried about. (T, rows, n)"""
    T, n = top.shape
    down = step * np.arange(rows)[:, None]
    z = top[0] - 1j * down + flare * down * np.linspace(0, 1, n)
    v = np.zeros_like(z)
    x = np.linspace(0, 1, n)
    # as wide at the hem as the shoulder needs with the arm out
    wide = np.abs(np.diff(top, axis=1)).max(0) * (1 + 0.8 * np.linspace(0, 1, rows))[:, None]
    slant = np.hypot(step, 0.5 * (wide[1:] + wide[:-1]))
    out, h = np.zeros((T, rows, n), complex), 1 / 24 / 20
    for f in range(T):
        out[f] = z
        for i in range(20):
            s = (f + i / 20) / 24
            F = np.zeros_like(z)
            for a, b, l, k in (
                ((slice(1, None), slice(None)), (slice(None, -1), slice(None)), step, 2600),
                ((slice(None), slice(1, None)), (slice(None), slice(None, -1)), wide, 700),
                ((slice(1, None), slice(1, None)), (slice(None, -1), slice(None, -1)), slant, 120),
                ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None)), slant, 120),
            ):
                d = z[a] - z[b]
                m = np.maximum(abs(d), 1e-9)
                e = k * (m - l) * d / m
                F[a] -= e
                F[b] += e
            wave = np.sin(5.0 * s - 0.8 * np.arange(rows)[:, None] + 3 * x + phase)
            F += -900j + light * (-150 * (1 + 0.5 * np.sin(1.3 * s + phase)) + 260 * wave)
            v = (v + h * F) / (1 + 3.0 * h)
            z = z + h * v
            z[0] = top[f] + (top[min(f + 1, T - 1)] - top[f]) * i / 20
    return out


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    st.pace = np.ones(T)
    st.cam = SPEED * t
    _ladies(st)
    _fans(st)
    # chandeliers, all of cut glass
    st.lamps = np.arange(-2, 7) * 760.0 + 260
    st.drop = np.linspace(-150, 150, 17)
    x = 540 + (st.lamps[None] - st.cam[:, None]) * 0.66
    hook = (x[:, :, None] + st.drop + 1j * (946 + 26 * np.cos(st.drop / 62))).reshape(T, -1)
    n = hook.shape[1]
    st.glass = dangle(
        hook,
        dice.uniform(-0.5, 0.5, (2, n)),
        (28, 26),
        dice.normal(0, 1, (2, n)),
        g=9.0,
        drag=0.02,
        px=60,
        extra=11 * np.sin(2.7 * t[:, None] + 0.35 * np.arange(n)),
    ).reshape(3, T, -1, 17)
    still = np.array([-84 + 34j, -90 + 8j, -86 - 18j, 84 + 34j, 90 + 8j, 86 - 18j])
    st.lock = dangle(
        np.repeat(still[None], T, 0),
        dice.uniform(-0.3, 0.3, (2, 6)),
        (34, 32),
        0.0,
        g=9.0,
        drag=0.06,
        px=60,
        extra=(6 * np.sin(4.8 * t))[:, None],
    )
    _cape(st)
    im = np.ones((W, W, 3)) * YELLOW * (1 + 0.03 * noise(3, 3) + 0.03 * noise(4, 80))[..., None]
    return Sheet(_byte(np.clip(im, 0, 1))).image


def _fan(sh, z, a, rib, r, dye):
    c, e = ((WHITE, INK), (INK, WHITE), (BRICK, WHITE), (GREEN, INK), (TEAL, GOLD), (ROSE, INK))[
        dye
    ]
    d = np.exp(1j * (a + rib))
    fold = np.empty(2 * RIBS - 1, complex)
    fold[::2], fold[1::2] = d, 0.95 * np.exp(1j * (a + 0.5 * (rib[1:] + rib[:-1])))
    sh.fill(np.r_[z + r * fold, z + 0.42 * r * d[::-1]], c, 1, INK, 3)
    for k in range(RIBS):
        sh.line([z, z + 0.44 * r * d[k]], 4.5, INK), sh.line([z, z + 0.44 * r * d[k]], 2, GOLD)
        sh.line([z + 0.44 * r * d[k], z + r * d[k]], 1.6, e, 0.8)
    m = 0.5 * (d[1:] + d[:-1])
    for k in range(0, RIBS - 1, 2):
        sh.dot(z + 0.74 * r * m[k], 0.07 * r, e)
    sh.dot(z, 5, INK)


def _hall(sh, st, f):
    cam = st.cam[f]
    X = lambda x, s: 540 + (x - cam) * s
    for i in range(
        int((cam - 900) // 330), int((cam + 900) // 330) + 1
    ):  # below the gallery: tall mirrors between peacock feathers
        x = X(330 * i, 0.72)
        a = np.linspace(0, np.pi, 24)
        sh.fill(
            np.r_[x - 74 + 238j, x - 74 * np.cos(a) + 500j + 74j * np.sin(a), x + 74 + 238j],
            WHITE,
            1,
            INK,
            5,
        )
        sh.line(
            np.r_[x - 62 + 238j, x - 62 * np.cos(a) + 500j + 62j * np.sin(a), x + 62 + 238j], 2, INK
        )
        x = X(330 * i + 165, 0.72)
        for b in np.linspace(-0.62, 0.62, 5):
            z = curve(
                [
                    x + 238j,
                    x + 110 * np.sin(b) + 380j,
                    x + 120 * np.sin(b) + 1j * (560 - 90 * abs(b)),
                ],
                16,
            )
            sh.line(z, 3, INK), sh.fill(oval(z[-1], 19, 25, -b), TEAL, 1, INK, 3), sh.fill(
                oval(z[-1], 11, 14, -b), GREEN
            ), sh.dot(z[-1], 6, INK)
    # the floor
    sh.fill([0j, W + 0j, W + 238j, 238j], WHITE), sh.line([238j, W + 238j], 6, INK)
    ys = np.array([238, 206, 162, 100, 10, -120.0])
    for j in range(5):
        y0, y1 = ys[j], ys[j + 1]
        for i in range(int((cam - 1000) // 150), int((cam + 1000) // 150) + 1):
            if (i + j) % 2:
                sh.fill(
                    [
                        X(150 * i, (640 - y0) / 520) + 1j * y0,
                        X(150 * i + 150, (640 - y0) / 520) + 1j * y0,
                        X(150 * i + 150, (640 - y1) / 520) + 1j * y1,
                        X(150 * i, (640 - y1) / 520) + 1j * y1,
                    ],
                    INK,
                )


def _lady(sh, st, f, t, r, k):
    q = 540 + (st.row[r][k] - st.cam[f]) * st.scale[r] + st.foot[r] + 1j * st.bob[r][f, k]
    if not -170 < q.real < W + 170:
        return
    n = len(st.row[r])
    up = 200j if r == 0 else 100j  # above, only half of her can be seen
    c, e = ((INK, WHITE), (WHITE, INK), (BRICK, WHITE), (WHITE, TEAL), (TEAL, WHITE))[
        (2 * k + r) % 5
    ]
    if r == 0:
        sway = 14 * np.sin(2.6 * t + k)
        sh.fill(
            loop(
                [
                    q - 26 + 130j,
                    q - 58 + 60j + sway,
                    q - 100 - 2j + sway,
                    q - 2j + sway,
                    q + 100 - 2j + sway,
                    q + 58 + 60j + sway,
                    q + 26 + 130j,
                ],
                44,
            ),
            c,
            1,
            INK,
            4,
        )
        for i in range(-4, 5):
            for j in range(4):
                sh.dot(
                    q + (i * (7 + 5.5 * j)) + sway * (0.4 + 0.15 * j) + 1j * (92 - 25 * j),
                    2.2 + 0.7 * j,
                    e,
                )
    else:
        sway = 5 * np.sin(2.6 * t + k)
        sh.fill(
            loop(
                [
                    q - 24 + 40j,
                    q - 50 + sway,
                    q - 60 - 48j,
                    q + 60 - 48j,
                    q + 50 + sway,
                    q + 24 + 40j,
                ],
                30,
            ),
            c,
            1,
            INK,
            4,
        )
        for i in range(-3, 4):
            sh.dot(q + 13 * i - 14j + sway, 3, e)
    sh.fill(
        loop([q + up - 26, q + up - 20 - 76j, q + up + 20 - 76j, q + up + 26, q + up - 9j], 26),
        c,
        1,
        INK,
        4,
    )
    for m in (k, k + n):
        z = curve(st.arms[r][:, f, m], 9)
        sh.line(z, 15, INK), sh.line(z, 9.5, SKIN if m % 3 else INK), sh.dot(
            z[-1], 8, SKIN, 1, 1, 0, INK, 2.5
        )
    h = q + up + 34j + 3 * np.sin(2.6 * t + k)
    sh.line([h - 34j, h], 17, INK), sh.line([h - 34j, h], 11, SKIN)
    tone = (INK, INK, BRICK, GOLD)[(k + 2 * r) % 4]
    sh.fill(
        loop(
            [
                h - 30 - 2j,
                h - 44 + 26j,
                h - 24 + 54j,
                h + 8 + 60j,
                h + 40 + 40j,
                h + 36 + 6j,
                h + 18 - 8j,
            ],
            34,
        ),
        tone,
        1,
        INK,
        3,
    )
    side = 1 if h.real < HERE else -1
    sh.fill(oval(h + 6j, 21, 26), SKIN, 1, INK, 3)
    for m in (-1, 1):
        g = h + 8 * m + 6 * side + 9j
        sh.line(curve([g - 5, g + 2.5j, g + 5], 6), 3, INK), sh.dot(g, 2.4, INK)
    sh.fill(oval(h + 6 * side - 7j, 5, 3.4 + 2 * abs(np.sin(5 * t + k))), BRICK)
    for m in range(3):  # roses in the hair
        sh.dot(
            h - 24 + 22 * m + (42 + 7 * (m == 1)) * 1j,
            8,
            (WHITE, ROSE, GREEN)[(m + k) % 3],
            1,
            1,
            0,
            INK,
            2.5,
        )


def _gallery(sh, st, f):
    sh.fill([626j, W + 626j, W + 664j, 664j], INK), sh.line([645j, W + 645j], 4, WHITE)
    sh.fill([740j, W + 740j, W + 752j, 752j], WHITE, 1, INK, 4)
    s = 0.72
    for i in range(int((st.cam[f] - 800) // 62), int((st.cam[f] + 800) // 62) + 1):
        x = 540 + (62 * i - st.cam[f]) * s
        a = np.linspace(-1, 1, 9)
        z = x + 9 * np.sin(np.pi * a) + 1j * (702 + 38 * a)
        sh.line(z, 9, INK), sh.line(z, 4, WHITE)


def _lights(sh, st, f, t):
    for i in range(len(st.lamps)):
        g = st.glass[:, f, i]
        x = g[0, 8].real
        if not -190 < x < W + 190:
            continue
        sh.line([x + 1080j, x + 975j], 7, INK)
        for j in range(17):
            z = g[:, j]
            sh.line(z, 2.6, INK)
            for m in (1, 2):
                sh.fill(
                    [z[m] + 10j, z[m] + 6, z[m] - 12j, z[m] - 6],
                    (WHITE, TEAL, GREEN)[(j + m) % 3],
                    1,
                    INK,
                    2,
                )
        sh.fill(np.r_[g[0], x + 60 + 990j, x - 60 + 990j], INK), sh.line(g[0], 5, GOLD)
        for b in range(-3, 4):
            p = x + 42 * b + 1j * (988 - 1.5 * b * b)
            sh.line([p, p + 34j], 9, INK), sh.line([p, p + 34j], 5, WHITE)
            w = 3 * np.sin(9 * t + 2 * b + i)
            sh.fill(
                loop([p + 34j - 6, p + 46j - 6, p + 66j + w, p + 46j + 6, p + 34j + 6], 16),
                BRICK,
                1,
                INK,
                2,
            )


def _bend(a, c, l, m, side):
    """The elbow or the knee between ``a`` and ``c``."""
    d = c - a
    r = min(abs(d), l + m - 0.5)
    d = d / max(abs(d), 1e-6)
    x = (l * l - m * m + r * r) / (2 * r)
    return a + d * (x + 1j * side * np.sqrt(max(l * l - x * x, 0))), a + d * r


def _glove(sh, h, d, fingers=1.0):
    """White kid, three points on the back."""
    for i, b in enumerate((0.42, 0.14, -0.14, -0.42)):
        z = [
            h + 8 * d * np.exp(1.2j * b),
            h + (27 + 6 * fingers - 5 * abs(b)) * d * np.exp(1j * b * (0.5 + 0.5 * fingers)),
        ]
        sh.line(z, 15, INK), sh.line(z, 9, WHITE)
    z = [h + 4j * d, h + 20 * d * np.exp(1.15j)]
    sh.line(z, 15, INK), sh.line(z, 9, WHITE)
    sh.fill(oval(h, 21, 18, np.angle(d)), WHITE, 1, INK, 3.5), sh.dot(h + 4 * d, 14, WHITE)
    for i in (-1, 0, 1):
        sh.line([h - 6 * d + 6j * i * d, h + 7 * d + 7j * i * d], 2, INK)


def _arm(sh, a, e, h, d=None, fingers=1.0):
    """A black sleeve, a white cuff, a white glove."""
    z = curve([a, 0.35 * a + 0.65 * e, e, 0.65 * e + 0.35 * h, h], 18)
    sh.tape(z, np.linspace(60, 43, 18), WHITE), sh.tape(z, np.linspace(54, 37, 18), INK)
    u = (h - e) / max(abs(h - e), 1e-6)
    sh.line([h - 18 * u, h - 5 * u], 42, INK, 1, "butt"), sh.line(
        [h - 16 * u, h - 6 * u], 36, WHITE, 1, "butt"
    )
    sh.dot(h - 11 * u - 9j * u, 4, GOLD, 1, 1, 0, INK, 1.5)
    _glove(sh, h + 8 * u, u if d is None else d, fingers)


def _lining(sh, z):
    """The long cape behind him, silk side to us; where it is turned over the black side is seen."""
    rows, cols = z.shape
    sh.line(np.r_[z[0], z[1:, -1], z[-1, -2::-1], z[-2::-1, 0]], 9, INK)
    for i in range(rows - 1):
        for j in range(cols - 1):
            p = np.array([z[i, j], z[i, j + 1], z[i + 1, j + 1], z[i + 1, j]])
            inside = (np.conj(p[2] - p[0]) * (p[3] - p[1])).imag < 0
            c = TEAL * (1.0 if j % 2 else 0.86) if inside else INK
            sh.fill(p, c, 1, c, 1.5)
            if inside and (i + j) % 2:
                m = p.mean()
                sh.dot(m, 9, GREEN, 1, 1, 0, INK, 2), sh.dot(m, 3.5, GOLD)
    for j in range(0, cols, 2):
        sh.line(curve(z[:, j], 24), 3, INK, 0.8)


def _cloak(sh, z):
    """The black pieces before him, with one white outline however they are folded."""
    s = np.array([curve(z[:, j], 16) for j in range(z.shape[1])])
    strips = [np.r_[a, b[::-1]] for a, b in zip(s[:-1], s[1:])]
    for p in strips:
        sh.line(np.r_[p, p[:1]], 8, WHITE)
    for p in strips:
        sh.fill(p, INK, 1, INK, 2.5)
    for j in range(1, len(s) - 1):
        room = np.minimum(abs(s[j] - s[j - 1]), abs(s[j + 1] - s[j]))
        sh.tape(s[j][3:], np.where(room > 11, np.linspace(0.4, 3.2, 16), 0)[3:], WHITE)
    sh.line(s[0], 5, TEAL)


def _cane(sh, h, d):
    """Louis Seize: ebony, a fluted gold knob, a ribbon tied in a bow."""
    sh.line([h - 30 * d, h + 232 * d], 14, WHITE), sh.line(
        [h - 30 * d, h + 232 * d], 9, INK
    ), sh.line([h + 214 * d, h + 232 * d], 9, GOLD)


def _knob(sh, h, d):
    k = h - 48 * d
    sh.fill(
        loop(
            [
                k + 20 * d - 8j * d,
                k + 8 * d - 17j * d,
                k - 14 * d - 13j * d,
                k - 24 * d,
                k - 14 * d + 13j * d,
                k + 8 * d + 17j * d,
                k + 20 * d + 8j * d,
            ],
            34,
        ),
        GOLD,
        1,
        INK,
        3.5,
    )
    for m in (-7, 0, 7):
        sh.line([k + 8 * d + 1j * m * d, k - 15 * d + 0.7j * m * d], 2, INK)
    sh.line([k + 12 * d - 14j * d, k + 12 * d + 14j * d], 4, WHITE)


def _hat(sh, p, a):
    """Silk, eight reflections."""
    d = np.exp(1j * a)
    P = lambda *v: np.array([p + (x + 1j * y) * d for x, y in v])
    sh.fill(
        loop(
            P(
                (-76, 4),
                (-73, 60),
                (-83, 142),
                (-40, 152),
                (40, 152),
                (83, 142),
                (73, 60),
                (76, 4),
                (0, -10),
            ),
            60,
        ),
        INK,
        1,
        WHITE,
        3,
    )
    for x, w in ((-50, 13), (-24, 4), (46, 6)):
        z = curve(P((x, 40), (0.97 * x, 90), (1.1 * x, 140)), 12)
        sh.tape(z, w * np.sin(np.linspace(0.3, 2.9, 12)), col("#8d9aa0"))
    sh.fill(P((-76, 6), (-74, 32), (74, 32), (76, 6)), TEAL)
    sh.fill(
        loop(
            P((-126, 16), (-80, 2), (0, -8), (80, 2), (126, 16), (84, -14), (0, -24), (-84, -14)),
            50,
        ),
        INK,
        1,
        WHITE,
        3,
    )


def _ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def _pose(t):
    """Hips, both arms and the hat at the time ``t``: he greets, he waits, he catches, he cools himself."""
    beat = 2 * np.pi * t / 1.3
    q = HERE + 384j + 7j * abs(np.sin(beat))
    c = q + 322j + 4 * np.sin(beat)
    tip = _ease(t, 2.2, 2.9) * (1 - _ease(t, 4.1, 4.8))
    crown = c + 74j + tip * (64 + 74j)
    near = _ease(t, 1.7, 2.2) * (1 - _ease(t, 4.8, 5.3))
    grab = _ease(t, CATCH - 0.6, CATCH - 0.05)
    keep = _ease(t, CATCH + 0.25, CATCH + 1.0)
    h = (q + 62 + 112j) * (1 - near) + (crown + (96 - 6j) * np.exp(-0.42j * tip)) * near
    h = h * (1 - grab) + grab * (
        (HOLD - 14 - 10j) * (1 - keep) + (q + 182 + 176j + 8 * np.sin(7 * t)) * keep
    )
    side = 1 - 2 * max(near, grab)  # the elbow hangs until the hand goes up
    a = q + 76 + 172j
    e, h = _bend(a, h, 118, 112, side)
    a2 = q - 74 + 172j
    e2, h2 = _bend(a2, q - 122 + 26 * np.sin(beat) - 24j + 6j * np.cos(beat), 118, 112, 1)
    return q, c, tip, crown, near, grab, keep, (a, e, h), (a2, e2, h2)


def _wilde(sh, st, f, t):
    """A long pale heavy face, hair parted in the middle and waving to the collar, thick lips, lids half down; a cape."""
    beat = 2 * np.pi * t / 1.3
    q, c, tip, crown, near, grab, keep, (a1, e1, h1), (a2, e2, h2) = _pose(t)
    _lining(sh, st.cape[f] + q)
    for m in (1, 0):  # legs: the foot on the floor goes back with the floor
        u = (t / 1.3 + 0.5 * m) % 1
        if u < 0.5:
            p = HERE + 52 - SPEED * 1.3 * u + 126j
        else:
            v = 2 * u - 1
            p = (
                HERE
                + 52
                - SPEED * 0.65 * (1 - v * v * (3 - 2 * v))
                + 126j
                + 46j * np.sin(np.pi * v)
            )
        a = q + 12 * (1 - 2 * m)
        k, p = _bend(a, p, 132, 130, 1)
        z = curve([a, 0.4 * a + 0.6 * k, k, 0.6 * k + 0.4 * p, p], 16)
        sh.tape(z, np.linspace(62, 38, 16), WHITE), sh.tape(z, np.linspace(56, 32, 16), INK)
        lift = 0.5 * np.sin(np.pi * max(2 * u - 1, 0))
        d = np.exp(-1j * lift)
        sh.fill(
            loop(
                [
                    p + (-20 + 12j) * d,
                    p + (14 + 16j) * d,
                    p + (56 - 2j) * d,
                    p + (58 - 15j) * d,
                    p + (-20 - 15j) * d,
                ],
                26,
            ),
            INK,
            1,
            WHITE,
            3,
        ), sh.line([p + 10 * d + 4j * d, p + 36 * d + 0j], 3, WHITE)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(
        loop(
            P(
                (-66, -30),
                (-90, 60),
                (-96, 150),
                (-62, 202),
                (0, 214),
                (62, 202),
                (96, 150),
                (90, 60),
                (66, -30),
                (0, -34),
            ),
            60,
        ),
        INK,
        1,
        WHITE,
        3,
    )
    sh.fill(
        loop(
            P(
                (-28, 212),
                (28, 212),
                (52, 110),
                (46, -6),
                (12, -22),
                (0, -10),
                (-12, -22),
                (-46, -6),
                (-52, 110),
            ),
            50,
        ),
        WHITE,
        1,
        INK,
        3,
    )
    sh.line(P((-46, 84), (0, 58), (46, 84)), 3, INK), sh.line(
        P((0, 58), (0, -10)), 2.5, INK
    )  # evening dress, a white waistcoat
    for y in (150, 112):
        sh.dot(q + 1j * y, 4.5, INK)
    for y in (40, 14):
        sh.dot(q + 9 + 1j * y, 5, GOLD, 1, 1, 0, INK, 2)
    # the arms, with the cape over the shoulders
    stick = np.exp(1j * (-1.2 + 0.3 * np.sin(beat - 0.6)))
    raised = max(near, grab)
    for m in (1, 0):
        _cloak(sh, st.front_[m][f])
    _cane(sh, h2, stick)
    _arm(sh, a2, e2, h2, stick * np.exp(0.9j), 0.2)
    _cloak(sh, st.cape2[1][f])
    _knob(sh, h2, stick)
    _cloak(sh, st.cape2[0][f])
    for s in (-1, 1):  # a high collar and a bow
        sh.fill(
            loop(
                P((22 * s, 196), (66 * s, 176), (112 * s, 196), (128 * s, 268), (84 * s, 236)), 30
            ),
            INK,
            1,
            WHITE,
            3,
        )
        sh.fill(
            loop(
                P((34 * s, 200), (70 * s, 192), (100 * s, 212), (114 * s, 250), (80 * s, 224)), 24
            ),
            TEAL,
        )
        sh.fill(loop(P((0, 208), (44 * s, 226), (48 * s, 186)), 20), WHITE, 1, INK, 3)
    sh.dot(q + 206j, 9, WHITE, 1, 1, 0, INK, 3)
    b = q - 40 + 132j  # the green carnation
    for a in np.linspace(0, 2 * np.pi, 12)[:-1]:
        e = np.exp(1j * a)
        sh.fill(
            [b, b + 24 * e * np.exp(0.26j), b + 18 * e, b + 24 * e * np.exp(-0.26j)],
            GREEN,
            1,
            INK,
            2,
        )
    H = lambda *v: np.array([c + x + 1j * y for x, y in v])
    sh.fill(H((-32, -66), (32, -66), (36, -106), (-36, -106)), SKIN, 1, INK, 4)
    for k in range(6):  # locks
        z = curve(st.lock[:, f, k] + c, 14)
        z = z + 7 * np.sin(np.linspace(0, 7, 14) + k)
        sh.tape(z, np.linspace(52, 26, 14), INK), sh.tape(z, np.linspace(44, 18, 14), HAIR)
    sh.fill(
        loop(H((-88, 10), (-94, 60), (-62, 108), (0, 116), (62, 108), (94, 60), (88, 10)), 50),
        HAIR,
        1,
        INK,
        5,
    )
    sh.fill(
        loop(
            H(
                (-70, 44),
                (-74, -10),
                (-68, -56),
                (-42, -96),
                (0, -108),
                (42, -96),
                (68, -56),
                (74, -10),
                (70, 44),
                (40, 84),
                (0, 94),
                (-40, 84),
            ),
            80,
        ),
        SKIN,
        1,
        INK,
        5,
    )
    sh.fill(
        loop(
            H((74, 0), (68, -56), (42, -96), (12, -106), (40, -70), (54, -20), (54, 40), (70, 44)),
            40,
        ),
        ROSE,
        0.35,
    )
    for s in (-1, 1):  # two curtains of hair
        sh.fill(
            loop(
                H(
                    (0, 100),
                    (40 * s, 92),
                    (72 * s, 60),
                    (84 * s, 6),
                    (96 * s, -10),
                    (104 * s, 40),
                    (86 * s, 98),
                    (40 * s, 118),
                    (0, 116),
                ),
                50,
            ),
            HAIR,
            1,
            INK,
            4,
        )
        for i in range(4):
            sh.line(
                curve(
                    H(
                        (4 * s, 108 - 3 * i),
                        ((46 + 5 * i) * s, 102 - 5 * i),
                        ((80 + 4 * i) * s, 56),
                        ((88 + 3 * i) * s, 14),
                    ),
                    16,
                ),
                2.6,
                ROSE,
                0.5,
            )
    look = np.exp(1j * (0.2 + 0.5 * np.sin(0.7 * t)))
    for s in (-1, 1):
        e = c + 31 * s + 12j
        sh.fill(
            loop([e - 19, e - 6 + 9j, e + 8 + 9j, e + 19 - 1j, e - 8j], 26), PALE, 1, INK, 3.5
        ), sh.dot(e + 6 * look.real + 2j * look.imag, 7.5, col("#4a6a8a"), 1, 1, 0, INK, 2.5)
        sh.fill(
            loop([e - 21, e - 6 + 13j, e + 8 + 13j, e + 21, e + 8 + 3j, e - 6 + 3j], 26),
            SKIN * 0.86,
            1,
            INK,
            3,
        )  # lids
        sh.tape(
            curve([e - 24 + 22j, e + 31j, e + 24 + 24j], 12),
            8 * np.sin(np.linspace(0.6, 2.6, 12)),
            INK,
        )
        sh.line(curve([e - 15 - 15j, e - 20j, e + 15 - 14j], 8), 2.4, BRICK, 0.7)
    sh.line(curve(H((-6, 14), (-14, -22), (-4, -32), (8, -31), (17, -22)), 18), 5, INK)
    sh.fill(
        loop(H((-29, -58), (-10, -49), (0, -53), (10, -49), (29, -58), (13, -73), (-13, -73)), 34),
        BRICK,
        1,
        INK,
        3,
    ), sh.line(curve(H((-30, -58), (0, -61), (31, -57 + 3 * np.sin(1.3 * t))), 12), 3.5, INK)
    sh.line(curve(H((-12, -84), (0, -87), (12, -84)), 8), 3, INK)
    _hat(sh, crown, -0.05 - 0.42 * tip)
    start = 0.25 * a1 + 0.75 * e1
    if t < CATCH:
        _arm(sh, start, e1, h1, None if raised > 0.3 else np.exp(2.5j), 0.4 + 0.6 * grab)
    else:
        g = st.rib[min(f, st.T - 1), 0]
        wide = np.linspace(-1.15, 1.15, RIBS) * _ease(t, CATCH + 0.05, CATCH + 0.45)
        turn = np.pi / 2 + 0.1 + keep * (0.32 + 0.36 * np.sin(7 * t))
        _fan(sh, h1 + 14j, turn, wide + 0.35 * g, 128, 0)
        _arm(sh, start, e1, h1, np.exp(1j * turn), 0.1)


def paint(sh, st, f, t):
    _hall(sh, st, f)
    _lights(sh, st, f, t)
    for k in range(len(st.row[1])):
        _lady(sh, st, f, t, 1, k)
    _gallery(sh, st, f)
    for k in range(len(st.row[0])):
        _lady(sh, st, f, t, 0, k)
    done = False
    for k in np.argsort(st.front + 0.001 * (300 - st.land)):
        if st.front[k] and not done:
            _wilde(sh, st, f, t)
            done = True
        z = st.z[f, k]
        if st.gone[f, k] and -120 < z.real < W + 120 and (k or t < CATCH):
            _fan(sh, z, st.turn[f, k], st.rib[f, k], st.size[k], st.dye[k])
    if not done:
        _wilde(sh, st, f, t)


def finish():
    n = (1 + 0.035 * noise(8, 0.9) + 0.02 * noise(9, 6)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
