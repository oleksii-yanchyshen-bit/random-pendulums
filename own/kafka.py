"""Kafka spent his days in an insurance office and in the margins of his notebooks drew black little men made of a few strokes. Here they are
the office: thirty clerks, whose arms are double pendulums, fling the files from desk to desk, and a small man with a
hat in his hand runs after his own file. It passes everybody, and never stops. In ink, like those drawings.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER, LINE, STAMP = col("#15131a"), col("#efe6d2"), col("#b9c4cc"), col("#b03a2e")
WARM = col("#d9c8a4")
FLOORS = (44, 246, 448, 650, 852)
N = 30
FILES = 46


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
    seat = [
        x + 1j * y
        for y, xs in zip(
            FLOORS,
            (
                (60, 180, 300, 780, 900, 1020),
                (90, 215, 865, 990),
                (90, 215, 865, 990),
                (70, 200, 330, 460, 620, 750, 880, 1010),
                (70, 200, 330, 460, 620, 750, 880, 1010),
            ),
        )
        for x in xs
    ]
    st.seat = np.array(seat)
    n = len(seat)
    st.n = n
    st.hop = 5 * abs(np.sin(3.1 * t + np.arange(n)))
    sh0 = st.seat[None] + 104j + 1j * st.hop
    hook = np.concatenate([sh0 - 16, sh0 + 16], 1)
    drive = 13 * np.sin((2.6 + 0.9 * dice.random(2 * n)) * t + dice.uniform(0, 6, 2 * n))
    st.arm = dangle(
        hook,
        dice.uniform(-3, 3, (2, 2 * n)),
        (50, 46),
        dice.uniform(-5, 5, (2, 2 * n)),
        g=7.0,
        drag=0.06,
        px=60,
        extra=drive,
    )
    # the files: thrown from one hand to another, for ever
    st.file = np.zeros((T, FILES), complex)
    st.spin = np.zeros((T, FILES))
    turn = dice.uniform(-6, 6, FILES)
    for k in range(FILES):
        a = int(dice.integers(0, 2 * n))
        t0, long = -dice.uniform(0, 1), dice.uniform(0.7, 1.2)
        b = a
        ang = dice.uniform(0, 6)
        for f in range(T):
            s = f / 24
            if s > t0 + long:
                a, t0 = b, s
                near = np.argsort(abs(st.seat[a % n] - st.seat) + dice.uniform(0, 260, n))
                b = int(near[1 + dice.integers(0, 5)]) + n * int(dice.integers(0, 2))
                long = dice.uniform(0.75, 1.5)
                turn[k] = dice.uniform(-7, 7)
            u = np.clip((s - t0) / long, 0, 1)
            hold = np.clip((u - 0.22) / 0.78, 0, 1)
            p, q = st.arm[2, f, a], st.arm[2, f, b]
            st.file[f, k] = p + (q - p) * hold + 4j * 120 * hold * (1 - hold)
            ang += turn[k] / 24 * (0 < hold < 1)
            st.spin[f, k] = ang
    # he runs to where his file is, one floor at a time, always a little late
    z, step = 540 + 1j * FLOORS[0], 0.0
    st.man, st.step, st.dir = np.zeros(T, complex), np.zeros(T), np.ones(T)
    way = 1.0
    for f in range(T):
        aim = st.file[max(f - 14, 0), 0]
        floor = min(FLOORS, key=lambda y: abs(y + 60 - aim.imag))
        if abs(floor - z.imag) > 4:  # by the ladder in the middle
            if abs(z.real - 540) > 9 and min(abs(z.imag - y) for y in FLOORS) < 5:
                go = 13 * np.sign(540 - z.real)
            else:
                go = 11j * np.sign(floor - z.imag)
        else:
            z = z.real + 1j * floor
            go = 13 * np.sign(aim.real - z.real) * (abs(aim.real - z.real) > 26)
        z = z + go
        step += abs(go) / 22
        way = np.sign(go.real) or way
        st.man[f], st.step[f], st.dir[f] = z, step, way
    st.stamp = [(2.0 + 0.8 * i + 0.3 * dice.random(), int(dice.integers(0, n))) for i in range(16)]
    im = np.ones((W, W, 3)) * PAPER + noise(3, 60, 20)[..., None] * 0.02
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    for y in range(24, 1080, 34):  # paper from an exercise book
        sh.line([1j * y, W + 1j * y], 1.6, LINE, 0.8)
    sh.line([74 + 0j, 74 + 1080j], 2, STAMP, 0.35)
    g = np.random.default_rng(4)
    for y in FLOORS:
        x = np.linspace(-5, W + 5, 60)
        z = x + 1j * (y + g.normal(0, 1.1, 60) - 3)
        for a, b in ((0, 60),) if y == FLOORS[0] else ((0, 28), (32, 60)):
            sh.line(z[a:b], 7, INK)
    for s in (-1, 1):
        z = 540 + 22 * s + 1j * np.linspace(42, 960, 30)
        sh.line(z + g.normal(0, 1.2, 30), 5, INK)
    for y in np.arange(62, 955, 25):
        sh.line([520 + 1j * (y + g.normal(0, 2)), 560 + 1j * (y + g.normal(0, 2))], 4, INK)
    return sh.image


def _clerk(sh, st, f, t, k):
    q = st.seat[k] + 1j * st.hop[f, k]
    lean = 9 * np.sin(1.9 * t + k)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.tape(
        curve(P((0, 34), (0.4 * lean, 74), (0, 106)), 12),
        np.array([34, 33, 31, 29, 28, 27, 27, 28, 30, 32, 30, 16]),
        INK,
    )
    h = P((lean, 128))[0]
    kind = k % 5
    sh.fill(oval(h, 13 + 3 * (kind == 1), 18 - 3 * (kind == 1), 0.02 * lean), INK)
    s = 1 if (k * 7 + int(t * 0.7 + k * 0.37)) % 2 else -1
    if kind == 0:
        sh.line([h - 24 + 13j, h + 24 + 13j], 5, INK), sh.fill(
            [h - 13 + 13j, h + 13 + 13j, h + 11 + 34j, h - 11 + 34j], INK
        )
    elif kind == 2:
        sh.line([h + 10 * s, h + 26 * s - 3j], 6, INK)  # a nose
    elif kind == 3:
        for m in (-1, 0, 1):
            sh.line([h + 14j, h + 9 * m + 28j], 3, INK)
    elif kind == 4:
        sh.fill([h - 16 + 10j, h + 16 + 10j, h + 30j], INK)
    sh.dot(h + 5 * s + 3j, 2.8, PAPER)
    x = 58
    d = st.seat[k]
    z = d + np.array([-x + 44j, x + 44j, x + 36j, -x + 36j])
    sh.fill(z, PAPER, 1, INK, 5)
    for m in (-1, 1):
        sh.line([d + 48 * m + 36j, d + 52 * m], 6, INK)
    for i in range(1 + k % 3):
        sh.fill(
            d
            + 24
            - 60 * (k % 2)
            + np.array([0, 30, 30 + 7j, 7j])
            + 1j * (46 + 8 * i)
            + 3 * (i % 2),
            PAPER,
            1,
            INK,
            2.5,
        )
    for m in (0, 1):
        z = curve(st.arm[:, f, k + m * st.n], 12)
        sh.line(z, 11, INK)
        e = z[-1]
        a = (z[-1] - z[-3]) / max(abs(z[-1] - z[-3]), 1e-6)
        for u in (-0.6, 0, 0.6):
            sh.line([e, e + 12 * a * np.exp(1j * u)], 4, INK)


def _paper(sh, q, a, mine):
    d = np.exp(1j * a)
    z = q + d * np.array([-17 - 12j, 17 - 12j, 17 + 12j, -17 + 12j]) * (1.5 if mine else 1)
    sh.fill(z, STAMP if mine else PAPER, 1, INK, 4)
    for y in (-5, 0, 5):
        sh.line(
            q + d * np.array([-10 + 1j * y, 10 + 1j * y]) * (1.5 if mine else 1),
            2.2,
            PAPER if mine else INK,
        )


def _man(sh, st, f, t):
    """Large dark eyes under black hair with a point in the middle, ears that stand off; the rest is a stroke or two."""
    q, s, w = st.man[f], st.step[f], st.dir[f]
    P = lambda *v: np.array([q + w * x + 1j * y for x, y in v])
    for m in (0, np.pi):
        x = 30 * np.sin(s + m)
        sh.tape(
            curve(P((0, 58), (0.5 * x + 9, 32), (x, 4 + 9 * max(np.cos(s + m), 0))), 10),
            np.linspace(17, 8, 10),
            INK,
        )
        sh.line(P((x - 3, 3), (x + 15, 3)), 7, INK)
    sh.tape(
        curve(P((0, 50), (5, 88), (9, 114)), 12),
        np.array([25, 27, 28, 28, 27, 27, 27, 28, 30, 31, 27, 15]),
        INK,
    )
    a = 22 * np.sin(s)
    sh.tape(curve(P((9, 108), (38, 98 + 0.5 * a), (68, 122 + a)), 10), np.linspace(13, 7, 10), INK)
    sh.tape(curve(P((7, 106), (-24, 90 - 0.5 * a), (-46, 74 - a)), 10), np.linspace(13, 7, 10), INK)
    h = P((-54, 68 - a))[0]
    sh.line([h - 18, h + 18], 5, INK), sh.fill([h - 11, h + 11, h + 10 - 18j, h - 10 - 18j], INK)
    c = P((16, 150))[0]
    H = lambda *v: np.array([c + w * x + 1j * y for x, y in v])
    for m in (-1, 1):
        sh.fill(
            loop(H((27 * m, 8), (42 * m, 16), (38 * m, -8), (26 * m, -9)), 16), PAPER, 1, INK, 4
        )
    sh.fill(
        loop(
            H(
                (-29, 20),
                (-28, -8),
                (-13, -31),
                (0, -38),
                (13, -31),
                (28, -8),
                (29, 20),
                (16, 38),
                (-16, 38),
            ),
            44,
        ),
        PAPER,
        1,
        INK,
        4.5,
    )
    sh.fill(
        loop(
            H(
                (-32, 6),
                (-35, 30),
                (-18, 49),
                (0, 53),
                (18, 49),
                (35, 30),
                (32, 6),
                (27, 20),
                (14, 26),
                (0, 17),
                (-14, 26),
                (-27, 20),
            ),
            60,
        ),
        INK,
    )
    for m in (-1, 1):
        e = H((12 * m, 2))[0]
        sh.fill(oval(e, 8.5, 7.5), PAPER, 1, INK, 2.5), sh.dot(e + 2.5 * w + 1j, 4.6, INK), sh.tape(
            H((12 * m - 11, 12), (12 * m, 15), (12 * m + 11, 12)), np.array([3, 6, 3]), INK
        )
    sh.line(H((2, 0), (6, -14), (-1, -15)), 2.6, INK), sh.line(
        curve(H((-7, -23), (0, -21), (8, -23)), 6), 3, INK
    )


def paint(sh, st, f, t):
    for when, k in st.stamp:  # a rubber stamp comes down, and leaves a ring
        u = t - when
        if u > 0:
            q = st.seat[k] + (70 if k % 2 else -66) + 74j
            sh.ring(q, 27, 4, STAMP, 0.75), sh.line([q - 17 - 5j, q + 17 + 6j], 5, STAMP, 0.7)
    for k in range(st.n):
        _clerk(sh, st, f, t, k)
    for k in range(FILES - 1, 0, -1):
        _paper(sh, st.file[f, k], st.spin[f, k], False)
    _man(sh, st, f, t)
    for m in range(5, 0, -1):
        z = st.file[max(f - 2 * m, 0), 0]
        sh.dot(z, 7 - m, STAMP, 0.5)
    _paper(sh, st.file[f, 0], st.spin[f, 0], True)


def finish():
    n = (1 + 0.025 * noise(8, 0.9) + 0.02 * noise(9, 30)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
