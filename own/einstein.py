"""The happiest thought: whoever falls does not feel their own weight. A lift without windows
hangs, drops, lands on a huge spring and flies up again; inside, only a balance, a pendulum
and a ray of light can tell, and in free fall they say nothing. A cutaway lithograph."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

CREAM, BRICK, TEAL, GOLD, NAVY, WOOD = (
    col(c) for c in ("#f3e6c8", "#b5523a", "#2f7f80", "#d9a23a", "#22304e", "#a86a3c")
)
G, CUT, DROP, STIFF = (
    5.0,
    2.0,
    22.5,
    1.35,
)  # gravity, when the cable goes, height, sqrt(k/m) of the great spring
X0, X1, FLOOR, ROOF = 70.0, 790.0, 215.0, 905.0  # the cabin on the picture
SUB = 40  # steps of the calculation in a frame


def motion(rng):
    s = Scene(g=G, d=0.004, half=5.4)
    s.seed = int(rng.integers(1 << 30))
    s.cab = s.node((0, 0), 0.4, 2.0)  # the rattle of the cabin in its rails
    _home(s, s.cab, 60)
    s.vel[s.cab] = (rng.uniform(0.4, 0.7), 0)
    top = s.node((4.62, 2.7), 0.1)  # a painter hangs from the roof
    s.drive[top] = ((0.05, 0.0), (0.3, 0.3), (0, 0))
    s.pendulum(top, 0.62, rng.uniform(0.5, 0.8) * rng.choice((-1, 1)), (0.15, 0.24), 0.0)
    return s


def _double(a, b, wa, wb, g):
    """Accelerations of a double pendulum with equal rods (length 1) and bobs."""
    d = a - b
    den = 2 - np.cos(d) ** 2
    s, c = np.sin(d), np.cos(d)
    A = (-wa * wa * s * c + g * np.sin(b) * c - wb * wb * s - 2 * g * np.sin(a)) / den
    B = (wb * wb * s * c + 2 * (g * np.sin(a) * c + wa * wa * s - g * np.sin(b))) / den
    return A, B


def ground(st):
    r = np.random.default_rng(st.s.seed)
    n, h = 6, 1 / (24 * SUB)
    y, v = DROP, 0.0  # the cabin above the relaxed spring
    head = np.array([0.0, 0.0])  # its height over where it sits at rest, and speed
    P = np.column_stack([[0.8, 4.35, 5.15, 5.95, 1.6, 6.6], np.full(n, 0.3)])
    V, turn, spin = np.zeros((n, 2)), r.uniform(-0.3, 0.3, n), np.zeros(n)
    lamp = np.array([r.uniform(0.7, 1.0) * r.choice((-1, 1)), 0.4, 0.0, 0.0])
    size = np.array([0.34, 0.30, 0.42, 0.30, 0.36, 0.26])
    kick = np.column_stack([r.uniform(-0.35, 0.35, n), r.uniform(0.35, 0.9, n)])
    twist = r.uniform(-1.3, 1.3, n)
    out, free = [], False
    for i in range(st.T * SUB):
        if i / SUB / 24 < CUT:
            a, v = 0.0, 0.0
        else:
            a = -G + STIFF**2 * max(0.0, -y)
            v += a * h
            y += v * h
        g = G + a  # what everything in the cabin feels
        x = head[0]  # a stool on a spring that hardens
        head[1] += h * (-16 * x - 9 * x**3 + (G - g) - 1.1 * head[1])
        head[0] += h * head[1]
        if g < 0.05 * G and not free:  # a push from the relaxed floor
            V, spin = V + kick, spin + twist
        free = g < 0.05 * G
        F = np.zeros((n, 2))
        F[:, 1] = -g
        for lo, hi, k in ((0.0, 7.2, 0), (0.0, 6.9, 1)):
            deep = np.maximum(lo + size - P[:, k], 0) - np.maximum(P[:, k] - hi + size, 0)
            F[:, k] += 900 * deep - 14 * V[:, k] * (deep != 0)
            if k:
                F[:, 0] -= 3.0 * V[:, 0] * (deep != 0)
                spin -= h * 5 * spin * (deep != 0)
                turn -= h * 3.0 * np.sin(turn) * (deep > 0) * (g > 1)
        d = P[:, None] - P[None]
        far = np.hypot(d[..., 0], d[..., 1]) + np.eye(n) * 99
        push = np.maximum(size[:, None] + size[None] - far, 0) / far * 300
        F += (d * push[..., None]).sum(1)
        V += F * h
        P += V * h
        turn += spin * h
        A, B = _double(*lamp, g / 0.64)
        lamp[2:] += h * np.array([A, B])
        lamp[:2] += h * lamp[2:]
        if i % SUB == 0:
            out.append((y, v, g / G, head[0], P.copy(), turn.copy(), lamp[:2].copy()))
    st.y, st.v, st.g, st.head, st.things, st.turn, st.lamp = (np.array(q) for q in zip(*out))
    im = np.ones((W, W, 3)) * col("#c98a63")
    sh = Sheet(_byte(im))
    # the house from outside, at the right
    sh.fill([845, W, W + W * 1j, 845 + W * 1j], col("#9cc7c4"))
    for x, y0, w in ((885, 560, 50), (1040, 640, 40), (960, 480, 40)):
        sh.fill([x - w, x + w, x + w + 1j * y0, x - w + 1j * y0], col("#7fb0ae"))
    sh.fill([890, 1010, 1010 + 820j, 890 + 820j], BRICK, 1, K, 5)
    sh.fill([912 + 820j, 988 + 820j, 988 + 870j, 912 + 870j], BRICK, 1, K, 5)
    sh.fill([938 + 870j, 962 + 870j, 950 + 960j], GOLD, 1, K, 4)
    for j in range(19):
        for x in (904, 984):
            sh.fill(
                [
                    x - 6 + 1j * (70 + 39 * j),
                    x + 14 + 1j * (70 + 39 * j),
                    x + 14 + 1j * (94 + 39 * j),
                    x - 6 + 1j * (94 + 39 * j),
                ],
                GOLD if (7 * j + x) % 3 else NAVY,
                1,
                K,
                2,
            )
    sh.fill([928 + 30j, 972 + 30j, 972 + 815j, 928 + 815j], CREAM, 1, K, 4)
    sh.line([845, 845 + W * 1j], 9, K)
    return sh.image


def _thing(sh, i, q, r, a):
    X = lambda x, y: q + r * np.exp(1j * a) * (x + 1j * y)
    P = lambda *v: [X(x, y) for x, y in v]
    if i == 0:  # an apple, by courtesy of Newton
        sh.fill(
            loop(
                P(
                    (0, 0.7),
                    (0.6, 0.85),
                    (1.0, 0.2),
                    (0.55, -0.9),
                    (0, -0.75),
                    (-0.55, -0.9),
                    (-1.0, 0.2),
                    (-0.6, 0.85),
                ),
                50,
            ),
            col("#c93a2c"),
            1,
            K,
            5,
        )
        sh.line(P((0, 0.65), (0.15, 1.2)), 6, K)
        sh.fill(loop(P((0.12, 1.0), (0.5, 1.35), (0.85, 1.15), (0.5, 0.95)), 20), TEAL, 1, K, 3)
    elif i == 1:  # a pipe
        sh.line(curve(P((-0.35, 0.0), (0.4, -0.2), (1.2, 0.55)), 14), 15, K)
        sh.line(curve(P((-0.35, 0.0), (0.4, -0.2), (1.2, 0.55)), 14), 8, WOOD)
        sh.fill(P((-1.0, 0.8), (-0.2, 0.8), (-0.25, -0.6), (-0.9, -0.6)), WOOD * 0.8, 1, K, 5)
    elif i == 2:  # a violin
        body = loop(
            P(
                (-1.25, 0.0),
                (-1.0, 0.55),
                (-0.5, 0.5),
                (-0.25, 0.3),
                (0.05, 0.45),
                (0.35, 0.3),
                (0.45, 0.0),
                (0.35, -0.3),
                (0.05, -0.45),
                (-0.25, -0.3),
                (-0.5, -0.5),
                (-1.0, -0.55),
            ),
            70,
        )
        sh.fill(body, col("#b5622a"), 1, K, 5)
        sh.line(P((-0.1, 0), (1.35, 0)), 13, K)
        sh.line(P((-0.85, 0), (1.3, 0)), 3, CREAM)
        for m in (-1, 1):
            sh.line(curve(P((-0.62, 0.3 * m), (-0.45, 0.2 * m), (-0.3, 0.26 * m)), 8), 4, K)
    elif i == 3:  # a cup, and the tea that has left it
        sh.line(X(0.85, 0.05) + 0.35 * r * np.exp(1j * np.linspace(0, 6.3, 20)), 7, K)
        sh.fill(P((-0.85, 0.7), (0.85, 0.7), (0.5, -0.75), (-0.5, -0.75)), SNOW, 1, K, 5)
        sh.line(P((-0.75, 0.3), (0.75, 0.3)), 6, TEAL)
    elif i == 4:  # a shoe; there never was a sock in it
        shoe = P(
            (-0.95, 0.75), (-0.25, 0.75), (-0.05, 0.15), (0.9, -0.1), (1.1, -0.55), (-0.95, -0.55)
        )
        sh.fill(loop(shoe, 50), col("#5a3a28"), 1, K, 5)
        sh.line(P((-0.95, -0.62), (1.1, -0.62)), 8, K)
        for k in range(3):
            sh.line(P((-0.15 + 0.2 * k, 0.4 - 0.16 * k), (0.1 + 0.2 * k, 0.5 - 0.16 * k)), 4, CREAM)
    else:  # a ball
        sh.dot(q, r, GOLD, 1, 1, 0, K, 5)
        sh.line(curve(P((-0.95, 0.1), (0, 0.4), (0.95, 0.1)), 12), 6, BRICK)


def paint(sh, st, f, t):
    s, y, v, g = st.s, st.y[f], st.v[f], st.g[f]
    shift = 100 * (st.node[s.cab, f] - st.node[s.cab, 0]) + 7 * max(0, g - 1.5) * np.sin(70 * t)
    shift = complex(shift)
    # the shaft: storeys run past, the spring waits below
    at = lambda h: FLOOR + 100 * (h - y)  # picture height of a height in the shaft
    blur = abs(v) * 100 / 24 * 0.5
    sh.fill([0j, 841, 841 + W * 1j, W * 1j], col("#d8a47e"))
    for k in range(-1, 14):
        h = at(3.9 * k - 3.0)
        if -480 < h < W + 60:
            for a in (0.0, 0.5, 1.0) if blur > 12 else (0.0,):
                d = 1j * blur * (a - 0.5) * 2 * (blur > 12)
                alpha = 0.45 if blur > 12 else 1
                sh.fill(
                    [1j * h + d, 841 + 1j * h + d, 841 + 1j * (h + 38) + d, 1j * (h + 38) + d],
                    CREAM,
                    alpha,
                    K,
                    4,
                )
                for x in (12, 800):
                    door = np.array([x, x + 34, x + 34 + 200j, x + 200j]) + 1j * (h + 95) + d
                    sh.fill(door, (GOLD, TEAL, NAVY)[k % 3], alpha, K, 4)
    for x in (56, 806):  # rails
        sh.line([x, x + W * 1j], 13, K)
        sh.line([x, x + W * 1j], 6, col("#8a8f98"))
    pit = at(-19.0)
    if pit > -2100:
        top = FLOOR - 34 if y < 0 else at(0) - 34
        for w, c in ((34, K), (22, TEAL)):
            sh.line(helix(430 + 1j * pit, 430 + 1j * top, 17, 135, 26), w, c)
        sh.fill(
            [
                270 + 1j * (top - 14),
                590 + 1j * (top - 14),
                590 + 1j * (top + 14),
                270 + 1j * (top + 14),
            ],
            GOLD,
            1,
            K,
            6,
        )
    m = 430 + 1j * (ROOF + 40) + shift
    if t < CUT:
        sh.line([m, 430 + W * 1j], 17, K)
        sh.line([m, 430 + W * 1j], 9, GOLD)
        near = np.clip(t / CUT, 0, 1)  # scissors for a steel cable
        q = 470 + 260 * (1 - near) + 1010j
        w = 0.42 * abs(np.cos(1.5 * np.pi * near))
        for e in (1, -1):
            d = np.exp(1j * (np.pi + e * w))
            sh.fill([q, q + 105 * d + 9j * e, q + 112 * d], col("#cfd6dc"), 1, K, 4)
            sh.line([q, q - 48 * d], 11, K)
            sh.ring(q - 70 * d, 25, 10, BRICK)
        sh.dot(q, 8, K)
    else:
        u = np.linspace(0, 1, 16)
        tail = m + 95j * u * np.clip(1.2 - g, -0.4, 1) + 60 * u * np.sin(5 * t + 4 * u)
        sh.line(tail, 15, K)
        sh.line(tail, 8, GOLD)
    a, b = complex(X0, FLOOR) + shift, complex(X1, ROOF) + shift
    room = np.array([a, b.real + 1j * a.imag, b, a.real + 1j * b.imag])
    sh.fill(room, CREAM, 1, K, 0)
    for k in range(9):  # panelling
        x = a.real + 80 * k + 40
        sh.line([x + 1j * a.imag, x + 1j * (a.imag + 215)], 3, WOOD, 0.6)
    sh.fill([a, a + 720, a + 720 + 215j, a + 215j], WOOD, 0.30)
    sh.line([a + 215j, a + 720 + 215j], 8, WOOD)
    # a ray of light: straight only for those who fall
    x = np.linspace(0, 1, 40)
    ray = a + 34 + 652 * x + 1j * (548 - 78 * g * x**2)
    for w, c, al in ((26, GOLD, 0.35), (13, GOLD, 1), (5, SNOW, 1)):
        sh.line(ray, w, c, al)
    sh.fill([a + 505j, a + 42 + 525j, a + 42 + 571j, a + 591j], NAVY, 1, K, 5)
    for k in range(5):
        sh.line(
            [a + 690 + 1j * (548 - 78 * k), a + 716 + 1j * (548 - 78 * k)], 7 if k < 2 else 4, K
        )
    # the lamp
    q = a + 548 + 1j * (ROOF - FLOOR - 165)
    sh.line([q, q + 165j], 14, K)
    sh.line([q, q + 165j], 6, GOLD)
    p1 = q + 64 * np.exp(1j * (st.lamp[f][0] - np.pi / 2))
    p2 = p1 + 64 * np.exp(1j * (st.lamp[f][1] - np.pi / 2))
    sh.line([q, p1, p2], 8, K)
    sh.dot(p1, 13, GOLD, 1, 1, 0, K, 4)
    e = np.exp(1j * st.lamp[f][1])
    sh.glow(oval(p2, 80, 80), col("#ffe48a"), 32, 0.7)
    sh.fill(p2 + e * np.array([-52 - 26j, 52 - 26j, 24 + 24j, -24 + 24j]), TEAL, 1, K, 5)
    sh.dot(p2 - 30j * e, 17, col("#fff2b8"), 1, 1, 0, K, 4)
    # the balance under him and its dial
    seat = a + 285 + 118j + 1j * 100 * np.clip(st.head[f], -0.85, 1.3) * 0.75
    plate = a + 285 + 46j
    sh.fill(plate + np.array([-120 - 40j, 120 - 40j, 120 + 0j, -120 + 0j]), NAVY, 1, K, 6)
    for w, c in ((15, K), (8, GOLD)):
        sh.line(helix(plate, seat, 5, 44), w, c)
    c = seat + 238j
    lean = 0.05 * np.sin(1.3 * t) + 0.10 * (g < 0.05) * np.sin(2.1 * t)
    d = p2 - c
    sh.fill(oval(seat + 6j, 105, 20), BRICK, 1, K, 5)
    for i, (p, r) in enumerate(zip(st.things[f], (34, 30, 42, 30, 36, 26))):
        _thing(sh, i, a + 100 * complex(*p), r, st.turn[f][i])
    _sit(sh, st, c, 116, lean, t, d / (abs(d) + 40), True)
    dial = a + 118 + 612j
    sh.dot(dial, 62, SNOW, 1, 1, 0, K, 7)
    for k in range(6):
        w = np.exp(1j * (np.pi * 1.25 - k * np.pi * 0.3))
        sh.line([dial + 46 * w, dial + 57 * w], 5, K)
        sh.text(str(k), dial + 33 * w - 8j, 21, K)
    w = np.exp(1j * (np.pi * 1.25 - np.clip(g, 0, 5.2) * np.pi * 0.3))
    sh.line([dial - 10 * w, dial + 48 * w], 7, BRICK)
    sh.dot(dial, 9, K)
    for w, c in ((34, K), (22, GOLD)):  # walls without a window
        sh.line(np.append(room, room[:2]), w, c)
    for p in room:
        sh.dot(p, 25, TEAL, 1, 1, 0, K, 6)
    # the same from outside
    z = 290 + (504 * y / DROP if y > 0 else 200 * y / 14.5)
    top = min(z - 17, 273)
    sh.line(helix(950 + 34j, 950 + 1j * top, 9, 15), 6, TEAL)
    if t < CUT:
        sh.line([950 + 1j * z, 950 + 815j], 4, K)
    sh.fill(950 + 1j * z + np.array([-18 - 17j, 18 - 17j, 18 + 17j, -18 + 17j]), GOLD, 1, K, 5)
    sh.dot(950 + 1j * z, 6, K)
    for joints, up, _ in bobs(st, f):
        sh.line([joints[0] - 40, joints[0]], 7, K)
        sh.line(joints, 5, K)
        X = lambda x, y: joints[-1] + 30 * up * (y - 1j * x)
        sh.line([X(-0.5, -0.9), X(-0.9, -1.9)], 11, NAVY)
        sh.line([X(0.4, -0.9), X(0.6, -2.0)], 11, NAVY)
        sh.fill([X(-0.7, 0.5), X(0.7, 0.5), X(0.75, -1.0), X(-0.75, -1.0)], SNOW, 1, K, 4)
        sh.dot(X(0, 1.05), 17, col("#e8b48c"), 1, 1, 0, K, 4)
        sh.fill([X(-0.65, 1.3), X(0.65, 1.3), X(0.4, 1.9), X(-0.4, 1.9)], TEAL, 1, K, 4)
        sh.fill([X(1.0, 0.0), X(1.7, 0.0), X(1.6, -0.8), X(1.1, -0.8)], BRICK, 1, K, 3)


def finish():
    grain = (0.075 * noise(3, 0.7) + 0.03 * noise(4, 2.0))[..., None].astype(np.float32)
    x, y = np.minimum(_COLS, W - 1 - _COLS), np.minimum(_ROWS, W - 1 - _ROWS)
    margin = np.clip((np.minimum(x, y) - 20) / 2, 0, 1)[..., None]
    paper = col("#f6edd6")

    def go(im):
        v = im.astype(np.float32) / 255
        mid = 1 - np.abs(2 * v.mean(-1, keepdims=True) - 1)  # crayon shows in the middle tones
        v = 0.06 + 0.92 * v + grain * mid
        v = v * np.array([1.0, 0.985, 0.94])
        return _byte(paper + (v - paper) * margin)

    return go
