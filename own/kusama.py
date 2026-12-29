"""As a child Kusama saw the pattern of a tablecloth spread over the room and over herself; later she covered rooms, pumpkins, horses and
people with dots. Here the dots come loose from the pumpkins: each is a point on a spring, and they settle on whatever is
near, until everything is a dot among dots, she herself too. Tentacles and hanging pumpkins are double pendulums. In her own manner.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

RED, WHITE, BLACK, YELLOW = col("#e0201c"), col("#fbf8f0"), col("#111111"), col("#f8c20f")
SKIN, WIG = col("#f0c8a4"), col("#e8321f")
HER = 540 + 330j
N = 620
A = 16  # tentacles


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
    x = np.r_[np.linspace(20, 330, A // 2), np.linspace(750, 1060, A // 2)]
    st.root = x + 1j * dice.uniform(-40, 60, A)
    long = dice.uniform(0.75, 1.25, A)
    st.arm = np.zeros((5, T, A), complex)
    k = np.arange(A)  # upside down: they grow
    one = dangle(
        np.repeat(st.root[None], T, 0),
        np.pi + dice.normal(0, 0.12, (2, A)),
        (190 * long, 160 * long),
        0.0,
        g=-13.0,
        drag=0.25,
        px=180,
        extra=4.0 * np.sin(1.4 * t + k) + 3.5 * np.sin(3.7 * t + 2 * k),
    )
    tip = dangle(
        one[2],
        np.pi + dice.normal(0, 0.6, (2, A)),
        (85 * long, 65 * long),
        0.0,
        g=-9.0,
        drag=0.15,
        px=110,
    )
    st.arm = np.r_[one, tip[1:]]
    st.wide = dice.uniform(56, 84, A)
    st.hook = np.array([130, 330, 560, 770, 960]) + 1100j
    st.pump = dangle(
        np.repeat(st.hook[None], T, 0),
        dice.uniform(-0.9, 0.9, (2, 5)),
        (120, 105),
        dice.uniform(-1.5, 1.5, (2, 5)),
        g=8.0,
        drag=0.01,
        px=150,
    )
    st.fat = np.array([78, 62, 84, 60, 76])
    # where a dot ends up: on her, on a tentacle, on the wall
    kind = np.r_[np.zeros(150, int), np.ones(270, int), np.full(N - 420, 2)][dice.permutation(N)]
    st.kind = kind
    st.arm_of, st.along, st.across = np.zeros(N, int), np.zeros(N), np.zeros(N)
    m = (kind == 1).sum()
    row = np.arange(m) // A  # two and one, two and one, thinner towards the tip
    st.arm_of[kind == 1] = np.arange(m) % A
    st.along[kind == 1] = 0.06 + 0.90 * row / row.max()
    st.across[kind == 1] = np.array([-0.24, 0.24, 0.0])[row % 3]
    seat = np.zeros(N, complex)
    body = _dress()
    for i in np.where(kind == 0)[0]:
        for _ in range(60):
            q = HER + dice.uniform(-190, 190) + 1j * dice.uniform(-330, 170)
            e = q - HER
            face = abs(e.real / 82 + 1j * (e.imag - 40) / 98) < 1
            if (face or _in(q, body)) and abs(e.real) > 0:
                near = seat[(kind == 0) & (seat != 0)]
                if not len(near) or abs(near - q).min() > 21:
                    break
        seat[i] = q
    wall = np.where(kind == 2)[0]
    g = np.array(
        [(90 * (i + 0.5 * (j % 2)) - 20) + 1j * (90 + 78 * j) for j in range(13) for i in range(13)]
    )
    seat[wall] = (
        g[dice.permutation(len(g))[: len(wall)]]
        if len(wall) <= len(g)
        else np.r_[g, dice.choice(g, len(wall) - len(g))]
    )
    st.seat = seat
    from_ = dice.integers(0, 5, N)
    st.leave = 0.9 + 11.0 * np.sort(dice.random(N)) ** 0.8
    r, a = np.sqrt(dice.random(N)) * 0.8, dice.uniform(0, 6.28, N)
    place = lambda f: st.pump[2, f][from_] + st.fat[from_] * (
        r * np.cos(a) + 0.8j * r * np.sin(a) - 0.85j
    )
    z, v = place(0), np.zeros(N, complex)
    st.z, st.size = np.zeros((T, N), complex), np.zeros((T, N))
    big = np.where(
        kind == 0,
        dice.uniform(6, 11, N),
        np.where(
            kind == 1,
            st.wide[st.arm_of] * 0.19 * np.sqrt(1.05 - 0.9 * st.along),
            dice.uniform(16, 30, N),
        ),
    )
    puff, pv = np.zeros(N), np.zeros(N)
    k0 = dice.uniform(9, 30, N)
    for f in range(T):
        go = f / 24 >= st.leave
        goal = np.where(kind == 1, _on_arm(st, f), seat)
        st.z[f], st.size[f] = z, big * np.clip(puff, 0, 1.6)
        for _ in range(6):
            v = np.where(go, v + (k0 * (goal - z) - 2.6 * v) / 144, 0)
            z = np.where(go, z + v / 144, z)
            pv = pv + (60 * ((0.35 + 0.65 * go) - puff) - 3.5 * pv) / 144
            puff = puff + pv / 144
        z = np.where(go, z, place(min(f + 1, T - 1)))
    st.go = st.leave
    sh = Sheet(_byte(np.ones((W, W, 3)) * WHITE))
    return sh.image


def _in(q, shape):
    p, n = shape, np.roll(shape, -1)
    a = (p.imag > q.imag) != (n.imag > q.imag)
    x = (n.real - p.real) * (q.imag - p.imag) / (n.imag - p.imag + 1e-9) + p.real
    return (a & (q.real < x)).sum() % 2 == 1


def _dress():
    return HER + loop(
        np.array([-70 - 78j, -150 - 130j, -190 - 330j, 190 - 330j, 150 - 130j, 70 - 78j]), 50
    )


def _on_arm(st, f):
    u = st.along[None] * 4
    i = np.minimum(u.astype(int), 3)[0]
    p, q = st.arm[i, f, st.arm_of], st.arm[i + 1, f, st.arm_of]
    d = q - p
    return (
        p
        + d * (u[0] - i)
        + 1j
        * d
        / np.maximum(abs(d), 1)
        * st.across
        * st.wide[st.arm_of]
        * np.sqrt(1.05 - 0.95 * st.along)
    )


def _pumpkin(sh, st, f, k):
    p, a, b = st.pump[:, f, k]
    r = st.fat[k]
    u = np.exp(1j * (np.angle(a - b) - np.pi / 2) * 0.6)
    sh.line(curve([p, a, b], 16), 6, BLACK)
    c = b - 0.85j * r * u
    for i in (-3, 3, -2, 2, -1, 1, 0):  # lobes with rows of dots, larger in the middle
        x = r * 0.36 * i
        q = c + x * u
        w, h = r * (0.42 - 0.03 * abs(i)), r * (0.92 - 0.07 * abs(i))
        sh.fill(oval(q, w, h, np.angle(u)), YELLOW, 1, BLACK, 4)
        for j in range(-4, 5):
            s = r * 0.115 * (1 - 0.18 * abs(j)) * (1.15 - 0.16 * abs(i))
            if s > 1.5:
                sh.dot(q + 1j * u * h * 0.21 * j, s, BLACK)
    sh.tape(
        curve([c + 0.8j * r * u, c + 1.02j * r * u, b + 4j * u], 8), np.linspace(24, 13, 8), BLACK
    )


def _tentacle(sh, st, f, k):
    z = curve(st.arm[:, f, k], 44)
    w = st.wide[k] * np.sqrt(np.linspace(1, 0.05, 44)) + 8
    sh.tape(z, w + 9, BLACK), sh.dot(z[-1], 0.5 * w[-1] + 4.5, BLACK)
    sh.tape(z, w, RED), sh.dot(z[-1], 0.5 * w[-1], RED)


def _her(sh, st, f, t):
    q = HER + 3j * np.sin(1.2 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(_dress() + 3j * np.sin(1.2 * t), YELLOW, 1, BLACK, 6)
    sh.fill(P((-34, -40), (34, -40), (40, -96), (-40, -96)), SKIN)
    w = 5 * np.sin(2 * t)
    sh.fill(
        loop(
            P(
                (-112 + w, -76),
                (-126, 40),
                (-104, 138),
                (0, 176),
                (104, 138),
                (126, 40),
                (112 + w, -76),
                (62, -70),
                (62, 60),
                (-62, 60),
                (-62, -70),
            ),
            90,
        ),
        WIG,
        1,
        BLACK,
        6,
    )
    sh.fill(
        loop(
            P((-80, 66), (-80, -8), (-56, -54), (0, -80), (56, -54), (80, -8), (80, 66), (0, 100)),
            60,
        ),
        SKIN,
        1,
        BLACK,
        5,
    )
    sh.fill(
        loop(
            P((-96, 62), (-94, 122), (0, 158), (94, 122), (96, 62), (50, 57), (0, 56), (-50, 57)),
            60,
        ),
        WIG,
        1,
        BLACK,
        5,
    )
    for i in range(-5, 6):
        sh.line(curve(P((17 * i, 60), (15 * i, 100), (7 * i, 148)), 8), 2.5, BLACK, 0.55)
    return q


def _face(sh, st, t, q):
    look = st.pump[2, min(int(24 * t), st.T - 1), int(t / 2.5) % 5] - q
    look = look / abs(look)
    for s in (-1, 1):  # she looks straight on, whatever happens
        e = q + 36 * s + 26j
        blink = 0.12 if (t + 0.4) % 3.7 < 0.13 else 1
        sh.fill(oval(e, 22, 15 * blink), WHITE, 1, BLACK, 5)
        if blink == 1:
            sh.dot(e + 6 * look.real + 4j * look.imag, 10, BLACK), sh.dot(
                e + 6 * look.real + 4j * look.imag + 3 + 3j, 3, WHITE
            )
        sh.line(curve([e - 25 - 3j, e + 19j, e + 26 + 1j], 10), 6, BLACK)
        sh.line(curve([e - 16 - 22j, e - 26j, e + 16 - 21j], 8), 2.5, BLACK, 0.7)
    sh.line(curve([q - 9 - 14j, q - 20j, q + 9 - 14j], 8), 4, BLACK)
    sh.fill(
        loop([q - 21 - 42j, q - 7 - 36j, q - 39j, q + 7 - 36j, q + 21 - 42j, q - 52j], 26),
        RED,
        1,
        BLACK,
        3,
    ), sh.line([q - 18 - 43j, q + 18 - 43j], 3, BLACK)


def paint(sh, st, f, t):
    late = [i for i in range(N) if t >= st.go[i]]
    for i in late:
        if st.kind[i] == 2:
            sh.dot(st.z[f, i], st.size[f, i], RED if i % 5 else BLACK)
    for k in np.argsort(-st.root.imag):
        _tentacle(sh, st, f, int(k))
        for i in late:
            if st.kind[i] == 1 and st.arm_of[i] == k:
                sh.dot(st.z[f, i], st.size[f, i], WHITE)
    for k in range(5):
        _pumpkin(sh, st, f, k)
    q = _her(sh, st, f, t)
    for i in late:
        if st.kind[i] == 0:
            on = abs(st.z[f, i] - st.seat[i]) < 120
            hair = on and st.seat[i].imag > HER.imag + 66
            sh.dot(
                st.z[f, i] + (q - HER), st.size[f, i], WHITE if hair else (RED if i % 3 else BLACK)
            )
    _face(sh, st, t, q)


def finish():
    n = (1 + 0.012 * noise(8, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
