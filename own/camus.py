"""One must imagine Sisyphus happy, and Camus kept goal in Algiers. So the stone is a ball. One shot goes in;
then there are five of Sisyphus, the balls come down in dozens and the oranges after them,
a dog and the gulls join in, and nobody minds. A travel poster, airbrushed."""

import numpy as np

from artists import Sheet, bobs, loop, noise, oval, ramp, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

NIGHT, SEA, FOAM = col("#17324d"), col("#1f8a9c"), col("#f7ecd2")
CLAY, SUN, ROSE, OLIVE = col("#c8452b"), col("#ffc93c"), col("#f29a6b"), col("#5d7a3a")
LOW, HIGH = 600 + 196j, 1090 + 590j  # the slope
ALONG = (HIGH - LOW) / abs(HIGH - LOW)
FOOT = LOW + 78 * ALONG + 62j * ALONG  # the path of the ball up the hill
TOP = LOW + 510 * ALONG + 62j * ALONG
SHOT, FIRST = 1.75, 2.5  # the first one is let go
MEN, UP, CYCLE = 5, 1.7, 2.5
NX, NY = 9, 6
STONE = (1.0, 0.93, 1.05, 0.9, 1.0, 1.06, 0.92, 1.03)


def motion(rng):
    s, k = Scene(g=2.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    xs, ys = np.linspace(-4.9, -0.2, NX), np.linspace(-0.1, -4.1, NY)
    s.net = [[s.node((x, y), 0.1, 0.12) for x in xs] for y in ys]
    for j in range(NY):
        for i in range(NX):
            q = s.net[j][i]
            if j == 0 or i in (0, NX - 1):
                s.drive[q] = ((0, 0), (1, 1), (0, 0))
            else:
                s.vel[q] = tuple(rng.normal(0, 0.7, 2))
            if i:
                s.edge(s.net[j][i - 1], q, 16 * k, "hide")
            if j:
                s.edge(s.net[j - 1][i], q, 16 * k, "hide")
    s.hero = s.node((-2.55, -2.2), 0.3, 1.2)
    _home(s, s.hero, 11)
    s.vel[s.hero] = (rng.uniform(0.9, 1.3) * rng.choice((-1, 1)), 0.4)
    for x, y in ((-4.0, 5.0), (-2.5, 5.2)):  # oranges on a branch
        top = s.node((x, y), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.05, 0.4, 0.8)
        s.pendulum(top, 0.55, rng.uniform(0.5, 1.0) * rng.choice((-1, 1)), (0.14, 0.24), 0)
    return s


def ground(st):
    y = 1 - _ROWS / W
    im = ramp(y, [(0.45, "#ffd77a"), (0.62, "#f7a25c"), (0.82, "#d9583b"), (1.0, "#8f2f3f")])
    sh = Sheet(_byte(im))
    q = 640 + 640j
    for k in range(22):
        a = 2 * np.pi * k / 22 + 0.07
        z = [q, q + 1100 * np.exp(1j * (a - 0.06)), q + 1100 * np.exp(1j * (a + 0.06))]
        sh.fill(z, SUN, 0.20)
    sh.dot(q, 190, SUN)
    sh.dot(q, 158, col("#ffe48a"))
    sh.fill([0, W, W + 560j, 560j], SEA)
    r = np.random.default_rng(4)
    for k in range(26):
        x, v = 640 + r.normal(0, 60 + 5 * k), 550 - 9 * k
        sh.line([x - 40 - 2 * k + 1j * v, x + 40 + 2 * k + 1j * v], 5, SUN, 0.8)
    x = 0
    while x < 560:  # white town above the bay
        w, h = r.uniform(38, 74), r.uniform(50, 190) * (1 - x / 900)
        sh.fill([x + 520j, x + w + 520j, x + w + 1j * (560 + h), x + 1j * (560 + h)], FOAM)
        sh.fill(
            [
                x + 0.66 * w + 520j,
                x + w + 520j,
                x + w + 1j * (560 + h),
                x + 0.66 * w + 1j * (560 + h),
            ],
            ROSE,
        )
        for v in range(int(h // 44)):
            sh.fill(oval(x + 0.32 * w + 1j * (582 + 44 * v), 6, 10), NIGHT)
        if r.random() < 0.3:
            sh.fill(
                [
                    x + 0.5 * w + 26 * np.exp(1j * a) + 1j * (560 + h)
                    for a in np.linspace(0, np.pi, 14)
                ],
                FOAM,
            )
        x += w
    sh.fill([0, W, W + 236j, 170j], col("#e0b04e"))
    hill = [560, LOW, HIGH, W]
    sh.fill(hill, CLAY)
    sh.fill([720, HIGH, W], CLAY * 0.72)
    for k in range(7):
        z = 960 + 34 * (k % 3) + 1j * (50 + 56 * k)
        sh.dot(z, 30 - 2 * k, OLIVE, 1, 0.8)
        sh.dot(z + 8 - 6j, 20 - k, OLIVE * 0.7, 1, 0.8)
    st.back = sh.image
    return st.back


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _climb(p):
    return FOOT + (TOP - FOOT) * _ease(p)


def _runner(i, t):
    """(pushing, share of the way) of the Sisyphus number ``i``; None before he comes."""
    start = FIRST + 0.42 * (i + 1)
    if t < start:
        return None
    u = (t - start) % CYCLE
    return (True, u / UP) if u < UP else (False, 1 - (u - UP) / (CYCLE - UP))


def _match(st):
    """The balls that nobody holds any more: they fall, roll, collide and pile up."""
    r, dt = np.random.default_rng(11), 1 / 96
    come = [(SHOT, TOP, -690 + 190j, 52, "ball")]
    for i in range(MEN):
        for k in range(8):
            when = FIRST + 0.42 * (i + 1) + UP + k * CYCLE
            v = complex(r.uniform(-620, -260), r.uniform(60, 430))
            come.append((when, TOP, v, r.uniform(34, 56), "ball" if r.random() < 0.7 else "stone"))
    for k in range(40):
        q = complex(r.uniform(60, 1000), 1150)
        come.append(
            (4.6 + 0.24 * k, q, complex(r.normal(0, 120), -200), r.uniform(22, 34), "orange")
        )
    come.sort(key=lambda c: c[0])
    when = np.array([c[0] for c in come])
    P, V = np.array([c[1] for c in come]), np.array([c[2] for c in come])
    Q, kinds = np.array([c[3] for c in come]), [c[4] for c in come]
    turn, inside = np.zeros(len(come)), np.zeros(len(come), bool)
    home = st.Z(st.node[st.s.hero])
    keeper, speed = home[0], 0j
    out = dict(P=[], turn=[], live=[], keeper=[], score=[], kinds=kinds, R=Q)
    hits, across = [], 1j * ALONG
    for f in range(st.T):
        for sub in range(4):
            t = f / 24 + sub * dt
            on = np.where(when <= t)[0]
            if len(on):
                V[on] -= 900j * dt
                V[on] *= 1 - 0.12 * dt
                P[on] += V[on] * dt
                p, q = P[on], Q[on]
                low = p.imag < 150 + q  # the sand
                V[on] = np.where(
                    low & (V[on].imag < 0), 0.985 * V[on].real - 0.62j * V[on].imag, V[on]
                )
                P[on] = np.where(low, p.real + 1j * (150 + q), p)
                w = ((P[on] - LOW) * across.conjugate()).real - q  # the hill
                n = (V[on] * across.conjugate()).real
                rock = (w < 0) & (P[on].real > 590)
                V[on] = np.where(rock & (n < 0), V[on] - 1.55 * n * across, V[on])
                P[on] = np.where(rock, P[on] - w * across, P[on])
                for wall, side in ((26, 1), (1130, -1)):
                    bad = side * (P[on].real - wall) < q
                    x = np.where(bad, side * abs(V[on].real) * 0.6, V[on].real)
                    V[on] = x + 1j * V[on].imag
                    P[on] = np.where(bad, wall + side * q, P[on].real) + 1j * P[on].imag
                d = P[on] - (keeper + 12j)  # a header
                far = abs(d) - q - 118
                n = (V[on] * (d / abs(d)).conj()).real
                near = far < 0
                V[on] = np.where(near & (n < 0), V[on] - 1.75 * n * d / abs(d), V[on])
                P[on] = np.where(near, P[on] - far * d / abs(d), P[on])
                if near.any() and (n[near] < -160).any():
                    hits.append(f)
                D = P[on][:, None] - P[on][None]  # and one another
                gap = abs(D) - q[:, None] - q[None]
                for i, j in np.argwhere(np.triu(gap < 0, 1)):
                    a, b = on[i], on[j]
                    e = (P[a] - P[b]) / (abs(P[a] - P[b]) + 1e-6)
                    m = Q[a] ** 2 / (Q[a] ** 2 + Q[b] ** 2)
                    g = abs(P[a] - P[b]) - Q[a] - Q[b]
                    P[a] -= g * (1 - m) * e
                    P[b] += g * m * e
                    n = ((V[a] - V[b]) * e.conjugate()).real
                    if n < 0:
                        V[a] -= 1.6 * (1 - m) * n * e
                        V[b] += 1.6 * m * n * e
                turn[on] -= V[on].real / q * dt
                inside[on] |= (P[on].real < 500) & (P[on].imag < 520)
            aim = home[f]  # he goes for the ball that is nearest in the air
            if t > 1.9 and len(on):
                up = [k for k in on if P[k].imag > 330 and P[k].real < 640]
                if up:
                    k = min(up, key=lambda k: abs(P[k] - keeper))
                    x = np.clip(P[k].real, 190, 400)
                    aim = complex(x, home[f].imag + 0.35 * np.clip(P[k].imag - 420, -60, 170))
            speed += (70 * (aim - keeper) - 9 * speed) * dt
            keeper += speed * dt
        out["P"].append(P.copy())
        out["turn"].append(turn.copy())
        out["live"].append(when <= f / 24)
        out["keeper"].append(keeper)
        out["score"].append(int(inside.sum()))
    out["hits"] = np.array(sorted(set(hits)))
    return out


def _ball(sh, q, r, turn, kind="ball"):
    if kind == "orange":
        sh.dot(q, r, col("#f08a1d"))
        sh.dot(q + r * (-0.3 + 0.3j), 0.35 * r, SUN, 0.8)
        z = q + 0.9 * r * np.exp(1j * (turn + 1.5))
        sh.fill(oval(z, 0.5 * r, 0.2 * r, turn + 2.1), OLIVE)
        return
    if kind == "stone":
        z = [q + r * k * np.exp(1j * (turn + a)) for a, k in zip(np.arange(8) * 0.785, STONE)]
        sh.fill(z, col("#8f6a6a"))
        sh.fill([z[0], z[1], z[2], q], col("#c49a8c"))
        sh.line([z[4], q + 0.2 * (z[5] - q), z[6]], 4, NIGHT, 0.6)
        return
    sh.dot(q, r, FOAM)
    sh.fill(
        [q + r * np.exp(1j * a) for a in np.linspace(-2.2, 0.9, 30)]
        + [q + 0.35 * r * np.exp(-0.65j)],
        ROSE,
        0.55,
    )
    e = np.exp(1j * turn)
    sh.fill([q + 0.36 * r * e * np.exp(2j * np.pi * k / 5) for k in range(5)], NIGHT)
    for k in range(5):
        a = e * np.exp(2j * np.pi * k / 5)
        sh.line([q + 0.36 * r * a, q + 0.7 * r * a], max(2, 0.08 * r), NIGHT)
        b = [q + r * a * v for v in (0.99 * np.exp(0.27j), 0.7, 0.99 * np.exp(-0.27j))]
        sh.fill(b, NIGHT)


def _gull(sh, q, t, k, load):
    flap = 0.5 * np.sin(9 * t + 2 * k)
    for m in (-1, 1):
        w = [q, q + 34 * m + 1j * (22 + 26 * flap), q + 78 * m + 1j * (6 + 40 * flap)]
        sh.tape(curve(w, 14), np.linspace(17, 4, 14), FOAM)
    sh.fill(oval(q - 4j, 27, 11), FOAM)
    sh.dot(q + 27 + 3j, 10, FOAM)
    sh.fill([q + 34 + 7j, q + 52, q + 34 - 3j], SUN)
    sh.dot(q + 30 + 6j, 2.6, NIGHT)
    if load:
        sh.line([q - 8j, q - 24j], 4, NIGHT)
        _ball(sh, q - 52j, 30, 0.3 * np.sin(3 * t), load)


def _dog(sh, q, m, t):
    """It has got one, and does not mean to give it back. ``m`` is where it runs."""
    X = lambda x, y: q + m * x + 1j * y
    for k, x in enumerate((-46, -34, 26, 38)):
        a = 0.8 * np.sin(17 * t + 1.7 * k)
        sh.line([X(x, 38), X(x + 34 * np.sin(a), 38 - 36 * np.cos(a))], 11, NIGHT)
    sh.fill(loop([X(-58, 42), X(-50, 62), X(0, 58), X(44, 68), X(52, 42), X(0, 32)], 40), NIGHT)
    sh.line(curve([X(-54, 56), X(-78, 74), X(-84, 98 + 14 * np.sin(24 * t))], 10), 9, NIGHT)
    sh.dot(X(58, 76), 21, NIGHT)
    sh.line([X(58, 72), X(88, 66)], 17, NIGHT)
    sh.tape(curve([X(50, 88), X(36, 78 + 8 * np.sin(17 * t)), X(28, 62)], 8), np.full(8, 14), NIGHT)
    sh.dot(X(64, 82), 4, FOAM)
    _ball(sh, X(112, 62), 29, -9 * m * t)


def _sisyphus(sh, q, u, t, glad):
    """A small bronze man; ``q`` is between his feet."""
    up = np.exp(1j * 0.0)
    X = lambda x, y: q + (x + 1j * y) * up
    lean = 34 if u < 3.0 else (6 if u < 4.15 else -20)
    step = np.sin(7 * t) if u < 3.0 or u > 4.15 else 0
    hip, neck = X(-14, 78), X(-14 + lean, 150)
    for m in (-1, 1):  # legs, then arms
        foot = X(
            -14 + 34 * m * step - (12 if u < 3 else 0), 6 + 12 * max(0, -m * step) + 15 * step * m
        )
        knee = (hip + foot) / 2 + 13 + 4j
        sh.line(curve([hip, knee, foot], 12), 21, NIGHT)
        sh.line([foot, foot + 17], 13, NIGHT)
    sh.tape(curve([hip, (hip + neck) / 2 - 5, neck], 12), np.linspace(30, 44, 12), NIGHT)
    sh.fill([hip - 22 + 14j, hip + 22 + 14j, hip + 25 - 24j, hip - 25 - 24j], FOAM)
    if u < 3.0:
        for d in (-10, 14):
            sh.line(
                curve([neck - 6j, neck + 28 + 1j * d, neck + 62 + 1j * (d + 12)], 10), 15, NIGHT
            )
    elif u < 4.15:  # there it goes
        for m in (-1, 1):
            sh.line(
                curve(
                    [neck - 6j, neck + 34 * m + 8j, neck + 38 * m + 1j * (52 + 6 * np.sin(20 * t))],
                    10,
                ),
                15,
                NIGHT,
            )
    else:
        for m in (-1, 1):
            sh.line(
                curve([neck - 6j, neck + 26 * m - 22j, neck + 30 * m * step + 20 - 40j], 10),
                15,
                NIGHT,
            )
    h = neck + 7 + 34j
    sh.dot(h, 27, NIGHT)
    sh.fill([h - 22 - 6j, h + 24 - 6j, h + 18 - 40j, h - 8 - 36j], NIGHT)
    m = 1 if u < 3.0 or u > 4.15 else -1
    sh.dot(h + 11 * m + 5j, 4.5, FOAM)
    a = np.linspace(np.pi + 0.35, 2 * np.pi - 0.35, 10)  # we must imagine it
    sh.line(h + 9 * m - 4j + (13 if glad else 8) * np.exp(1j * a), 5, FOAM)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.33:
        return NIGHT
    if v[0] - v[2] > 0.15:
        return ROSE * 0.80 if g < 0.52 else (ROSE if g < 0.64 else col("#f7b98d"))
    return OLIVE if g < 0.5 else FOAM


def paint(sh, st, f, t):
    s, G0 = st.s, st.game
    storm = np.clip((t - 3.6) / 2.6, 0, 1)
    past = f - G0["hits"][G0["hits"] <= f][-1:] if len(G0["hits"]) else []
    knock = float(np.exp(-0.35 * past[0])) if len(past) else 0.0
    if storm:  # the sun has never seen anything like it
        q = 640 + 640j + 10 * storm * np.sin(9 * t) + 1j * 14 * storm * abs(np.sin(6 * t))
        for k in range(22):
            a = 2 * np.pi * k / 22 + 0.07 + 0.5 * (t - 3.6)
            r1 = 214 + 22 * storm * (1 + np.sin(11 * t + 2.4 * k))
            z = [
                q + 200 * np.exp(1j * (a - 0.09)),
                q + r1 * np.exp(1j * a),
                q + 200 * np.exp(1j * (a + 0.09)),
            ]
            sh.fill(z, SUN, storm)
        sh.dot(q, 190, SUN)
        sh.dot(q, 158, col("#ffe48a"))
        for m in (-1, 1):
            a = np.linspace(0.3, np.pi - 0.3, 14)
            sh.line(q + 62 * m + 40j + 26 * np.exp(1j * a), 11, CLAY, storm)
            sh.dot(q + 104 * m - 2j, 24, ROSE, 0.7 * storm)
        a = np.linspace(np.pi, 2 * np.pi, 24)
        wide = 0.6 + 0.4 * abs(np.sin(8 * t))
        sh.fill(q - 4j + 58 * np.cos(a) + 58j * wide * np.sin(a), CLAY, storm)
        sh.im[520:, :, :3] = st.back[520:]
        lift = sh.im[:520, :560, :3]  # the town stays in front
        lift[st.town] = st.back[:520, :560][st.town]
    for k in range(7):  # waves, higher and higher
        x = (170 * k + (26 + 60 * storm) * t) % (W + 200) - 100
        v = np.linspace(-44, 44, 14)
        y = 270 + 40 * k + (6 + 13 * storm) * np.sin(v / 13 + (2 + 3 * storm) * t)
        sh.line(x + v + 1j * y, 5, FOAM, 0.75)
    for k in range(1 + 3 * (storm > 0.2)):
        z = (760 + 90 * k - (9 + 40 * storm) * t * (1 if k % 2 else 1.4)) % (W + 160) - 80
        z = z + 1j * (520 - 26 * k + (5 + 12 * storm) * np.sin((1.7 + 2 * storm) * t + k))
        e = np.exp(0.35j * storm * np.sin(3 * t + k))
        sh.fill(z + e * np.array([-34, 34, 22 - 14j, -24 - 14j]), CLAY)
        sh.fill(z + e * np.array([6j, 84j, 32 + 10j]), FOAM)
        sh.fill(z + e * np.array([-5 + 6j, -5 + 66j, -25 + 10j]), ROSE)
    sh.im[st.hill, :3] = st.back[st.hill]
    P, R, turn, live = G0["P"][f], G0["R"], G0["turn"][f], G0["live"][f]
    # the net, and what the balls do to it
    G = st.Z(st.node[np.array(s.net), f]) * 1.0
    inner = np.zeros(G.shape)
    inner[1:, 1:-1] = 1
    for k in np.where(live & (P.real < 540) & (P.imag < 560))[0]:
        near = np.exp(-(abs(G - P[k]) ** 2) / 5200.0)
        G = G + inner * near * (-16 + 12j + 7 * np.sin(16 * t + k))
    back = 26 + 16j
    for row in G + back:
        sh.line(curve(row, 40), 3.5, FOAM, 0.9)
    for row in (G + back).T:
        sh.line(curve(row, 30), 3.5, FOAM, 0.9)
    frame = np.exp(1j * (0.05 * storm * np.sin(5 * t) + 0.05 * knock * np.sin(40 * t)))
    X = lambda z: 290 + 120j + frame * (z - 290 - 120j)
    for a, b in ((50 + 120j, 50 + 540j), (532 + 120j, 532 + 540j), (43 + 540j, 539 + 540j)):
        sh.line([X(a), X(b)], 19, FOAM)
        sh.line([X(a + 5), X(b + 5)], 5, ROSE)
    first = _climb(t / 1.5) + 9 * np.sin(18 * (t - 1.5)) * (1.5 < t < SHOT)
    c = G0["keeper"][f]
    order = [k for k in np.where(live)[0]]
    near = sorted(order, key=lambda k: abs(P[k] - c - 60j))
    goal = P[near[0]] if near else first
    look = goal - c
    for k in order[::2]:  # some fall behind him
        _ball(sh, P[k], R[k], turn[k], G0["kinds"][k])
    rot = np.clip(-0.0011 * (c - st.Z(st.node[s.hero, f])).real, -0.4, 0.4) + 0.05 * np.sin(1.7 * t)
    rot = rot + 0.22 * knock * np.sin(30 * t)
    _sit(sh, st, c, 132, rot, t, look / (abs(look) + 1e-6), True, _tone, 1.0)
    if knock > 0.25:
        for k in range(5):
            z = c + 1j * 175 + 92 * np.cos(7 * t + 1.257 * k) + 26j * np.sin(7 * t + 1.257 * k)
            e = 15 * np.exp(1j * (np.arange(10) * np.pi / 5 + 3 * t))
            sh.fill(z + e * np.where(np.arange(10) % 2, 0.42, 1), SUN)
    want = [k for k in near if P[k].imag > 260][:6]
    for m in (-1, 1):  # gloves, each for a ball of its own, and always the wrong one
        g = c + 172 * m - 96j + (14 + 30 * storm) * 1j * np.sin((3 + 8 * storm) * t + 2 * m)
        side = [k for k in want if (P[k] - c).real * m > 0]
        if side and t > 1.9:
            d = P[side[0]] - g
            g = g + d * min(1, 170 / (abs(d) + 1e-6)) * np.clip((t - 1.9) / 0.3, 0, 1)
        root = c + 128 * m - 180j
        sh.line(curve([root, (root + g) / 2 + 24 * m - 14j, g], 14), 40, OLIVE)
        sh.dot(g, 35, SUN)
        for k in range(4):
            a = np.pi / 2 + (k - 1.5) * (0.34 + 0.16 * storm)
            sh.line([g, g + 48 * np.exp(1j * a)], 18, SUN)
        sh.line([g - 16 - 30j, g + 16 - 30j], 14, CLAY)
    # the hill, and everybody who is happy on it
    lift = 62j * ALONG + 136 * ALONG
    if t < SHOT:
        _sisyphus(sh, first - lift, 1.0 if t < 1.5 else 3.1, t, False)
        _ball(sh, first, 56, -9 * _ease(t / 1.5))
    elif t < FIRST:
        _sisyphus(sh, TOP - lift + 24j * abs(np.sin(9 * t)), 3.5, t, True)
    for i in range(MEN):
        now = _runner(i, t)
        if now is None:
            continue
        push, p = now
        at = _climb(p)
        if push:
            _sisyphus(sh, at - lift, 1.0, t + i, False)
            _ball(sh, at, 50, -9 * _ease(p), "stone" if i % 3 == 2 else "ball")
        else:
            _sisyphus(sh, at - lift + 40j * abs(np.sin(7 * t + i)), 4.5, t + i, True)
    for k, when, m, y in ((0, 4.2, 1, 62), (1, 7.0, -1, 22), (2, 9.4, 1, 48), (3, 12.0, -1, 40)):
        x = -150 + 430 * (t - when)
        if -140 < x < W + 150:
            _dog(sh, (x if m > 0 else W - x) + 1j * (y + 16 * abs(np.sin(8 * t))), m, t)
    for k in order[1::2]:
        _ball(sh, P[k], R[k], turn[k], G0["kinds"][k])
    for k in range(5):
        x = -100 + (170 + 34 * k) * (t - 2.9 - 1.0 * k)
        if t > 2.9 + 1.0 * k:
            x = x % (W + 260) - 120
            y = 800 - 52 * k + 40 * np.sin(1.9 * t + k)
            _gull(sh, x + 1j * y, t, k, (None, "ball", None, "orange", "ball")[k])
    # branch and score
    shiver = 1 + 5 * storm
    sh.line(curve([-10 + 1010j, 90 + 1046j, 200 + 1040j, 330 + 1064j], 30), 13, NIGHT)
    for k in range(7):
        z = 20 + 48 * k + 1j * (1030 + 5 * k)
        e = np.exp(1j * (0.6 * (-1) ** k + 0.08 * shiver * np.sin(2 * shiver * t + k)))
        sh.fill(z + e * oval(32, 34, 13), OLIVE if k % 2 else OLIVE * 0.75)
    for joints, up, _ in bobs(st, f):
        sh.line(joints, 5, NIGHT)
        for q, r in ((joints[1], 24), (joints[2], 37)):
            sh.dot(q, r, col("#f08a1d"))
            sh.dot(q - 0.3 * r + 0.3j * r, 0.4 * r, SUN, 0.8)
            sh.fill(oval(q + up * r, 0.5 * r, 0.22 * r, 0.6), OLIVE)
    n = G0["score"][f]
    since = f - G0["score"].index(n)
    pop = 1 + 0.5 * np.exp(-0.35 * since) * (n > 0)
    end = t > 13.6
    sh.text("L'ABSURDE", 690 + 978j, 66, FOAM, 1, 0, "poster")
    sh.text("CAMUS", 690 + 896j, 66, FOAM, 1, 0, "poster")
    shake = 0.12 * storm * np.sin(23 * t)
    sh.text("∞" if end else str(n), 960 + 978j, (100 if end else 74) * pop, SUN, 1, shake, "poster")
    sh.text("0", 960 + 896j, 74, SUN, 1, -shake, "poster")


_ground = ground


def ground(st):
    back = _ground(st)
    town = back[:520, :560].astype(int)
    st.town = (abs(town - _byte(FOAM)).sum(-1) < 12) | (abs(town - _byte(ROSE)).sum(-1) < 12)
    st.town[:300] = False
    st.town |= abs(town - _byte(NIGHT)).sum(-1) < 12
    z = np.arange(W)[None] + 1j * (W - np.arange(W)[:, None])
    under = ((z - LOW) * (1j * ALONG).conjugate()).real < 0
    st.hill = under & (z.real > 560) | (z.imag < 200) & (z.real > 600)
    st.game = _match(st)
    return back


def finish():
    grain = (1 + 0.055 * noise(8, 0.7) + 0.02 * noise(9, 22)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * grain)
