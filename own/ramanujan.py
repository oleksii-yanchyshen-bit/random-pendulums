"""One and two and three and so on for ever make -1/12, he wrote to Hardy, and added that he might be
sent to the lunatic asylum for it. Here it is weighed: row after row of double pendulums is
hung on a spring balance; the needle goes round and round, and stops a little below nought. So
the weights are lighter than nothing, and fall upwards. In the manner of Indian lorry painting."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, _byte
from oscillators import dangle, network
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, CREAM = col("#1c1a2b"), col("#fff3d2")
YELLOW, RED, GREEN = col("#ffc91f"), col("#e2332d"), col("#1f9a58")
BLUE, PINK, ORANGE = col("#1c6fb8"), col("#f0569a"), col("#f47a20")
SKY = col("#17a6b4")
ROWS = 6
COME = (0.5, 1.4, 2.3, 3.1, 3.8, 4.4)  # when each row is hung
LAST = 7.0  # the needle stops
DIAL = 540 + 808j


def motion(rng):
    s = Scene(g=9.0, d=0.0, half=5.4)
    s.hero = s.node((-3.85, -2.75), 0.5, 1.6)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.5, 0.9) * rng.choice((-1, 1)), rng.uniform(0.7, 1.1))
    s.hardy = s.node((3.95, -2.9), 0.4, 1.2)
    _home(s, s.hardy, 20)
    s.vel[s.hardy] = (rng.uniform(0.4, 0.7), rng.uniform(0.9, 1.3))
    for x in (-4.6, -3.7, 3.7, 4.6):  # tassels against the evil eye
        top = s.node((x, 3.85), 0.1)
        s.drive[top] = _sway(rng, 0.14, 0.06, 0.5, 0.9)
        s.pendulum(top, 0.62, rng.uniform(1.2, 2.5) * rng.choice((-1, 1)), (0.15, 0.24), 0)
    s.seed = int(rng.integers(1 << 30))
    return s


def _lotus(sh, q, r, c, turn=0.0, n=8):
    for a, m, ink in ((0, 1.0, c), (np.pi / n, 0.72, CREAM)):
        for k in range(n):
            e = m * r * np.exp(1j * (2 * np.pi * k / n + a + turn))
            z = [q, q + e * (0.55 + 0.27j), q + e, q + e * (0.55 - 0.27j)]
            sh.fill(curve([*z, z[0]], 18), ink, 1, INK, 3)
    sh.dot(q, 0.24 * r, YELLOW, 1, 1, 0, INK, 3)


def _peacock(sh, q, m, r):
    """It looks to the middle of the board, of course."""
    for k in range(9):
        e = r * np.exp(1j * (np.pi / 2 + m * (0.35 + 0.22 * k)))
        sh.line([q, q + 2.3 * e], 0.24 * r, INK)
        sh.line([q, q + 2.3 * e], 0.14 * r, GREEN)
        sh.dot(q + 2.35 * e, 0.31 * r, GREEN, 1, 1, 0, INK, 3)
        sh.dot(q + 2.35 * e, 0.19 * r, YELLOW)
        sh.dot(q + 2.35 * e, 0.11 * r, BLUE)
    z = [q - 0.4j * r, q + 0.8 * m * r - 0.1j * r, q + 0.75 * m * r + 0.9j * r]
    z += [q + 0.95 * m * r + 1.7j * r, q + 0.45 * m * r + 1.75j * r, q - 0.3 * m * r + 0.6j * r]
    sh.fill(loop(z, 50), BLUE, 1, INK, 5)
    h = q + 0.72 * m * r + 1.62j * r
    sh.fill(
        [h + 0.2 * m * r + 0.12j * r, h + 0.62 * m * r - 0.06j * r, h + 0.18 * m * r - 0.14j * r],
        YELLOW,
        1,
        INK,
        3,
    )
    sh.dot(h, 0.12 * r, CREAM)
    sh.dot(h, 0.06 * r, INK)
    for k in (-1, 0, 1):
        sh.line([h + 0.2j * r, h + (0.2 * k + 0.62j) * r], 4, INK)
        sh.dot(h + (0.2 * k + 0.62j) * r, 6, PINK)


def ground(st):
    r = np.random.default_rng(st.s.seed)
    # the triangle of 21 hooks on springs; gravity changes its mind
    st.row = np.repeat(np.arange(ROWS), np.arange(1, ROWS + 1))
    st.col = np.concatenate([np.arange(k + 1) for k in range(ROWS)])
    z = 540 + (st.col - st.row / 2) * 122 + 1j * (648 - 64 * st.row)
    n, first = len(z), np.cumsum(np.arange(ROWS + 1))
    at = lambda i, j: first[i] + j
    edges = [(n, 0)]
    for i in range(ROWS):
        for j in range(i + 1):
            if i + 1 < ROWS:
                edges += [(at(i, j), at(i + 1, j)), (at(i, j), at(i + 1, j + 1))]
            if j < i:
                edges.append((at(i, j), at(i, j + 1)))
    st.edges = edges
    top = DIAL - 100j
    here = np.array([np.count_nonzero(np.array(COME) + 0.12 <= f / 24) for f in range(st.T + 1)])
    kick = r.normal(0, 1, (ROWS, n)) + 1j * r.normal(0, 1, (ROWS, n))

    def force(t, z, v):
        F = np.zeros(n + 1, complex)
        k = here[min(int(t * 24), st.T)]
        on = st.row < k
        F[:n] = np.where(on, -26j, 0)  # pixels, units of its own
        if t > LAST:
            F[:n] = 150j * min(1.0, 3 * (t - LAST))
        for i, c in enumerate(COME):
            u = t - c - 0.12
            if 0 < u < 0.10:
                F[:n] += (700 * kick[i] - 1500j) * (st.row <= i) / (i + 2)
        if LAST - 1.8 < t < LAST:
            F[:n] += 260 * np.sin(21 * t + 2.0 * st.col + st.row)
        return F

    pin = np.append(z, top)
    st.net = network(st.T, pin, edges, 60.0, drag=0.9, held=(n,), force=force, steps=12)
    late = np.clip((np.arange(st.T) / 24 - LAST) * 3, 0, 1)[:, None]
    # the balance itself comes down, so that there is room to fall up
    u = np.clip((np.arange(st.T) / 24 - LAST - 0.2) / 1.5, 0, 1)
    st.sink = -405j * u * u * (3 - 2 * u)
    st.net = st.net + (st.sink * 205 / 405)[:, None]
    a = r.uniform(0.5, 1.6, (2, n)) * r.choice((-1, 1), (2, n))
    st.hang = dangle(
        st.net[:, :n], a, (36, 36), r.uniform(-4, 4, (2, n)), 7.0, 0.04, extra=-14j * late, px=70.0
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * YELLOW))
    sh.fill([0, W, W + 1j * W, 1j * W], RED)
    for k in range(27):  # the border
        for q, c in (
            (20 + 40 * k, 0),
            (20 + 40 * k + 1j * W, 0),
            (20j + 40j * k, 0),
            (W + 20j + 40j * k, 0),
        ):
            sh.dot(q, 27, (GREEN, YELLOW, BLUE)[k % 3], 1, 1, 0, INK, 4)
            sh.dot(q, 12, CREAM)
    p = [42 + 42j, W - 42 + 42j, W - 42 + 1j * (W - 42), 42 + 1j * (W - 42)]
    sh.fill(p, SKY, 1, INK, 9)
    c = 540 + 560j
    for k in range(32):  # rays
        if k % 2:
            continue
        a, b = np.exp(1j * np.pi * k / 16), np.exp(1j * np.pi * (k + 1) / 16)
        sh.fill(
            [
                c,
                c + 470 * a / max(abs(a.real), abs(a.imag)),
                c + 470 * b / max(abs(b.real), abs(b.imag)),
            ],
            SKY * 0.80 + 0.2,
        )
    sh.fill([44 + 44j, W - 44 + 44j, W - 44 + 128j, 44 + 128j], ORANGE, 1, INK, 7)
    sh.text("SUM  OK  PLEASE", 560 + 70j, 42, CREAM, 1, 0, "DejaVu Serif")
    sh.fill([44 + 950j, W - 44 + 950j, W - 44 + 1036j, 44 + 1036j], GREEN, 1, INK, 7)
    for k in range(13):
        q = 540 + 78 * (k - 6) + 993j
        sh.line([q - 39 - 22j, q - 39 + 22j], 5, CREAM)
        _lotus(sh, q, 27 if k % 2 else 21, (YELLOW, PINK, ORANGE)[k % 3])
    _peacock(sh, 165 + 640j, 1, 48)
    _peacock(sh, W - 165 + 640j, -1, 48)
    for q, size, ink in (
        (330 + 175j, 46, PINK),
        (750 + 175j, 46, PINK),
        (450 + 165j, 32, YELLOW),
        (630 + 165j, 32, YELLOW),
        (540 + 178j, 48, RED),
    ):
        _lotus(sh, q, size, ink)
    return sh.image


def _needle(st, t):
    """Turns of the needle; 0 is nought, a whole turn is 24."""
    n = 0.0
    for k, c in enumerate(COME):
        u = max(0.0, t - c - 0.12)
        n += (k + 1) / 24 * (1 - np.exp(-5 * u) * np.cos(13 * u)) * (u > 0)
    if t > COME[-1] + 0.6:  # and so on
        u = min(t, LAST) - COME[-1] - 0.6
        n += 0.9 * u**2.6
    if t > LAST:
        u = t - LAST
        end = -1 / 12 / 2.2
        n = end + (n % 1 - end) * np.exp(-3.4 * u) * np.cos(16 * u)
    return n


def _dial(sh, st, f, t):
    q, r = DIAL + st.sink[f] + (6 * np.sin(33 * t) if COME[-1] + 0.6 < t < LAST else 0), 104
    sh.dot(q, r + 16, RED, 1, 1, 0, INK, 7)
    for k in range(20):
        sh.dot(q + (r + 8) * np.exp(1j * np.pi * k / 10), 6, YELLOW)
    sh.dot(q, r, CREAM, 1, 1, 0, INK, 6)
    for k in range(24):
        e = np.exp(1j * (np.pi / 2 - 2 * np.pi * k / 24))
        sh.line(
            [q + (r - 6) * e, q + (r - (22 if k % 6 == 0 else 14)) * e], 5 if k % 6 == 0 else 3, INK
        )
    sh.text("0", q + 58j, 27, INK)
    n = _needle(st, t)
    late = t > LAST + 0.4
    if late:
        sh.text("−1/12", q - 55j, 33, RED, 1, 0, "DejaVu Serif")
    elif t > COME[-1] + 0.6:
        sh.text("∞", q - 62j, 46, RED)
    else:
        k = sum(t > c + 0.12 for c in COME)
        sh.text(str(k * (k + 1) // 2), q - 60j, 36, INK)
    e = np.exp(1j * (np.pi / 2 - 2 * np.pi * n))
    sh.fill([q - 20 * e + 9j * e, q + 82 * e, q - 20 * e - 9j * e], RED, 1, INK, 4)
    sh.dot(q, 13, YELLOW, 1, 1, 0, INK, 4)


def _hardy(sh, q, t, shock):
    skin = col("#f2c3a0")
    sh.fill(
        [q - 112 - 230j, q - 90 - 62j, q - 36 - 26j, q + 36 - 26j, q + 90 - 62j, q + 112 - 230j],
        INK,
        1,
        INK,
        6,
    )
    sh.fill([q - 34 - 30j, q + 34 - 30j, q - 105j], CREAM, 1, INK, 4)
    sh.fill([q - 18 - 44j, q + 18 - 44j, q + 10 - 100j, q - 10 - 100j], RED, 1, INK, 4)
    sh.dot(q + 30j, 66, skin, 1, 1.12, 0, INK, 6)
    jump = (24 + 9 * np.sin(17 * t)) * shock  # his bowler
    h = q + 1j * (74 + jump)
    a = np.linspace(0, np.pi, 24)
    sh.fill(h + 66 * np.cos(a) + 68j * np.sin(a), INK, 1, INK, 5)
    sh.line([h - 92, h + 92], 17, INK)
    sh.line([h - 60 + 13j, h + 60 + 13j], 10, PINK)
    for m in (-1, 1):
        r = 15 + 9 * shock
        sh.dot(q + 25 * m + 40j, r, CREAM, 1, 1, 0, INK, 4)
        sh.dot(q + 25 * m - 5 * (1 - shock) + 44j + 5j * shock, 6, INK)
        sh.line([q + 12 * m + (62 + 9 * shock) * 1j, q + 42 * m + (66 + 5 * shock) * 1j], 8, INK)
    sh.dot(q + 23j - 12j, 10, ORANGE * 0.4 + skin * 0.6, 1, 1, 0, INK, 3)
    if shock > 0.3:
        sh.dot(q - 20j, 17, INK, 1, 1.25)
    else:
        sh.line([q - 18 - 18j, q + 18 - 16j], 8, INK)
    a = 0.5 * np.sin(4.7 * t) + 1.3 * shock * np.sin(9 * t)  # the monocle on its string
    b = 0.8 * np.sin(5.9 * t + 1) + 1.9 * shock * np.sin(7 * t)
    one = q + 25 + 22j - 44j * np.exp(1j * a)
    two = one - 40j * np.exp(1j * b) if shock > 0.3 else q + 25 + 40j
    sh.line([q + 58 - 40j, one, two], 3, YELLOW)
    sh.dot(two, 25, CREAM, 0.35, 1, 0, INK, 6)
    sh.ring(two, 25, 3, YELLOW)


def paint(sh, st, f, t):
    s, n = st.s, len(st.row)
    net, hang = st.net[f], st.hang[:, f]
    pops = np.clip((t - np.array(COME)) / 0.22, 0, 1)
    size = pops * (1 + 0.5 * np.sin(np.pi * pops))
    for a, b in st.edges:
        k = max(st.row[b], st.row[a] if a < n else 0)
        if pops[k] <= 0:
            continue
        z = helix(net[a], net[b], 9 if a == n else 6, 13 if a == n else 9)
        sh.line(z, 9, INK)
        sh.line(z, 4, CREAM)
    inks = (RED, YELLOW, PINK, GREEN, ORANGE, BLUE)
    for j in range(n):
        g = size[st.row[j]]
        if g <= 0:
            continue
        h, one, two = hang[:, j]
        c = inks[st.row[j]]
        up = (one - two) / (abs(one - two) + 1e-6)
        sh.line([h, one, two], 9, INK)
        sh.line([h, one, two], 4, CREAM)
        sh.dot(h, 13 * g, CREAM, 1, 1, 0, INK, 4)
        sh.dot(one, 12 * g, c, 1, 1, 0, INK, 4)
        X = lambda x, y: two + g * up * (y - 1j * x)  # a brass weight with its number
        sh.dot(X(0, 13), 9 * g, c, 1, 1, 0, INK, 4)
        z = [X(-17, 8), X(17, 8), X(25, -24), X(-25, -24)]
        sh.fill(z, c, 1, INK, 5)
        turn = np.angle(up) - np.pi / 2
        ink = INK if st.row[j] == 1 else CREAM
        sh.text(str(st.row[j] + 1), X(0, -18), 26 * g + 0.1, ink, 1, turn)
    _dial(sh, st, f, t)
    for joints, up, k in bobs(st, f):  # tassels
        sh.line(joints, 7, INK)
        sh.line(joints, 3, YELLOW)
        _lotus(sh, joints[1], 25, (PINK, RED)[k % 2], 2 * t, 6)
        z = joints[2]
        for j in range(5):
            e = -44 * up * np.exp(1j * (0.18 * (j - 2) + 0.12 * np.sin(9 * t + j)))
            sh.line([z, z + e], 9, INK)
            sh.line([z, z + e], 5, (INK * 1.5, RED)[j % 2])
        sh.dot(z, 16, YELLOW, 1, 1, 0, INK, 4)
    shock = float(np.clip((t - LAST - 0.3) * 5, 0, 1))
    hero, hardy = st.Z(st.node[s.hero, f]), st.Z(st.node[s.hardy, f])
    for k in range(20):  # a garland for him
        e = np.exp(2j * np.pi * k / 20 + 0.3j * t)
        sh.dot(hero + 6j + 136 * e, 21, (ORANGE, YELLOW)[k % 2], 1, 1, 0, INK, 3)
    sh.dot(hero + 6j, 128, PINK, 1, 1, 0, INK, 5)
    look = (net[0] - hero) / abs(net[0] - hero)
    _sit(sh, st, hero, 92, 0.07 * np.sin(2.3 * t), t, look if t < LAST + 1 else 1.0, True)
    _hardy(sh, hardy, t, shock)


def finish():
    grain = 1 + 0.018 * noise(6, 0.8) + 0.02 * noise(7, 30)
    chip = np.clip(noise(8, 1.4) + 0.5 * noise(9, 20) - 2.3, 0, 1)[..., None]
    tin = col("#8f8a86")

    def go(im):
        v = im.astype(np.float32) / 255 * grain[..., None]
        return _byte(v + (tin - v) * 0.8 * chip)

    return go
