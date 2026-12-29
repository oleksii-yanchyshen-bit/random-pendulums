"""For ten years he played on strings to an empty house, with a graviton in the front row that nobody had
invited. In 1984 the anomalies cancelled, and suddenly there was not a seat to be had.
Scratched out of black board, with a little gold."""

import numpy as np

from artists import Sheet, bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

BLACK, BONE, GOLD = col("#0d0c0d"), col("#f4efe2"), col("#f2b632")
WINE, TEAL = col("#b3243a"), col("#39b7ad")
NS, NP = 8, 13
YEAR, FLASH = 0.78, 7.8
STAGE = 366


def motion(rng):
    s, k = Scene(g=0.5, d=0.010, half=5.4), rng.uniform(0.9, 1.1)
    s.string = []
    for i in range(NS):
        x, line, m = -2.75 + 5.5 * i / (NS - 1), [], rng.integers(1, 4)
        amp = rng.uniform(1.1, 1.8) * rng.choice((-1, 1))
        for j in range(NP):
            q = s.node((x, 4.2 - 5.9 * j / (NP - 1)), 0.1, 0.09)
            if j in (0, NP - 1):
                s.drive[q] = ((0, 0), (1, 1), (0, 0))
            else:
                s.vel[q] = (amp * np.sin(np.pi * m * j / (NP - 1)), 0)
            if j:
                s.edge(line[-1], q, (26 + 5 * i) * k, "hide")
            line.append(q)
        s.string.append(line)
    s.hero = s.node((0, 0.45), 0.3, 1.2)
    _home(s, s.hero, 11)
    s.vel[s.hero] = (rng.uniform(1.2, 1.7) * rng.choice((-1, 1)), 0.4)
    s.loop, m = [], 12  # the uninvited closed string
    for i in range(m):
        a = 2 * np.pi * i / m
        q = s.node((0.0 + 0.62 * np.cos(a), -3.35 + 0.62 * np.sin(a)), 0.1, 0.07)
        _home(s, q, 1.3)
        s.vel[q] = (1.3 * np.cos(a) * np.cos(2 * a), 1.3 * np.sin(a) * np.cos(2 * a))
        s.loop.append(q)
    for i in range(m):
        s.edge(s.loop[i], s.loop[(i + 1) % m], 16 * k, "hide")
    for x in (-4.7, 4.7):
        top = s.node((x, 5.45), 0.1)
        s.drive[top] = _sway(rng, 0.08, 0.02, 0.4, 0.8)
        s.pendulum(top, 0.55, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.24), 0)
    return s


def _scratch(sh, z, dx, n, c, w=3.0, seed=0, a=1.0):
    """Short parallel cuts of the knife along the path ``z``."""
    r = np.random.default_rng(seed)
    p = curve(z, n) if len(z) > 2 else np.linspace(z[0], z[1], n)
    for q in p:
        sh.tape(
            q + dx * np.linspace(0, r.uniform(0.6, 1.0), 4),
            np.array([w, 1.2 * w, 0.8 * w, 0.4]),
            c,
            a,
        )


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * BLACK))
    for k in range(46):  # boards of the stage
        x = 24 * k
        sh.line([540 + (x - 540) * 0.72 + 1j * STAGE, x * 1.0 + 1j * (STAGE - 78)], 2.4, BONE, 0.55)
    sh.line([140 + 1j * STAGE, 940 + 1j * STAGE], 4, BONE)
    sh.line([1j * (STAGE - 78), W + 1j * (STAGE - 78)], 7, GOLD)
    for m in (-1, 1):  # curtains in folds
        for k in range(17):
            top, low = 540 + m * (540 - 17 * k), 540 + m * (540 - 9.5 * k)
            z = curve(
                [
                    top + 1000j,
                    (top + low) / 2 + 14 * m + 720j,
                    low - 10 * m + 560j,
                    low + 1j * (STAGE - 60),
                ],
                40,
            )
            sh.tape(z, np.linspace(7, 10, 40) * (0.55 + 0.45 * np.sin(1.3 * k) ** 2), WINE)
            if k % 3 == 1:
                sh.line(z + 4, 1.8, BONE, 0.6)
        z = 540 + m * 440 + 560j
        sh.line([z - 74, z + 74], 13, GOLD)
    for k in range(7):  # the pelmet
        x = 77 + 154 * k
        a = np.linspace(np.pi, 2 * np.pi, 24)
        for r in range(9, 82, 9):
            sh.line(
                x + (r * 0.96) * np.cos(a) + 1j * (1010 + r * np.sin(a)),
                4.6,
                WINE if r < 73 else GOLD,
            )
        sh.dot(x + 77 + 1000j, 9, GOLD)
    sh.fill([1010j, W + 1010j, W + 1080j, 1080j], BLACK)
    for k in range(60):
        sh.line([18 * k + 1016j, 18 * k + 9 + 1074j], 2.4, GOLD, 0.8)
    return sh.image


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.30:
        return BLACK
    if v[0] - v[2] > 0.12:
        return col("#c9a57e") if g < 0.55 else col("#efd9b4")
    return col("#6d6a68") if g < 0.55 else BONE


def _seat(sh, q, r):
    z = [
        q - 0.9 * r - 1.6j * r,
        q - 0.9 * r + 0.2j * r,
        q - 0.55 * r + 0.55j * r,
        q + 0.55 * r + 0.55j * r,
        q + 0.9 * r + 0.2j * r,
        q + 0.9 * r - 1.6j * r,
    ]
    sh.fill(z, BLACK, 1, WINE, 4)
    for k in range(5):
        sh.line(
            [q + (-0.55 + 0.27 * k) * r + 0.35j * r, q + (-0.6 + 0.3 * k) * r - 1.3j * r],
            2.6,
            WINE,
            0.85,
        )


def _back(sh, q, r, k, t, cheer):
    """Somebody seen from behind."""
    kind = k % 5
    c = (BONE, GOLD, TEAL, WINE, col("#cfa98a"))[(3 * k) % 5]
    if cheer > 0:
        for m in (-1, 1):  # clapping
            gap = 0.10 + 0.32 * abs(np.sin(11 * t + 1.7 * k))
            hand = q + 1j * 1.5 * r * cheer + gap * m * r
            sh.line(
                curve([q + 0.95 * m * r - 0.9j * r, q + 1.1 * m * r + 0.5j * r, hand], 12),
                0.30 * r,
                BLACK,
            )
            sh.line(
                curve([q + 0.95 * m * r - 0.9j * r, q + 1.1 * m * r + 0.5j * r, hand], 12),
                0.10 * r,
                c,
            )
            sh.dot(hand, 0.2 * r, BONE)
    sh.fill(
        loop(
            [
                q - 1.15 * r - 1.7j * r,
                q - 0.9 * r - 0.95j * r,
                q - 0.72j * r,
                q + 0.9 * r - 0.95j * r,
                q + 1.15 * r - 1.7j * r,
            ],
            40,
        ),
        BLACK,
        1,
        c,
        4,
    )
    z = oval(q, 0.66 * r, 0.78 * r)
    if kind == 1:
        z = loop(
            [
                q - 0.95 * r - 0.8j * r,
                q - 0.75 * r + 0.4j * r,
                q + 0.86j * r,
                q + 0.75 * r + 0.4j * r,
                q + 0.95 * r - 0.8j * r,
            ],
            40,
        )
    sh.fill(z, BLACK, 1, c, 4)
    for j in range(9):
        x = -0.5 + 0.125 * j
        y = 0.72 * np.sqrt(max(0.0, 1 - (x / 0.66) ** 2))
        if kind == 2:
            y *= 0.2
        sh.line([q + r * (x + 1j * y), q + r * (1.15 * x + 1j * (y - 0.62))], 2.6, c, 0.9)
    if kind == 0:
        for j in range(9):
            a = 0.3 + j * 0.32
            sh.line([q + 0.7 * r * np.exp(1j * a), q + 1.05 * r * np.exp(1j * a)], 4, c)
    if kind == 3:
        sh.dot(q + 0.95j * r, 0.27 * r, BLACK, 1, 1, 0, c, 4)


def _rose(sh, q, a, c):
    e = np.exp(1j * a)
    sh.line([q, q - 46 * e], 5, TEAL)
    sh.fill([q - 22 * e, q - 30 * e + 13j * e, q - 36 * e], TEAL)
    sh.dot(q, 17, c)
    sh.line(q + 10 * np.linspace(0.1, 1, 24) * np.exp(1j * np.linspace(0, 9, 24)), 3, BLACK)


def _bolt(sh, x, seed):
    r = np.random.default_rng(seed)
    y = np.linspace(1000, STAGE + 40, 9)
    z = x + np.cumsum(r.normal(0, 46, 9)) + 1j * y
    sh.line(z, 26, GOLD)
    sh.line(z, 11, BONE)
    for i in (3, 5):
        sh.line(z[i] + np.array([0, 60 - 50j, 44 - 110j]) * r.choice((-1, 1)), 9, BONE)


def paint(sh, st, f, t):
    s = st.s
    on = np.clip((t - FLASH) / 1.2, 0, 1)
    # the light on him
    z = [400 + 1010j, 520 + 1010j, 790 + 1j * STAGE, 290 + 1j * STAGE]
    for k in range(38):
        u = k / 37
        a, b = z[0] + (z[1] - z[0]) * u, z[3] + (z[2] - z[3]) * u
        sh.line([a + (b - a) * 0.05, b], 2.2 + 1.6 * on, GOLD, 0.30 + 0.35 * on)
    now = [curve(st.Z(st.node[np.array(line), f]), 60) for line in s.string]
    for i, p in enumerate(now):
        mean = 540 + 100 * (-2.75 + 5.5 * i / (NS - 1))
        p = mean + 1.0 * (p.real - mean) * (1 + 0.35 * on) + 1j * p.imag
        now[i] = p
    behind = [i for i in range(NS) if i % 2]
    for i in behind:
        sh.line(now[i], 6.5, GOLD if on > 0.5 else BONE)
    c = st.Z(st.node[s.hero, f])
    c = c + 14j * np.sin(6 * t) * on
    look = -0.4 - 1j if t < FLASH else np.exp(1j * (-np.pi / 2 + 1.0 * np.sin(1.7 * t)))
    if FLASH - 0.1 < t < FLASH + 0.6:
        look = 0.2 + 1j
    r = 134
    _sit(sh, st, c, r, _tilt(st, s.hero, f) + 0.07 * np.sin(3.1 * t), t, look, True, _tone, 1.3)
    for i in range(0, NS, 2):
        sh.line(now[i], 9, BLACK)
        sh.line(now[i], 6.5, GOLD if on > 0.5 else BONE)
    for m, i in ((-1, 1), (1, 6)):  # hands on the strings
        y = 560 + 90 * np.sin(2.6 * t + (0 if m < 0 else 2))
        p = now[i]
        q = p[np.argmin(abs(p.imag - y))]
        sh.line(
            curve([c + 150 * m - 205j, c + 225 * m - 170j, q + 16 * m - 14j], 16),
            50,
            col("#6d6a68"),
        )
        sh.dot(q, 27, BLACK, 1, 1, 0, col("#efd9b4"), 7)
        for k in range(3):
            sh.line([q, q - m * 30 + 1j * (18 - 17 * k)], 11, col("#efd9b4"))
    # an easel with the year
    year = min(1984, 1974 + int(t / YEAR))
    q = 862 + 470j
    pop = 1 + (0.35 * np.exp(-9 * (t % YEAR)) if t < FLASH else 0.10 * np.sin(8 * t))
    for m in (-1, 1):
        sh.line([q + 20 * m + 40j, q + 52 * m - 118j], 8, GOLD)
    sh.fill([q - 82 - 42j, q + 82 - 42j, q + 82 + 46j, q - 82 + 46j], BLACK, 1, GOLD, 7)
    sh.text(str(year), q - 20j * pop, 62 * pop, BONE if on < 0.5 else GOLD, 1, 0, "poster")
    if FLASH - 0.25 < t < FLASH + 0.55:
        if int(16 * t) % 3:
            _bolt(sh, 190, int(8 * t))
            _bolt(sh, 850, int(8 * t) + 7)
    if on > 0.3:  # what was left of the anomalies
        k = 1 + 0.06 * np.sin(7 * t)
        q = 540 + 905j
        for j in range(24):
            a = 2 * np.pi * j / 24 + 0.2 * t
            sh.line(
                [q + 230 * np.cos(a) + 72j * np.sin(a), q + 274 * np.cos(a) + 98j * np.sin(a)],
                6,
                GOLD,
            )
        sh.fill(oval(q, 214, 62), BLACK, 1, GOLD, 5)
        sh.text("496 − 496 = 0", q - 21j, 58 * k, BONE, 1, 0, "poster")
    # the house
    rows = ((250, 46, 11, 0.0), (150, 60, 9, 0.5), (38, 78, 7, 0.0))
    n = 0
    for j, (y, r_, m, shift) in enumerate(rows):
        for i in range(m):
            x = W * (i + 0.5) / m
            mine = j == 1 and i == m // 2
            q = x + 1j * y
            _seat(sh, q, r_)
            if not mine:
                u = np.clip((t - FLASH - 0.4 - 0.045 * ((7 * n) % 27)) / 0.35, 0, 1)
                if u > 0:
                    up = (1 - (1 - u) ** 2) + 0.25 * np.sin(np.pi * u)
                    _back(
                        sh,
                        q + 1j * r_ * (1.7 * up - 1.2 + 0.08 * np.sin(9 * t + n)),
                        r_ * 0.86,
                        n,
                        t,
                        u,
                    )
            n += 1
        if j == 1:
            L = curve(
                np.append(st.Z(st.node[np.array(s.loop), f]), st.Z(st.node[s.loop[0], f])), 80
            )
            mid = L.mean()
            L = mid + 22j + (L - mid) * (1.0 + 0.12 * on) + 12j * abs(np.sin(6 * t)) * (0.3 + on)
            mid = L.mean()
            sh.fill(L, BLACK)
            sh.line(L, 17, TEAL)
            sh.line(L, 5, BONE)
            for d in (-20, 20):  # from behind the head it looks back at us now and then
                back = np.sin(0.9 * t) > 0.2 or t > FLASH + 2
                if back:
                    sh.dot(mid + d + 8j, 11, BONE)
                    sh.dot(mid + d + 8j + 4 * np.exp(1j * 1.2 * np.sin(t)), 5, BLACK)
            if np.sin(0.9 * t) > 0.2 or t > FLASH + 2:
                sh.line(
                    mid - 8j + 17 * np.exp(1j * np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 10)),
                    5,
                    BONE,
                )
            if t > FLASH + 1.6:  # now it has the best seat
                w = mid + 72j
                sh.fill(
                    [
                        w + v
                        for v in (-36 - 8j, -44 + 34j, -18 + 12j, 40j, 18 + 12j, 44 + 34j, 36 - 8j)
                    ],
                    GOLD,
                    1,
                    BLACK,
                    3,
                )
            elif t < FLASH and (t % 2.4) < 0.9:  # polite applause of one
                w = (t % 2.4) / 0.9
                sh.text("clap", mid + 104 + 1j * (30 + 40 * w), 30, TEAL, 1 - w)
    for k in range(26):
        u = (t - FLASH - 1.2 - 0.21 * k) / 1.15
        if 0 < u < 1:
            r1 = np.random.default_rng(k)
            a, b = r1.uniform(60, 1020) + 200j, r1.uniform(300, 780) + 1j * (STAGE + 6)
            _rose(
                sh, a + (b - a) * u + 4j * 330 * u * (1 - u), 6 * u + k, (WINE, GOLD, BONE)[k % 3]
            )
        elif u >= 1:
            r1 = np.random.default_rng(k)
            r1.uniform(60, 1020)
            b = r1.uniform(300, 780) + 1j * (STAGE + 6)
            _rose(sh, b - 12j, 0.2 + k % 3, (WINE, GOLD, BONE)[k % 3])
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, GOLD)
        q = joints[2]
        X = lambda x, y: q + 34 * up * (y - 1j * x)
        sh.fill([X(-0.5, 1), X(0.5, 1), X(0.9, -0.8), X(-0.9, -0.8)], BLACK, 1, GOLD, 6)
        for a in np.linspace(-0.7, 0.7, 4):
            e = -up * np.exp(1j * a)
            sh.line([q + 40 * e, q + 72 * e], 4.5, GOLD)
        sh.dot(joints[1], 10, GOLD)
    if FLASH < t < FLASH + 0.18:
        sh.fill([0, W, W + 1j * W, 1j * W], BONE, 0.8 * (1 - (t - FLASH) / 0.18))


def finish():
    """The board shows through where the knife was light."""
    chalk = np.clip(0.93 + 0.10 * noise(61, 0.7), 0.6, 1.08).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * chalk)
