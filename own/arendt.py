"""Evil can be banal: nobody has to be a monster, it is enough that nobody thinks. The clerks nod and stamp
until the smoke of her cigarette reaches them as a question; then the paper flies. One line of a pen and
some rubber stamps, after Saul Steinberg."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

PEN, PAPER, RED, VIOLET = col("#1a1a1e"), col("#faf7ee"), col("#c22b2b"), col("#5a3fa0")
DESKS = ((0.55, 2.5), (2.4, 2.5), (4.25, 2.5), (0.95, -0.35), (2.7, -0.35), (4.45, -0.35))
ORDER = (3, 0, 4, 1, 2)  # who wakes up, one after the other; the sixth never does
SQUARE = ((-1, -1), (1, -1), (1, 1), (-1, 1))
WAKE = {k: 3.0 + 2.1 * i for i, k in enumerate(ORDER)}
INKS = [col(c) for c in ("#f2c230", "#5aa9d6", "#ef8f7a", "#7dbb6b", "#c79be0", "#bbbbbb")]


def motion(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.clerks = []
    for i, (x, y) in enumerate(DESKS):
        seat = s.node((x, y - 0.75), 0.1)
        s.drive[seat] = ((0, 0.05), (1, 2.0), (0, i))
        q = s.node((x, y + 0.25), 0.3, 0.5)
        _home(s, q, 3.0)
        s.edge(seat, q, 15 * k, "neck")
        s.vel[q] = (rng.uniform(0.8, 1.4) * rng.choice((-1, 1)), rng.uniform(1.6, 2.4))
        s.clerks.append(q)
    s.hero = s.node((-3.2, -1.2), 0.4, 2.0)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), 0.6)
    for x in (-4.3, -3.1, -1.9, -0.7):  # stamps on their hooks
        top = s.node((x, 4.35), 0.1)
        s.drive[top] = _sway(rng, 0.22, 0.05, 0.6, 1.0)
        s.pendulum(
            top,
            rng.uniform(0.5, 0.7),
            rng.uniform(1.2, 2.3) * rng.choice((-1, 1)),
            (0.12, 0.28),
            1.0,
        )
    return s


def _pen(sh, z, w=3.2, c=PEN, seed=0):
    z = np.asarray(z, complex)
    k = np.arange(len(z))
    sh.line(z + 0.9 * (np.sin(1.9 * k + seed) + 1j * np.cos(2.3 * k + seed)), w, c)


def ground(st):
    sh = Sheet(_byte(PAPER * (1 + 0.012 * noise(1, 0.9))[..., None]))
    for i, (x, y) in enumerate(DESKS):  # desks, all alike
        q = 540 + 100 * x + 1j * (540 + 100 * y - 88)
        for d in (0, 5):
            _pen(sh, [q - 84 + 1j * d, q + 84 + 1j * d], 3, PEN, i)
        for m in (-1, 1):
            _pen(sh, [q + 74 * m, q + 70 * m - 92j], 3, PEN, m)
            _pen(sh, [q + 62 * m, q + 60 * m - 92j], 2.2, PEN, m)
        _pen(sh, [q - 120 - 92j, q + 120 - 92j], 2, PEN, 3)
    _pen(sh, [15 + 978j, 520 + 978j], 5)
    for k in range(24):  # stairs without a banister
        x, y = 330 + 30 * k, 60 + 9.0 * k
        _pen(sh, [x + 1j * y, x + 30 + 1j * y, x + 30 + 1j * (y + 9)], 2.6)
    r = np.random.default_rng(11)
    st.loose = []  # sheets of paper: when each flies up, from which desk, how it flutters
    for k, wake in WAKE.items():
        for j in range(11):
            st.loose.append((wake + 0.09 * j + r.uniform(0, 0.3), k, *r.uniform(-1, 1, 5)))
    st.marks = [  # what the stamps hit when nobody aims any more
        (t, 60 + 960 * r.uniform() + 1j * (50 + 940 * r.uniform()), r.uniform(-1.2, 1.2), k)
        for k, t in enumerate(np.sort(r.uniform(3.4, 14.4, 26)))
    ]
    return sh.image


def _flying(sh, start, t, v):
    """A sheet that somebody has thrown away; it sails down in swings, and is picked up again."""
    a, b, c, d, e = v
    u = t - start
    q = 1j * (430 * (1 - np.exp(-1.6 * u)) - 118 * u) + 260 * a * (1 - np.exp(-0.8 * u))
    q += (70 + 30 * b) * np.sin((2.3 + 0.6 * c) * u + 3 * d) + 55 * np.sin(0.9 * u + e)
    turn = 0.9 * np.cos((2.3 + 0.6 * c) * u + 3 * d) + 1.5 * e * np.exp(-u)
    return q, turn, np.cos(3.1 * u + 2 * c)


def _seal(sh, q, r, c, turn, words="OK", a=0.8):
    """The print of a rubber stamp, never quite complete."""
    sh.ring(q, r, 0.10 * r, c, a)
    sh.ring(q, 0.72 * r, 0.05 * r, c, a)
    e = np.exp(1j * turn)
    sh.text(words, q - 0.24j * r * e, 0.72 * r, c, a, turn, "poster")
    for k in range(20):
        b = turn + 2 * np.pi * k / 20
        sh.line([q + 0.79 * r * np.exp(1j * b), q + 0.88 * r * np.exp(1j * b)], 0.05 * r, c, a)
    for k in range(5):
        z = q + r * 0.9 * np.sin(5 * k + q.real) * np.exp(1j * (2.4 * k + q.imag))
        sh.dot(z, 0.07 * r, PAPER, 0.8)


def _clerk(sh, q, seat, k, t, on, wake):
    """On: a colour spreads in him; before that he is the print of a stamp."""
    z = helix(seat, q - 40j, 5, 13)
    sh.line(z, 3, PEN)
    sh.dot(q, 57, PAPER)
    if on:
        g = min(1.0, (t - wake) / 0.7)
        sh.dot(q + 3 - 3j, 57 * g, INKS[k])
    sh.line(oval(q, 57, 57, 0, True), 3.5, PEN)
    if not on:  # his face is a finger's print, like all the others
        for r in range(6, 54, 6):
            a = np.linspace(0.35, 2 * np.pi - 0.35, 40) + np.pi / 2
            sh.line(
                q - 4j + r * (0.82 * np.cos(a) + 1j * 1.02 * np.sin(a)) + 1.5 * np.sin(5 * a + r),
                2,
                VIOLET,
                0.6,
            )
    for m in (-1, 1):
        e = q + 17 * m + 6j
        if on:
            sh.dot(e, 10, SNOW, 1, 1, 0, PEN, 2.5)
            sh.dot(e + (-4 + 5j if k % 2 else 3 + 5j), 4, PEN)
            up = 7 * min(1.0, (t - wake) / 0.3) + 3 * np.sin(2 * t + k)
            sh.line(e + 1j * (13 + up) + 11 * np.exp(1j * np.linspace(0.5, 2.6, 7)) - 6j, 3, PEN)
        else:
            sh.line([e - 9, e + 9], 4, PEN)
    if on:
        sh.line(oval(q - 21j, 6, 5 + 2 * np.sin(3 * t + k), 0, True), 3, PEN)
    else:
        sh.line([q - 12 - 22j, q + 12 - 22j], 3.5, PEN)
    hat = 1j * 46 * abs(np.sin(4.6 * (t - wake) + k)) if on else 0
    q = q + hat
    sh.fill(
        [q - 48 + 46j, q + 48 + 46j, q + 31 + 58j, q + 28 + 94j, q - 28 + 94j, q - 31 + 58j],
        INKS[k] if on else PEN,
        1,
        PEN,
        3,
    )


def _question(sh, q, r, turn, c, w):
    a = np.linspace(np.pi * 0.95, -np.pi * 0.45, 30)
    z = np.concatenate(
        [0.5j + 0.52 * np.exp(1j * a), curve([0.12 + 0.02j, 0.0 - 0.18j, 0.0 - 0.42j], 8)]
    )
    e = r * np.exp(1j * turn)
    sh.line(q + e * z, w, c)
    sh.dot(q - 0.78j * e, 0.75 * w, c)


def paint(sh, st, f, t):
    s = st.s
    man = st.Z(st.node[s.hero, f])
    for at, q, turn, k in st.marks:
        if t >= at:
            _seal(
                sh,
                q,
                34 * (1 + 1.2 * max(0, 1 - (t - at) / 0.12)),
                (RED, VIOLET)[k % 2],
                turn,
                "OK",
                0.5,
            )
    period = 0.75
    for k, n in enumerate(s.clerks):
        q, base = st.Z(st.node[n, f]), 540 + 100 * DESKS[k][0] + 1j * (540 + 100 * DESKS[k][1] - 88)
        wake = WAKE.get(k, 99.0)
        on = t >= wake
        done = int(min(t, wake) / period + 0.13 * k)
        for j in range(max(0, done - 7), done):  # what they have passed so far
            p = base - 34 + 8 * np.sin(4 * j + k) + 1j * (12 + 5 * (j % 6))
            sh.fill([p - 32, p + 26, p + 34 + 9j, p - 24 + 9j], SNOW, 1, PEN, 2)
        if done:
            _seal(sh, base - 32 - 47j, 27, (RED, VIOLET)[k % 2], 0.5 * np.sin(3 * done + k), "OK")
        u = (min(t, wake) / period + 0.13 * k) % 1
        lift = (np.sin(np.pi * u) ** 2 if u > 0.0 else 0) * 62 if not on else 0
        hand = base + (-34 if not on else 40) + 1j * (52 + lift)
        sh.line(
            curve(
                [
                    q - 38 - 26j if not on else q + 36 - 26j,
                    0.5 * (q + hand) - 22 - 20j if not on else q + 60 - 60j,
                    hand,
                ],
                12,
            ),
            4,
            PEN,
        )
        sh.fill(
            [
                hand - 20 - 34j,
                hand + 20 - 34j,
                hand + 20 - 22j,
                hand + 7 - 18j,
                hand + 7,
                hand - 7,
                hand - 7 - 18j,
                hand - 20 - 22j,
            ],
            (RED, VIOLET)[k % 2],
            1,
            PEN,
            3,
        )
        sh.dot(hand + 5j, 11, (RED, VIOLET)[k % 2], 1, 1, 0, PEN, 3)
        _clerk(sh, q - (0 if on else 1j * max(0, 12 - lift)), base + 5j, k, t, on, wake)
        if on:  # now there are two who ask
            v = 0.5 * (t - wake)
            _question(
                sh,
                q + 62 + 1j * (62 + 8 * np.sin(2 * t + k)),
                34 * min(1, 2 * v),
                0.2 * np.sin(1.7 * t + k),
                INKS[k] * 0.75,
                7,
            )
    for start, k, *v in st.loose:
        if t < start:
            continue
        q, turn, fold = _flying(sh, start, t, v)
        q += 540 + 100 * DESKS[k][0] + 1j * (540 + 100 * DESKS[k][1] - 60)
        q = (q.real % (W + 120)) - 60 + 1j * ((q.imag + 60) % (W + 120) - 60)
        e = np.exp(1j * turn)
        page = [q + e * (x * 25 + 1j * y * 33 * (0.35 + 0.65 * abs(fold))) for x, y in SQUARE]
        sh.fill(page, SNOW, 1, PEN, 2.5)
        for y in (0.5, 0.15, -0.2):
            sh.line(
                [
                    page[0] * (1 - y) / 2 + page[3] * (1 + y) / 2 + 9 * e,
                    page[1] * (1 - y) / 2 + page[2] * (1 + y) / 2 - 9 * e,
                ],
                2,
                PEN,
                0.6,
            )
        if v[0] > 0.2:
            sh.ring(q + e * 6, 11, 3, (RED, VIOLET)[k % 2], 0.8)
    # she thinks, therefore she smokes
    tone = lambda v: (
        lambda g, u: PEN if g < 0.32 else (RED if u[0] - u[1] > 0.32 and g < 0.55 else SNOW)
    )(float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15))), np.clip(v, 0, 1))
    draw = min(1.0, abs((t % 2.1) - 0.9) / 0.5)
    ahead = next((WAKE[k] for k in ORDER if WAKE[k] > t), 99.0)
    to = next((k for k in ORDER if WAKE[k] > t), 5)
    aim = st.Z(st.node[s.clerks[to], f]) - man
    _sit(sh, st, man, 125, _tilt(st, s.hero, f), t, aim / abs(aim), True, tone, 1.0)
    for k in range(9):  # hatching on the suit
        x = man - 150 + 26 * k - 268j
        _pen(sh, [x, x + 24 + 62j - 1j * abs(k - 4) * 6], 2.4, PAPER, k)
    hand = man + 172 - 118j + 40j * (1 - draw) - 32 * (1 - draw)
    sh.line(curve([man + 190 - 270j, man + 214 - 190j, hand], 14), 34, PEN)
    for j in range(4):
        sh.line([hand - 6 + 1j * (12 * j - 20), hand + 22 + 1j * (13 * j - 16)], 11, PEN)
        sh.line([hand - 6 + 1j * (12 * j - 20), hand + 22 + 1j * (13 * j - 16)], 6, SNOW)
    tip = hand + 58 + 50j
    sh.line([hand + 10 + 12j, tip], 11, PEN)
    sh.line([hand + 10 + 12j, tip], 6, SNOW)
    sh.dot(tip, 6 + 1.5 * np.sin(9 * t), RED)
    x = np.linspace(0, 1, 160)  # the smoke is the same line that draws everything
    thread = (
        tip
        + 1j * 300 * x
        + 90 * x * np.sin(9 * x - 3 * t)
        + 74 * x**2 * np.exp(1j * (27 * x - 5 * t))
    )
    _pen(sh, thread, 3)
    for k in ORDER:  # a question travels to somebody
        u = (t - WAKE[k] + 1.9) / 1.9
        if 0 <= u < 1:
            goal = st.Z(st.node[s.clerks[k], f])
            way = curve([tip, tip + 40 + 190j, 0.5 * (tip + goal) + 120j, goal], 60)
            q = way[int(59 * u * u * (3 - 2 * u))]
            _question(
                sh,
                q,
                26 + 52 * np.sin(np.pi * min(1, u * 0.75 + 0.2)),
                0.35 * np.sin(6 * t),
                PEN,
                8,
            )
    if ahead == 99.0 and t > 13.0:  # but the last one approves even that
        hop = max(0.0, 1 - (t - 13.0) / 0.25)
        _seal(sh, 905 + 205j, 128 * (1 + hop), RED, -0.2, "OK", 1)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 3.5, PEN)
        q = joints[-1]
        X = lambda x, y: q + 34 * up * (y - 1j * x)
        sh.dot(X(0, 0.7), 17, (VIOLET, RED)[k % 2], 1, 1, 0, PEN, 3)
        sh.fill(
            [
                X(-0.25, 0.4),
                X(0.25, 0.4),
                X(0.3, -0.5),
                X(1.0, -0.7),
                X(1.0, -1.2),
                X(-1.0, -1.2),
                X(-1.0, -0.7),
                X(-0.3, -0.5),
            ],
            (VIOLET, RED)[k % 2],
            1,
            PEN,
            3,
        )
