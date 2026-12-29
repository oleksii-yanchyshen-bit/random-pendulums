"""Two sides of the index theorem have nothing in common and carry one bridge. Two engineers once
sat like this to explain the Forth Bridge outside Edinburgh. A blueprint."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

BLUE, DEEP, PALE = col("#1c4f8f"), col("#0f2f5e"), col("#e9f1f2")


def motion(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.seat = s.node((0, -2.35), 0.4, 1.5)
    _home(s, s.seat, 3)
    s.vel[s.seat] = (rng.choice((-1, 1)) * rng.uniform(1.2, 1.8), -2.6)
    s.hand, s.back, s.neck = [], [], []
    for m in (-1, 1):
        neck = s.node((3.15 * m, 0.35), 0.1)
        s.drive[neck] = ((0.03, 0.05), (0.4, 0.5), (0, 1))
        hip = s.node((3.15 * m, -3.0), 0.1)
        s.drive[hip] = ((0, 0), (1, 1), (0, 0))
        for side, x in ((s.hand, 1.95 * m), (s.back, 4.6 * m)):
            q = s.node((x, -1.15), 0.2, 0.5)
            _home(s, q, 4)
            s.edge(neck, q, 60 * k, "arm")  # pulled
            s.edge(hip, q, 60 * k, "stick")  # pushed
            side.append(q)
        s.edge(s.hand[-1], s.seat, 30 * k, "coil")
        s.neck.append(neck)
        s.neck.append(hip)
        s.pendulum(s.back[-1], 0.5, m * rng.uniform(0.2, 0.5), (0.2, 0.32), 0)
    return s


def _truss(sh, x, y, r, w, a):
    """One tower of the bridge with its two arms."""
    X = lambda u, v: x + r * u + 1j * (y + r * v)
    top, low = [], []
    for u in np.linspace(-1, 1, 41):
        h = 1 - abs(u)
        top.append(X(u, 0.02 + 0.52 * h**1.15))
        low.append(X(u, -0.02 - 0.36 * h**1.6))
    sh.line(top, w, PALE, a)
    sh.line(low, w, PALE, a)
    sh.line([X(-1, 0), X(1, 0)], w, PALE, a)
    for i in range(0, 40, 5):
        sh.line([top[i], low[i + 5]], w * 0.6, PALE, a)
        sh.line([low[i], top[i + 5]], w * 0.6, PALE, a)
    for u in (-0.09, 0.09):
        sh.line([X(u, -0.62), X(0.6 * u, 0.56)], w * 1.6, PALE, a)


def ground(st):
    im = BLUE * (1 + 0.05 * noise(3, 2, 50))[..., None]
    sh = Sheet(_byte(im))
    for k in range(0, W, 45):
        for z in ([k, k + W * 1j], [1j * k, W + 1j * k]):
            sh.line(z, 1, PALE, 0.13)
    for x in (120, 540, 960):
        _truss(sh, x, 850, 205, 3.4, 0.62)
    for k in range(60):  # the firth
        x, y = (k * 197) % W, 690 - (k * 37) % 46
        sh.line(curve([x + 1j * y, x + 25 + 1j * (y + 5), x + 50 + 1j * y], 8), 2, PALE, 0.4)
    sh.line([28 + 28j, 1052 + 28j, 1052 + 1052j, 28 + 1052j, 28 + 28j], 4, PALE)
    sh.line([40 + 40j, 1040 + 40j, 1040 + 1040j, 40 + 1040j, 40 + 40j], 1.6, PALE)
    sh.line([40 + 112j, 1040 + 112j], 2, PALE)
    sh.text(
        "ind D  =  dim ker D − dim coker D  =  ∫ Â(M) ch(E)",
        540 + 66j,
        33,
        PALE,
        1,
        0,
        "DejaVu Serif",
    )
    for x, words in ((226, "ANALYSIS"), (854, "TOPOLOGY")):
        sh.text(words, x + 986j, 27, PALE, 1, 0, "DejaVu Sans Mono")
    for x0, x1 in ((225, 540), (540, 855)):  # dimension lines
        sh.line([x0 + 6 + 150j, x1 - 6 + 150j], 1.8, PALE)
        for x, d in ((x0 + 6, 1), (x1 - 6, -1)):
            sh.fill([x + 150j, x + 20 * d + 156j, x + 20 * d + 144j], PALE)
    return sh.image


def _chalk(sh, z, w, a=1.0):
    sh.line(z, w + 9, DEEP, 0.75 * a)
    sh.line(z, w, PALE, a)


def _sitter(sh, m, neck, hip, hand, back, t):
    X = lambda x, y: hip + 100 * (m * x + 1j * y)
    lean = neck - hip
    sh.line([X(0.75, -0.1), X(0.75, 2.6)], 9, PALE)  # the chair
    for x in (-0.55, 0.7):
        sh.line([X(x, -0.15), X(x, -1.0)], 9, PALE)
    sh.fill([X(-0.65, -0.18), X(0.8, -0.18), X(0.8, 0.0), X(-0.65, 0.0)], BLUE, 1, PALE, 4)
    for d in (0, 0.22):  # legs
        z = curve([X(0.3, 0.22), X(-0.5 - d, 0.25), X(-0.92 - d, 0.1), X(-0.95 - d, -0.95)], 24)
        sh.line(z, 46, PALE)
        sh.line(z, 38, DEEP)
        sh.fill(
            [X(-1.35 - d, -1.05), X(-0.72 - d, -1.05), X(-0.72 - d, -0.8), X(-1.0 - d, -0.8)],
            DEEP,
            1,
            PALE,
            4,
        )
    body = loop(
        [
            X(-0.35, 0),
            X(0.55, 0),
            neck + 62 * m - 60j,
            neck + 55 * m + 8j,
            neck - 55 * m + 8j,
            neck - 62 * m - 70j,
        ],
        50,
    )
    sh.fill(body, DEEP, 1, PALE, 5)
    for y in (0.35, 0.6, 0.85):
        sh.dot(hip + lean * y + 4 * m, 5, PALE)


def paint(sh, st, f, t):
    s = st.s
    P = lambda n: st.Z(st.node[n, f])
    seat = P(s.seat)
    for i, m in enumerate((-1, 1)):
        neck, hip, hand, back = P(s.neck[2 * i]), P(s.neck[2 * i + 1]), P(s.hand[i]), P(s.back[i])
        _sitter(sh, m, neck, hip, hand, back, t)
        for q in (hand, back):
            sh.line([hip + 12j, q], 21, PALE)  # the strut under the arm
            sh.line([hip + 12j, q], 13, BLUE)
            z = curve([neck - 22j, neck * 0.45 + q * 0.55 + 5j, q], 20)
            sh.line(z, 38, PALE)
            sh.line(z, 30, DEEP)
            sh.dot(q, 21, PALE, 1, 1, 0, DEEP, 4)
            for u in (0.3, 0.6):  # which way the force goes
                a, d = neck + (q - neck) * u, (q - neck) / abs(q - neck)
                sh.fill([a + 13 * d, a - 9 * d + 8j * d, a - 9 * d - 8j * d], PALE)
        head = neck + 78j + 4j * np.sin(3 * t + i)
        if i == 0:  # analysis: a head full of waves
            sh.dot(head, 66, DEEP, 1, 1.1, 0, PALE, 5)
            u = np.linspace(-1, 1, 60)
            for k in range(3):
                sh.line(
                    head
                    + 54 * u
                    + 1j
                    * (
                        13 * np.sin((k + 2) * 2.6 * u + (2 + k) * t) * (1 - u * u)
                        + 33
                        - 0.0 * u
                        - 14 * k
                    ),
                    3,
                    PALE,
                )
            for d in (-20, 22):
                sh.dot(head + d - 14j, 7, PALE)
            sh.line(
                curve(
                    [
                        head - 26 - 40j,
                        head - 10 - 32j,
                        head + 2 - 38j,
                        head + 14 - 32j,
                        head + 30 - 40j,
                    ],
                    20,
                ),
                9,
                PALE,
            )
        else:  # topology: a doughnut
            a = 0.35 * np.sin(1.1 * t)
            sh.fill(oval(head + 8j, 86, 62, a), DEEP, 1, PALE, 5)
            hole = oval(head + 24j, 32, 14, a)
            sh.fill(hole, BLUE, 1, PALE, 4)
            for k in range(14):
                w = 2 * np.pi * k / 14 + 0.5 * t
                e = np.cos(w) + 1j * np.sin(w)
                z0 = head + 24j + (32 * e.real + 14j * e.imag) * np.exp(1j * a)
                z1 = head + 8j + (86 * e.real + 62j * e.imag) * np.exp(1j * a)
                sh.line([z0, z1], 1.8, PALE, 0.7)
            for d in (-24, 24):
                sh.dot(head + d - 14j, 7, PALE)
            sh.line(curve([head - 18 - 32j, head - 38j, head + 18 - 32j], 9), 4, PALE)
        for z in ([head - 46 + 70j, head + 46 + 70j],):
            sh.line(z, 9, PALE)
        sh.fill(
            [head - 30 + 72j, head + 30 + 72j, head + 27 + 122j, head - 27 + 122j], DEEP, 1, PALE, 4
        )
    # he is the sign of equality
    turn = _tilt(st, s.seat, f, 0.03)
    c = seat + 186j
    tone = (
        lambda v: DEEP + (PALE - DEEP) * np.clip(1.12 * np.dot(v, (0.35, 0.5, 0.15)), 0, 1) ** 1.15
    )
    for a, b, u in springs(st, f, "coil"):
        z = helix(a, b + (135 if a.real > b.real else -135), 5, 17)
        _chalk(sh, z, 6)
    _sit(sh, st, c, 114, turn, t, st.look(st.node[s.seat, f], f), True, tone, 0.7)
    for y in (8, -34):
        w = np.exp(1j * turn)
        bar = seat + w * (
            np.array([-148, 148, 148, -148]) + 1j * (y + np.array([-13, -13, 13, 13]))
        )
        sh.fill(bar, PALE, 1, DEEP, 5)
    for joints, up, k in bobs(st, f):  # bricks for balance
        sh.line(joints, 5, PALE)
        X = lambda x, y: joints[-1] + 40 * up * (y - 1j * x)
        for j in range(3):
            y = 0.5 - 0.62 * j
            sh.fill(
                [X(-1.05, y - 0.55), X(1.05, y - 0.55), X(1.05, y), X(-1.05, y)], BLUE, 1, PALE, 4
            )
    car = (85 * t) % 1300 - 160  # a train crosses
    for k in range(4):
        q = car - 46 * k + 850j + 3j
        sh.fill([q, q + 40, q + 40 + 22j, q + 22j], PALE)
        if k == 0:
            sh.fill([q + 26 + 22j, q + 34 + 22j, q + 34 + 36j, q + 26 + 36j], PALE)
    for k in range(7):
        q = car + 30 - 26 * k + 1j * (895 + 9 * k + 4 * np.sin(3 * t + k))
        sh.ring(q, 5 + 3 * k, 2, PALE, 0.8 - 0.1 * k)


def finish():
    tooth = noise(5, 0.8, 2)
    wash = noise(6, 40)
    k = (1 + 0.05 * tooth + 0.05 * wash)[..., None].astype(np.float32)
    m = np.minimum(np.minimum(_COLS, W - 1 - _COLS), np.minimum(_ROWS, W - 1 - _ROWS))
    crease = 0.09 * np.exp(-(((_COLS - 540) / 2.5) ** 2)) + 0.09 * np.exp(
        -(((_ROWS - 540) / 2.5) ** 2)
    )
    fade = (0.12 * np.clip(1 - m / 90, 0, 1) ** 2 + crease)[..., None].astype(np.float32)

    def go(im):
        v = im.astype(np.float32) / 255
        return _byte((v + (PALE - v) * fade) * k)

    return go
