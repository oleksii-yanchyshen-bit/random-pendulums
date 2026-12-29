"""First the sock and then the shoe is not the same as first the shoe and then the sock: what is left
over is the bracket [X, Y], and Lie built everything on it. He is a centipede here, for a great
transformation is made of very many very small steps. Half of his feet were dressed in the wrong
order, and off he goes; every leg is a double pendulum. Rosemaling, the painting of Norwegian chests.
"""

import numpy as np

from artists import Sheet, bobs, helix, noise, _COLS, _byte
from oscillators import dangle
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

INK, CREAM, DEEP = col("#17242e"), col("#f7ead0"), col("#1d4a55")
RED, OCHRE, GREEN = col("#cf4436"), col("#eeb040"), col("#7fae7a")
BLUE, ROSE = col("#6fa9c4"), col("#eda48f")
PARTS = 10
LINK = 86  # half of a leg
RUN = 7.6  # everybody is dressed; off he goes


def motion(rng):
    s = Scene(g=3.0, d=0.03, half=5.4)
    x = np.linspace(-4.3, 1.75, PARTS)
    s.body = []
    for k in range(PARTS):
        q = s.node((x[k], 1.05 + 0.35 * np.sin(1.1 * k)), 0.3, 0.6)
        _home(s, q, 3.4)
        s.vel[q] = (rng.uniform(-0.5, 0.5), 2.0 * np.sin(1.3 * k + rng.uniform(0, 6)))
        s.body.append(q)
        if k:
            s.edge(s.body[-2], q, 26)
    s.hero = s.node((3.2, 1.65), 0.5, 1.4)
    _home(s, s.hero, 9)
    s.vel[s.hero] = (rng.uniform(0.5, 0.9), rng.uniform(1.0, 1.6))
    s.edge(s.body[-1], s.hero, 26)
    for x in (-4.4, -2.4, -0.4, 1.6, 4.5):  # laundry
        top = s.node((x, 4.75), 0.1)
        s.drive[top] = _sway(rng, 0.16, 0.06, 0.5, 0.9)
        s.pendulum(top, 0.6, rng.uniform(1.2, 2.4) * rng.choice((-1, 1)), (0.14, 0.24), 0)
    s.seed = int(rng.integers(1 << 30))
    return s


def _stroke(sh, z, w, c, light=None):
    """One pull of a loaded brush: fat at the start, thin at the end, with a lighter edge."""
    z = curve(z, 40)
    u = np.linspace(0, 1, len(z))
    v = w * np.sin(np.pi * np.clip(0.12 + 0.88 * u, 0, 1)) ** 0.7
    sh.tape(z, v + 5, INK, 0.55)
    sh.tape(z, v, c)
    n = 1j * np.gradient(z)
    sh.tape(z + 0.2 * v * n / (abs(n) + 1e-6), 0.28 * v, CREAM if light is None else light, 0.75)


def _scroll(sh, q, e, c, d):
    """A curl of acanthus from ``q``; ``e`` holds its size, turn and hand."""
    p = lambda *v: [q + (e * x if x.imag >= -99 else x) for x in v]
    _stroke(sh, p(0j, 0.45 + 0.35j, 1.0 + 0.32j, 1.2 - 0.1j, 0.95 - 0.35j, 0.7 - 0.12j), 38, c)
    for k, (a, b, m) in enumerate(((0.35, 0.9j, 0.4), (0.7, 1.0j, 0.9), (0.95, 0.8j, 1.5))):
        w = d if k % 2 else c
        _stroke(sh, p(a + 0.26j, a + 0.1 + 0.55 * b, m + 0.8 * b), 24, w)
    _stroke(sh, p(0.2 + 0j, 0.35 - 0.35j, 0.75 - 0.65j), 24, d)
    for k in range(5):
        sh.dot(q + e * (0.75 + 0.14 * k - 0.16j * (k - 2) ** 2 - 0.75j), 6, CREAM)


def _rose(sh, q, r, c, t=0.0):
    for k in range(6):
        a = np.pi * k / 3 + t
        sh.dot(q + 0.62 * r * np.exp(1j * a), 0.46 * r, c, 1, 1, 0, INK, 2.5)
        sh.line(q + 0.72 * r * np.exp(1j * (a + np.linspace(-0.35, 0.35, 6))), 0.09 * r, CREAM)
    sh.dot(q, 0.36 * r, OCHRE, 1, 1, 0, INK, 2.5)
    sh.dot(q, 0.14 * r, RED)


def ground(st):
    s, r = st.s, np.random.default_rng(st.s.seed)
    t = np.arange(st.T)[:, None] / 24
    body = st.Z(st.node[s.body]).T
    go = np.clip((t - RUN) / 0.6, 0, 1)
    k = np.arange(PARTS)
    st.body = body + go * (30 * np.sin(8 * t - 1.1 * k) * 1j + 12 * np.sin(8 * t - 1.1 * k + 1.4))
    hook = np.repeat(st.body, 2, 1) + np.tile([-13 - 34j, 15 - 34j], PARTS)
    a = r.uniform(-1.0, 1.0, (2, 2 * PARTS))
    # when he runs, the hips push the legs as well
    push = -go * 26 * np.sin(8 * t - 1.1 * np.repeat(k, 2) + np.tile([0, np.pi], PARTS))
    st.legs = dangle(hook, a, (LINK, LINK), r.uniform(-2, 2, a.shape), 8.0, 0.1, 0.8, extra=push)
    st.when = 0.7 + (RUN - 1.6) * np.sort(r.random(2 * PARTS)) * 0.95
    st.when = st.when[r.permutation(2 * PARTS)]
    st.wrong = np.tile([False, True], PARTS)
    grain = 1 + 0.05 * np.sin(_COLS / 7.0 + 5 * noise(2, 50)) + 0.03 * noise(3, 1.0)
    sh = Sheet(_byte(DEEP * grain[..., None]))
    for x in (270, 540, 810):  # boards
        sh.line([x + 0j, x + 1j * W], 4, INK, 0.6)
    for q, e, c, d in (
        (70 + 120j, 190 * np.exp(0.5j), RED, OCHRE),
        (1010 + 120j, None, RED, OCHRE),
        (80 + 930j, 180 * np.exp(-0.9j), OCHRE, RED),
        (1000 + 930j, None, OCHRE, RED),
    ):
        if e is None:  # the same in a mirror
            z = Sheet(0)
            del z
            m = {120: 190 * np.exp(0.5j), 930: 180 * np.exp(-0.9j)}[int(q.imag)]
            flip = Sheet(sh.image[:, ::-1])
            _scroll(flip, W - q.real + 1j * q.imag, m, c, d)
            sh = Sheet(flip.image[:, ::-1])
        else:
            _scroll(sh, q, e, c, d)
    for m in (-1, 1):
        for x, y, size, c in (
            (395, 330, 54, BLUE),
            (330, 95, 40, ROSE),
            (455, 205, 34, RED),
            (455, 700, 42, RED),
            (290, 890, 38, BLUE),
        ):
            q = 540 + m * x + 1j * y
            for k in range(5):  # leaves behind it
                e = size * np.exp(1j * (1.3 * k + 0.4 * m))
                z = [q + e, q + 1.7 * e * np.exp(0.25j), q + 2.3 * e * np.exp(-0.1j)]
                _stroke(sh, z, 0.55 * size, GREEN, OCHRE)
            _rose(sh, q, size, c)
    for w, c in ((56, RED), (40, OCHRE), (30, DEEP)):
        b = 14
        sh.line([b + 1j * b, W - b + 1j * b, W - b + 1j * (W - b), b + 1j * (W - b), b], w, c)
    for k in range(28):
        for q in (k * 40 + 6j, k * 40 + 1j * (W - 6), 6 + 40j * k, W - 6 + 40j * k):
            sh.dot(q, 5, CREAM)
    return sh.image


def _foot(sh, knee, two, side):
    """A frame at the ankle: x to the toes, y up the leg."""
    up = (knee - two) / (abs(knee - two) + 1e-6)
    return lambda x, y: two + up * (y - 1j * x * side)


def _sock(sh, X, c, over, k):
    fat = 1.42 if over else 1.0
    z = [
        X(-13 * fat, 44),
        X(13 * fat, 44),
        X(13 * fat, 6),
        X(40 * fat, -4),
        X(44 * fat, -18 * fat),
        X(-6, -20 * fat),
        X(-15 * fat, -8),
    ]
    sh.fill(curve([*z, z[0]], 40), c, 1, INK, 5)
    for y in (36, 24):
        sh.line([X(-12 * fat, y), X(12 * fat, y)], 6, CREAM)
    sh.dot(X(30 * fat, -11), 6 * fat, CREAM)


def _shoe(sh, X, c, under):
    z = [X(-17, 12), X(12, 12), X(20, 2), X(46, -6), X(52, -22), X(-19, -22)]
    sh.fill(curve([*z, z[0]], 40), c, 1, INK, 5)
    sh.line([X(-19, -24), X(51, -24)], 8, INK)
    for x in (10, 20):
        sh.line([X(x, 6 - x / 4), X(x + 8, -8)], 4, CREAM)


def _leg(sh, st, f, t, k, far):
    h, one, two = st.legs[:, f, k]
    c = GREEN if k % 4 < 2 else BLUE
    for z in ([h, one], [one, two]):
        sh.line(z, 23, INK)
        sh.line(z, 14, c)
    sh.dot(one, 14, OCHRE, 1, 1, 0, INK, 5)
    sh.dot(one, 5, RED)
    X = _foot(sh, one, two, 1)
    u = t - st.when[k]
    order = ("shoe", "sock") if st.wrong[k] else ("sock", "shoe")
    ink = (RED, OCHRE)[(k // 2) % 2], (RED, OCHRE)[(k // 2 + 1) % 2]
    if u < 0.35:
        sh.dot(X(8, -8), 14, ROSE, 1, 0.8, 0, INK, 5)
    for j, what in enumerate(order):
        v = np.clip((u - 0.75 * j) / 0.4, 0, 1)
        if v <= 0:
            continue
        w = 1 - v * v * (3 - 2 * v)  # they fly in from the side
        off = (320 if k > PARTS else -320) * w + 1j * 380 * w * (1.2 - 0.6 * w)
        spin = np.exp(9j * w)
        Y = lambda x, y: two + off + (X(x, y) - two) * spin
        if what == "sock":
            _sock(sh, Y, ink[0], j == 1, k)
        else:
            _shoe(sh, Y, ink[1], j == 0)


def paint(sh, st, f, t):
    s, body = st.s, st.body[f]
    head = st.Z(st.node[s.hero, f])
    if t > RUN:
        head = head + 1j * 16 * np.sin(8 * t - 1.1 * PARTS)
    for x in (0,):  # the rope with the laundry
        ends = st.Z(st.node[list(s.pend), f])
        rope = np.array([-20 + 1040j, *ends, W + 20 + 1035j])
        sh.line(curve(rope, 60), 9, INK)
        sh.line(curve(rope, 60), 4, CREAM)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, CREAM)
        for j, z in enumerate(joints[1:]):
            u = up * np.exp(0.6j * (1 - 2 * j))
            X = lambda x, y: z + 1.15 * u * (y - 1j * x * (1 - 2 * (k % 2)) - 20)
            c = (RED, OCHRE, ROSE, BLUE, GREEN)[(k + 2 * j) % 5]
            if (j + k) % 2:
                _shoe(sh, X, c, False)
            else:
                _sock(sh, X, c, False, k)
    for k in range(1, 2 * PARTS, 2):  # the legs on the far side
        _leg(sh, st, f, t, k, True)
    spine = curve([*body, head - 60 - 95j], 90)
    sh.line(spine, 96, INK)
    sh.line(spine, 84, RED)
    for k in range(PARTS):  # every segment is a cushion with a rose on it
        c = (RED, OCHRE)[k % 2]
        sh.dot(body[k], 53, c, 1, 1.05, 0, INK, 6)
        sh.line(body[k] + 42 * np.exp(1j * np.linspace(0.6, 2.5, 14)), 5, CREAM, 0.9)
        _rose(sh, body[k] - 3j, 25, (OCHRE, ROSE, BLUE)[k % 3], 0.4 * np.sin(2 * t + k))
        if k:
            z = helix(body[k - 1] + 48j, body[k] + 48j, 4, 9)
            sh.line(z, 6, INK)
            sh.line(z, 3, OCHRE)
    for k in range(0, 2 * PARTS, 2):
        _leg(sh, st, f, t, k, False)
    for m in (-1, 1):  # the same two things in the other order
        a = 0.22 * np.sin(2.4 * t + m) * (1 + 0.4 * (t > RUN))
        top = 540 + 165 * m + 318j
        ankle = top - 172j * np.exp(1j * a)
        up = (top - ankle) / abs(top - ankle)
        Y = lambda x, y: ankle + 2.1 * up * (y - 1j * x)
        sh.line([top, ankle], 50, INK)
        sh.line([top, ankle], 36, GREEN if m < 0 else BLUE)
        _rose(sh, top, 34, RED if m < 0 else OCHRE, t)
        if m < 0:
            _sock(sh, Y, RED, False, 0)
            _shoe(sh, Y, OCHRE, False)
        else:
            _shoe(sh, Y, OCHRE, True)
            _sock(sh, Y, RED, True, 0)
            for x in (-6, 22, 44):  # one can see what is under it
                sh.line([Y(x, -34), Y(x + 9, -34)], 9, OCHRE)
    run = t > RUN + 0.5
    look = -0.9 - 0.5j if not run else -0.4 - 0.9j + 0.6 * np.sin(6 * t)
    lean = 0.08 * np.sin(2.2 * t) * (2.4 if run else 1)
    _sit(sh, st, head, 108, lean, t, look, True)
    e = np.exp(1j * lean)
    for m in (-1, 1):  # feelers on springs
        a = head + e * (55 * m + 117j)
        b = head + e * ((105 + 22 * np.sin(5.3 * t + m)) * m + 1j * (205 + 18 * np.sin(6.1 * t)))
        z = helix(a, b, 6, 10)
        sh.line(z, 9, INK)
        sh.line(z, 4, OCHRE)
        _rose(sh, b, 25, RED, 3 * t)


def finish():
    crack = np.clip(noise(8, 1.0) + 0.7 * noise(9, 9) - 1.9, 0, 1)
    k = (0.22 * crack).astype(np.float32)[..., None]
    grain = (1 + 0.02 * noise(6, 0.9)).astype(np.float32)[..., None]
    wood = col("#c79a63").astype(np.float32)

    def go(im):
        v = im.astype(np.float32) / 255 * grain
        return _byte(v + (wood - v) * k)

    return go
