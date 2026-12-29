"""A frame of three arrows rides over the hills: he describes the road by how the frame has to turn,
never by a map. Intarsia, every hill a different wood."""

import numpy as np
from scipy.ndimage import gaussian_filter

from artists import bobs, helix, loop, oval, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from thinkers import _sit

DARK, PALE = col("#2a160c"), col("#f0d9a8")
E1, E2, E3 = col("#c8402a"), col("#2f7a5a"), col("#2c5f9e")
WOODS = ["#f0d6a2", "#dcae6c", "#b9793e", "#8f4e26", "#5f3018", "#7a8a52", "#3c2014", "#c9552f"]
SPEED = 235.0  # pixels in a second


def motion(rng):
    s = Scene(g=8.0, d=0.003, half=5.4)
    s.seed = int(rng.integers(1 << 30))
    top = s.node((0, 0), 0.1)  # the lamp of the cart
    s.drive[top] = ((0.07, 0.05), (0.55, 0.9), (0, 1))
    s.pendulum(top, 0.42, rng.uniform(0.3, 0.5) * rng.choice((-1, 1)), (0.12, 0.2), 0)
    s.edge(top, s.node((1, 1), 0.1, 1.0), 5, "hide")
    s.drive[1] = ((0, 0), (1, 1), (0, 0))
    return s


def _road(x):
    return 300 + 78 * np.sin(x / 190.0) + 46 * np.sin(x / 83.0 + 1.0) + 26 * np.sin(x / 330.0 + 2)


def _slope(x):
    return (
        78 / 190.0 * np.cos(x / 190.0)
        + 46 / 83.0 * np.cos(x / 83.0 + 1.0)
        + 26 / 330.0 * np.cos(x / 330.0 + 2)
    )


def _bend(x):
    k = (
        -78 / 190.0**2 * np.sin(x / 190.0)
        - 46 / 83.0**2 * np.sin(x / 83.0 + 1.0)
        - 26 / 330.0**2 * np.sin(x / 330.0 + 2)
    )
    return 100 * k / (1 + _slope(x) ** 2) ** 1.5


def ground(st):
    r = np.random.default_rng(st.s.seed)
    st.x0 = r.uniform(0, 3000)
    # his seat on two springs over the frame: height above it and lean
    n, h = 20, 1 / 480
    q, lean, x = np.zeros(2), np.array([0.15, 0.0]), st.x0
    out = []
    for i in range(st.T * n):
        v = SPEED / np.sqrt(1 + _slope(x) ** 2)
        x += v * h
        a = (
            _bend(x) / 100 * SPEED**2 / np.sqrt(1 + _slope(x) ** 2)
        )  # the road throws the cart about
        q[1] += h * (-60 * q[0] - 1.6 * q[1] - 1.0 * a)
        q[0] += h * q[1]
        lean[1] += h * (-26 * lean[0] - 0.8 * lean[1] + 0.010 * a)
        lean[0] += h * lean[1]
        if i % n == 0:
            out.append((x, q[0], lean[0]))
    st.ride = np.array(out)
    st.wood = []
    for k, c in enumerate(WOODS):  # grain that may be rolled along without a seam
        g = np.random.default_rng(k)
        slow = gaussian_filter(g.normal(size=(W, W)), (26, 190), mode="wrap")
        fine = gaussian_filter(g.normal(size=(W, W)), (0.8, 34), mode="wrap")
        rings = np.sin(_ROWS * 0.0349 * 3 + 9 * slow / slow.std() * 0.55)
        tone = 1 + 0.085 * rings + 0.07 * fine / fine.std()
        st.wood.append((col(c) * tone[..., None]).clip(0, 1).astype(np.float32))
    return _byte(st.wood[0])


def _inlay(sh, st, z, k, shift=0.0, w=3.0):
    box, cover = sh._box(z, 1)
    if box is not None:
        x = (np.arange(box[1].start, box[1].stop) + int(shift)) % W
        sh._mix(box, cover, st.wood[k][box[0]][:, x])
        if w:
            sh.line(np.append(z, z[0]), w, DARK, 0.85)


def _arrow(sh, a, d, w, c):
    e = d / (abs(d) + 1e-6)
    tip = a + d
    sh.line([a, tip - 20 * e], w + 7, DARK)
    sh.fill([tip + 9 * e, tip - 38 * e + 25j * e, tip - 38 * e - 25j * e], DARK)
    sh.line([a, tip - 22 * e], w, c)
    sh.fill([tip, tip - 32 * e + 17j * e, tip - 32 * e - 17j * e], c)


def paint(sh, st, f, t):
    x, bounce, lean = st.ride[f]
    left = x - 430
    for k in range(18):  # rays of the sun, veneer cut in a fan
        a0, a1 = (np.pi * k / 9 + 0.02 * t, np.pi * (k + 1) / 9 + 0.02 * t)
        sun = 800 + 800j
        if k % 2:
            _inlay(
                sh,
                st,
                np.array([sun, sun + 1500 * np.exp(1j * a0), sun + 1500 * np.exp(1j * a1)]),
                1,
                0,
                2,
            )
    _inlay(sh, st, oval(800 + 800j, 88, 88), 7)
    u = np.linspace(-10, W + 10, 60)
    for k, (wood, far, y, amp, wave) in enumerate(
        ((2, 0.12, 560, 70, 210), (5, 0.25, 470, 62, 160), (3, 0.45, 385, 52, 130))
    ):
        X = u + far * left
        top = y + amp * np.sin(X / wave + 2 * k) + 0.4 * amp * np.sin(X / wave * 2.3)
        _inlay(sh, st, np.append(u + 1j * top, [W + 10, -10]), wood, far * left)
        gap = (300, 340, 420)[k]
        for j in range(int(far * left // gap), int((far * left + W) // gap) + 2):  # poplars
            p = j * gap + 90 * np.sin(5.0 * j)
            h = y + amp * np.sin(p / wave + 2 * k) + 0.4 * amp * np.sin(p / wave * 2.3)
            q = p - far * left + 1j * (h - 6)
            r = 1 + 0.55 * k
            _inlay(
                sh,
                st,
                loop([q, q + r * (17 + 30j), q + r * (3 + 105j), q + r * (-17 + 30j)], 24),
                4 if k % 2 else 5,
                p,
            )
    u = np.linspace(-10, W + 10, 140)
    road = _road(u + left)
    _inlay(sh, st, np.append(u + 1j * road, [W + 10, -10]), 4, left, 0)
    for j in range(int(left // 135) - 1, int((left + W) // 135) + 2):  # planks of the road
        p = np.linspace(j * 135, (j + 1) * 135, 14)
        top, low = p - left + 1j * (_road(p) + 2), p - left + 1j * (_road(p) - 40)
        _inlay(sh, st, np.concatenate([top, low[::-1]]), (0, 2)[j % 2], left)
        z = p[7] - left + 1j * (_road(p[7]) - 128)
        _inlay(sh, st, np.array([z - 44, z + 44j, z + 44, z - 44j]), (1, 3, 5)[j % 3], left)
    step = 215
    for j in range(int((x - 520) // step), int((x - 120) // step) + 1):  # frames left behind
        p = j * step
        if p > left - 60:
            q, e = p - left + 1j * (_road(p) + 6), (1 + 1j * _slope(p)) / np.hypot(1, _slope(p))
            _arrow(sh, q, 78 * e, 6, E1)
            _arrow(sh, q, 78j * e, 6, E2)
            sh.dot(q, 9, DARK)
    e = np.exp(1j * np.arctan(_slope(x)))
    # wheels stand on the road, the box between them turns with the frame
    wheels = []
    for m in (-1, 1):
        p = x + m * 98 * e.real
        d = np.exp(1j * np.arctan(_slope(p)))
        wheels.append(p - left + 1j * _road(p) + 46j * d)
    axle = (wheels[1] - wheels[0]) / abs(wheels[1] - wheels[0])
    o = (wheels[0] + wheels[1]) / 2 + 52j * axle
    seat = o + 1j * axle * (88 + np.clip(1.0 * bounce, -46, 70))
    B = lambda a, b: o + axle * (a + 1j * b)
    tip = np.exp(1j * lean)
    c = seat + 1j * axle * tip * 214
    for m in (-1, 1):
        a, b = B(m * 88, 14), seat + axle * tip * (m * 88)
        sh.line(helix(a, b, 4, 19), 14, DARK)
        sh.line(helix(a, b, 4, 19), 7, PALE)
    _arrow(sh, B(0, 0), 330 * axle, 15, E1)
    pole = B(-170, 10)
    _arrow(sh, pole, 470j * axle, 15, E2)
    tone = lambda v: _marquetry(v)
    _sit(
        sh,
        st,
        c,
        122,
        np.angle(axle * tip),
        t,
        (1 + 0.25j + 0.3 * st.look(st.node[0, f], f)) * 0.7,
        True,
        tone,
    )
    plank = [
        seat + axle * tip * (a + 1j * b) for a, b in ((-142, -6), (142, -6), (142, 22), (-142, 22))
    ]
    _inlay(sh, st, np.array(plank), 1, 0, 5)
    _inlay(sh, st, np.array([B(-190, -20), B(190, -20), B(205, 28), B(-205, 28)]), 7, 0, 6)
    _arrow(sh, B(0, 4), 120 * axle * np.exp(-0.75j), 15, E3)
    sh.dot(B(0, 4), 17, PALE, 1, 1, 0, DARK, 6)
    turn = -(x - st.x0) / 46
    for q in wheels:
        sh.dot(q, 46, col("#b9793e"), 1, 1, 0, DARK, 8)
        sh.dot(q, 32, PALE, 1, 1, 0, DARK, 4)
        for k in range(6):
            sh.line([q, q + 40 * np.exp(1j * (turn + k * np.pi / 3))], 8, DARK)
        sh.dot(q, 10, E1, 1, 1, 0, DARK, 4)
    joints, up, _ = next(bobs(st, f))
    joints = joints - joints[0] + pole + 1j * axle * 330 - 70 * axle
    sh.line([pole + 330j * axle, joints[0]], 9, DARK)
    sh.line(joints, 5, DARK)
    X = lambda a, b: joints[-1] + 40 * up * (b - 1j * a)
    kappa = _bend(x)  # the only thing the traveller reads
    plate = [X(-1.75, 0.55), X(1.75, 0.55), X(1.75, -0.75), X(-1.75, -0.75)]
    _inlay(sh, st, np.array(plate), 0, 0, 5)
    sh.text(
        f"κ = {kappa:+.1f}".replace("-", "−"),
        X(0, -0.33),
        32,
        DARK,
        1,
        np.angle(X(1, 0) - X(0, 0)),
        "DejaVu Serif",
    )


_STEPS = np.array(
    [col(c) for c in ("#22120a", "#5f3018", "#8f4e26", "#b9793e", "#dcae6c", "#f3dfb4")]
)


def _marquetry(v):
    g = np.clip(np.dot(v, (0.35, 0.5, 0.15)) * 1.1, 0, 0.999)
    return _STEPS[int(g * 6)]


def finish():
    g = np.random.default_rng(9)
    pores = gaussian_filter(g.normal(size=(W, W)), (0.6, 9))
    pores = np.clip(1 + 0.05 * pores / pores.std(), 0.8, 1.15)[..., None]
    lac = np.exp(-(((_COLS + 0.6 * _ROWS - 560) / 230) ** 2))[..., None] * 0.07
    x, y = np.minimum(_COLS, W - 1 - _COLS), np.minimum(_ROWS, W - 1 - _ROWS)
    rim = np.minimum(x, y)
    frame = (rim < 22)[..., None]
    edge = col("#3c2014") * (0.9 + 0.25 * (((_COLS + _ROWS) // 22) % 2))[..., None]
    edge = np.where((rim > 17)[..., None], PALE, edge)
    return lambda im: _byte(np.where(frame, edge, im / 255.0) * pores + lac)
