"""Any curve is a sum of circles: a chain of turning wheels draws his face with a red-hot
point, and the line cools down the way his equation says. Below, masses on springs add up
to a square wave."""

import numpy as np

from artists import (
    SNOW,
    Flat,
    Sheet,
    bobs,
    helix,
    loop,
    noise,
    oval,
    springs,
    _COLS,
    _ROWS,
    _blur,
    _byte,
)
from painting import W, col
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _sway

from artists import ramp
from scipy.ndimage import distance_transform_edt

ODD = 1, 3, 5, 7, 9
F0 = 0.2
IRON = col("#14100f")
HOT = [(0, "#4a130c"), (0.25, "#a5260f"), (0.5, "#f0641a"), (0.75, "#ffc04a"), (1, "#fffbe8")]
DRAW = 12.6


def motion(rng):
    s = Scene(g=0.0, d=0.0, half=5.4)
    s.tones, sign = [], rng.choice((-1, 1))
    for i, n in enumerate(ODD):
        top, q = s.node((-4.7 + 0.72 * i, -2.7), 0.1), s.node((-4.7 + 0.72 * i, -4.05), 0.2, 0.1)
        s.drive[top] = ((0, 0), (1, 1), (0, 0))
        s.edge(top, q, 0.1 * (2 * np.pi * F0 * n) ** 2, "coil")
        s.vel[q] = (0, sign * 0.72 * 2 * np.pi * F0)  # so the n-th swings n times less
        s.tones.append(q)
    for m in (-1, 1):
        top = s.node((4.2 * m, 3.7), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.1, 0.3, 0.6)
        s.pendulum(top, 0.55, rng.uniform(0, 6), (0.15, 0.2), rng.uniform(2, 3.5) * m)
    return s


def _path(person):
    """One closed line through all the ink of the portrait."""
    sh = Sheet(np.full((W, W, 3), 255, np.uint8))
    portrait(Flat(sh), 540 + 650j, 240, 0, 0.16, 0.2 + 0j, 1.0, person)
    lum = sh.image @ np.array([0.35, 0.5, 0.15])
    x, y = (_COLS - 540) / 240, (W - _ROWS - 650) / 240
    inner = (abs(x) < 0.52) & (y > -0.75) & (y < 0.42)  # brows, eyes and lips have colour, not ink
    ink = ((sh.image.max(-1) < 60) | (inner & (lum < 138)))[: W - 300]
    deep = distance_transform_edt(ink)
    ys, xs = np.nonzero(ink)
    o = np.argsort(
        -np.minimum(deep[ys, xs], 4) + 0.02 * np.random.default_rng(0).uniform(size=len(xs))
    )
    left = xs[o] + 1j * (W - ys[o])  # the middle of a stroke comes first
    pts = []
    while len(left):  # thin the ink out to separate dots
        pts.append(left[0])
        left = left[abs(left - left[0]) > 7.0]
    pts = np.array(pts)
    tour, free = [0], np.ones(len(pts), bool)
    free[0] = False
    while free.any():
        d = np.where(free, abs(pts - pts[tour[-1]]), 1e9)
        tour.append(int(d.argmin()))
        free[tour[-1]] = False
    z = pts[tour]
    for _ in range(4):  # uncross it
        n, better = len(z), False
        for i in range(1, n - 2):
            j = np.arange(i + 1, n - 1)
            gain = (
                abs(z[i - 1] - z[i])
                + abs(z[j] - z[j + 1])
                - abs(z[i - 1] - z[j])
                - abs(z[i] - z[j + 1])
            )
            k = gain.argmax()
            if gain[k] > 1e-6:
                z[i : j[k] + 1] = z[i : j[k] + 1][::-1].copy()
                better = True
        if not better:
            break
    z = np.append(z, z[0])
    s = np.append(0, np.cumsum(abs(np.diff(z)) + 1.5))
    u = np.linspace(0, s[-1], 4096, endpoint=False)
    jump = np.interp(u, s, np.append(abs(np.diff(z)) > 17, 0)) > 0.5
    return np.interp(u, s, z.real) + 1j * np.interp(u, s, z.imag), jump


def ground(st):
    z, st.jump = _path(st.person or "fourier")
    C = np.fft.fft(z) / len(z)
    k = np.fft.fftfreq(len(z), 1 / len(z)).astype(int)
    order = np.argsort(-abs(C) * (k != 0))
    st.C, st.k, st.order = C, k, order
    keep = np.zeros_like(C)
    keep[0] = C[0]
    keep[order[:900]] = C[order[:900]]
    st.line = np.fft.ifft(keep) * len(z)
    im = (
        IRON
        * (1 + 0.16 * noise(3, 0.8, 3, 40))[..., None]
        * (1.5 - 0.9 * np.hypot(_COLS / W - 0.5, _ROWS / W - 0.45))[..., None]
    )
    sh = Sheet(_byte(im))
    sh.fill([30 + 30j, 1050 + 30j, 1050 + 292j, 30 + 292j], col("#1e1715"), 1, col("#5b4638"), 5)
    for q in (30 + 30j, 1050 + 30j, 1050 + 292j, 30 + 292j):
        sh.volume(oval(q, 13, 13), col("#8a7058"), 0.8)
    sh.line([430 + 135j, 1035 + 135j], 1.5, col("#5b4638"))
    return sh.image


def _heat(v):
    return ramp(np.array([v]), HOT)[0]


def paint(sh, st, f, t):
    s, N = st.s, len(st.C)
    u = min(1.0, t / DRAW)
    n = int(6 * 60 ** min(1, t / 7.0))  # more and more circles
    keep = np.zeros_like(st.C)
    keep[0] = st.C[0]
    keep[st.order[:n]] = st.C[st.order[:n]]
    z = np.fft.ifft(keep) * N
    sh.line(np.append(z, z[0]), 3.0, col("#8a4a30"), 0.75)
    m = int(u * N)
    if m > 2:
        done = np.append(st.line, st.line[0])[: m + 1]
        flash = np.exp(-((t - DRAW - 0.5) ** 2) / 0.35) if t > DRAW - 0.6 else 0
        cuts = np.nonzero(np.diff(st.jump[:m].astype(int)))[0] + 1
        for i0, i1 in zip([0, *cuts], [*cuts, m]):  # on the way to another place it hardly glows
            far = st.jump[i0]
            sh.line(
                done[i0 : i1 + 1], 2 if far else 5.5, _heat(0.10 if far else 0.42 + 0.5 * flash)
            )
        for a in range(14, 0, -1):  # it cools down as one over the root of time
            i0, i1 = max(0, m - 55 * a), m - 55 * (a - 1)
            if i1 - i0 > 1 and i1 > 1 and t < DRAW + 0.8:
                sh.line(done[max(0, i0) : i1 + 1], 5.5 + 3 / a, _heat(0.42 + 0.58 / np.sqrt(a)))
        tail = done[-60:]
        if t < DRAW:
            sh.glow(oval(tail[-1], 46, 46), col("#ff8a2a"), 26, 0.8)
    if u < 1:
        a = st.C[0]
        ph = np.exp(2j * np.pi * st.k * u)
        for i, j in enumerate(st.order[:46]):
            b = a + st.C[j] * ph[j]
            r = abs(st.C[j])
            if r > 3:
                sh.ring(a, r, 1.8, col("#d9b48a"), 0.42)
            sh.line([a, b], max(1.5, 5 - 0.12 * i), col("#f2dcb8"), 0.85)
            a = b
        tip = st.line[m % N]
        sh.line([a, tip], 1.5, col("#f2dcb8"))
        sh.dot(tip, 9, SNOW)
    total = np.zeros(f + 1)
    for i, q in enumerate(s.tones):
        y = st.node[q].imag
        total += y[: f + 1] - y[0]
        for a, b, _ in list(springs(st, f, "coil"))[i : i + 1]:
            sh.line(helix(a, b, 6, 12), 4, col("#c9a888"))
            sh.volume(oval(b, 24 - 2 * i, 24 - 2 * i), _heat(0.55 + 0.08 * i), 0.7)
            sh.text(str(ODD[i]), a + 12j, 22, col("#c9a888"))
    x = 1020 - 3.4 * np.arange(f, -1, -1.0)
    ok = x > 440
    if ok.sum() > 1:
        w = 135 + 100 * total
        sh.line((x + 1j * w)[ok], 7, _heat(0.6))
        sh.line((x + 1j * w)[ok][-30:], 7, _heat(0.85))
        sh.dot(x[-1] + 1j * w[-1], 9, SNOW)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 4, col("#c9a888"))
        sh.dot(joints[1], 8, col("#c9a888"))
        q = joints[-1]
        sh.glow(oval(q, 40, 40), col("#ff7a2a"), 26, 0.6)
        g = 12 * np.sin(6 * t + k)
        sh.fill(
            loop([q - 30j, q + 27 - 8j, q + 14 + 24j, q + g + 58j, q - 16 + 22j, q - 27 - 8j], 40),
            _heat(0.55),
        )
        sh.fill(loop([q - 24j, q + 14 - 6j, q + 0.6 * g + 26j, q - 14 - 6j], 30), _heat(0.9))


def finish():
    def go(im):
        v = im.astype(np.float32) / 255
        hot = np.clip(v[..., 0] - 0.55, 0, 1)
        b = _blur(hot, 9)[..., None] * np.array([1.3, 0.45, 0.10])
        return _byte(v + b)

    return go
