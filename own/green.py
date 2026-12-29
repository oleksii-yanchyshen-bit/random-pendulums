"""In the summer of 1984, in Aspen, Green and Schwarz added up everything by which a theory of strings could spoil itself.
Outside there was a thunderstorm; the gods, they joked, did not want them to finish. The sum was nought, but
only for groups of dimension 496. Here are 496 pendulums of coloured glass, half left and half right.
They swing each its own way, until left and right become mirror images and all the discord cancels.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from artists import Sheet, curve, loop, noise, _byte
from oscillators import hang, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

LEAD = col("#0c0b12")
JEWELS = [
    col(c)
    for c in (
        "#e01f3d",
        "#1c4fd6",
        "#f5b81f",
        "#1a9c5b",
        "#7b2fc0",
        "#ef6a1c",
        "#16a3c9",
        "#d63b94",
    )
]
HALF = 124  # double pendulums on one side: 2 x 2 x 124 = 496
MEET = 8.0
L = (0.78, 0.72)
FACE = 540 + 400j


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _light(t):
    """Dark in the storm, bright once it all cancels."""
    return float(np.clip((t - MEET + 0.5) / 1.2, 0, 1))


def _hooks():
    """On the right: arches one above another round the medallion."""
    z = []
    for r in np.arange(318, 1100, 55.0):
        n = max(3, int(r * np.pi / 54))
        for a in (np.arange(n) + 0.5) * np.pi / n - np.pi / 2:
            q = FACE + r * np.exp(1j * a)
            if 566 < q.real < 1062 and 92 < q.imag < 1062:
                z.append(q)
    z = np.array(z)
    return z[np.argsort(abs(z - FACE))]


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    z = _hooks()
    keep = np.sort(dice.permutation(len(z))[:HALF]) if len(z) >= HALF else np.arange(len(z))
    st.right = z[keep]
    n = len(st.right)
    assert n == HALF, n
    m = int(24 * MEET)
    a = np.stack([dice.uniform(-2.4, 2.4, n), dice.uniform(-2.8, 2.8, n)])
    v = dice.uniform(-3, 3, (2, n))
    # forwards both sides are one motion; backwards from that moment they had been two
    ahead = swarm(max(T - m, 2), a, v, L, 7.0, 0.16, 1.0)
    st.a = np.zeros((2, T, 2, n))
    for side in (0, 1):
        spoil = v + (dice.normal(0, 0.35, (2, n)) if side else 0)
        past = swarm(m + 1, a, -spoil, L, 7.0, 0.0, 1.0)[::-1]
        st.a[side, : m + 1] = past[:T]
        if T > m:
            st.a[side, m:] = ahead[: T - m]
    ring = np.unique(np.round(abs(st.right - FACE)), return_inverse=True)[1]
    st.color = [JEWELS[k] for k in np.array((2, 0, 5, 7, 4, 6, 3))[ring % 7]]
    st.other = [JEWELS[k] for k in np.array((0, 5, 2, 4, 6, 3, 2))[ring % 7]]
    st.order = np.argsort(-st.right.imag)
    st.bolts = []
    for k in range(9):  # lightning; it strikes on either side by turns
        q = [540 + (-1) ** k * dice.uniform(40, 420) + 1090j]
        while q[-1].imag > 330:
            q.append(q[-1] + dice.uniform(-95, 95) - 1j * dice.uniform(60, 130))
        st.bolts.append((dice.uniform(0, 0.5) + 0.86 * k, np.array(q)))
    # night in long panes round the medallion, and the same panes when it is over
    storm = [col(c) for c in ("#141a52", "#1b2468", "#231650", "#10305e")]
    calm = [col(c) for c in ("#bfe6ee", "#ffe9a6", "#8fd0e6", "#fff4d0")]
    st.sky = []
    grain = 1 + 0.10 * noise(5, 7) + 0.06 * noise(6, 1.4)
    dice = np.random.default_rng(3)
    for shades in (storm, calm):
        sh = Sheet(_byte(np.ones((W, W, 3)) * LEAD))
        for r, more in ((1000, 40), (680, 32), (440, 24)):
            for i in range(more):
                a, b = (FACE + (r + 90) * np.exp(2j * np.pi * (i + u) / more) for u in (0, 1))
                c = shades[int(dice.integers(4))] * dice.uniform(0.85, 1.12)
                sh.fill([FACE, a, b], np.clip(c, 0, 1), 1, LEAD, 6)
        st.sky.append(sh.image.astype(np.float32) / 255 * grain[..., None].astype(np.float32))
    return _byte(st.sky[0])


def _him(sh, q, k, t, joy):
    """Silver hair in short unruly waves, heavy dark brows, deep dark eyes, folds beside the mouth, a blue shirt."""
    P = lambda *v: [q + k * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 80)
    lead = 8
    glass = lambda z, ink: sh.fill(z, ink, 1, LEAD, lead)
    skin, warm, rose = col("#f2c095"), col("#dd9a6c"), col("#c9775a")
    hair, silver = col("#cfd3da"), col("#eef0f2")
    shirt, deep = col("#2f6fe0"), col("#1b47ab")
    ring = np.exp(1j * np.linspace(0, 2 * np.pi, 25))
    for i in range(24):  # the frame of the medallion
        a, b = ring[i], ring[i + 1]
        glass([q + 252 * a, q + 252 * b, q + 296 * b, q + 296 * a], JEWELS[(0, 2)[i % 2]])
    sh.dot(q, 250, col("#123b36"), 1, 1, 0, LEAD, 9)
    for i in range(12):
        a = np.exp(1j * (2 * np.pi * i / 12 + 0.1))
        sh.line([q, q + 250 * a], 6, LEAD)
    bottom = [q + 246 * np.exp(1j * v) for v in np.linspace(-np.pi * 0.80, -np.pi * 0.20, 30)]
    glass([*bottom, *P((104, -118), (40, -92), (-40, -92), (-104, -118))], shirt)
    glass(P((-40, -90), (40, -90), (0, -170)), warm)
    for m in (-1, 1):
        glass(P((42 * m, -80), (4 * m, -166), (56 * m, -176), (88 * m, -112)), deep)
        sh.line(P((104 * m, -120), (76 * m, -212)), lead, LEAD)
        glass(c((92 * m, 20), (112 * m, 28), (108 * m, -28), (90 * m, -34)), warm)
    face = c(
        (-94, 60),
        (-96, 0),
        (-84, -58),
        (-50, -100),
        (0, -114),
        (50, -100),
        (84, -58),
        (96, 0),
        (94, 60),
        (50, 104),
        (-50, 104),
    )
    glass(face, skin)
    glass(
        c(
            (-90, -24),
            (-84, -58),
            (-50, -100),
            (0, -114),
            (50, -100),
            (84, -58),
            (90, -24),
            (54, -48),
            (0, -86),
            (-54, -48),
        ),
        warm,
    )
    glass(c((-46, 88), (0, 96), (46, 88), (50, 62), (0, 56), (-50, 62)), col("#f8d3ab"))
    # hair
    locks = (
        ((-94, 8), (-112, 50), (-104, 92), (-84, 84), (-80, 40)),
        ((94, 8), (112, 50), (106, 92), (86, 84), (80, 40)),
        ((-104, 84), (-126, 128), (-88, 142), (-58, 150), (-54, 104), (-80, 74)),
        ((-66, 142), (-74, 178), (-26, 172), (2, 176), (-6, 124), (-32, 84), (-58, 100)),
        ((104, 84), (122, 122), (92, 150), (62, 158), (50, 112), (80, 74)),
        ((-4, 170), (28, 190), (66, 166), (78, 146), (52, 98), (16, 80), (-14, 104)),
    )
    for i, v in enumerate(locks):
        glass(
            loop(P(*[(x + 3 * np.sin(2.1 * t + i + y / 30), y) for x, y in v]), 50),
            (hair, silver)[i % 2],
        )
    for m in (-1, 1):
        glass(
            c((14 * m, 44), (46 * m, 60), (82 * m, 44), (76 * m, 34), (46 * m, 46)), col("#4b4650")
        )
        z = P((45 * m, 14))[0]
        glass([z - 27 * k, z + 13j * k, z + 27 * k, z - 11j * k], silver)
        sh.dot(
            z + k * 6 * np.exp(1j * (0.8 + 1.1 * np.sin(1.3 * t))),
            10 * k,
            col("#3a2016"),
            1,
            1,
            0,
            LEAD,
            4,
        )
        sh.line(curve(P((26 * m, -4), (48 * m, -9), (68 * m, 0)), 10), 4, rose)
        sh.line(curve(P((26 * m, -32), (50 * m, -48), (56 * m, -74)), 14), 6, LEAD)
    glass(P((-11, 34), (11, 34), (24, -24), (0, -36), (-22, -24)), col("#eab185"))
    lift = 9 * joy
    glass(c((-42, -60 + lift), (0, -64), (42, -60 + lift), (24, -78), (-24, -78)), rose)
    sh.line(curve(P((-40, -61 + lift), (0, -70), (40, -61 + lift)), 14), 5, LEAD)


def paint(sh, st, f, t):
    joy = _light(t)
    flash = 0.0
    for at, z in st.bolts:
        if at <= t < at + 0.5 and t < MEET - 0.3:
            flash = max(flash, np.exp(-5 * (t - at)) * (0.6 + 0.4 * np.cos(50 * (t - at))))
    if joy or flash:
        a = max(joy, 0.42 * flash)
        sh.im[..., :3] = _byte(st.sky[0] + a * (st.sky[1] - st.sky[0]))
    for at, z in st.bolts:
        if at <= t < at + 0.5 and t < MEET - 0.3 and int((t - at) * 24) % 5 < 4:
            i = len(z) // 2  # and a branch
            side = z[i] + np.cumsum([0, 60 - 70j, 20 - 80j, 70 - 60j])
            for wide, c in ((40, LEAD), (24, col("#fff7c2"))):
                sh.line(z, wide, c)
                sh.line(side, 0.6 * wide, c)
    for side in (0, 1):
        top, joint, end = _joints(st, side, f)
        for k in st.order:
            a, b, c = top[k], joint[k], end[k]
            for p, q, w, ink in ((a, b, 13, st.color[k]), (b, c, 19, st.other[k])):
                d = q - p
                n = 1j * d / max(abs(d), 1e-6) * w
                sh.fill([p, p + 0.62 * d + n, q, p + 0.62 * d - n], ink, 1, LEAD, 5)
            sh.dot(b, 6, LEAD)
    _him(sh, FACE, 1.02, t, joy)


def _joints(st, side, f):
    z = [st.right, *hang(st.right, st.a[side, f], 78.0, 72.0)]
    return z if side == 0 else [W - np.conj(v) for v in z]


def finish():
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    ripple = (1 + 0.05 * noise(14, 9) + 0.045 * noise(15, 2.0)).astype(np.float32)
    sun = np.exp(-(((x - 540) / 620) ** 2 + ((y - 640) / 560) ** 2)).astype(np.float32)
    shade = (ripple * (0.80 + 0.22 * sun))[..., None]

    def shine(im):
        """Glass glows and lead does not."""
        v = im.astype(np.float32) / 255 * shade
        halo = np.stack([gaussian_filter(v[::4, ::4, k], 5) for k in range(3)], -1)
        halo = np.repeat(np.repeat(halo, 4, 0), 4, 1)
        return _byte(np.clip(v + 0.16 * halo, 0, 1))

    return shine
