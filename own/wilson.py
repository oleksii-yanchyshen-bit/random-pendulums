"""Wilson's way of looking: four become one, one steps back, and there is the same picture again. He was a folk dancer, so
here a whole quilt of folk dancers does it, six times over: of every four the one with the majority swallows the
others, while the camera draws back twice as far. Red and blue are a critical pattern, which is the only
kind that looks alike at every size. The arms and legs, 256 of them, are double pendulums."""

import numpy as np

from artists import curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CELL, STEP, SIDE, POOL = 135.0, 2.5, 512, 90
LINEN, THREAD, INK = col("#f1e6cf"), col("#fdf8ea"), col("#33241f")
RED, BLUE, MUSTARD, GREEN = col("#b63a32"), col("#2e5475"), col("#d9a036"), col("#4f7a4c")
ROSE, SKY, SKIN, HAIR = col("#e8b0a0"), col("#a9c4cf"), col("#efc19c"), col("#2f2320")
TWEED = col("#8d8069")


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
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(SIDE), np.fft.fftfreq(SIDE)))
    k[0, 0] = 1
    wave = np.fft.fft2(dice.normal(size=(SIDE, SIDE))) * k**-0.95
    wave[0, 0] = 0
    f = np.real(np.fft.ifft2(wave))
    f = f - np.median(f)
    st.spin, st.who, st.lead = [np.where(f > 0, 1, -1)], [dice.integers(0, POOL, (SIDE, SIDE))], []
    while len(st.spin[-1]) > 8:
        s, w = st.spin[-1], st.who[-1]
        n = len(s) // 2
        four = np.stack([s[a::2, b::2] for a in (0, 1) for b in (0, 1)])
        m = np.sign(four.sum(0) + 0.5 * four[0]).astype(int)
        ok = four == m
        lead = np.argmax(ok * dice.random((4, n, n)), 0)
        st.lead.append(lead), st.spin.append(m)
        st.who.append(
            np.take_along_axis(
                np.stack([w[a::2, b::2] for a in (0, 1) for b in (0, 1)]), lead[None], 0
            )[0]
        )
    t = np.arange(T)[:, None] / 24
    st.beat = dice.uniform(0, 6.28, POOL)
    hook = np.concatenate(
        [np.tile(r + 0 * st.beat, (T, 1)) for r in (-13 + 14j, 13 + 14j, -8 - 18j, 8 - 18j)], 1
    )
    b = np.stack([dice.uniform(-2.2, 2.2, 4 * POOL), dice.uniform(-2.6, 2.6, 4 * POOL)])
    kick = 17 * np.sin(
        2 * np.pi * 0.95 * t + np.repeat([0, np.pi, np.pi, 0], POOL) + np.tile(st.beat, 4)
    )
    st.limb = dangle(
        hook, b, (19, 18), dice.uniform(-5, 5, b.shape), g=8.0, drag=0.06, px=32, extra=kick
    )
    weave = 1 + 0.05 * noise(4, 0.9) + 0.03 * np.sin(np.arange(W) * np.pi / 2)[None]
    return _byte(np.ones((W, W, 3)) * LINEN * weave[..., None])


def _him(sh, q, s, j, lean, up):
    """A dancer cut out of cloth; the red ones are Wilson, the blue ones dance with him."""
    e = s * np.exp(1j * lean)
    P = lambda *v: q + e * np.array([x + 1j * y for x, y in v])
    him = up > 0
    for i in (2, 3, 0, 1):
        z = curve(q + e * j[:, i], 10)
        c = (TWEED if i < 2 else INK) if him else (THREAD if i < 2 else SKIN)
        sh.line(z, 10.5 * s, THREAD), sh.line(z, 8 * s, c)
        sh.dot(z[-1], (4.6 if i < 2 else 5.5) * s, SKIN if i < 2 else (RED if not him else HAIR))
    if him:
        sh.fill(P((-18, 20), (18, 20), (19, -22), (-19, -22)), TWEED, 1, THREAD, 1.6 * s)
        sh.fill(P((-6, 21), (6, 21), (0, -2)), THREAD), sh.fill(
            P((-2, 19), (2, 19), (3, 2), (0, -2), (-3, 2)), RED
        )
        for m in (-1, 1):
            sh.line(P((8 * m, 20), (1 * m, -4), (1 * m, -21)), 1.4 * s, INK)
    else:
        sh.fill(
            P((-13, 20), (13, 20), (10, 2), (31, -28), (-31, -28), (-10, 2)),
            MUSTARD,
            1,
            THREAD,
            1.6 * s,
        )
        sh.fill(P((-10, 1), (10, 1), (15, -24), (-15, -24)), THREAD)
        for x in (-9, 0, 9):
            sh.dot(P((x, -17))[0], 2.4 * s, RED)
    h = P((0, 38))[0]
    H = lambda *v: h + e * np.array([x + 1j * y for x, y in v])
    if him:  # a broad round face, dark hair swept over the forehead, heavy brows, a grin
        for m in (-1, 1):
            sh.fill(oval(H((18 * m, -1))[0], 3.6 * s, 5.5 * s), SKIN * 0.94)
        sh.fill(
            loop(
                H(
                    (-17, 8),
                    (-17.5, -6),
                    (-11, -17),
                    (0, -20),
                    (11, -17),
                    (17.5, -6),
                    (17, 8),
                    (0, 18),
                ),
                30,
            ),
            SKIN,
            1,
            THREAD,
            1.4 * s,
        )
        sh.fill(
            loop(
                H(
                    (-18, -1),
                    (-21, 11),
                    (-13, 23),
                    (4, 26),
                    (18, 20),
                    (21, 6),
                    (18, -1),
                    (15, 9),
                    (4, 9),
                    (-8, 15),
                    (-14, 8),
                ),
                40,
            ),
            HAIR,
        )
        for m in (-1, 1):
            sh.line(curve(H((7 * m - 4.5, 5), (7 * m, 6.6), (7 * m + 4.5, 5)), 6), 2.2 * s, HAIR)
            sh.dot(H((7 * m, 0))[0], 2.1 * s, INK)
            sh.line(curve(H((9 * m, -6), (12 * m, -9), (11 * m, -13)), 6), 1.0 * s, SKIN * 0.72)
        sh.line(curve(H((-1, 1), (-3.4, -6), (3, -6.5)), 8), 1.6 * s, SKIN * 0.66)
        sh.fill(
            loop(H((-7.5, -10), (0, -11), (7.5, -10), (4, -15), (-4, -15)), 14),
            THREAD,
            1,
            INK,
            1.2 * s,
        )
    else:
        sh.fill(oval(h, 15 * s, 17 * s, lean), SKIN, 1, THREAD, 1.4 * s)
        sh.fill(
            loop(
                H((-19, -12), (-19, 8), (0, 23), (19, 8), (19, -12), (12, 6), (0, 11), (-12, 6)), 30
            ),
            RED,
        )
        for x, y in ((-9, 14), (0, 17), (9, 14)):
            sh.dot(H((x, y))[0], 1.7 * s, THREAD)
        for m in (-1, 1):
            sh.dot(H((6 * m, 0))[0], 2 * s, INK), sh.dot(H((9 * m, -7))[0], 3 * s, RED, 0.45)
        sh.line(curve(H((-5, -8), (0, -11), (5, -8)), 8), 1.8 * s, RED)


def _patch(sh, z, r, up, kind):
    c, d = (RED, ROSE) if up > 0 else (BLUE, SKY)
    if kind % 2:
        c, d = d, c
    sq = z + r * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    sh.fill(sq, c)
    if kind % 3 == 0:
        for u in (-0.6, -0.2, 0.2, 0.6):
            sh.line(z + r * np.array([u - 1j, u + 1j]), 0.10 * r, d, 0.8), sh.line(
                z + r * np.array([-1 + 1j * u, 1 + 1j * u]), 0.10 * r, d, 0.45
            )
    elif kind % 3 == 1:
        for a in range(4):
            sh.fill(z + r * 1j**a * np.array([1 + 1j, 1 + 0.15j, 0.15 + 1j]), d)
    else:
        for x in (-0.75, -0.25, 0.25, 0.75):
            for y in (-0.75, -0.25, 0.25, 0.75):
                sh.dot(z + r * (x + 1j * y), 0.075 * r, d)
    b = z + 0.90 * r * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j, -1 - 1j])
    n = 7
    for a in range(4):  # the seam, stitch by stitch
        u = b[a] + (b[a + 1] - b[a]) * np.linspace(0, 1, 2 * n + 1)
        for i in range(n):
            sh.line(u[2 * i : 2 * i + 2], max(2.0, 0.03 * r), THREAD, 0.9)


def paint(sh, st, f, t):
    level = min(int(t / STEP), len(st.lead) - 1)
    p = t / STEP - level
    size = CELL * 2 ** (1 - p)
    join = np.clip((p - 0.45) / 0.45, 0, 1)
    join = join**2 * (3 - 2 * join)
    spin, who, lead = st.spin[level], st.who[level], st.lead[level]
    n = len(spin)
    eye = 540 + 540j
    reach = int(540 / size) + 3
    cells = []
    for y in range(n // 2 - reach, n // 2 + reach):
        for x in range(n // 2 - reach, n // 2 + reach):
            z = eye + size * (x - n / 2 + 0.5 + 1j * (y - n / 2 + 0.5))
            if (
                0 <= x < n
                and 0 <= y < n
                and abs(z.real - 540) < 540 + size
                and abs(z.imag - 540) < 540 + size
            ):
                cells.append((x, y, z))
    for x, y, z in cells:
        _patch(sh, z, size / 2 + 0.5, spin[y, x], who[y, x])
    if join > 0:  # the new, larger patches are laid over
        for x, y, z in cells:
            if x % 2 == 0 and y % 2 == 0:
                a, b = y // 2, x // 2
                _patch(
                    sh,
                    z + size * (0.5 + 0.5j),
                    size * join,
                    st.spin[level + 1][a, b],
                    st.who[level + 1][a, b],
                )
    draw = []
    for x, y, z in cells:
        mine = 2 * (y % 2) + x % 2 == lead[y // 2, x // 2]
        mid = z + size * (0.5 - x % 2 + 1j * (0.5 - y % 2))
        k = who[y, x]
        s = size / 112 * (1 + join if mine else 1 - 0.96 * join)
        hop = 5 * abs(np.sin(6 * t + st.beat[k])) * s
        draw.append((mine, -z.imag, z + (mid - z) * join + 1j * hop - 4j * s, s, k, spin[y, x]))
    for mine, _y, z, s, k, up in sorted(draw, key=lambda d: d[:2]):
        if s > 0.06:
            _him(sh, z, s, st.limb[:, f, k::POOL], 0.17 * np.sin(3 * t + st.beat[k]), up)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    cloth = (
        1
        + 0.035 * np.sin(x * np.pi / 2)
        + 0.035 * np.sin(y * np.pi / 2)
        + 0.03 * noise(5, 1.0)
        + 0.05 * noise(6, 26)
    )
    cloth = cloth.astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * cloth, 0, 1))
