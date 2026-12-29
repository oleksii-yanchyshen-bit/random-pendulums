"""What is left when nearly everything has been thrown away: the middle third is cut out of
every strip, again and again. The length goes to nothing, the points stay as many as before.
Painted paper and scissors."""

import numpy as np

from artists import K, Sheet, bobs, helix, noise, springs, _byte
from painting import col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

PAPERS = [col(c) for c in ("#1f4fa3", "#e4432f", "#f2b21c", "#2f8f5b", "#d9508c")]
CREAM = col("#f6f0df")
CUT = 0.9, 3.0, 5.1, 7.2  # when the middles of each level drop out


def motion(rng):
    s, k = Scene(g=5.0, d=0.035, half=5.4), rng.uniform(0.9, 1.1)
    s.bars, ys = [[], [], [], [], []], (4.55, 3.25, 2.0, 0.95, 0.15)

    def bar(n, x, L, up):
        y = ys[n]
        if n > 2:  # too short to bend
            q = s.node((x + L / 2, y), 0.1, 0.12 if n == 3 else 0.05)
            s.vel[q] = rng.normal(0, 0.5, 2)
            for u in up:
                s.edge(u, q, 9 if n == 3 else 5, "thread")
            s.bars[n].append((q, L))
            ends = [[q], [q]]
        else:
            P = [s.node((x + L * j / 3, y), 0.1, 0.10 + 0.05 * L) for j in range(4)]
            top = s.node((x + L / 2, y + 0.35 * L + 0.1), 0.1, 0.05)
            for i in range(4):
                s.edge(P[i], top, 160, "hide")
                for j in range(i):
                    s.edge(P[j], P[i], 220, "hide")
            if n:
                s.edge(up[0], P[0], 13 * k, "coil")
                s.edge(up[1], P[3], 13 * k, "coil")
                s.vel[P[0]] = rng.normal(0, 1.5, 2)
            else:
                for j, m in ((0, -1), (3, 1)):
                    a = s.node((5.0 * m, 6.6), 0.1)
                    s.drive[a] = _sway(rng, 0.25, 0.25, 0.25, 0.45)
                    s.edge(a, P[j], 60 * k, "coil")
            s.bars[n].append((P, L))
            ends = [[P[0], P[1]], [P[2], P[3]]]
        if n < 4:
            two = [bar(n + 1, x, L / 3, ends[0]), bar(n + 1, x + 2 * L / 3, L / 3, ends[1])]
            if n > 1:
                s.edge(*two, 6, "hide")
        return q if n > 2 else P[1]

    bar(0, -4.8, 9.6, None)
    s.hero = s.node((-1.0, -2.75), 0.4, 2.0)
    _home(s, s.hero, 20)
    s.vel[s.hero] = (rng.uniform(0.8, 1.4), 0)
    for x in (2.15, 4.35):  # two tags: how long, how many
        a = s.node((x, -1.75), 0.1)
        s.drive[a] = _sway(rng, 0.15, 0.1, 0.3, 0.6)
        s.pendulum(a, 0.5, rng.uniform(-0.9, 0.9), (0.15, 0.24), rng.uniform(-1, 1))
    return s


def _sheet(sh, z, c, a=1.0, lift=7):
    z = np.asarray(z)
    sh.glow(z + lift * (0.8 - 1j), K, 0.8 * lift, 0.35 * a)
    sh.fill(z, c, a)


def _weed(q, r, turn, n=5):
    """One of those leaves that scissors make."""
    a = np.linspace(0, 2 * np.pi, 16 * n, endpoint=False)
    return q + r * (0.62 + 0.38 * np.cos(n * a) ** 3) * np.exp(1j * (a + turn))


def ground(st):
    im = CREAM * (1 + 0.012 * noise(2, 1.0, 30))[..., None]
    sh = Sheet(_byte(im))
    blocks = (
        ((0, 0), (560, 0), (548, 446), (0, 452), "#8fc3e8"),
        ((560, 0), (1080, 0), (1080, 440), (548, 446), "#f7c9c4"),
        ((0, 452), (372, 449), (380, 1080), (0, 1080), "#fbe7a1"),
        ((372, 449), (1080, 440), (1080, 1080), (380, 1080), "#f6f0df"),
    )
    for *p, c in blocks:
        sh.fill([x + 1j * y for x, y in p], col(c))
    r = np.random.default_rng(4)
    for x, y, c in (
        (90, 330, 0),
        (1000, 330, 3),
        (640, 360, 1),
        (60, 90, 3),
        (1010, 60, 0),
        (470, 60, 2),
    ):
        _sheet(
            sh,
            _weed(x + 1j * y, r.uniform(50, 80), r.uniform(0, 6), int(r.integers(4, 7))),
            PAPERS[c] * 0.5 + 0.5,
            1,
            3,
        )
    st.fall = []
    for n in range(4):
        for i, (P, L) in enumerate(st.s.bars[n]):
            f0 = int(24 * (CUT[n] + 0.12 * i))
            if f0 >= st.T:
                continue
            z = st.Z(st.node[P, f0])
            q, a = ((z[1] + z[2]) / 2, np.angle(z[2] - z[1])) if n < 3 else (z, 0.0)
            place = (r.uniform(620, 1000) if n else 800) + 1j * (26 + 20 * n + r.uniform(0, 40))
            st.fall.append((n, i, f0, q, a, place, r.uniform(-0.5, 0.5), L * 100 / 3))
    return sh.image


def _strip(z, w):
    c = curve(z, 24) if len(z) > 2 else np.linspace(z[0], z[1], 12)
    d = np.gradient(c)
    n = 1j * d / abs(d) * w / 2
    return np.concatenate([c + n, (c - n)[::-1]])


WIDE = 74, 62, 50, 38, 28


def paint(sh, st, f, t):
    s = st.s
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 6, 10), 4, K)
    for a, b, u in springs(st, f, "thread"):
        sh.line([a, b], 2, K)
    for n in range(5):
        for i, (P, L) in enumerate(s.bars[n]):
            c = PAPERS[n]
            if n < 3:
                z = st.Z(st.node[P, f])
                if f < int(24 * (CUT[n] + 0.12 * i)):
                    _sheet(sh, _strip(z, WIDE[n]), c)
                else:
                    sh.line(z[1:3], 2.5, c, 0.7)
                    for p in (z[:2], z[2:]):
                        _sheet(sh, _strip(p, WIDE[n]), c)
            else:
                q, w = st.Z(st.node[P, f]), 100 * L
                box = (
                    lambda x0, x1: q
                    + np.array([x0 - 1j, x1 - 1j, x1 + 1j, x0 + 1j]).real * w
                    + 1j * np.array([-1, -1, 1, 1]) * WIDE[n] / 2
                )
                if n == 3 and f >= int(24 * (CUT[3] + 0.12 * i)):
                    parts = (-0.5, -1 / 6), (1 / 6, 0.5)
                else:
                    parts = ((-0.5, 0.5),)
                for x0, x1 in parts:
                    _sheet(sh, box(x0, x1), c, 1, 4)
    for n, i, f0, q, a, place, turn, w in st.fall:
        if f < f0:
            continue
        u = (f - f0) / 24
        T = np.sqrt((q - place).imag / 210)
        v = min(1, u / T)
        z = (
            q.real
            + (place - q).real * v
            + 60 * np.sin(5 * u) * np.sin(np.pi * v)
            + 1j * (q.imag + (place - q).imag * v**2)
        )
        rot = a + (turn - a) * v + 0.9 * np.sin(6 * u) * np.sin(np.pi * v)
        h = WIDE[n] / 2
        _sheet(
            sh,
            z
            + np.exp(1j * rot)
            * np.array([-w / 2 - 1j * h, w / 2 - 1j * h, w / 2 + 1j * h, -w / 2 + 1j * h]),
            PAPERS[n],
            1,
            5,
        )
    c = st.Z(st.node[s.hero, f])
    _sheet(sh, _weed(c + 20j, 262, 0.1 * np.sin(t), 9), PAPERS[2])
    _sit(sh, st, c, 136, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f))
    left = (2 / 3) ** sum(t > x for x in CUT)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 3, K)
        X = lambda x, y: joints[-1] + 62 * up * (y - 1j * x)
        tag = [X(*p) for p in ((0, 1.15), (0.85, 0.6), (0.85, -0.9), (-0.85, -0.9), (-0.85, 0.6))]
        _sheet(sh, tag, (PAPERS[1], PAPERS[0])[k])
        a = np.angle(up) - np.pi / 2
        sh.text((f"{left:.2f}", "∞")[k], X(0, (-0.35, -0.5)[k]), (40, 84)[k], CREAM, 1, a)
        sh.dot(X(0, 0.75), 6, CREAM)
