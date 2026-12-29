"""Two roots go under a square root, three under a cubic one, and four fit too, with some pushing. The five roots of
the quintic change places whenever its last coefficient takes a walk, and no nest of radicals can
hold them: they break out of their stamp and wreck the album. That is his theorem. The letter with
a post for him comes two days too late, and the five settle down as the stars of his portrait."""

import numpy as np

from artists import helix, loop, noise, oval, springs, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

ALBUM, PAPER, INK = col("#23262b"), col("#f7f0df"), col("#26201d")
# centre, size, colour
STAMPS = (
    (145 + 905j, 232, 282, "#b4472e"),
    (408 + 905j, 232, 282, "#2f7a5a"),
    (672 + 905j, 232, 282, "#2f5f9e"),
    (935 + 905j, 232, 282, "#7a3f7d"),
    (158 + 520j, 258, 392, "#8a5a1f"),
    (540 + 520j, 420, 430, "#1f4f7f"),
    (922 + 520j, 258, 392, "#a8323e"),
    (185 + 155j, 312, 250, "#1f6f80"),
    (540 + 155j, 330, 250, "#4b5b8f"),
    (895 + 155j, 312, 250, "#566b2f"),
)
LINKS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (1, 5),
    (2, 5),
    (3, 6),
    (4, 5),
    (5, 6),
    (4, 7),
    (5, 8),
    (6, 9),
    (7, 8),
    (8, 9),
)
# the postmarks: when, on which, what
MARKS = ((1.5, 0, "SOLVED"), (2.3, 1, "SOLVED"), (3.1, 2, "SOLVED"), (4.5, 3, "NEVER"))
OUT, CALM = 4.0, 11.0  # the five break out, and find their places among the stars
HUES = [col(c) for c in ("#ff5a3c", "#ffc531", "#3fc7a4", "#58a6ff", "#f58ad0")]
STARS = (-34 + 44j, 36 + 44j, -72 + 118j, 70 + 118j, 0 + 160j)  # eyes, temples and crown
ROUTE = (4, 7, 8, 9, 6, 5)
LEAVE, HOP, GONE = 5.9, 0.85, 9.6


def motion(rng):
    s, k = Scene(g=0.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.at = []
    for q, w, h, _ in STAMPS:
        p = s.node((q.real / 100 - 5.4, q.imag / 100 - 5.4), 0.2, 0.7)
        _home(s, p, 7)
        a = rng.uniform(0, 2 * np.pi)
        s.vel[p] = tuple(rng.uniform(0.7, 1.0) * np.array([np.cos(a), np.sin(a)]))
        s.at.append(p)
    for a, b in LINKS:
        s.edge(s.at[a], s.at[b], 9 * k, "gum")
    post = s.node((5.0, 5.2), 0.1)
    s.drive[post] = ((0, 0), (1, 1), (0, 0))
    s.pendulum(post, 0.5, rng.uniform(0.8, 1.2), (0.08, 0.12), 0)  # the string of the album
    return s


def _roots(n, t):
    """The roots of x^n - x = a while a walks round the branch points: they truly change places."""
    a = 0.95 * np.sin(1.35 * t) * np.exp(1.1j * t) if n > 2 else 0.6 * np.exp(2.2j * t)
    p = np.zeros(n + 1, complex)
    p[0], p[-1] = 1, -a
    if n > 2:
        p[-2] = -1
    return np.roots(p)


def _follow(n, times):
    """The same roots, each with a name that it keeps."""
    out = [np.sort_complex(_roots(n, times[0]))]
    for t in times[1:]:
        new, old, got = list(_roots(n, t)), out[-1], []
        for z in old:
            k = int(np.argmin([abs(z - v) for v in new]))
            got.append(new.pop(k))
        out.append(np.array(got))
    return np.array(out)


def _riot(st, frames):
    """Five balls at large, as in a pinball machine: every stamp is a bumper, and every blow is written down."""
    q = np.array(STAMPS[3][0] + 46 * st.kin[5][int(OUT * 24)])
    rng = np.random.default_rng(5)
    v = 1150 * np.exp(1j * np.array([2.9, 3.4, 3.9, 4.4, 5.0]))
    path, st.blows, r, sub = [], [], 26, 6
    for f in range(frames):
        t = f / 24
        for _ in range(sub if OUT <= t < CALM + 1.4 else 0):
            q = q + v / 24 / sub
            for k in range(5):
                for i, (c, w, h, _) in enumerate(STAMPS):
                    d, reach = q[k] - c, 0.36 * min(w, h) + r
                    if abs(d) < reach and not (i == 3 and t < OUT + 0.5):
                        n = d / abs(d)
                        q[k] = c + n * reach
                        inward = (v[k] * np.conj(n)).real
                        if inward < 0:
                            v[k] = 1150 * n * np.exp(1j * rng.uniform(-1.1, 1.1))
                            if t < CALM:
                                st.blows.append((t, i, q[k] - r * n, k))
                if not (
                    r < q[k].real < W - r and r < q[k].imag < W - r
                ):  # back into the thick of it
                    q[k] = complex(np.clip(q[k].real, r, W - r), np.clip(q[k].imag, r, W - r))
                    goal = complex(*rng.uniform(200, W - 200, 2))
                    v[k] = 1150 * (goal - q[k]) / abs(goal - q[k])
        path.append(q.copy())
    return np.array(path)


def ground(st):
    long = max(st.T, 362)  # the riot is reckoned to its end, however short the film
    st.kin = {n: _follow(n, np.arange(long) / 24) for n in (2, 3, 4, 5)}
    st.riot = _riot(st, long)
    r = np.random.default_rng(12)
    st.sky = [complex(*v) for v in r.uniform((-185, -120), (185, 190), (60, 2))]
    return _byte(np.ones((W, W, 3)) * ALBUM * (1 + 0.05 * noise(3, 1.0, 20))[..., None])


class _Stamp:
    """One stamp: its own units, its own ink, and its own shade."""

    def __init__(self, sh, q, w, h, c, turn):
        self.sh, self.q, self.w, self.h, self.c, self.e = sh, q, w, h, col(c), np.exp(1j * turn)
        self.turn = turn

    def P(self, *v):
        return np.array([self.q + self.e * (complex(*p) if isinstance(p, tuple) else p) for p in v])

    def base(self, shade=0.16):
        sh, w, h = self.sh, self.w / 2, self.h / 2
        box = lambda a, b: self.P(-a - 1j * b, a - 1j * b, a + 1j * b, -a + 1j * b)
        sh.fill(box(w, h) + 7 - 9j, 0 * INK, 0.45)
        sh.fill(box(w, h), PAPER)
        nx, ny = int(self.w // 20), int(self.h // 20)
        for k in range(nx + 1):
            x = -w + self.w * k / nx
            for m in (-1, 1):
                sh.dot(self.P(x + 1j * m * h)[0], 6, ALBUM)
        for k in range(ny + 1):
            y = -h + self.h * k / ny
            for m in (-1, 1):
                sh.dot(self.P(m * w + 1j * y)[0], 6, ALBUM)
        sh.fill(box(w - 18, h - 18), self.c * shade + PAPER * (1 - shade), 1, self.c, 5)

    def hatch(self, y0, y1, step=9, wave=0.0, t=0.0, a=0.8, w=2.6):
        x = np.linspace(-self.w / 2 + 22, self.w / 2 - 22, 40)
        for v in np.arange(y0, y1, step):
            self.sh.line(
                self.q + self.e * (x + 1j * (v + wave * np.sin(x / 17 + v + 2.4 * t))), w, self.c, a
            )

    def text(self, words, z, size, c=None, family="DejaVu Serif"):
        self.sh.text(words, self.P(z)[0], size, self.c if c is None else c, 1, self.turn, family)

    def fill(self, *v, c=None, w=4.5):
        self.sh.fill(self.P(*v), self.c if c is None else c, 1, self.c, w)

    def line(self, *v, w=5, c=None):
        self.sh.line(self.P(*v), w, self.c if c is None else c)


def _radical(p, q, w, h, n, c, a=1.0):
    """The sign of a root, big enough to live in."""
    z = [
        q - w / 2 - 20 + 2j,
        q - w / 2 - 8 + 12j,
        q - w / 2 + 6 - 1j * h / 2,
        q - w / 2 + 20 + 1j * h / 2,
        q + w / 2 + 1j * h / 2,
        q + w / 2 + 1j * (h / 2 - 14),
    ]
    p.sh.line(p.P(*z), 13, PAPER, a), p.sh.line(p.P(*z), 7, c, a)
    if n > 2:
        p.sh.text(
            str(n), p.P(q - w / 2 - 10 + 1j * (h / 2 - 8))[0], 27, c, a, p.turn, "DejaVu Serif"
        )


def _root(sh, q, r, c, t, k, look=0.6 + 0j, glad=True):
    """A root has eyes, and opinions."""
    sh.dot(q, r + 4, INK), sh.dot(q, r, c)
    for m in (-1, 1):
        o = q + r * (0.36 * m + 0.22j)
        sh.dot(o, 0.29 * r, PAPER), sh.dot(o + 0.11 * r * look, 0.15 * r, INK)
    a = np.linspace(np.pi + 0.35, 2 * np.pi - 0.35, 9)
    if glad:
        z = q - 0.12j * r + 0.48 * r * np.exp(1j * a)
        sh.fill(z, INK)
    else:
        sh.line(q - 0.62j * r + 0.3 * r * np.exp(-1j * a), 0.13 * r, INK)


def _roots_stamp(p, n, f, t):
    """The roots walk about in their plane, until a radical sign comes down upon them."""
    z = p.sh
    when = MARKS[n - 2][0]
    shut = float(np.clip((t - when + 0.55) / 0.5, 0, 1))
    for k in range(-2, 3):
        p.line(-92 + 34j * k - 8j, 92 + 34j * k - 8j, w=1.6), p.line(
            42 * k - 84j, 42 * k + 66j, w=1.6
        )
    size = {2: 60, 3: 48, 4: 45, 5: 46}[n]
    at = size * st_kin(p, n, f) - 8j
    if n == 5 and t > OUT:  # a hole, with torn paper round it
        g = min(1.0, (t - OUT) * 6)
        v = np.arange(22)
        edge = (
            np.where(v % 2, 46, 84) * np.exp(2j * np.pi * v / 22) * (1 + 0.12 * np.sin(5 * v)) * g
            - 8j
        )
        p.fill(*edge, c=ALBUM, w=6)
        for j in range(0, 22, 2):
            flap = [
                edge[j] * 0.95,
                edge[j] * 1.25 + 9 * np.exp(1j * (7 * t + j)),
                edge[(j + 1) % 22],
            ]
            p.fill(*flap, c=PAPER, w=3)
    else:
        if n < 5:
            at = at * (1 - 0.45 * shut) + (12 - 14j) * shut * (n > 1)
        trail = size * p.kin[n][max(0, f - 22) : f + 1]
        for k in range(n):
            c = p.c if n < 5 else HUES[k]
            if shut == 0 or n == 5:
                p.sh.line(p.P(*(trail[:, k] - 8j)), 5, c, 0.55) if len(trail) > 1 else None
        for k in range(n):
            q = p.P(at[k])[0]
            _root(
                z,
                q,
                17 if n < 5 else 19,
                HUES[(k + n) % 5] if n < 5 else HUES[k],
                t,
                k,
                0.8 * np.exp(1j * (2 * t + k)),
                n == 5 or shut < 1,
            )
        if n < 5 and shut > 0:
            drop = 130j * (1 - shut) ** 2
            for j in range(n - 1):  # as many signs as it takes
                _radical(
                    p,
                    12 - 14j + drop * (1 + 0.6 * j),
                    150 - 30 * j,
                    118 - 26 * j,
                    (2, 3, 2)[j] if n > 2 else 2,
                    p.c,
                )
        if n == 5 and t > 2.6:  # they try it with him too
            for j in range(3):
                u = (t - 2.6) * 1.6 + 0.33 * j
                p.sh.line(p.P(0), 1, p.c)
                _radical(
                    p,
                    10 - 8j + 70j * abs(np.cos(5 * u)) + 9 * np.sin(23 * t + j),
                    160 - 38 * j,
                    122 - 30 * j,
                    (5, 3, 2)[j],
                    col("#c0282d"),
                )
    p.text("x" + "²³⁴⁵"[n - 2] + (" = a" if n == 2 else " − x = a"), 0 + 86j, 31)
    p.text("NORGE", 0 - 114j, 22)


def st_kin(p, n, f):
    return p.kin[n][f]


def _berlin(p, t):
    p.hatch(60, 170, 9, 0, 0, 0.45)
    for k in range(6):  # the gate
        x = -84 + 33.6 * k
        p.fill(x - 8 - 90j, x + 8 - 90j, x + 7 + 12j, x - 7 + 12j, c=PAPER)
        p.line(x + 2 - 88j, x + 2 + 10j, w=3)
    p.fill(-104 + 12j, 104 + 12j, 104 + 44j, -104 + 44j, c=PAPER)
    p.fill(-70 + 44j, 70 + 44j, 60 + 62j, -60 + 62j)
    for k in range(4):  # the horses
        q = -36 + 20 * k + 1j * (76 + 4 * abs(np.sin(5 * t + k)))
        p.fill(q - 8 - 10j, q + 8 - 10j, q + 12 + 14j, q + 4 + 20j, q + 1 + 4j, q - 8 + 5j)
    p.line(40 + 62j, 52 + 112j, w=6)
    p.sh.dot(p.P(52 + 118j)[0], 9, p.c)
    p.fill(-104 - 106j, 104 - 106j, 104 - 90j, -104 - 90j)
    p.text("BERLIN", 0 - 150j, 36), p.text("10", -84 + 134j, 34)


def _ship(p, t):
    a = 0.10 * np.sin(2.2 * t)
    E = lambda *v: [np.exp(1j * a) * complex(*q) + 1j * 5 * np.sin(2.2 * t + 1) for q in v]
    p.fill(*E((-72, -18), (72, -18), (52, -52), (-50, -52)))
    for x, h in ((-36, 62), (2, 84), (38, 58)):
        p.line(*E((x, -18), (x, h)), w=5)
        for k in range(2):
            y = h - 12 - 0.42 * h * k
            b = 6 + 5 * np.sin(2.2 * t + k)
            p.fill(
                *E(
                    (x - 14 - 3 * k, y),
                    (x + 14 + 3 * k, y),
                    (x + 17 + 3 * k + b, y - 0.18 * h),
                    (x + 16 + 3 * k, y - 0.36 * h),
                    (x - 13 - 3 * k, y - 0.36 * h),
                    (x - 11 - 3 * k + b, y - 0.18 * h),
                ),
                c=PAPER,
                w=4
            )
    p.hatch(-98, -40, 9, 4, t, 1, 4)
    p.text("KATTEGAT", -72 + 86j, 20)


def _hills(p, t):
    p.hatch(20, 100, 9, 0, 0, 0.35)
    for x, h, w in ((-90, 60, 90), (75, 72, 105), (-8, 92, 95)):
        p.fill(
            x - w - 95j if x - w > -140 else -140 - 95j,
            x + 1j * h,
            x + w - 95j if x + w < 140 else 140 - 95j,
            c=PAPER,
        )
        for k in range(7):
            u = k / 7
            p.line(
                x + 0.0 + 1j * (h - (h + 90) * u),
                min(138, x + w * u * 0.85) + 1j * (h - (h + 90) * u - 10),
                w=3,
            )
    for k in range(16):
        v = (0.22 * t + 0.0625 * k) % 1
        p.sh.dot(
            p.P(-138 + 276 * ((k * 0.381) % 1) + 7 * np.sin(3 * t + k) + 1j * (100 - 195 * v))[0],
            4,
            p.c,
        )
    p.text("−30°", -108 + 74j, 28)


def _sleigh(p, t):
    p.hatch(-98, -62, 8, 1.5, 0, 0.8)
    for k in range(5):  # firs
        x = -120 + 60 * k + ((-26 * t) % 60)
        if abs(x) < 132:
            for j in range(3):
                p.fill(
                    x - 21 + 6 * j + 1j * (22 + 20 * j),
                    x + 21 - 6 * j + 1j * (22 + 20 * j),
                    x + 1j * (54 + 20 * j),
                    w=3,
                )
    hop = 5 * abs(np.sin(8 * t))
    q = 52 + 1j * (-30 + hop)
    for m in range(4):  # the horse
        a = 0.6 * np.sin(8 * t + 1.6 * m)
        p.line(q - 24 + 16 * m - 8j, q - 24 + 16 * m + 30 * np.exp(1j * (-np.pi / 2 + a)) - 4j, w=6)
    p.fill(
        q - 32 - 10j,
        q + 26 - 10j,
        q + 34 + 8j,
        q + 54 + 34j,
        q + 66 + 24j,
        q + 70 + 32j,
        q + 52 + 48j,
        q + 38 + 42j,
        q + 20 + 14j,
        q - 32 + 14j,
    )
    c = -66 + 1j * (-34 + 0.5 * hop)
    p.line(c - 46 - 24j, c + 42 - 24j, c + 56 - 8j, w=6)
    p.fill(c - 42 - 14j, c + 30 - 14j, c + 40 + 6j, c - 10 + 2j, c - 34 + 30j, c - 48 + 28j)
    p.sh.dot(p.P(c - 12 + 34j)[0], 13, p.c)
    p.fill(c - 28 + 2j, c + 8 + 2j, c - 2 + 26j, c - 22 + 26j)
    p.line(c + 2 + 16j, q + 30 + 14j, w=3)


def _house(p, t, late):
    p.hatch(40, 170, 9, 0, 0, 0.8 if late else 0.35)
    p.fill(-104 - 110j, 104 - 110j, 104 - 62j, 40 - 48j, -40 - 48j, -104 - 62j, c=PAPER)
    p.fill(-74 - 60j, 74 - 60j, 74 + 18j, -74 + 18j, c=PAPER)
    for k in range(7):
        p.line(-74 + 1j * (-52 + 10 * k), 74 + 1j * (-52 + 10 * k), w=2.5)
    p.fill(-92 + 14j, 92 + 14j, 58 + 66j, -58 + 66j)
    p.fill(-14 - 60j, 14 - 60j, 14 - 14j, -14 - 14j)
    lit = col("#ffd65a") if not late else p.c
    for x in (-46, 46):
        p.fill(x - 14 - 34j, x + 14 - 34j, x + 14 - 6j, x - 14 - 6j, c=lit)
    for k in range(4 if not late else 0):
        v = (0.4 * t + 0.25 * k) % 1
        p.sh.dot(
            p.P(40 + 14 * np.sin(4 * v + t) + 1j * (74 + 74 * v))[0], 8 + 11 * v, p.c, 0.6 * (1 - v)
        )
    p.fill(32 + 40j, 48 + 40j, 48 + 78j, 32 + 78j)
    p.text("FROLAND", 0 - 150j, 32), p.text("25", -84 + 134j, 34)


def _portrait(sh, st, p, t, f):
    """Abel, until he is a constellation."""
    gone = float(np.clip((t - GONE) / 1.6, 0, 1))
    w, h = p.w / 2 - 18, p.h / 2 - 18
    night = col("#0e2140")
    sh.fill(
        p.P(-w - 1j * h, w - 1j * h, w + 1j * h, -w + 1j * h),
        (p.c * 0.16 + PAPER * 0.84) * (1 - gone) + night * gone,
        1,
        p.c,
        5,
    )
    if gone < 1:
        for k in range(26):  # rays of the engraver
            a = np.pi * k / 13 + 0.05 * t
            z = np.clip((420 * np.exp(1j * a)).real, -w, w) + 1j * np.clip(
                (420 * np.exp(1j * a)).imag, -h, h
            )
            sh.line(p.P(150 * np.exp(1j * a), z), 3, p.c, 0.5 * (1 - gone))
        oval_ = oval(p.P(0 + 12j)[0], 148, 172, p.turn, False, 80)
        sh.fill(oval_, PAPER * (1 - gone) + night * gone, 1, p.c, 7)

        def tone(v):
            g = float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15)))
            c = (
                PAPER
                if g > 0.66
                else (
                    p.c * 0.35 + PAPER * 0.65
                    if g > 0.45
                    else (p.c * 0.75 + PAPER * 0.1 if g > 0.24 else p.c * 0.55)
                )
            )
            return c * (1 - gone) + night * gone

        merry = 0.05 * np.sin(8 * t) if 4.2 < t < 6 else 0
        _sit(
            sh,
            st,
            p.P(0 + 18j)[0],
            96,
            p.turn + _tilt(st, st.s.at[5], f) + merry,
            t,
            0.8 * np.exp(1j * (0.9 if t < 5 else 3.8)),
            True,
            tone,
            1.5 * (1 - gone) + 0.2,
        )
        sh.fill(
            p.P(-w - 1j * h, w - 1j * h, w + 1j * (62 - h), -w + 1j * (62 - h)),
            p.c * (1 - gone) + night * gone,
        )
    if gone > 0.15:
        for k, q in enumerate(st.sky):
            sh.dot(p.P(q)[0], 2.2 + 1.6 * np.sin(3 * t + k) ** 2, PAPER, gone)
        # his head, in stars: hair, brow, nose, mouth, chin
        lines = (
            (
                -78 + 40j,
                -84 + 100j,
                -40 + 152j,
                22 + 158j,
                74 + 122j,
                80 + 56j,
                66 - 18j,
                34 - 74j,
                0 - 90j,
                -34 - 74j,
                -66 - 14j,
                -78 + 40j,
            ),
            (-80 + 66j, -30 + 112j, 40 + 104j, 78 + 74j),
            (-6 + 36j, -14 - 10j, 6 - 14j),
            (-24 - 42j, 0 - 50j, 26 - 38j),
        )
        for z in lines:
            z = p.P(*[v + 3 * np.exp(1j * (2 * t + v.real)) for v in z])
            sh.line(z, 3.5, PAPER, 0.75 * gone)
            for v in z:
                sh.dot(v, 6.5, PAPER, gone)
        for k, x in enumerate((-32, 34)):
            q = p.P(x + 40j)[0]
            g = 20 + 6 * np.sin(4 * t + k)
            sh.fill(
                q + g * np.where(np.arange(8) % 2, 0.25, 1) * np.exp(1j * np.arange(8) * np.pi / 4),
                col("#ffe08a"),
                gone,
            )
    p.text("NIELS HENRIK ABEL", 0 - 160j, 29, PAPER)
    p.text("1802–1829", 0 - 188j, 23, PAPER)


def _mark(sh, q, words, since, c, turn):
    """A postmark comes down."""
    if since < 0:
        return
    k = 1 + 1.6 * np.exp(-14 * since)
    a = min(1.0, 0.25 + since * 9) * 0.9
    r = 82 * k
    sh.ring(q, r, 8, c, a), sh.ring(q, r * 0.72, 4, c, a)
    bar = q + r * np.exp(1j * turn) * np.array(
        [-1.25 - 0.27j, 1.25 - 0.27j, 1.25 + 0.27j, -1.25 + 0.27j]
    )
    sh.fill(bar, PAPER, a, c, 7)
    size = min(37, 270 / len(words))
    sh.text(words, q - 0.35j * size * k, size * k, c, a, turn)


def _letter(sh, q, s, turn, t, flap=0.0):
    e = s * np.exp(1j * turn)
    P = lambda *v: np.array([q + e * complex(*p) for p in v])
    beat = np.sin(15 * t)
    if flap == 0:
        for m in (-1, 1):
            sh.fill(
                loop(
                    P(
                        (0.6 * m, 0.3),
                        (1.2 * m, 0.95 + 0.5 * beat),
                        (1.9 * m, 0.6 + 0.8 * beat),
                        (1.4 * m, 0.25 + 0.4 * beat),
                        (0.7 * m, 0.0),
                    ),
                    24,
                ),
                PAPER,
                1,
                INK,
                5,
            )
    sh.fill(P((-1, -0.62), (1, -0.62), (1, 0.62), (-1, 0.62)) + 5 - 7j, 0 * INK, 0.35)
    sh.fill(P((-1, -0.62), (1, -0.62), (1, 0.62), (-1, 0.62)), col("#fffaf0"), 1, INK, 6)
    sh.line(P((-1, 0.62), (0, -0.10), (1, 0.62)), 5, INK)
    sh.dot(P((0, -0.08))[0], 0.20 * s, col("#c0282d"), 1, 1, 0, INK, 4)


def paint(sh, st, f, t):
    s = st.s
    at = st.Z(st.node[s.at, f])
    hit = np.zeros(len(at))
    spin = np.zeros(len(at))
    for when, i, where, _ in st.blows:  # every blow of a root is felt
        if 0 < t - when < 2.2:
            u = t - when
            push = STAMPS[i][0] - where
            at[i] += 40 * push / (abs(push) + 1) * np.exp(-3.2 * u) * np.sin(17 * u)
            spin[i] += 0.16 * np.sign((np.conj(push) * 1j).real) * np.exp(-2.2 * u) * np.sin(13 * u)
    loose = float(np.clip((t - OUT) / 2, 0, 1) * np.clip((CALM + 1.6 - t) / 1.6, 0.25, 1))
    for when, i, _ in MARKS:  # the sheet jumps at every blow
        if t > when:
            hit[i] += np.exp(-5 * (t - when)) * np.sin(24 * (t - when))
    for a, b, _ in springs(st, f, "gum"):
        z = helix(a, b, 16, 13)
        sh.line(z, 9, 0 * INK, 0.5), sh.line(z, 5, col("#c9a24a"))
    late = t > GONE
    ps = []
    for i, (q, w, h, c) in enumerate(STAMPS):
        turn = (
            (0.022 + 0.05 * loose) * np.sin(1.4 * t + 1.7 * i)
            + 0.10 * hit[i]
            + float(np.clip(spin[i], -0.35, 0.35))
        )
        p = _Stamp(sh, at[i], w * (1 + 0.05 * hit[i]), h * (1 + 0.05 * hit[i]), c, turn)
        p.kin = st.kin
        p.base()
        ps.append(p)
    for i in range(4):
        _roots_stamp(ps[i], i + 2, f, t)
    _berlin(ps[4], t), _portrait(sh, st, ps[5], t, f), _house(ps[6], t, late)
    _ship(ps[7], t), _hills(ps[8], t), _sleigh(ps[9], t)
    for when, i, words in MARKS:
        _mark(
            sh,
            ps[i].q - 52j,
            words,
            t - when,
            col("#c0282d") if words == "NEVER" else INK,
            0.22 if i % 2 else -0.18,
        )
    u = (t - LEAVE) / HOP
    if u > -0.6:
        k = int(np.clip(np.floor(u), 0, len(ROUTE) - 2))
        v = np.clip(u - k, 0, 1) if u > 0 else 0
        v = v * v * (3 - 2 * v)
        a, b = at[ROUTE[k]], at[ROUTE[k + 1]]
        end = u >= len(ROUTE) - 1
        q = a + (b - a) * v + 1j * (70 * np.sin(np.pi * v) - 30) if not end else at[5] - 142j
        size = 58 if not end else 58 + 14 * np.clip((u - 5) * 2, 0, 1)
        if end:
            rise = float(np.clip((u - 5.5) * 1.2, 0, 1))
            if rise > 0:  # it opens
                e = q + 1j * (10 + 62 * rise)
                sh.fill(
                    e + np.array([-62 - 44j, 62 - 44j, 62 + 42j, -62 + 42j]),
                    col("#fffaf0"),
                    1,
                    INK,
                    5,
                )
                if rise > 0.7:
                    sh.text("Herr Abel,", e + 14j, 20, INK, 1, 0, "DejaVu Serif")
                    sh.text("COME!", e - 14j, 25, col("#c0282d"), 1, 0, "DejaVu Serif")
        _letter(sh, q, size, 0.10 * np.sin(6 * t) * (not end), t, float(end))
    if t > OUT:  # the five, and the braid that they plait
        home = float(np.clip((t - CALM) / 1.3, 0, 1))
        home = home * home * (3 - 2 * home)
        g = int(OUT * 24)
        for k in range(5):
            z = st.riot[max(g, f - 34) : f + 1, k]
            if len(z) > 1 and home < 1:
                sh.tape(z, np.linspace(3, 15, len(z)) + 5, INK, 1 - home)
                sh.tape(z, np.linspace(3, 15, len(z)), HUES[k], 1 - home)
        for k in range(5):
            q = st.riot[f, k] * (1 - home) + ps[5].P(STARS[k])[0] * home
            way = st.riot[min(f + 1, len(st.riot) - 1), k] - st.riot[f, k]
            if home > 0.98:
                g = 27 + 8 * np.sin(4 * t + k)
                sh.fill(
                    q
                    + g
                    * np.where(np.arange(8) % 2, 0.25, 1)
                    * np.exp(1j * (np.arange(8) * np.pi / 4 + 0.3 * t)),
                    HUES[k],
                )
            else:
                _root(sh, q, 27 - 8 * home, HUES[k], t, k, 0.8 * way / (abs(way) + 1))
    for when, i, where, k in st.blows:  # bang
        if 0 <= t - when < 0.16 and t < CALM:
            sh.fill(
                where
                + np.where(np.arange(16) % 2, 24, 52) * np.exp(1j * np.arange(16) * np.pi / 8),
                PAPER,
                1,
                INK,
                5,
            )
    _mark(sh, at[4] - 40 - 110j + 90, "8 APR 1829", t - LEAVE + 0.8, INK, 0.15)


def finish():
    fibre = (1 + 0.03 * noise(6, 0.8)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * fibre)
