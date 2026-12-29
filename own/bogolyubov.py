"""The institute in Kyiv that bears his name has a mosaic wall by Mykola Storozhenko: scholars with
scrolls, and words of Skovoroda about minds that are tied by invisible threads. So here every stone
is an oscillator, tied to its neighbours by springs that are not drawn; the wall is let go once and
swings by itself, held only at its edges. Things differ by the way the stones are laid: courses,
rings, rhombs and rows let a wave through, while the background, thrown on at random, scatters it.
"""

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from artists import Sheet, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

INK, CREAM, GREY, BLUE, BRICK = (
    col(c) for c in ("#26211f", "#dccfb2", "#8f9ba6", "#4a75a8", "#a8412f")
)
TERRA, WINE, FLESH, OCHRE, OLIVE, TEAL, PINK = (
    col(c) for c in ("#c9794c", "#672c33", "#d09a70", "#b98f38", "#7b7a3c", "#5f938f", "#cda69b")
)
MORTAR = col("#3c342d")
SMALL = 0.97  # the wall within its frame
CENTRE = 540 + 800j  # his head
# the ways to cut a stone
FLOW, SCATTER, GRID, COURSES, WAVES, RHOMBS, RAYS, ARCH = range(8)


def motion(rng):
    s, k = Scene(g=0.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.who = []
    # what each of the figures sways upon: him, his head, two arms, and the three students
    for x, y, m, home in (
        (0.0, 0.5, 1.2, 9),
        (0.0, 2.6, 0.5, 6),
        (-2.1, 1.7, 0.3, 4),
        (2.5, 1.3, 0.3, 4),
        (-3.9, 1.0, 0.5, 5),
        (3.5, -2.1, 0.5, 5),
        (4.2, 1.6, 0.4, 5),
    ):
        q = s.node((x, y), 0.2, m)
        _home(s, q, home)
        s.vel[q] = (rng.uniform(0.6, 1.1) * rng.choice((-1, 1)), rng.uniform(-0.6, 0.6))
        s.who.append(q)
    for a, b in (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (3, 6),
    ):  # tied, though one does not see it
        s.edge(s.who[a], s.who[b], 7 * k, "hide")
    top = s.node((0, 6.0), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.05, 0.4, 0.7)
    s.pendulum(top, 0.3, 0.5, (0.05, 0.08), 0)
    s.seed = int(rng.integers(1_000_000))
    return s


# --------------------------------------------------------------------------- #
# The cartoon of the wall, and how it is laid in stones                        #
# --------------------------------------------------------------------------- #


class _Cartoon:
    """A drawing for one piece of the wall; every shape is built of bands, from its edge inwards."""

    def __init__(self):
        self.sh, self.on = Sheet(_byte(MORTAR)), Sheet(0)
        self.how, self.cut = np.zeros((W, W), int), FLOW

    def shape(self, z, core, *bands):
        z = np.asarray(z, complex)
        t = Sheet(_byte(core))
        total = sum(w for w, _ in bands)
        for w, c in reversed(bands):
            t.line(np.append(z, z[:2]), 2 * total, c)
            total -= w
        self.sh.texture(z, t.im[..., :3].astype(np.float32) / 255)
        self.on.fill(z, col("#ffffff"))
        if self.cut:
            mask = Sheet(0)
            mask.fill(z, col("#ffffff"))
            self.how[mask.im[..., 0] > 127] = self.cut

    def line(self, z, w, c):
        self.sh.line(z, w, c)

    def limb(self, z, w, core, *bands):
        """An arm or a leg about the curve ``z``."""
        z = curve(z, 24)
        g = np.gradient(z)
        n = 0.5j * g / abs(g) * np.asarray(w)
        cap = lambda q, d, r: q + r * d * np.exp(1j * np.linspace(np.pi / 2, -np.pi / 2, 9))[1:-1]
        end = cap(z[-1], g[-1] / abs(g[-1]), abs(n[-1]))
        self.shape(np.concatenate([z + n, end, (z - n)[::-1]]), core, *bands)


def _lay(pic, on, size, rng):
    """Stones in rows along the contours: places, directions, and which pixel gives the colour."""
    im = pic.astype(np.float32)
    jump = np.zeros((W, W), bool)
    for ax in (0, 1):
        d = np.abs(np.diff(im, axis=ax)).max(-1) > 26
        jump[tuple(slice(0, n) for n in d.shape)] |= d
    d = distance_transform_edt(~jump & on)
    soft = gaussian_filter(d, 1.6)
    gy, gx = np.gradient(soft)
    row = np.floor(d / size)
    off = np.abs(d - (row + 0.5) * size)
    ys, xs = np.nonzero(on & (off < 0.75) & (d > 0.3 * size))
    order = np.lexsort((xs // 3 + ys // 3, row[ys, xs]))
    taken = np.zeros((W + 40, W + 40), bool)
    r = 0.86 * size
    k = int(np.ceil(r))
    v, u = np.mgrid[-k : k + 1, -k : k + 1]
    disc = u * u + v * v < r * r
    out = []
    for _ in range(2):  # the second time round stones go wherever there is still room
        for i in order:
            y, x = ys[i] + 20, xs[i] + 20
            if not taken[y, x]:
                taken[y - k : y + k + 1, x - k : x + k + 1] |= disc
                out.append((x - 20, y - 20))
        ys, xs = np.nonzero(on & ~taken[20:-20, 20:-20])
        order = rng.permutation(len(xs))
    x, y = np.array(out).T
    way = np.arctan2(-gy[y, x], gx[y, x]) + rng.normal(0, 0.07, len(x))
    return x, y, way


def _face(c, q, r, skin, hair, mood, glasses=False, beard=False, look=0.0):
    """Frontal and grave, with brows that run into the nose; ``mood`` 0 calm, 1 alarmed, 2 glad."""
    P = lambda *v: [q + r * complex(*p) for p in v]
    ink = (0.085 * r + 2, INK)
    if not glasses:
        c.shape(
            loop(
                P(
                    (0, 1.42),
                    (0.72, 1.20),
                    (0.95, 0.45),
                    (0.98, -0.45),
                    (0.62, -0.62),
                    (-0.62, -0.62),
                    (-0.98, -0.45),
                    (-0.95, 0.45),
                    (-0.72, 1.20),
                )
            ),
            hair,
            ink,
            (0.13 * r, hair * 1.7),
        )
    else:
        for m in (-1, 1):  # ears
            c.shape(
                loop(
                    P((0.70 * m, 0.35), (1.04 * m, 0.38), (1.00 * m, -0.18), (0.70 * m, -0.25)), 30
                ),
                skin * 0.85,
                ink,
            )
    face = P(
        (0, 1.20),
        (0.55, 1.08),
        (0.80, 0.55),
        (0.80, -0.20),
        (0.62, -0.78),
        (0.25, -1.08),
        (-0.25, -1.08),
        (-0.62, -0.78),
        (-0.80, -0.20),
        (-0.80, 0.55),
        (-0.55, 1.08),
    )
    c.shape(loop(face, 80), skin, ink, (0.13 * r, skin * 0.72), (0.10 * r, skin * 0.87))
    for m in (-1, 1):  # planes of the cheeks and the temple, the light on the brow
        c.shape(
            loop(P((0.16 * m, -0.18), (0.58 * m, -0.10), (0.50 * m, -0.52), (0.26 * m, -0.60)), 30),
            skin * 1.13,
        )
        c.line(
            curve(P((0.24 * m, -0.30), (0.40 * m, -0.52), (0.36 * m, -0.76)), 10),
            0.06 * r,
            skin * 0.55,
        )
    c.shape(loop(P((-0.42, 0.72), (0, 0.98), (0.42, 0.72), (0, 0.66)), 30), skin * 1.2)
    if glasses:
        cap = P(
            (-0.86, 0.62),
            (-0.80, 1.12),
            (-0.42, 1.50),
            (0.08, 1.60),
            (0.55, 1.44),
            (0.86, 1.08),
            (0.86, 0.62),
            (0.60, 0.92),
            (0.05, 1.04),
            (-0.56, 0.90),
        )
        c.shape(loop(cap, 80), GREY * 1.15, (0.06 * r, INK), (0.07 * r, CREAM))
        for k in range(6):  # hair combed straight back
            x = -0.58 + 0.235 * k
            z = curve(
                P(
                    (x, 1.00 - 0.22 * x * x),
                    (x + 0.02, 1.24 - 0.2 * x * x),
                    (0.88 * x + 0.10, 1.46 - 0.25 * x * x),
                ),
                12,
            )
            c.line(z, 0.045 * r, INK if k % 2 else GREY * 0.6)
        for m in (-1, 1):
            c.shape(
                loop(P((0.66 * m, 0.98), (0.95 * m, 0.72), (0.93 * m, 0.30), (0.74 * m, 0.42)), 24),
                GREY * 1.1,
                (0.05 * r + 1, INK),
            )
    else:
        c.shape(
            loop(
                P(
                    (-0.82, 0.42),
                    (-0.60, 1.14),
                    (0, 1.34),
                    (0.60, 1.14),
                    (0.82, 0.42),
                    (0.36, 0.82),
                    (-0.36, 0.82),
                ),
                50,
            ),
            hair,
            (0.05 * r, INK),
            (0.08 * r, hair * 1.7),
        )
    lift = 0.10 * (mood == 1)
    for m in (-1, 1):
        o = P((0.37 * m, 0.20))[0]
        x = np.linspace(-1, 1, 16)
        high = (0.42, 0.95, 0.50)[mood] if mood < 3 else 0.0
        eye = np.concatenate(
            [
                o + 0.27 * r * (x + 1j * high * (1 - x**2)),
                o + 0.27 * r * (x[::-1] - 1j * high * (1 - x**2)),
            ]
        )
        if mood == 3:  # asleep
            c.line(
                o
                + 0.25 * r * np.exp(1j * np.linspace(np.pi + 0.25, 2 * np.pi - 0.25, 14))
                + 0.08j * r,
                0.10 * r,
                INK,
            )
        else:
            c.shape(eye, CREAM * 1.12, (0.05 * r + 1, INK))
            c.shape(
                oval(o + 0.10 * r * look, 0.115 * r, 0.125 * r, 0, False, 24),
                TEAL * 0.8 if glasses else INK,
                (0.045 * r, INK),
            )
        if glasses:
            ring = loop(
                P(
                    (0.09 * m, 0.30),
                    (0.20 * m, 0.48),
                    (0.58 * m, 0.46),
                    (0.72 * m, 0.26),
                    (0.60 * m, -0.05),
                    (0.20 * m, -0.05),
                ),
                50,
            )
            c.line(np.append(ring, ring[:2]), 0.125 * r, INK)
            c.line(P((0.71 * m, 0.30), (0.88 * m, 0.33)), 0.10 * r, INK)
        brow = curve(
            P((0.09 * m, 0.50 + lift), (0.40 * m, 0.66 + lift), (0.72 * m, 0.50 + lift)), 14
        )
        c.line(brow, 0.13 * r, GREY * 0.62 if glasses else INK)
    nose = P(
        (-0.085, 0.42),
        (0.085, 0.42),
        (0.11, -0.05),
        (0.22, -0.30),
        (0, -0.40),
        (-0.22, -0.30),
        (-0.11, -0.05),
    )
    c.shape(nose, skin * 1.16, (0.055 * r, skin * 0.5))
    if glasses:
        c.line(P((-0.12, 0.28), (0.12, 0.28)), 0.10 * r, INK)
    if beard:
        c.shape(
            loop(
                P(
                    (-0.34, -0.60),
                    (-0.12, -0.46),
                    (0.12, -0.46),
                    (0.34, -0.60),
                    (0.40, -0.86),
                    (0, -0.60),
                    (-0.40, -0.86),
                ),
                40,
            ),
            INK * 1.3,
        )
    if mood == 1:
        c.shape(
            oval(P((0, -0.71))[0], 0.17 * r, 0.17 * r, 0, False, 30),
            WINE * 0.6,
            (0.05 * r + 1, BRICK),
        )
    else:
        up = 0.10 * (mood == 2)
        c.line(curve(P((-0.27, -0.66 + up), (0, -0.70), (0.27, -0.66 + up)), 14), 0.13 * r, BRICK)
        c.line(
            curve(P((-0.27, -0.66 + up), (0, -0.70), (0.27, -0.66 + up)), 14), 0.045 * r + 1, INK
        )


def _hand(c, q, d, s=1.0):
    """A big mosaic hand with its fingers together; ``d`` is where they point."""
    n = 1j * d
    for k in range(4):
        a = q + s * ((-19 + 13 * k) * n + 16 * d)
        c.limb([a, a + s * 24 * d, a + s * (46 - 5 * abs(k - 1.4)) * d], 15 * s, FLESH, (3, INK))
    c.shape(
        loop(
            [
                q + s * v
                for v in (-26 * d - 18 * n, 24 * d - 27 * n, 26 * d + 25 * n, -26 * d + 17 * n)
            ],
            30,
        ),
        FLESH * 1.05,
        (4 * s, INK),
        (6 * s, FLESH * 0.75),
    )
    c.limb(
        [q + s * (-14 * d + 20 * n), q + s * (10 * d + 36 * n), q + s * (30 * d + 38 * n)],
        15 * s,
        FLESH,
        (3, INK),
    )


def _scroll(c, x, y, w, h, lines):
    z = [x + 1j * y, x + w + 1j * (y + 5), x + w - 4 + 1j * (y + h), x + 3 + 1j * (y + h - 4)]
    c.shape(z, CREAM * 1.12, (7, INK), (8, CREAM * 0.8))
    for k in range(lines):  # nobody has ever read them
        v = y + h - 34 - (h - 56) * k / max(1, lines - 1)
        c.line(
            [x + 20 + 1j * v, x + w - 20 - (18 if k % 3 == 2 else 0) + 1j * v],
            6.5,
            INK * 1.6 if k % 4 else BRICK,
        )


def _wall(c):
    """Kyiv of the seventeenth century, two cartouches and a frieze."""
    c.cut = SCATTER
    c.shape([0, W, W + 1080j, 1080j], WINE * 1.1)
    c.cut = COURSES
    for k, (x, w, h, peak, tint) in enumerate(
        (
            (0, 130, 760, 90, TERRA),
            (130, 150, 740, 130, BRICK),
            (800, 140, 740, 130, TERRA * 0.9),
            (940, 140, 760, 90, BRICK),
            (278, 152, 900, 160, GREY * 0.8),
            (650, 152, 900, 160, BLUE * 0.75),
            (430, 220, 960, 110, TEAL * 0.62),
        )
    ):
        z = [x, x + w, x + w + 1j * h, x + w / 2 + 1j * (h + peak), x + 1j * h]
        c.shape(z, tint, (6, INK), (10, tint * 1.4), (5, tint * 0.6), (8, CREAM * 0.8))
        for q, big in [(x + w / 2 + 1j * (h - 60), 1.45)] + [
            (x + w * (m + 0.5) / 2 + 1j * (h - 230 - 130 * j), 0.95)
            for j in range(int((h - 230) // 130))
            for m in range(2)
        ]:
            arch = 24 * np.exp(1j * np.linspace(np.pi, 0, 14)) + 14j
            arch = q + big * np.concatenate([[-24 - 46j], arch, [24 - 46j]])
            lit = TERRA * 1.25 if big > 1 else (OCHRE * 1.2 if k % 2 else WINE)
            c.shape(arch, lit, (6, INK), (8, CREAM), (5, BRICK))
    c.cut = RAYS
    # the nimbus of a man who thinks
    c.shape(
        oval(CENTRE + 6j, 205, 205, 0, False, 90),
        OCHRE * 1.25,
        (8, INK),
        (17, BRICK),
        (6, INK),
        (17, CREAM),
        (17, OCHRE * 0.85),
        (17, OCHRE * 1.4),
    )
    c.cut = WAVES
    c.shape([0, W, W + 74j, 74j], BLUE * 0.8, (7, INK))
    x = np.linspace(-20, W + 20, 240)
    c.line(x + 1j * (38 + 15 * np.sin(x / 21)), 13, CREAM), c.line(
        x + 1j * (20 + 12 * np.sin(x / 21 + 1.2)), 7, TEAL * 1.4
    )


def _words(c):
    """What Skovoroda says on the real wall: minds are tied by invisible threads."""
    for x, words in ((14, ("УМИ", "ПОВ'Я", "ЗАНІ")), (756, ("НЕВИДИ", "МИМИ", "НИТЯМИ"))):
        z = [x + 862j, x + 310 + 862j, x + 310 + 1066j, x + 1066j]
        c.shape(z, OCHRE * 1.12, (6, INK), (10, OLIVE * 0.9), (5, OCHRE * 1.4))
        for k, word in enumerate(words):
            size = 62 if len(word) < 6 else 58
            for d in (0, 1.6, 1.6j, 1.6 + 1.6j):
                c.sh.text(word, x + 154 + 1j * (1003 - 58 * k) + d, size, INK, 1, 0, "clean")


def _gown(c, z, tint, light, folds):
    """Cloth in the manner of the wall: a dark seam, a light band, and folds that echo one another."""
    c.shape(z, tint, (7, INK), (12, light), (5, tint * 0.6))
    for f in folds:
        c.line(curve(f, 24), 21, light), c.line(curve(f, 24), 8, tint * 0.55)


def _pieces():
    """Every movable piece: its pivot, the node it follows, the size of its stones and its cartoons."""
    out = []
    c = _Cartoon()
    _wall(c)
    out.append((0j, None, 0.0, 9.6, [c]))
    c = _Cartoon()
    _words(c)
    out.append((0j, None, 0.0, 5.0, [c]))

    # the student on the left, with buttons
    c = _Cartoon()
    for m in (-1, 1):
        c.shape(
            [150 + 8 * m + 320j, 150 + 72 * m + 320j, 150 + 60 * m + 120j, 150 + 14 * m + 120j],
            GREY * 1.05,
            (6, INK),
            (11, CREAM),
            (5, GREY * 0.6),
        )
        c.shape(
            loop(
                [150 + 10 * m + 128j, 150 + 62 * m + 128j, 150 + 84 * m + 78j, 150 + 12 * m + 76j],
                34,
            ),
            BRICK,
            (6, INK),
            (8, TERRA),
        )
    coat = [92 + 556j, 208 + 556j, 250 + 500j, 236 + 290j, 64 + 290j, 50 + 500j]
    _gown(
        c,
        loop(coat, 80),
        BLUE * 0.85,
        GREY * 1.2,
        ([80 + 500j, 92 + 400j, 82 + 306j], [220 + 500j, 208 + 400j, 218 + 306j]),
    )
    c.shape([118 + 562j, 182 + 562j, 150 + 470j], CREAM, (6, INK))
    for k in range(3):
        for m in (-1, 1):
            c.shape(
                oval(150 + 24 * m + 1j * (445 - 52 * k), 15, 15, 0, False, 24),
                OCHRE * 1.35,
                (5, INK),
            )
    _scroll(c, 178, 268, 78, 176, 7)
    c.limb(
        [236 + 505j, 268 + 420j, 216 + 372j],
        np.linspace(56, 40, 24),
        BLUE * 0.85,
        (6, INK),
        (9, GREY * 1.2),
    )
    c.limb(
        [62 + 505j, 36 + 400j, 130 + 338j],
        np.linspace(56, 40, 24),
        BLUE * 0.85,
        (6, INK),
        (9, GREY * 1.2),
    )
    _hand(c, 214 + 372j, np.exp(1j * 2.6), 0.8), _hand(c, 150 + 330j, np.exp(0.2j), 0.8)
    out.append((150 + 80j, 4, 0.030, 8.4, [c]))
    heads = []
    for mood in (0, 1, 2):
        c = _Cartoon()
        c.shape([128 + 590j, 172 + 590j, 178 + 545j, 122 + 545j], FLESH * 0.8, (5, INK))
        _face(c, 150 + 645j, 68, FLESH, WINE * 0.75, mood, look=(0.9, 0.5 + 0.8j, 0.9)[mood])
        heads.append(c)
    out.append((150 + 565j, 4, 0.075, 5.9, heads))

    # the one who thinks, behind the arch
    c = _Cartoon()
    _gown(
        c,
        loop([870 + 640j, 1050 + 640j, 1100 + 560j, 1090 + 400j, 850 + 400j, 838 + 560j], 70),
        OLIVE,
        CREAM * 0.9,
        ([895 + 610j, 915 + 520j, 900 + 420j], [1010 + 600j, 1000 + 520j, 1020 + 420j]),
    )
    c.shape([930 + 650j, 990 + 650j, 960 + 560j], CREAM, (6, INK))
    out.append((960 + 400j, 6, 0.030, 8.4, [c]))
    heads = []
    for mood in (0, 1, 2):
        c = _Cartoon()
        _face(
            c,
            960 + 718j,
            66,
            FLESH * 0.95,
            INK * 1.5,
            mood,
            beard=True,
            look=(-0.9, -0.5 + 0.8j, -0.9)[mood],
        )
        heads.append(c)
    out.append((960 + 640j, 6, 0.075, 5.9, heads))

    # the one who sleeps over his psaltery, in a niche
    c = _Cartoon()
    arch = np.concatenate(
        [[742 + 76j], 902 + 160 * np.exp(1j * np.linspace(np.pi, 0, 40)) + 312j, [1062 + 76j]]
    )
    c.shape(
        arch, OLIVE * 1.35, (8, INK), (18, BRICK), (6, INK), (18, OCHRE * 1.4), (8, OLIVE * 0.7)
    )
    out.append((902 + 76j, None, 0.0, 8.8, [c]))
    c = _Cartoon()
    _gown(
        c,
        loop([836 + 268j, 960 + 278j, 1040 + 200j, 1046 + 84j, 790 + 84j, 806 + 180j], 80),
        CREAM * 0.95,
        GREY * 1.1,
        ([960 + 250j, 1000 + 180j, 996 + 96j], [900 + 250j, 930 + 170j, 920 + 96j]),
    )
    c.shape(
        [752 + 88j, 800 + 84j, 856 + 262j, 812 + 288j], TERRA * 1.05, (7, INK), (9, OCHRE * 1.4)
    )
    for k in range(3):
        c.line([774 + 12 * k + 100j, 818 + 13 * k + (262 - 6 * k) * 1j], 4, INK)
    c.limb(
        [1010 + 215j, 950 + 120j, 850 + 150j],
        np.linspace(58, 42, 24),
        CREAM * 0.95,
        (6, INK),
        (10, GREY * 1.1),
    )
    _hand(c, 846 + 152j, np.exp(1j * 2.7), 0.85)
    out.append((900 + 84j, 5, 0.022, 8.0, [c]))
    heads = []
    for mood in (3, 1, 2):
        c = _Cartoon()
        _face(
            c,
            880 + 322j,
            66,
            FLESH * 1.05,
            TERRA * 0.62,
            mood,
            look=(0, 0.9j, -0.6 + 0.7j)[mood % 3],
        )
        heads.append(c)
    out.append((880 + 262j, 5, 0.09, 5.9, heads))

    # Bogolyubov
    c = _Cartoon()
    for m in (-1, 1):
        c.shape(
            loop(
                [
                    540 + 12 * m + 170j,
                    540 + 78 * m + 170j,
                    540 + 104 * m + 92j,
                    540 + 60 * m + 76j,
                    540 + 12 * m + 80j,
                ],
                40,
            ),
            BRICK * 0.9,
            (7, INK),
            (10, TERRA),
        )
    robe = [
        446 + 686j,
        634 + 686j,
        704 + 640j,
        676 + 480j,
        700 + 330j,
        736 + 148j,
        540 + 132j,
        344 + 148j,
        380 + 330j,
        404 + 480j,
        376 + 640j,
    ]
    _gown(
        c,
        loop(robe, 120),
        GREY * 0.92,
        CREAM,
        (
            [420 + 620j, 452 + 470j, 410 + 168j],
            [660 + 620j, 628 + 470j, 670 + 168j],
            [452 + 640j, 486 + 460j, 466 + 164j],
            [628 + 640j, 594 + 460j, 614 + 164j],
        ),
    )
    c.shape([496 + 600j, 584 + 600j, 592 + 142j, 488 + 142j], CREAM, (6, INK), (6, OCHRE))
    for k in range(6):  # a stole like a Hutsul one, each square a cell of the crystal
        y = 178 + 72 * k
        c.shape(
            [506 + 1j * (y - 28), 574 + 1j * (y - 28), 574 + 1j * (y + 28), 506 + 1j * (y + 28)],
            BLUE if k % 2 else BRICK,
            (5, INK),
        )
        c.shape(
            [540 + 1j * (y - 21), 562 + 1j * y, 540 + 1j * (y + 21), 518 + 1j * y],
            OCHRE * 1.5 if k % 2 else CREAM * 1.1,
            (4, INK),
        )
    c.shape([400 + 480j, 680 + 480j, 684 + 446j, 396 + 446j], BRICK, (6, INK), (6, OCHRE * 1.4))
    c.shape([474 + 700j, 606 + 700j, 540 + 560j], CREAM * 1.12, (6, INK))
    c.shape([524 + 676j, 556 + 676j, 566 + 590j, 540 + 552j, 514 + 590j], BRICK, (6, INK))
    for m in (-1, 1):
        c.shape(
            [
                540 + 56 * m + 712j,
                540 + 116 * m + 688j,
                540 + 74 * m + 612j,
                540 + 88 * m + 598j,
                540 + 6 * m + 512j,
                540 + 26 * m + 590j,
            ],
            BLUE * 0.8,
            (7, INK),
            (9, GREY * 1.35),
        )
    out.append((540 + 80j, 0, 0.022, 8.4, [c]))
    c = _Cartoon()  # the arm with the scroll
    _scroll(c, 226, 520, 92, 246, 10)
    c.limb(
        [410 + 640j, 330 + 575j, 316 + 712j],
        np.linspace(88, 56, 24),
        GREY * 0.92,
        (7, INK),
        (12, CREAM),
        (5, GREY * 0.55),
    )
    c.line([288 + 690j, 344 + 690j], 14, BRICK)
    _hand(c, 318 + 736j, np.exp(1j * 1.75), 1.12)
    out.append((410 + 640j, 2, 0.05, 7.8, [c]))
    c = _Cartoon()  # and the arm that holds the threads
    c.limb(
        [670 + 640j, 768 + 548j, 778 + 640j],
        np.linspace(88, 56, 24),
        GREY * 0.92,
        (7, INK),
        (12, CREAM),
        (5, GREY * 0.55),
    )
    c.line([750 + 618j, 806 + 618j], 14, BRICK)
    _hand(c, 780 + 660j, np.exp(1j * 1.45), 1.12)
    out.append((670 + 640j, 3, 0.05, 7.8, [c]))
    heads = []
    for mood in (0, 1, 2):
        c = _Cartoon()
        c.shape([494 + 730j, 586 + 730j, 590 + 672j, 540 + 650j, 490 + 672j], FLESH * 0.8, (6, INK))
        _face(
            c, CENTRE, 118, FLESH * 1.07, GREY, mood, glasses=True, look=(0.6, 0.2 + 0.9j, 0)[mood]
        )
        heads.append(c)
    out.append((540 + 680j, 1, 0.05, 6.2, heads))
    return out


# --------------------------------------------------------------------------- #
# How every thing is cut: the order or the disorder of the stones is what it is #
# --------------------------------------------------------------------------- #


def _flat(im):
    """The colours of the cartoon without the soft pixels at the edges, as one number each."""
    im = im.astype(int)
    soft = np.zeros((W, W), bool)
    for ax in (0, 1):
        d = np.abs(np.diff(im, axis=ax)).max(-1) > 14
        a, b = (slice(1, None),), (slice(None, -1),)
        pad = (slice(None),) * ax
        soft[pad + a] |= d
        soft[pad + b] |= d
    at = distance_transform_edt(soft, return_distances=False, return_indices=True)
    im = im[at[0], at[1]] // 10
    return im[..., 0] * 900 + im[..., 1] * 30 + im[..., 2]


def _near(p):
    """The number of the nearest point at every pixel."""
    q = np.column_stack([_COLS.ravel(), _ROWS.ravel()]).astype(np.float32)
    return cKDTree(p).query(q, workers=2)[1].reshape(W, W)


def _rows(x, y, w, h, shift=0.5):
    """Courses of masonry in the coordinates x, y."""
    j = np.floor(y / h)
    return ((j + 50) * 1000 + np.floor(x / w + shift * (j % 2)) + 300).astype(int)


def _pattern(how, rng):
    """Which stone every pixel would belong to, were the whole wall cut in this way."""
    x, y = _COLS.astype(float), W - _ROWS.astype(float)
    if how == SCATTER:  # thrown on at random, though none far from the next
        i, j = np.mgrid[-1 : W // 8 + 2, -1 : W // 8 + 2]
        p = np.stack([i + 0.5 * (j % 2), j], -1).reshape(-1, 2) * 8.8
        return _near(p + rng.uniform(-3.9, 3.9, p.shape))
    if how == GRID:
        return _rows(x, y, 7.6, 7.6, 0)
    if how == COURSES:
        return _rows(x, y, 10.5, 8.4)
    if how == WAVES:
        return _rows(x + 5 * np.sin(y / 9), y - 15 * np.sin(x / 21), 10, 7.6)
    if how == RHOMBS:
        return _rows(x + 0.6 * y, x - 0.6 * y, 11, 11, 0)
    # rings about a head
    if how in (RAYS, ARCH):
        c, h = (CENTRE + 6j, 8.6) if how == RAYS else (902 + 312j, 8.8)
        z = x + 1j * y - c
        r = np.floor(abs(z) / h)
        n = np.maximum(1, np.round(2 * np.pi * (r + 0.5) * h / 9.5))
        return (r * 1000 + np.floor((np.angle(z) / 2 / np.pi + 0.5) * n)).astype(int)
    raise ValueError(how)


def _polygons(cell, count, corners=12):
    """The outlines of the stones, all with as many corners, and where their middles are."""
    k, x, y = cell.ravel(), _COLS.ravel().astype(float), W - _ROWS.ravel().astype(float)
    area = np.maximum(np.bincount(k, minlength=count), 1)
    mid = np.bincount(k, x, count) / area + 1j * np.bincount(k, y, count) / area
    # only the edge of a stone can be a corner
    edge = np.ones((W, W), bool)
    same = cell[1:-1, 1:-1]
    edge[1:-1, 1:-1] = (
        (cell[:-2, 1:-1] != same)
        | (cell[2:, 1:-1] != same)
        | (cell[1:-1, :-2] != same)
        | (cell[1:-1, 2:] != same)
    )
    e = np.flatnonzero(edge.ravel())
    k, z = k[e], x[e] + 1j * y[e]
    out = np.zeros((count, corners), complex)
    for i in range(corners):
        d = np.exp(2j * np.pi * (i + 0.5) / corners)
        order = np.lexsort(((z * np.conj(d)).real, k))
        last = np.flatnonzero(np.append(np.diff(k[order]) > 0, True))
        out[k[order[last]], i] = z[order[last]]
    return out, mid, area


def _cut(rng):
    """The wall as stones: their outlines, the colours for every mood, and how each was cut."""
    parts = _pieces()
    whole, how = np.zeros((W, W, 3), np.uint8), np.zeros((W, W), int)
    face, piece = np.zeros((W, W), int), np.zeros((W, W), int)
    moods = [whole, whole.copy(), whole.copy()]
    seeds, squares, many = np.zeros((W, W), int), [], 0
    for i, (_, node, _, size, cartoons) in enumerate(parts):
        c = cartoons[0]
        on = c.on.im[..., 0] > 127
        for m in range(3):
            moods[m][on] = cartoons[min(m, len(cartoons) - 1)].sh.im[on, :3]
        piece[on] = i
        face[on] = 1 + node if len(cartoons) > 1 else 0
        at = {1: GRID, 2: SCATTER, 4: RHOMBS, 6: ARCH}.get(i, FLOW)
        how[on] = c.how[on] if i == 0 else at
        if at == FLOW and i:  # rows of stones that follow the form
            x, y, way = _lay(c.sh.im[..., :3], on, 0.93 * size, rng)
            seeds[on] = many + _near(np.column_stack([x, y]))[on]
            corner = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) + rng.normal(0, 0.09, (len(x), 4))
            corner = corner + 1j * rng.normal(0, 0.09, (len(x), 4))
            corner = corner * np.exp(1j * way)[:, None] * 0.45 * size
            squares.append((many + np.arange(len(x)), x, y, corner))
            many += len(x)
    tone = _flat(whole)
    name = np.zeros((W, W), np.int64)
    for k in np.unique(how):
        on = how == k
        name[on] = (seeds if k == FLOW else _pattern(k, rng))[on]
    tone = np.where(how == FLOW, 0, tone)
    name = name + 100_000 * (piece * 16 + how) + 100_000_000 * tone.astype(np.int64)
    # one stone is what hangs together
    n = np.arange(W * W).reshape(W, W)
    a = name[:, 1:] == name[:, :-1]
    b = name[1:] == name[:-1]
    i = np.concatenate([n[:, 1:][a], n[1:][b]])
    j = np.concatenate([n[:, :-1][a], n[:-1][b]])
    net = coo_matrix((np.ones(len(i), np.int8), (i, j)), (W * W, W * W))
    count, cell = connected_components(net, False)
    # crumbs join the stone beside them
    big = np.bincount(cell) >= 20
    at = distance_transform_edt(
        ~big[cell].reshape(W, W), return_distances=False, return_indices=True
    )
    cell = cell.reshape(W, W)[at[0], at[1]]
    cell = np.unique(cell, return_inverse=True)[1].reshape(W, W)
    count = cell.max() + 1
    k, x, y, corner = (np.concatenate(v) for v in zip(*squares))
    seen = (seeds[y, x] == k) & (how[y, x] == FLOW)
    squares = cell[y, x][seen], (x + 1j * (W - y))[seen], corner[seen]
    return cell, count, moods, how, face, squares


def _swing(T, mid, order, face, cell, rng, sub=8):
    """Every stone is an oscillator tied to the stones beside it. Where they are cut alike a wave
    goes through; where they are cut at random it is scattered and stays."""
    n = len(mid)
    pairs = np.concatenate(
        [
            np.stack([cell[:, 3:].ravel(), cell[:, :-3].ravel()], 1),
            np.stack([cell[3:].ravel(), cell[:-3].ravel()], 1),
        ]
    )
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    code = np.unique(np.sort(pairs, 1) @ np.array([n, 1]))
    i, j = code // n, code % n
    k = 900.0 * np.where(order[i] & order[j], 1.0, rng.uniform(0.01, 0.35, len(i)))
    k = np.where((face[i] > 0) & (face[i] == face[j]), 2600.0, k)
    net = coo_matrix((k, (i, j)), (n, n))
    net = (net + net.T).tocsr()
    total = np.asarray(net.sum(1)).ravel()
    own = np.where(order, 1.5, rng.uniform(1, 30, n))  # its own beat
    # nobody pushes the wall: it is let go once, a little bent, and is left to itself
    u, v = np.zeros(n, complex), np.zeros(n, complex)
    for _ in range(9):
        r = abs(mid - W * complex(*rng.uniform(0, 1, 2)))
        hill = np.exp(-((r / rng.uniform(150, 300)) ** 2))
        u += hill * rng.normal(0, 15) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        v += hill * rng.normal(0, 50) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    v += np.where(order, 0, 14) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    # the edge is set in the frame and stays where it is, like that of a drum
    free = np.ones(n)
    for edge in (cell[:3], cell[-3:], cell[:, :3], cell[:, -3:]):
        free[np.unique(edge)] = 0
    rim = np.minimum.reduce([mid.real, W - mid.real, mid.imag, W - mid.imag]).clip(0, 200) / 200
    held = free * np.sin(np.pi / 2 * rim)
    u, v = u * held, v * held
    beat = np.where(order, 5.0, rng.uniform(3, 20, n))
    a, w = np.zeros(n), rng.normal(0, 1, n) * np.where(order, 0.08, 0.5) * (face == 0) * free
    places, turns = np.zeros((T, n), np.complex64), np.zeros((T, n), np.float32)
    h = 1 / 24 / sub
    for f in range(T):
        places[f], turns[f] = u, a
        for _ in range(sub):
            v = free * (v + h * (net @ u - total * u - own * u - 0.02 * v))
            w = w - h * beat * a
            u, a = u + h * v, a + h * w
    # the springs are linear, so a larger bend at the start only makes everything larger
    size = np.sqrt((abs(places) ** 2).mean())
    return places * np.float32(17 / max(size, 1)), turns


def ground(st):
    rng = np.random.default_rng(st.s.seed)
    cell, count, moods, how, face, (k, z, corner) = _cut(rng)
    shape, mid, area = _polygons(cell, count)
    mid[k] = z  # those that follow the form are square
    shape[k] = z[:, None] + np.repeat(corner, 3, 1)
    y = np.clip((W - mid.imag).round().astype(int), 0, W - 1)
    x = np.clip(mid.real.round().astype(int), 0, W - 1)
    first = np.unique(cell.ravel(), return_index=True)[1]
    how, face = how.ravel()[first], face.ravel()[first]
    order = how != SCATTER
    d = shape - mid[:, None]
    joint = np.where(how == FLOW, 0.0, 0.45)[:, None]
    st.shape = SMALL * d * (1 - joint / (abs(d) + 1e-3)).clip(0.3)
    st.bed = SMALL * d * (1 + 2.2 / (abs(d) + 1e-3))  # the mortar that goes with the stone
    hue = rng.normal(1.0, 0.075, (count, 1)) + rng.normal(0, 0.022, (count, 3))
    # the colour of most of the stone, not of its soft edge
    k = cell.ravel()
    st.tint = []
    for m in moods:
        mean = np.stack([np.bincount(k, m[..., c].ravel(), count) / area for c in range(3)], 1)
        c = np.where(face[:, None] > 0, m[y, x], 0.35 * mean + 0.65 * m[y, x])
        st.tint.append(np.clip(c / 255 * hue, 0, 1))
    st.mid, st.face, st.order = _small(mid), face, order
    st.move, st.turn = _swing(st.T, mid, order, face, cell, rng)
    # a face is startled when it is thrown about, and then it likes it
    st.fright = {}
    for who in np.unique(face[face > 0]):
        z = st.move[:, face == who].mean(1)
        v = gaussian_filter(abs(np.gradient(z)) if st.T > 2 else abs(z), 4)
        st.fright[who] = v > max(np.quantile(v, 0.82), 0.8)
    sh = Sheet(_byte(np.ones((W, W, 3)) * MORTAR))
    z = np.array([0, W, W + 1j * W, 1j * W, 0])
    sh.line(z, 34, INK), sh.line(z, 22, BRICK * 0.8), sh.line(z, 8, OCHRE)
    return sh.image


def _small(z):
    return 540 + 540j + SMALL * (z - 540 - 540j)


def _stones(sh, q, tint, levels=16):
    """Many stones at once: those of nearly one colour go into a single path."""
    key = np.round(np.clip(tint, 0, 1) * levels).astype(int)
    code = key[:, 0] * 10000 + key[:, 1] * 100 + key[:, 2]
    order = np.argsort(code, kind="stable")
    cuts = np.flatnonzero(np.diff(code[order])) + 1
    for g in np.split(order, cuts):
        _heap(sh, q[g], tint[g].mean(0))


def _heap(sh, polygons, c, alpha=1.0):
    n = polygons.shape[1]
    codes = [Path.MOVETO] + [Path.LINETO] * (n - 1) + [Path.CLOSEPOLY]
    for a in range(0, len(polygons), 700):
        q = polygons[a : a + 700]
        v = np.concatenate([q, q[:, :1]], 1)
        path = Path(np.column_stack([v.real.ravel(), v.imag.ravel()]), np.tile(codes, len(q)))
        sh._draw(path, c, None, 0, alpha)


def paint(sh, st, f, t):
    turn = st.turn[f]
    q = (st.mid + st.move[f])[:, None] + np.exp(1j * turn)[:, None] * st.shape
    tint = st.tint[0].copy()
    for who, fright in st.fright.items():
        on = st.face == who
        tint[on] = st.tint[1 if fright[f] else (2 if t > 1.6 else 0)][on]
    # light runs over the glass as the stones turn and lean
    lean = 0.9 * turn + 0.0025 * (st.move[f].real + st.move[f].imag)
    tint = np.clip(tint * np.clip(1 + lean, 0.75, 1.3)[:, None], 0, 1)
    bed = (st.mid + st.move[f])[:, None] + np.exp(1j * turn)[:, None] * st.bed
    _heap(sh, bed[:, ::2] + 6 - 8j, INK * 1.3)
    _heap(sh, bed[:, ::2], MORTAR)
    _stones(sh, q, tint)


def finish():
    grain = (1 + 0.03 * noise(6, 0.8) + 0.05 * noise(7, 70)).astype(np.float32)[..., None]

    def done(im):
        v = im.astype(np.float32) / 255 * grain
        g = v @ np.array([0.35, 0.5, 0.15], np.float32)
        return _byte(
            g[..., None] + (v - g[..., None]) * 0.76 + 0.03
        )  # smalt, dusty for fifty years

    return done
