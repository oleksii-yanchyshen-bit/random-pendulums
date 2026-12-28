"""Baudrillard and his television sets as a hyperrealist painting.

The portrait (``assets/baudrillard.jpg``) was drawn by a program, stroke by stroke. It
hangs behind the sets on the same springs as they do, and every set shows a worse copy
of the one before it. The things on the pendulums come from ``still_life.py``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

import still_life
from artists import Sheet, _byte, bobs, noise, oval
from painting import W, col
from thinkers import _sit

ASSETS = Path(__file__).resolve().parent / "assets"
SPREAD = 650  # half the side of the portrait: larger than the picture, so its edges never show
REST = 540 + 575j  # where the middle of the portrait rests, y up
HEAD = (169, 164, 1143, 1138)  # the part of the portrait that the screens show
UNIT, MID = 300, 540 + 590j  # the flat portrait of anybody else

PAINTS = [(0.50, 0.012, 0.018), (0.62, 0.58, 0.47), (0.018, 0.150, 0.105), (0.72, 0.170, 0.010)]
TILT, TURN, CASE = 0.10, -0.13, 420
# the things on the pendulums: model, pitch, centre, half of what the picture spans, radius in px
THINGS = (
    (still_life.microphone, 0.04, (0, -0.02, 0), 1.06, 106),
    (still_life.cup, 0.42, (0.12, -0.10, 0), 1.0, 78),
    (still_life.ball, 0.12, (0, 0, 0), 1.06, 56),
    (still_life.ashtray, 0.62, (0, -0.05, 0), 1.0, 80),
)
COIL = 177.0  # pixels to one unit of the springs
STEEL = ((0, 1.0, "#3f4449"), (0.06, 0.80, "#727a81"), (0.12, 0.54, "#a7afb6"))
STEEL += ((0.17, 0.30, "#dfe5ea"), (0.19, 0.14, "#ffffff"))


# --------------------------------------------------------------------------- #
# Pictures of single things                                                     #
# --------------------------------------------------------------------------- #


def _resized(im, size):
    """Every channel of a float picture brought to ``size`` (columns, rows)."""
    planes = [Image.fromarray(im[..., k]).resize(size, Image.BOX) for k in range(im.shape[2])]
    return np.dstack([np.asarray(p) for p in planes])


def _cut_out(draw):
    """What ``draw(sheet)`` paints, without a background: premultiplied RGB and coverage."""
    shots = []
    for ground in (0, 255):
        sh = Sheet(np.full((W, W, 3), ground, np.uint8))
        draw(sh)
        shots.append(sh.image.astype(np.float32) / 255)
    return np.dstack([shots[0], np.clip(1 - (shots[1] - shots[0]).mean(-1), 0, 1)])


@lru_cache(1)
def _baudrillard():
    """The portrait, and the head alone for the screens."""
    whole = Image.open(ASSETS / "baudrillard.jpg").convert("RGB")
    head = np.asarray(whole.crop(HEAD).resize((540, 540), Image.LANCZOS)).astype(np.float32) / 255
    cover = Image.open(ASSETS / "baudrillard_cover.png").convert("L")
    cover = np.asarray(cover.resize((540, 540), Image.BOX)).astype(np.float32)[..., None] / 255
    return whole.resize((2 * SPREAD,) * 2, Image.LANCZOS), np.dstack([head * cover, cover])


def _anybody(st):
    """Somebody else sits before a plain wall, painted flat."""
    y, x = np.mgrid[0:W, 0:W] / W
    sh = Sheet(_byte(np.array(col("#b4aaa4")) * (1.06 - 0.16 * x - 0.05 * y)[..., None]))
    sit = lambda sheet: _sit(sheet, st, MID, 0.95 * UNIT, 0, 0, 0.2 + 0j)
    sit(sh)
    whole = Image.fromarray(sh.image).resize((2 * SPREAD,) * 2, Image.BICUBIC)
    return whole, _resized(_cut_out(sit), (540, 540))


@lru_cache(1)
def _cases():
    return still_life.shoot(
        still_life.television(), CASE, 1.0, TILT, TURN, paints=PAINTS, reach=5.0
    )


@lru_cache(None)
def _thing(k, i):
    """One of the hanging things, turned by ``i`` eighths: the window stays where it is."""
    parts, pitch, centre, span, r = THINGS[k]
    return still_life.shoot(parts(), 2 * r + 8, span, pitch, 0.0, centre, turn=i * np.pi / 4)


@lru_cache(None)
def _coil(j, n, i):
    """A spring about 1.05**j pixels long with ``n`` turns, at ``i`` eighths of a turn."""
    long = 1.05**j
    w = int(long + 24)
    spiral = still_life.coil(long / COIL, 15 / COIL, 3.1 / COIL, n)
    turn = i * np.pi / 4
    return still_life.shoot(spiral, (w, 48), w / 2 / COIL, turn=turn, reach=3.6, steps=60)


@lru_cache(1)
def _pin():
    """A steel dome: a joint, or the end of a spring."""
    steel = still_life.plain((0, 0, 0), metal=1.0, f0=(0.70, 0.72, 0.75), rough=0.06)
    dome = lambda p: np.maximum(np.sqrt((p * p).sum(-1)) - np.float32(0.8), -p[..., 2])
    return still_life.shoot([(dome, steel)], 34, 1.0)


def _between(f, angle):
    """``f(i)`` for the two nearest eighths of a turn, mixed, so that the light never jumps."""
    x = (angle / (np.pi / 4)) % 8
    i, t = int(x), x - int(x)
    return f(i) * (1 - t) + f((i + 1) % 8) * t if t > 0.02 else f(i)


@lru_cache(1)
def _glass():
    """The bulging glass of a screen: outline, falling light, reflections, phosphor dots."""
    y, x = np.mgrid[0:360, 0:360].astype(np.float32)
    u, v = (x - 179.5) / 180, (y - 179.5) / 180
    d = (np.abs(u) ** 7 + np.abs(v) ** 7) ** (1 / 7)
    vignette = np.clip(1.12 - 0.55 * (u * u + v * v) ** 1.6, 0.15, 1)
    # a window with a cross, bent by the curved glass, and its glow
    a, b = u + 0.10 * v * v + 0.52, v + 0.12 * u * u + 0.56
    pane = np.maximum(np.abs(a), np.abs(b)) < 0.24
    pane = (pane & (np.minimum(np.abs(a), np.abs(b)) > 0.016)).astype(np.float32)
    light = 0.217 * gaussian_filter(pane, 1.8) + 0.07 * gaussian_filter(pane, 22)
    light += 0.05 * np.clip(1 - np.abs(u + 0.55 * v - 0.62) * 5, 0, 1)
    light += 0.20 * np.exp(-(((d - 0.965) / 0.018) ** 2)) * (v < 0.2)
    dots = np.stack([0.80 + 0.34 * (x % 3 == k) for k in range(3)], -1)
    dots = dots * (0.90 + 0.14 * (y % 3 > 0))[..., None]
    edge = np.clip((1 - d) * 90, 0, 1)
    return edge, vignette[..., None], light[..., None], dots.astype(np.float32)


# --------------------------------------------------------------------------- #
# Laying them on the picture                                                    #
# --------------------------------------------------------------------------- #


def _homography(src, dst):
    """Coefficients that take pixels of the picture to pixels of the cut-out."""
    A, b = [], []
    for (u, v), (x, y) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float))


def _corners(im):
    h, w = im.shape[:2]
    return [(0, h), (w, h), (w, 0), (0, 0)]


def paste(sh, im, src, dst, reach=0.0):
    """Lay a cut-out on the sheet: its points ``src`` (column, row) land on ``dst``.

    ``reach`` widens the frame, as a share of the size, for parts beyond ``src``.
    """
    dst = np.array([(z.real, W - z.imag) for z in dst])
    pad = reach * max(np.ptp(dst, 0))
    x0, y0 = np.maximum(0, np.floor(dst.min(0) - pad)).astype(int)
    x1, y1 = np.minimum(W, np.ceil(dst.max(0) + pad)).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    how = _homography(src, dst - (x0, y0))
    size = (int(x1 - x0), int(y1 - y0))
    turn = lambda p: Image.fromarray(p).transform(size, Image.PERSPECTIVE, how, Image.BICUBIC)
    q = np.clip(np.dstack([np.asarray(turn(im[..., k])) for k in range(4)]), 0, 1)
    under = sh.im[y0:y1, x0:x1, :3].astype(np.float32)
    new = under * (1 - q[..., 3:]) + 255 * q[..., :3]
    sh.im[y0:y1, x0:x1, :3] = np.clip(new + 0.5, 0, 255).astype(np.uint8)


def _square(sh, im, z, half):
    """A cut-out around ``z``; ``half`` points from its middle to its right side."""
    e, n = half, 1j * half
    paste(sh, im, _corners(im), [z - e - n, z + e - n, z + e + n, z - e + n])


def _spread(sh, canvas, hub, along):
    """The portrait moves with its springs; it covers the whole picture at every moment."""
    e = along / abs(along)
    m = hub + (540 + 540j - REST) * e
    z = (540 + 540j - m) * np.conj(e)
    need = 541 * (abs(e.real) + abs(e.imag)) + max(abs(z.real), abs(z.imag))
    a = np.conj(e) / max(1.0, need / SPREAD)
    p = (0.5 + 1j * (W - 0.5) - m) * a  # the upper left pixel of the picture
    how = (a.real, a.imag, p.real + SPREAD, -a.imag, a.real, SPREAD - p.imag)
    sh.im[..., :3] = np.asarray(canvas.transform((W, W), Image.AFFINE, how, Image.BICUBIC))


def _shade(sh, shapes, lines):
    """One soft shadow of everything that hangs before the portrait."""
    k, drop = 4, 30 - 40j
    im = Image.new("L", (W // k, W // k), 0)
    d = ImageDraw.Draw(im)
    at = lambda z: [((q + drop).real / k, (W - (q + drop).imag) / k) for q in z]
    for z in shapes:
        d.polygon(at(z), fill=255)
    for a, b, w in lines:
        d.line(at((a, b)), fill=150, width=max(1, int(w / k)))
    m = np.asarray(im).astype(np.float32) / 255
    m = 0.55 * gaussian_filter(m, 3.0) + 0.45 * gaussian_filter(m, 9.0)
    m = np.asarray(Image.fromarray(m).resize((W, W), Image.BICUBIC))[..., None]
    dark = 1 - 0.62 * m * np.array([0.92, 1.0, 1.0], np.float32)
    sh.im[..., :3] = np.clip(sh.im[..., :3] * dark + 0.5, 0, 255).astype(np.uint8)


def _spring(sh, st, k, a, b, strain):
    """A spring keeps its number of turns, however far it is pulled."""
    turns = int(np.clip(round(abs(b - a) / (1 + strain) / 14), 7, 15))
    n = st.turns.setdefault(k, turns)
    long, e = max(abs(b - a), 30.0), (b - a) / (abs(b - a) + 1e-6)
    j = int(round(np.log(long) / np.log(1.05)))
    im = _between(lambda i: _coil(j, n, i), np.angle(e))
    m, side = 12 * long / (im.shape[1] - 24) * e, 24j * e
    paste(sh, im, _corners(im), [a - m - side, b + m - side, b + m + side, a - m + side])


def _rod(sh, a, b, w=9.0):
    """A thin steel tube, lit from the upper left."""
    side = 1j * (b - a) / (abs(b - a) + 1e-6)
    side = side if (side * np.conj(-0.7 + 0.7j)).real > 0 else -side
    for off, wide, c in STEEL:
        sh.line(np.array([a, b]) + side * off * w, wide * w, col(c))


def _screen(st, i, t, f):
    """What set number ``i`` shows: every copy is made from the one before it."""
    edge, vignette, light, dots = _glass()
    y = np.linspace(0, 1, 360, dtype=np.float32)[:, None, None]
    im = np.array([0.30, 0.42, 0.48], np.float32) * (1.15 - 0.75 * y) * np.ones((1, 360, 1))
    size = 1.02 + 0.05 * np.sin(0.5 * t) + 0.07 * i  # the head fills more and more of the screen
    lean = 0.05 * np.sin(1.3 * t)
    c, s = np.cos(lean) / size * 1.10, np.sin(lean) / size * 1.10
    how = (c, -s, 272 + 9 * np.sin(0.8 * t) - 180 * (c - s), s, c, 235 - 180 * (s + c))
    turn = lambda p: Image.fromarray(p).transform((360, 360), Image.AFFINE, how, Image.BICUBIC)
    q = np.dstack([np.asarray(turn(st.head[..., k])) for k in range(4)])
    im = im * (1 - np.clip(q[..., 3:], 0, 1)) + q[..., :3]
    r = np.random.default_rng(997 * i + f)
    u, v = r.integers(0, 60, 2)
    grain = st.drift[u : u + 360, v : v + 360, None]
    im = im + (im.mean(-1, keepdims=True) - im) * (0, 0.25, 0.75, 1.0, 1.0)[i]
    if i == 1:  # colours come apart
        im = np.stack([np.roll(im[..., 0], 5, 1), im[..., 1], np.roll(im[..., 2], -5, 1)], -1)
    soft = (0, 1.0, 1.6, 2.4, 3.6)[i]
    im = gaussian_filter(im, (soft, soft, 0))
    im = (im - 0.40) * (1, 1.2, 1.6, 2.4, 3.4)[i] + 0.42 + (0, 0.03, 0.07, 0.12, 0.26)[i] * grain
    roll = (np.arange(360) - int(23 * t * i)) % 360  # a bar that rolls through the picture
    im = im * (1 - 0.10 * i * np.exp(-(((roll - 40) / 26.0) ** 2)))[:, None, None]
    if i > 2:  # torn lines
        for row in r.integers(0, 340, 3 * i):
            im[row : row + 6] = np.roll(im[row : row + 6], int(r.normal(0, 7 * i)), 1)
    tint = ((1, 1, 1), (1, 0.98, 1.02), (0.96, 1, 0.98), (0.80, 0.95, 1.1), (0.86, 1, 0.90))[i]
    im = np.clip(np.clip(im, 0, 1) * np.array(tint) * dots * vignette, 0, 1)
    im = 1 - (1 - im) * (1 - np.clip(light, 0, 1))
    return np.dstack([im * edge[..., None], edge]).astype(np.float32)


# --------------------------------------------------------------------------- #
# The scene                                                                     #
# --------------------------------------------------------------------------- #


def television_ground(st):
    st.canvas, st.head = _baudrillard() if st.person == "baudrillard" else _anybody(st)
    st.drift = np.random.default_rng(5).normal(size=(420, 420)).astype(np.float32)
    st.turns = {}
    x, y = still_life.SET
    face = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)]
    (gx, gy), (gw, gh) = still_life.GLASS
    gw, gh = gw - 0.012, gh - 0.012
    tube = [(gx + a * gw, gy + b * gh, -0.10) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    st.front, st.tube = (still_life.project(q, CASE, 1.0, TILT, TURN) for q in (face, tube))
    return np.zeros((W, W, 3), np.uint8)


def television(sh, st, f, t):
    s = st.s
    sheet, *sets = [st.Z(st.node[np.array(corners), f]) for _, corners in s.sets]
    _spread(sh, st.canvas, st.Z(st.node[s.sets[0][0], f]), sheet[2] - sheet[0])
    ends = {k: e for k, e in enumerate(s.edges) if s.look[k] == "string"}
    coils = {k: st.Z(st.node[list(e), f]) for k, e in ends.items()}
    hung = list(bobs(st, f))
    discs = [oval(joints[-1], *2 * (0.62 * THINGS[k][-1],)) for joints, _, k in hung]
    lines = [(a, b, 24) for a, b in coils.values()]
    lines += [(a, b, 9) for joints, _, _ in hung for a, b in zip(joints, joints[1:])]
    _shade(sh, [*sets, *discs], lines)
    for k, (a, b) in coils.items():
        _spring(sh, st, k, a, b, st.strain(k, f))
    held = {q for _, corners in s.sets[1:] for q in corners}
    for q in {n for e in ends.values() for n in e} - held:
        _square(sh, _pin(), st.Z(st.node[q, f]), 15)
    for i, z in enumerate(sets, 1):
        paste(sh, _cases()[i - 1], st.front, z, 0.55)
        h = _homography([(q.real, q.imag) for q in z], st.front)
        glass = [
            complex(h[0] * u + h[1] * v + h[2], h[3] * u + h[4] * v + h[5])
            / (h[6] * u + h[7] * v + 1)
            for u, v in st.tube
        ]
        im = _screen(st, i, t - 0.22 * i, f)
        paste(sh, im, _corners(im), glass)
    for joints, up, k in hung:
        for a, b in zip(joints, joints[1:]):
            _rod(sh, a, b)
        _square(sh, _pin(), joints[0], 9)
        _square(sh, _pin(), joints[1], 15)
        e = up * (THINGS[k][-1] + 4) * (1j if k == 0 else -1j)  # a microphone hangs head down
        _square(sh, _between(lambda i: _thing(k, i), np.angle(e)), joints[-1], e)


def television_finish():
    """A last thin glaze: the picture is painted, very smoothly, in oil."""
    y, x = np.mgrid[0:W, 0:W] / W - 0.5
    fall = (1.04 - 0.42 * (x * x + y * y))[..., None].astype(np.float32)
    grain = (0.7 * noise(71, 0.7))[..., None].astype(np.float32)
    return lambda im: np.clip(im * fall + grain, 0, 255).astype(np.uint8)


HYPERREAL = {"television": (television_ground, television, television_finish)}
