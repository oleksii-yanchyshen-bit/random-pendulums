"""\"One will find no figures in this work\": Lagrange's mechanics has no pictures, so here
everything, his face too, is set in type. T and V grow and shrink with the true energies."""

from functools import lru_cache

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from artists import K, Flat, bobs, springs, zigzag, _byte
from painting import W, col
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

PAPER, INK, RED = col("#f4ecd8"), col("#1e1a18"), col("#b3261e")
CW, CH = 6, 9
CHARS = " .,:;'-~+*=/|()[]{}!?ivxlcrstzjfyuneaokhdbpqgwmLTVJICFYXPSUZKAERDGOQNHBMW&@#δ∂∫∑"


def motion(rng):
    s, k = Scene(g=9.0, d=0.003, half=5.4), rng.uniform(0.9, 1.1)
    s.top = s.node((-2.55, 2.9), 0.3)
    s.drive[s.top] = _sway(rng, 0.15, 0.1, 0.2, 0.4)
    s.pendulum(s.top, 1.15, rng.choice((-1, 1)) * rng.uniform(1.6, 2.1), (0.4, 0.4), 0)
    s.hero = s.node((2.15, 0.2), 0.4, 2.0)
    _home(s, s.hero, 18)
    s.vel[s.hero] = (rng.uniform(1, 1.6), 0.4)
    s.pans = []  # the two letters stand on springs
    for x in (-4.1, -1.3):
        foot, q = s.node((x, -4.9), 0.1), s.node((x, -3.0), 0.2, 0.6)
        s.drive[foot] = _sway(rng, 0.05, 0.12, 0.5, 0.9)
        s.edge(foot, q, 34 * k, "coil")
        for m in (-1, 1):
            g = s.node((x + 2.2 * m, -3.0), 0.1)
            s.drive[g] = ((0, 0), (1, 1), (0, 0))
            s.edge(g, q, 9, "hide")
        s.vel[q] = (rng.normal(0, 1), rng.uniform(1.5, 2.5))
        s.pans.append(q)
    s.edge(*s.pans, 10, "coil")
    a = s.node((0.3, 4.6), 0.1), s.node((4.8, 4.4), 0.1)
    for q in a:
        s.drive[q] = _sway(rng, 0.15, 0.15)
        s.edge(q, s.hero, 9, "coil")
        s.bob(q, rng, 0.55, 3)
    return s


@lru_cache(None)
def _atlas():
    """The sorts of the type case, from the lightest to the darkest."""
    path = font_manager.findfont("DejaVu Serif")
    font, out = ImageFont.truetype(path, 10), []
    for bold in (path, font_manager.findfont("DejaVu Serif:bold")):
        font = ImageFont.truetype(bold, 10)
        for ch in CHARS:
            im = Image.new("L", (CW, CH), 0)
            x0, y0, x1, y1 = font.getbbox(ch)
            ImageDraw.Draw(im).text(((CW - x1 - x0) / 2, -2), ch, 255, font)
            out.append(np.asarray(im, np.float32) / 255)
    out = np.array(out)
    ink = out.mean((1, 2))
    order = np.argsort(ink)
    return out[order], ink[order] / ink.max()


def _set_in_type(im, seed):
    """The picture as a page of letters whose blackness follows the tones."""
    v = im.astype(np.float32) / 255
    small = v.reshape(W // CH, CH, W // CW, CW, 3).mean((1, 3))
    dark = np.clip(1 - small @ np.array([0.3, 0.55, 0.15], np.float32), 0, 1)
    sorts, ink = _atlas()
    want = np.clip(dark * 1.12 - 0.05, 0, 1)
    jitter = np.random.default_rng(seed).integers(-2, 3, want.shape)
    pick = np.clip(np.searchsorted(ink, want) + jitter * (want > 0.12), 0, len(ink) - 1)
    pick[want < 0.03] = 0
    page = sorts[pick].transpose(0, 2, 1, 3).reshape(W, W)
    red = (small[..., 0] - small[..., 1:].max(-1) > 0.30).repeat(CH, 0).repeat(CW, 1)
    colour = np.where(red[..., None], RED, INK)
    solid = np.clip((want - 0.86) * 5, 0, 1).repeat(CH, 0).repeat(CW, 1) * 0.6
    cover = np.maximum(page, solid)[..., None]
    return _byte(PAPER * (1 - cover) + colour * cover)


def ground(st):
    s = st.s  # energies of the big double pendulum
    J = st.J[s.top]
    dt = 1 / 24
    speed = np.abs(np.gradient(J, dt, axis=1)) ** 2
    st.kin = speed[1:].sum(0) / 2
    y = J[1:].imag - J[0].imag
    st.pot = s.g * (y.sum(0) + 3 * abs(J[1] - J[0]).mean())
    st.pot -= st.pot.min()
    st.top_e = np.percentile(np.maximum(st.kin, st.pot), 98)
    return np.full((W, W, 3), 255, np.uint8)


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    path = st.Z(st.fine[0][max(0, 4 * f - 150) : 4 * f + 1])
    if len(path) > 8:
        sh.tape(path, np.linspace(2, 30, len(path)), col("#a8a8a8"))
    for a, b, u in springs(st, f, "coil"):
        sh.line(zigzag(a, b, 9, 24), 13, RED)
    c = z[s.hero]
    face = lambda v: np.clip(1.15 * (np.asarray(v) - 0.10), 0, 1)
    portrait(
        Flat(sh, face, 2.3),
        c,
        232,
        _tilt(st, s.hero, f),
        0.10 + 0.08 * np.sin(4 * t),
        st.look(st.node[s.hero, f], f),
        t,
        st.person or "lagrange",
    )
    links = list(bobs(st, f))
    for joints, up, i in links:
        sh.line(joints, 12 if i == 0 else 8, K)
        sh.dot(joints[0], 20 if i == 0 else 12, K)
    sh.im[..., :3] = _set_in_type(sh.image, 5)
    joints, up, _ = links[0]  # the pendulum's own letters
    for q, text, size in ((joints[1], "m₁", 84), (joints[2], "m₂", 96)):
        sh.dot(q, 0.62 * size, PAPER)
        sh.ring(q, 0.62 * size, 5, INK)
        sh.text(text, q - 0.26j * size, 0.72 * size, INK, 1, 0, "DejaVu Serif")
    for (joints, up, _), text in zip(links[1:], ("δ", "∂")):
        sh.text(text, joints[-1] - 28j, 88, RED, 1, np.angle(up) - np.pi / 2, "DejaVu Serif")
    e = np.array([st.kin[f], st.pot[f]]) / st.top_e
    for q, text, v, c in zip(s.pans, "TV", np.clip(e, 0.04, 1), (RED, INK)):
        size = 75 + 190 * np.sqrt(v)
        sh.text(text, z[q] + 6j, size, c, 1, 0.05 * np.sin(2 * t), "DejaVu Serif")
    m = (z[s.pans[0]] + z[s.pans[1]]) / 2
    sh.text("−", m + 45j, 80, INK, 1, 0, "DejaVu Serif")
    sh.fill([560 + 34j, 1050 + 34j, 1050 + 96j, 560 + 96j], PAPER)
    sh.text("On ne trouvera point de Figures", 805 + 70j, 25, INK, 1, 0, "DejaVu Serif")
    sh.text("dans cet Ouvrage.", 805 + 42j, 25, INK, 1, 0, "DejaVu Serif")
