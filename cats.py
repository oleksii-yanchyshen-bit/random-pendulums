"""International Cat Day: two real cats, cut out of their photographs. Each photograph is printed
on a net of springs, so the whole cat sways. One leans in from the right, one hangs in the air."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates, zoom

from artists import Sheet, bobs, helix, loop, noise, oval, springs, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

ASSETS = Path(__file__).parent / "assets"
INK, STEEL, SNOW = col("#26363a"), col("#e3e7ea"), col("#fffdf8")
YARN = col("#e2574c"), col("#f0b63c")
NETS = {  # photograph: left, top and width in the world, columns and rows of its net
    "cat_reader": (-1.95, 4.15, 7.65, 6, 5),
    "cat_bowl": (-4.45, 0.15, 4.6, 5, 5),
}
RIM = 9  # white paper left around a cut-out, in pixels


def _photo(name):
    im = Image.open(ASSETS / f"{name}.jpg").convert("RGB")
    cover = Image.open(ASSETS / f"{name}_cover.png").convert("L")
    return im, cover


def cats(rng):
    s, k = Scene(g=6.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.nets = {}
    for name, (x0, y0, w, n, m) in NETS.items():
        size = _photo(name)[0].size
        h = w * size[1] / size[0]
        net = [
            [s.node((x0 + w * i / (n - 1), y0 - h * j / (m - 1)), 0.32, 0.12) for i in range(n)]
            for j in range(m)
        ]
        s.nets[name] = net
        for j in range(m):
            for i in range(n):
                for a, b, c in ((1, 0, 55), (0, 1, 55), (1, 1, 28), (-1, 1, 28)):
                    if 0 <= i + a < n and j + b < m:
                        s.edge(net[j][i], net[j + b][i + a], c * k, "hide")
    lean, hang = s.nets["cat_reader"], s.nets["cat_bowl"]
    for row in lean:  # its back stays outside the picture
        s.drive[row[-1]] = _sway(rng, 0.03, 0.05, 0.3, 0.5)
    s.grip = []  # where on the photograph each spring is fastened
    for name, i, j, x, at in (
        ("cat_reader", 2, 0, 1.0, (0.50, 0.12)),
        ("cat_bowl", 1, 0, -4.2, (0.22, 0.12)),
        ("cat_bowl", 3, 0, -1.0, (0.62, 0.12)),
    ):
        q = s.nets[name][j][i]
        s.grip.append((name, at))
        top = s.node((x, 5.75), 0.1)
        s.drive[top] = _sway(rng, 0.08, 0.12, 0.35, 0.6)
        s.edge(top, q, 34 * k, "coil")
    _home(s, hang[2][2], 8)
    _home(s, hang[4][2], 9)  # keeps it from turning over
    _home(s, lean[3][0], 6)  # the paw rests
    for net, v in ((lean, 2.4), (hang, 2.3)):
        turn, push = rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), rng.choice((-1, 1))
        mid = np.mean([s.pts[q] for row in net for q in row], 0)
        for row in net:
            for q in row:
                if q not in s.drive:
                    d = np.subtract(s.pts[q], mid)
                    s.vel[q] = (-turn * d[1] + 0.3 * push, turn * d[0] + v * push)
    for q in hang[-1][:3]:  # the tail
        s.vel[q] = (rng.uniform(2.0, 3.0) * rng.choice((-1, 1)), 0)
    for x, r in ((3.0, 0.42), (4.35, 0.34)):  # balls of wool
        top = s.node((x, -1.35), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.05, 0.3, 0.55)
        s.pendulum(top, 0.95, rng.uniform(0.7, 1.2) * rng.choice((-1, 1)), (r * 0.7, r), 0)
    return s


def cats_ground(st):
    y = _ROWS / W
    im = np.stack([np.interp(y, (0, 1), c) for c in ((0.16, 0.42), (0.52, 0.72), (0.56, 0.68))], -1)
    im = im * (1 + 0.03 * noise(3, 6, 60))[..., None]
    sh = Sheet(_byte(im))
    for j in range(9):  # wallpaper with fish and paws
        for i in range(9):
            q = 140 * i + 70 * (j % 2) + 1j * (30 + 138 * j)
            c = np.clip(
                im[min(W - 1, int(W - 1 - q.imag)) % W, min(W - 1, int(q.real))] * 1.13, 0, 1
            )
            if (i + j) % 2:
                sh.fill(loop([q - 24, q - 4 + 12j, q + 18, q - 4 - 12j], 24), c)
                sh.fill([q + 14, q + 32 + 12j, q + 32 - 12j], c)
            else:
                sh.fill(oval(q - 5j, 13, 10), c)
                for d in (-15 + 7j, -6 + 16j, 6 + 16j, 15 + 7j):
                    sh.dot(q + d, 5, c)
    st.cut = {}
    for name, (_, _, w, _, _) in NETS.items():
        im, cover = _photo(name)
        k = 100 * w / im.size[0]
        size = round(im.size[0] * k), round(im.size[1] * k)
        pad = 4 * RIM
        cat = np.zeros((size[1] + 2 * pad, size[0] + 2 * pad, 5), np.float32)
        cat[pad:-pad, pad:-pad, :3] = np.asarray(im.resize(size, 3)) / 255.0
        cat[pad:-pad, pad:-pad, 3] = np.asarray(cover.resize(size, 3)) / 255.0
        whole = Image.fromarray(_byte(cat[..., 3]))
        rim = whole.filter(ImageFilter.GaussianBlur(RIM * 0.8))
        cat[..., 4] = np.clip(np.asarray(rim) / 255.0 * 9 - 0.6, 0, 1)
        st.cut[name] = np.moveaxis(cat, 2, 0), size, pad
    return sh.image


def _print(im, cut, net):
    """Lay a cut-out on its net: ``net`` holds the pixels (from the top) of its nodes now."""
    cat, (w, h), pad = cut
    m, n = net.shape
    gy, gx = np.mgrid[0:m, 0:n]
    rest = np.stack([gx.ravel() * w / (n - 1), gy.ravel() * h / (m - 1), np.ones(m * n)], 1)
    fit = np.linalg.lstsq(rest, np.stack([net.real.ravel(), net.imag.ravel()], 1), rcond=None)[0]
    off = net - (rest @ (fit @ [1, 1j])).reshape(m, n)  # what is left is a smooth bend
    x0, x1 = np.clip([net.real.min() - 50, net.real.max() + 50], 0, W).astype(int)
    y0, y1 = np.clip([net.imag.min() - 50, net.imag.max() + 90], 0, W).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    step = 6
    yy, xx = np.mgrid[y0 : y1 + step : step, x0 : x1 + step : step].astype(float)
    back = np.linalg.inv(fit[:2])
    P = np.stack([xx, yy], -1) - fit[2]
    S = P @ back
    for _ in range(4):  # where on the photograph does this pixel come from?
        at = [S[..., 1] / h * (m - 1), S[..., 0] / w * (n - 1)]
        u = [map_coordinates(v, at, order=3, mode="nearest") for v in (off.real, off.imag)]
        S = (P - np.stack(u, -1)) @ back
    ny, nx = y1 - y0, x1 - x0
    fine = np.mgrid[0:ny, 0:nx] / step
    at = [map_coordinates(S[..., k], fine, order=1) + pad for k in (1, 0)]
    rgb = np.stack([map_coordinates(c, at, order=1) for c in cat[:3]], -1)
    alpha, rim = (map_coordinates(c, at, order=1)[..., None] for c in cat[3:])
    part = im[y0:y1, x0:x1]
    small = zoom(rim[..., 0], 0.125, order=1)
    soft = np.asarray(
        Image.fromarray(_byte(small)).filter(ImageFilter.GaussianBlur(1.6)).resize((nx, ny), 2)
    )
    shade = np.zeros((ny, nx, 1))
    shade[16:, 10:, 0] = soft[:-16, :-10] / 255.0
    part *= 1 - 0.38 * shade
    part += (SNOW - part) * rim
    part += (rgb - part) * alpha


def paint_cats(sh, st, f, t):
    s = st.s
    nets = {k: st.Z(st.node[np.array(v), f]) for k, v in s.nets.items()}
    for (a, _, _), (name, (x, y)) in zip(springs(st, f, "coil"), s.grip):
        net = nets[name]
        at = [[y * (net.shape[0] - 1)], [x * (net.shape[1] - 1)]]
        b = complex(*(map_coordinates(v, at, order=1)[0] for v in (net.real, net.imag)))
        z = helix(a, b, 8 if name == "cat_reader" else 15, 17)
        sh.line(z, 11, INK)
        sh.line(z, 6, STEEL)
        sh.dot(a, 12, INK)
    for joints, up, k in bobs(st, f):
        thread = curve(joints, 24)
        sh.line(thread, 9, INK)
        sh.line(thread, 5.5, YARN[k])
        for q, r in zip(joints[1:], ((28, 42), (24, 34))[k]):
            sh.volume(oval(q, r, r), YARN[k], 0.4, YARN[k] * 0.55)
            for i in range(5):
                a = 0.5 * i + np.angle(up)
                arc = np.linspace(-0.85, 0.85, 14)
                bend = (0.18 * i - 0.36) * 2 * np.sqrt(1 - arc**2)
                sh.line(q + r * 0.95 * (arc + 1j * bend) * np.exp(1j * a), 2.6, YARN[k] * 0.62, 0.8)
    im = sh.image.astype(np.float32) / 255.0
    for name in ("cat_bowl", "cat_reader"):
        _print(im, st.cut[name], nets[name].real + 1j * (W - nets[name].imag))
    sh.im[..., :3] = _byte(im)
