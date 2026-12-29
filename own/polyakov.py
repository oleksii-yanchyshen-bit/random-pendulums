"""A sum over all surfaces. Between two loops of string every surface is allowed, and he goes through
them one after another: plain, with a hole, with two. The surfaces are paint combed on water, and so
are his curls: marbled paper."""

import numpy as np
from PIL import Image

from artists import Sheet, bobs, noise, oval, _COLS, _ROWS, _blur, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, CREAM = col("#1b1a2e"), col("#f7efdc")
PAINTS = np.array(
    [
        col(c)
        for c in (
            "#12355b",
            "#f7efdc",
            "#c8352e",
            "#f2b63c",
            "#1d7f86",
            "#f7efdc",
            "#6b2d5c",
            "#ee8a5a",
        )
    ],
    np.float32,
)
FLESH = np.array(
    [
        col(c)
        for c in (
            "#6b2d5c",
            "#a8323a",
            "#c8553a",
            "#e08a55",
            "#f2b63c",
            "#f6cf9a",
            "#f7efdc",
            "#ffffff",
        )
    ],
    np.float32,
)
ROUND = 5.0


def motion(rng):
    s, k = Scene(g=3.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.lips = []
    for m in (1, -1):  # the two edges of the surface
        line = []
        for i in range(9):
            q = s.node(
                (-3.5 + 0.875 * i, -3.15 + m * (0.95 + 0.42 * np.sin(np.pi * i / 8))), 0.1, 0.22
            )
            _home(s, q, 3 if 0 < i < 8 else 14)
            s.vel[q] = (
                0,
                1.5 * np.sin(np.pi * i * rng.integers(1, 4) / 8) * rng.choice((-1, 1)) + 0.2,
            )
            line.append(q)
        for a, b in zip(line, line[1:]):
            s.edge(a, b, 24 * k, "edge")
        s.lips.append(line)
    s.hero = s.node((0, 1.6), 0.4, 1.8)
    _home(s, s.hero, 13)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), rng.uniform(0.6, 0.9))
    for m in (-1, 1):  # two droppers of paint
        top = s.node((4.1 * m, 5.2), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.03, 0.3, 0.5)
        s.pendulum(top, 1.15, rng.uniform(0.35, 0.6) * rng.choice((-1, 1)), (0.1, 0.25), 0)
    return s


def ground(st):
    st.x = (_COLS[::2, ::2] / 100.0).astype(np.float32)
    st.y = ((W - _ROWS[::2, ::2]) / 100.0).astype(np.float32)
    st.fleck = (0.35 * noise(3, 25))[::2, ::2].astype(np.float32)
    st.paper = (1 + 0.02 * noise(6, 0.8)).astype(np.float32)[..., None]
    return _byte(np.ones((W, W, 3)) * CREAM)


def _marble(st, t, seed, comb, fine):
    """Rings of paint, drawn through by a comb: which paint lies where."""
    x, y = st.x, st.y
    y = y + 0.55 * np.sin(comb * x + 0.5 * t + seed) + 0.10 * np.sin(3.1 * comb * x - 0.8 * t)
    x = x + 0.75 * np.sin(0.8 * y - 0.45 * t + 2 * seed) + 0.16 * np.sin(4.2 * y + 0.7 * t)
    r = np.full_like(x, 1e9)
    for i in range(3):
        cx = 5.4 + 3.4 * np.cos(2.1 * i + seed + 0.07 * t)
        cy = 5.4 + 3.4 * np.sin(2.1 * i + seed - 0.09 * t)
        r = np.minimum(r, np.hypot(x - cx, y - cy))
    v = (fine * r - 0.55 * t + st.fleck).astype(np.float32)
    return np.asarray(Image.fromarray(v).resize((W, W), Image.BILINEAR))


def _ink(v, paints):
    """Bands of paint with soft edges, thin and thick by turns."""
    n = len(paints)
    k = np.floor(v).astype(int)
    u = (v - k)[..., None]
    a, b = paints[k % n], paints[(k + 1) % n]
    w = np.clip((u - 0.93) / 0.07, 0, 1)
    return a + (b - a) * w


def paint(sh, st, f, t):
    s = st.s
    n, u = divmod(t, ROUND)
    holes = int(n) % 3
    grown = float(np.clip(2.2 * u, 0, 1) * np.clip((ROUND - u) * 3, 0, 1))
    pale = _ink(
        _marble(st, t, 0.4, 1.3, 2.4),
        np.array(
            [col(c) for c in ("#f3e6c8", "#dfe9e4", "#f7efdc", "#f2d3b8", "#c9dfe0")], np.float32
        ),
    )
    vivid = _ink(_marble(st, 1.8 * t, 2.0 + 1.7 * n, 1.9, 4.4), PAINTS)
    # the surface of the moment
    up, low = (st.Z(st.node[line, f]) for line in s.lips)
    top, bottom = curve(up, 80), curve(low, 80)
    mask = Sheet(0)
    mask.im[..., :3] = 0
    mask.fill(np.concatenate([top, bottom[::-1]]), np.ones(3))
    mid = (top + bottom) / 2
    spots = {0: (), 1: (0.5,), 2: (0.30, 0.70)}[holes]
    rims = []
    for i, v in enumerate(spots):
        q = mid[int(79 * v)] + 8 * np.exp(2j * t + 2j * i)
        z = oval(q, 78 * grown + 0.1, 46 * grown + 0.1, 0.15 * np.sin(2 * t + i))
        mask.fill(z, np.zeros(3))
        rims.append(z)
    m = mask.im[..., :1].astype(np.float32) / 255
    # light on a tube: it is round, and it is wet
    lo = np.interp(_COLS[0], bottom.real, bottom.imag)
    hi = np.interp(_COLS[0], top.real, top.imag)
    v = np.clip(((W - _ROWS) - lo) / np.maximum(hi - lo, 1), 0, 1)[..., None].astype(np.float32)
    im = pale + (vivid - pale) * m
    # him: his hair is paint as well
    c = st.Z(st.node[s.hero, f])
    plate = Sheet(0)
    plate.im[..., 0], plate.im[..., 1], plate.im[..., 2] = 0, 255, 0
    _sit(
        plate, st, c, 152, _tilt(st, s.hero, f), t, 0.35 * np.sin(1.3 * t) - 0.75j, True, None, 1.6
    )
    p = plate.im[..., :3].astype(np.float32) / 255
    x, y = _COLS, _ROWS
    dx = (8 * np.sin(y / 38.0 + 1.9 * t) + 3 * np.sin(y / 13.0 - 2.6 * t)).astype(int)
    dy = (7 * np.sin(x / 41.0 - 1.6 * t)).astype(int)
    p = p[np.clip(y + dy, 0, W - 1).astype(int), np.clip(x + dx, 0, W - 1).astype(int)]
    body = 1 - np.clip((p[..., 1] - np.maximum(p[..., 0], p[..., 2]) - 0.35) * 5, 0, 1)
    grey = np.ptp(p, axis=-1) < 0.10
    light = p.mean(-1)
    high = (W - _ROWS) > c.imag + 20
    hair = _blur((grey & (light > 0.55) & high & (body > 0.5)).astype(np.float32), 2.0)
    coat = _blur(
        (((W - _ROWS) < c.imag - 132) & (light < 0.42) & (body > 0.5)).astype(np.float32), 1.5
    )
    curls = _ink(
        _marble(st, 1.4 * t, 5.0, 2.6, 5.5),
        np.array([col(q) for q in ("#ffffff", "#c9d3dc", "#f7f3ea", "#8fa3b5")], np.float32),
    )
    wool = _ink(
        _marble(st, 1.2 * t, 3.3, 2.2, 4.0),
        np.array([col(q) for q in ("#1b1a2e", "#27406b", "#1b1a2e", "#6b2d5c")], np.float32),
    )
    p = p + (curls * (0.55 + 0.45 * light[..., None]) - p) * np.clip(1.5 * hair, 0, 1)[..., None]
    p = p + (wool - p) * np.clip(1.4 * coat, 0, 1)[..., None]
    # skin: the light of the face says which paint, the comb draws the paints into each other
    face = np.clip(1 - 1.5 * hair - 1.4 * coat, 0, 1) * (np.ptp(p, axis=-1) > 0.10)
    face = face * ((W - _ROWS) < c.imag + 158) * (light > 0.2)
    tone = _blur(light, 2.5)
    comb = _marble(st, 0.9 * t, 4.1, 3.2, 4.4)
    step = 1.9 * np.sin(2 * np.pi * comb / 2.0)
    skin = _ink(np.clip(11.5 * (tone - 0.30) + step, 0, 6.9), FLESH)
    p = (
        p
        + (skin - p)
        * (_blur(face.astype(np.float32), 1.0) * np.clip((light - 0.22) * 7, 0, 1))[..., None]
    )
    im = im + (p - im) * body[..., None]
    sh.im[..., :3] = _byte(im)
    for z in (top, bottom):
        sh.line(z, 9, INK)
    for z in rims:
        sh.line([*z, z[0]], 9, INK)
    for k, (a, b) in enumerate(
        ((top[0], bottom[0]), (top[-1], bottom[-1]))
    ):  # the strings at its ends
        q, h = (a + b) / 2, abs(a - b) / 2
        th = np.linspace(0, 2 * np.pi, 260)
        r = 1 + 0.10 * np.sin(26 * th + 4 * t)
        z = q + 34 * r * np.cos(th) + 1j * h * r * np.sin(th)
        sh.fill(oval(q, 32, h), CREAM)
        sh.line(z, 13, INK)
        sh.line(z, 6, PAINTS[3] if k else PAINTS[2])
    sh.text("+", 60 + 215j, 92, INK, 1, 0, "DejaVu Sans")
    sh.text("+…", 1008 + 215j, 66, INK, 1, 0, "DejaVu Sans")
    for k, (joints, up_, _) in enumerate(bobs(st, f)):
        q = joints[-1]
        P = lambda x, y: q + 40 * up_ * (y - 1j * x)
        c_ = PAINTS[2] if k else PAINTS[4]
        w = (0.55 * t + 0.5 * k) % 1  # a drop falls and spreads
        land = q - 330j
        if w < 0.35:
            sh.dot(P(0, -1.6) + (land - P(0, -1.6)) * (w / 0.35) ** 2, 10, c_, 1, 1.4, 0, INK, 3)
        else:
            v_ = (w - 0.35) / 0.65
            for j in range(4):
                sh.line(
                    oval(land, (22 + 78 * v_) * (j + 1) / 4, (15 + 52 * v_) * (j + 1) / 4, 0, True),
                    8,
                    PAINTS[(2, 3, 4, 0)[j]],
                    1 - v_,
                )
        sh.line(joints, 5, INK)
        sh.fill(
            [
                P(-0.32, 0.9),
                P(0.32, 0.9),
                P(0.32, -0.6),
                P(0.08, -1.5),
                P(-0.08, -1.5),
                P(-0.32, -0.6),
            ],
            CREAM,
            1,
            INK,
            5,
        )
        sh.fill([P(-0.26, 0.2), P(0.26, 0.2), P(0.26, -0.55), P(-0.26, -0.55)], c_)
        sh.dot(P(0, 1.25), 21, c_, 1, 1.2, np.angle(up_), INK, 5)
    out = sh.im[..., :3].astype(np.float32) / 255
    sh.im[..., :3] = _byte(out * st.paper)
