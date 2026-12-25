"""Whole-picture styles for some painted scenes.

A style takes a finished frame (H x W x 3, uint8), the frame number, the frame
rate and the ``Stage``, and returns the frame redrawn as a television picture, a
blueprint, a collage and so on. Everything is a function of the frame number,
so a video can be repeated exactly.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from painting import W

_Y, _X = np.mgrid[0:W, 0:W]


def _to_image(z):
    """Canvas position (complex, y up) to (column, row)."""
    return z.real, W - z.imag


def television(im, f, fps, stage):
    """Scan lines, colour fringes and now and then a torn picture."""
    r = np.random.default_rng(f // 3)
    out = im.copy()
    glitch = (f // fps) % 3 == 2 and f % fps < 14
    if glitch:
        for _ in range(9):
            y, h, dx = r.integers(0, W - 90), r.integers(12, 90), int(r.integers(-130, 130))
            out[y : y + h] = np.roll(out[y : y + h], dx, axis=1)
    s = 14 if glitch else 4
    out = np.stack(
        [np.roll(out[..., 0], s, 1), out[..., 1], np.roll(out[..., 2], -s, 1)], -1
    ).astype(float)
    out *= np.where(_Y % 4 < 2, 1.0, 0.72)[..., None]
    bar = (f * 9) % (W + 300) - 150
    out *= (1 + 0.28 * np.exp(-(((_Y - bar) / 60.0) ** 2)))[..., None]
    out *= (1.3 - 0.5 * (((_X - W / 2) ** 2 + (_Y - W / 2) ** 2) / (W * W / 2)))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def searchlight(im, f, fps, stage):
    """Only what the beam from the tower touches is lit."""
    x, y = _to_image(stage.Z(stage.node[0, f]))
    dx, dy = _X - x, y - _Y
    rad = np.hypot(dx, dy)
    beam = np.angle(np.exp(1j * (np.arctan2(dy, dx) - 0.95 * f / fps)))
    light = np.exp(-((beam / 0.36) ** 4))
    light = np.maximum(light, np.exp(-((rad / 175) ** 6)))
    grey = im.mean(-1, keepdims=True)
    dark = (0.45 * im + 0.55 * grey) * np.array([0.42, 0.48, 0.66])
    lit = im * np.array([1.16, 1.10, 0.92])
    out = dark + (lit - dark) * light[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def collage(im, f, fps, stage):
    """Torn scraps of the picture itself, pasted back in the wrong places."""
    out = im.copy()
    r = np.random.default_rng(100 + f // (2 * fps))
    x0, y0 = _to_image(stage.Z(stage.node[0, f]))
    pasted = 0
    while pasted < 9:
        w, h = r.integers(130, 270, 2)
        cx, cy = r.uniform(80, W - 80, 2)
        kind, tilt = pasted % 4, r.uniform(-0.5, 0.5)
        sx, sy = r.integers(0, W - 400, 2)
        rough = r.normal(size=8)
        if np.hypot(cx - x0, cy - y0) < 300:
            pasted += r.random() < 0.05  # leave the hero alone
            continue
        pasted += 1
        u = (_X - cx) * np.cos(tilt) + (_Y - cy) * np.sin(tilt)
        v = (_Y - cy) * np.cos(tilt) - (_X - cx) * np.sin(tilt)
        torn = 4 * np.sin(u / 9 + rough[0]) + 3 * np.sin(v / 7 + rough[1])
        inside = (np.abs(u) + torn < w / 2) & (np.abs(v) + torn < h / 2)
        paper = (np.abs(u) + torn < w / 2 + 10) & (np.abs(v) + torn < h / 2 + 10)
        shadow = np.roll(paper, (8, 8), (0, 1)) & ~paper
        out[shadow] = (out[shadow] * 0.55).astype(np.uint8)
        out[paper] = (246, 240, 226)
        yy = np.clip(sy + v[inside] + 200, 0, W - 1).astype(int)
        xx = np.clip(sx + u[inside] + 200, 0, W - 1).astype(int)
        piece = im[yy, xx]
        if kind == 0:  # newspaper halftone
            tone = piece.mean(-1) / 255
            dots = 0.5 + 0.25 * (np.cos(u[inside] * 0.9) + np.cos(v[inside] * 0.9))
            piece = np.where((dots < tone)[:, None], (238, 230, 208), (30, 24, 26))
        elif kind == 1:
            piece = piece[:, ::-1]
        elif kind == 2:
            piece = 255 - piece
        else:
            piece = im[xx, W - 1 - yy]
        out[inside] = piece
    return out


def paradigm_shift(im, f, fps, stage):
    """Halfway through, a wave turns every colour into another one."""
    grow = (f - stage.T / 2) / (0.9 * fps)
    old = im.mean(-1, keepdims=True) * np.array([1.06, 0.96, 0.78])
    old = 0.45 * im + 0.55 * old
    if grow <= 0:
        return np.clip(old, 0, 255).astype(np.uint8)
    new = im[..., [2, 0, 1]].astype(float) * 1.05
    x, y = _to_image(stage.Z(stage.node[stage.s.hub, f]))
    rad = np.hypot(_X - x, _Y - y) + 26 * np.sin(9 * np.arctan2(_Y - y, _X - x))
    edge = grow * W
    out = np.where((rad < edge)[..., None], new, old)
    out[np.abs(rad - edge) < 14] = (255, 250, 230)
    return np.clip(out, 0, 255).astype(np.uint8)


def blueprint(im, f, fps, stage):
    """White lines on squared blue paper."""
    grey = gaussian_filter(im.mean(-1) / 255, 1.1)
    ink = np.clip((0.30 - grey) / 0.18, 0, 1)
    edges = np.hypot(np.gradient(grey, axis=0), np.gradient(grey, axis=1))
    line = np.clip(ink + np.clip(4.5 * edges - 0.22, 0, 0.5), 0, 1)[..., None]
    grid = 0.10 * ((_X % 27 < 1) | (_Y % 27 < 1)) + 0.14 * ((_X % 135 < 2) | (_Y % 135 < 2))
    paper = np.array([24, 66, 132.0]) + 95 * grid[..., None] + 26 * (grey[..., None] - 0.6)
    out = paper + (np.array([238, 244, 250.0]) - paper) * line
    return np.clip(out, 0, 255).astype(np.uint8)


_STITCH = 9
_u, _v = _X % _STITCH - _STITCH // 2, _Y % _STITCH - _STITCH // 2
_CROSS = np.minimum(np.abs(_u - _v), np.abs(_u + _v)) < 2.6
_OVER = np.abs(_u - _v) < 2.6


def cross_stitch(im, f, fps, stage):
    """Every nine pixels become one stitch on linen."""
    n = _STITCH
    small = im.reshape(W // n, n, W // n, n, 3).mean((1, 3))
    small = np.round(small / 24) * 24
    big = np.repeat(np.repeat(small, n, 0), n, 1)
    out = np.where(_CROSS[..., None], big * np.where(_OVER, 1.08, 0.86)[..., None], 0.72 * big + 40)
    return np.clip(out, 0, 255).astype(np.uint8)


def upside_down(im, f, fps, stage):
    """The picture hangs upside down, but comes to its senses for a moment."""
    return im if 7.5 < f / fps < 9.5 else im[::-1, ::-1]


STYLES = {
    "television": television,
    "panopticon": searchlight,
    "collage": collage,
    "duckrabbit": paradigm_shift,
    "ladder": blueprint,
    "vyshyvanka": cross_stitch,
    "april_fish": upside_down,
}
