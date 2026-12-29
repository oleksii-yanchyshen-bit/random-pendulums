"""Clothes, hats and headscarves."""

from __future__ import annotations

import numpy as np

from .head import _Head, _tint
from painting import BLU, GRN, HOT, INK, ORA, PNK, RED, WHT, YEL, col, poly


def _clothes(h, w, skin):
    kind, main = w["kind"], col(w["main"])
    h.fill(
        [
            (-0.50, -0.80),
            (-1.15, -1.12),
            (-1.55, -2.1),
            (0, -2.25),
            (1.55, -2.1),
            (1.15, -1.12),
            (0.50, -0.80),
            (0, -1.3),
            (-0.50, -0.80),
        ],
        main,
        0.3,
        1.4,
    )
    if kind == "vest":
        for y in (-1.35, -1.62, -1.89):
            for s in (-1, 1):
                h.stroke(
                    [(s * 0.42, y - 0.08), (s * 0.85, y), (s * 1.3, y - 0.12)],
                    0.10,
                    _tint(main, 1.9),
                )
    if kind == "shirt" and "check" in w:
        for x in np.linspace(-1.2, 1.2, 9):
            h.p.line(
                h(x, -1.25 - 0.12 * abs(x)),
                h(x * 1.05, -2.1),
                max(2, h.r * 0.025),
                col(w["check"]),
                n=5,
            )
        for y in (-1.5, -1.72, -1.94):
            h.p.line(h(-1.3, y), h(1.3, y), max(2, h.r * 0.025), col(w["check"]), n=8)
    neck = [h(-0.38, -0.68), h(0.38, -0.68), h(0.20, -1.12), h(0, -1.24), h(-0.20, -1.12)]
    if kind == "suit":
        shirt = col(w["shirt"])
        poly(
            h.p,
            [h(-0.46, -0.8), h(0.46, -0.8), h(0.30, -1.4), h(0, -2.1), h(-0.30, -1.4)],
            h.r * 0.2,
            shirt,
            h.lw,
            h.rot,
        )
        if "tie" in w:
            poly(
                h.p,
                [h(-0.09, -1.12), h(0.09, -1.12), h(0.15, -1.95), h(0, -2.12), h(-0.15, -1.95)],
                h.r * 0.12,
                col(w["tie"]),
                h.lw * 0.8,
                h.rot,
            )
        elif "bow" not in w:
            poly(h.p, neck, h.r * 0.2, _tint(skin, 0.86), 0, h.rot)
        for s in (-1, 1):
            poly(
                h.p,
                [
                    h(s * 0.50, -0.80),
                    h(s * 0.72, -1.12),
                    h(s * 0.50, -1.40),
                    h(s * 0.60, -1.48),
                    h(s * 0.06, -2.15),
                    h(s * 0.30, -1.35),
                ],
                h.r * 0.16,
                _tint(main, 1.25),
                h.lw,
                h.rot,
            )
            poly(
                h.p,
                [h(s * 0.44, -0.72), h(s * 0.46, -1.0), h(s * 0.20, -1.24), h(s * 0.04, -1.12)],
                h.r * 0.12,
                shirt,
                h.lw * 0.8,
                h.rot,
            )
        if "bow" in w:
            for s in (-1, 1):
                poly(
                    h.p,
                    [h(0, -1.20), h(s * 0.32, -1.05), h(s * 0.32, -1.38)],
                    h.r * 0.1,
                    col(w["bow"]) * 1.4,
                    h.lw * 0.8,
                    h.rot,
                )
        if "ribbon" in w:
            for s in (-1, 1):
                for k, c in enumerate(w["ribbon"]):
                    h.p.line(
                        h(s * (0.62 - 0.10 * k), -0.98),
                        h(s * (0.22 - 0.08 * k), -2.1),
                        h.r * 0.11,
                        col(c),
                        n=8,
                        dry=0.05,
                    )
        return
    if kind == "robe":
        _robe(h, w, skin, main)
        return
    collar = col(w.get("collar", w["main"]))
    poly(h.p, neck, h.r * 0.2, _tint(skin, 0.86), 0, h.rot)
    if kind == "sweater":
        h.stroke(
            [(-0.62, -0.88), (-0.34, -1.34), (0, -1.5), (0.34, -1.34), (0.62, -0.88)],
            0.10,
            _tint(main, 1.7),
        )
    for s in (-1, 1):
        poly(
            h.p,
            [h(s * 0.46, -0.70), h(s * 0.62, -0.98), h(s * 0.30, -1.42), h(s * 0.04, -1.18)],
            h.r * 0.14,
            collar,
            h.lw,
            h.rot,
        )
        if kind == "sweater" and "check" in w:
            for u in (0.2, 0.5, 0.8):
                h.p.line(
                    h(s * (0.50 - 0.4 * u), -0.78 - 0.36 * u),
                    h(s * (0.60 - 0.32 * u), -0.98 - 0.4 * u),
                    max(2, h.r * 0.03),
                    col(w["check"]),
                    n=3,
                )


def _robe(h, w, skin, main):
    """A cloth over the left shoulder, the right one is bare."""
    neck = [h(-0.44, -0.70), h(0.50, -0.70), h(0.52, -1.0), h(0, -1.4), h(-0.55, -1.1)]
    poly(h.p, neck, h.r * 0.2, _tint(skin, 0.86), 0, h.rot)
    bare = [(-0.42, -0.72), (-1.13, -1.12), (-1.48, -1.95), (-0.95, -2.12), (0.52, -0.80)]
    h.fill([*bare, (0.0, -0.95), (-0.42, -0.72)], _tint(skin, 0.92), 0.2, 1.0)
    h.stroke([(-0.42, -1.18), (-0.18, -1.28), (0.02, -1.24)], 0.03, _tint(skin, 0.6))
    for k in range(5):  # folds
        h.stroke(
            [
                (0.62 + 0.10 * k, -0.90 - 0.05 * k),
                (0.12 + 0.2 * k, -1.55),
                (-0.62 + 0.36 * k, -2.12),
            ],
            0.035,
            _tint(main, 0.62),
        )
    h.stroke([(0.52, -0.78), (0.02, -1.42), (-0.92, -2.10)], 0.11, col(w["edge"]), dry=0.05)
    if "sash" in w:
        h.stroke([(0.78, -0.92), (0.55, -1.5), (0.35, -2.16)], 0.17, col(w["sash"]), dry=0.05)
    h.p.blob(h(0.58, -0.94), 0.10 * h.r, col("#d8a63c"), w=0.08 * h.r)


def _jabot(h, c):
    """A lace cravat of the seventeenth century."""
    for y, x in ((-1.16, 0.20), (-1.36, 0.27), (-1.58, 0.33)):
        h.fill(
            [
                (-0.10, y + 0.1),
                (0.10, y + 0.1),
                (x, y - 0.22),
                (0, y - 0.28),
                (-x, y - 0.22),
                (-0.10, y + 0.1),
            ],
            c,
            0.12,
            0.8,
        )
        for u in (-0.5, 0, 0.5):
            h.stroke([(u * 0.2, y + 0.04), (u * x * 1.5, y - 0.18)], 0.025, c * 0.62)


def _cowboy_hat(h):
    felt = col("#8a5a34")
    h.fill(
        [
            (-0.62, 0.74),
            (-0.60, 1.28),
            (-0.40, 1.62),
            (-0.12, 1.50),
            (0.12, 1.50),
            (0.40, 1.62),
            (0.60, 1.28),
            (0.62, 0.74),
            (0, 0.66),
            (-0.62, 0.74),
        ],
        felt,
        0.2,
        1.2,
    )
    h.stroke([(-0.62, 0.86), (0, 0.78), (0.62, 0.86)], 0.12, felt * 0.45)
    h.fill(
        [
            (-1.35, 1.0),
            (-1.0, 0.66),
            (-0.5, 0.56),
            (0, 0.53),
            (0.5, 0.56),
            (1.0, 0.66),
            (1.35, 1.0),
            (0.9, 0.84),
            (0.45, 0.74),
            (0, 0.71),
            (-0.45, 0.74),
            (-0.9, 0.84),
            (-1.35, 1.0),
        ],
        _tint(felt, 1.15),
        0.12,
        1.2,
    )


def _turban(h, t):
    """The silk scarf of Euler's best-known portrait."""
    silk = [col(c) for c in ("#d8d4cc", "#c2beb8", "#ece8e0", "#aeaaa6")]
    tail = 0.05 * np.sin(2.3 * t)
    h.fill(
        [
            (0.52, 1.0),
            (0.98, 0.95),
            (1.06 + tail, 0.25),
            (0.80 + tail, 0.18),
            (0.62, 0.7),
            (0.52, 1.0),
        ],
        silk[1],
        0.14,
    )
    h.fill(
        [
            (-0.76, 0.62),
            (-0.86, 1.05),
            (-0.55, 1.52),
            (0.05, 1.70),
            (0.70, 1.55),
            (0.96, 1.12),
            (0.76, 0.66),
            (0, 0.92),
            (-0.76, 0.62),
        ],
        silk[0],
        0.2,
    )
    for k in range(6):
        u = k / 5
        h.stroke(
            [
                (-0.74 + 0.1 * u, 0.74 + 0.5 * u),
                (0.05, 1.00 + 0.55 * u),
                (0.80 - 0.05 * u, 0.80 + 0.5 * u),
            ],
            0.085,
            silk[(k + 2) % 4],
            dry=0.1,
        )
    h.stroke([(0.35, 1.0), (0.62, 1.3), (0.60, 1.55)], 0.03, silk[3] * 0.7)


def _headwear(h, s, t):
    """A straw or a white summer hat, a beret, a flowered headscarf, a scholar's velvet cap or a cloth band."""
    w, kind = s["width"], s["hat"]
    if kind == "straw":
        crown = [(-0.62, 1.02), (-0.56, 1.62), (0, 1.76), (0.56, 1.62), (0.62, 1.02), (-0.62, 1.02)]
        h.fill(crown, YEL * 0.92, 0.16)
        h.stroke([(-0.62, 1.12), (0, 1.02), (0.62, 1.12)], 0.17, BLU, dry=0.05)
        a = np.linspace(0, 2 * np.pi, 24)
        h.fill(
            list(zip(1.28 * np.cos(a), 0.98 + 0.17 * np.sin(a) - 0.07 * np.cos(a) ** 2)), YEL, 0.13
        )
        for k in range(18):
            b = 2 * np.pi * k / 18
            x, y = np.cos(b), np.sin(b)
            h.stroke([(0.7 * x, 0.98 + 0.08 * y), (1.36 * x, 0.96 + 0.2 * y)], 0.035, ORA * 0.8)
    elif kind == "scarf":
        half = [(w + 0.14, -0.34), (w + 0.24, 0.55), (0.56, 1.32), (0.25, 1.52), (0, 1.56)]
        hem = [(0, 1.0), (0.32, 0.96), (w * 0.86, 0.72), (w, 0.25), (w - 0.02, -0.30)]
        for sd in (-1, 1):
            poly(h.p, [h(sd * x, y) for x, y in half + hem], h.r * 0.16, RED, h.lw, h.rot)
        h.stroke([(0, 0.98), (0, 1.55)], 0.14, RED, dry=0)
        for sd in (-1, 1):  # the knot under the chin
            h.fill([(0, -1.02), (sd * 0.42, -0.98), (sd * 0.34, -1.42), (0, -1.02)], RED, 0.12)
            h.stroke(
                [(sd * (w + 0.05), -0.28), (sd * 0.40, -0.98), (0, -1.06)], 0.13, RED, dry=0.05
            )
        for k, (x, y) in enumerate(
            ((-0.6, 0.95), (-0.25, 1.28), (0.2, 1.30), (0.58, 0.98), (-0.8, 0.45), (0.8, 0.45))
        ):
            z = h(x, y)
            for a in np.arange(5) * 2 * np.pi / 5 + k:
                h.p.blob(
                    z + 0.075 * h.r * np.exp(1j * a),
                    0.055 * h.r,
                    [YEL, WHT, PNK][k % 3],
                    w=0.05 * h.r,
                )
            h.p.blob(z, 0.045 * h.r, GRN, w=0.04 * h.r)
    elif kind == "cap":
        h.fill(
            [
                (-w, 0.98),
                (-0.66, 1.42),
                (-0.3, 1.66),
                (0.35, 1.64),
                (0.70, 1.40),
                (w, 0.98),
                (0, 1.12),
                (-w, 0.98),
            ],
            INK * 1.8,
            0.16,
        )
        h.stroke([(-w, 1.0), (0, 1.14), (w, 1.0)], 0.10, BLU * 0.8, dry=0.05)
        sway = 0.05 * np.sin(2 * t)
        h.stroke([(0, 1.64), (0.42, 1.52), (0.74 + sway, 1.05)], 0.05, YEL, dry=0)
    elif kind == "panama":  # Hilbert's white summer hat
        crown = [(-0.64, 0.98), (-0.58, 1.50), (-0.2, 1.66), (0, 1.58), (0.2, 1.66), (0.58, 1.50)]
        h.fill([*crown, (0.64, 0.98), (-0.64, 0.98)], col("#f1ead8"), 0.16)
        h.stroke([(-0.64, 1.10), (0, 1.01), (0.64, 1.10)], 0.17, INK * 1.6, dry=0.05)
        a = np.linspace(0, 2 * np.pi, 24)
        rim = list(zip(1.16 * np.cos(a), 0.96 + 0.15 * np.sin(a) + 0.07 * np.cos(a) ** 2))
        h.fill(rim, col("#fbf6e8"), 0.13)
        h.stroke([(-1.0, 0.93), (0, 0.84), (1.0, 0.93)], 0.03, col("#b8ab8c"))
    elif kind == "beret":
        cap = [
            (-0.70, 0.98),
            (-0.92, 1.22),
            (-0.55, 1.56),
            (0.15, 1.66),
            (0.78, 1.46),
            (0.86, 1.16),
        ]
        h.fill([*cap, (0.66, 0.98), (0, 1.10), (-0.70, 0.98)], col("#28324e"), 0.18)
        h.stroke([(-0.68, 1.0), (0, 1.12), (0.66, 1.0)], 0.08, INK * 1.5, dry=0.05)
        h.stroke([(0.08, 1.62), (0.11, 1.78)], 0.05, INK * 1.5, dry=0)
    else:
        h.stroke(
            [(-w - 0.10, 0.80), (-0.42, 1.22), (0, 1.30), (0.42, 1.22), (w + 0.10, 0.80)],
            0.24,
            BLU,
            dry=0.05,
        )
        h.stroke(
            [(-w - 0.08, 0.84), (-0.42, 1.27), (0, 1.36), (0.42, 1.27), (w + 0.08, 0.84)],
            0.05,
            WHT,
            dry=0.1,
        )


def party_hat(p, c, r, rot, t, base=1.30):
    """A striped birthday cone with a pompom, worn slightly askew."""
    h = _Head(p, c, r, rot)
    X = lambda x, y: h(0.10 + x * 0.96 + y * 0.22, base + y * 0.96 - x * 0.22)
    poly(p, [X(-0.36, 0), X(0, -0.05), X(0.36, 0), X(0, 0.82)], r * 0.12, YEL, h.lw, rot)
    for y, c_ in ((0.10, RED), (0.32, BLU), (0.54, GRN)):
        w = 0.34 * (1 - y / 0.82)
        p.line(X(-w, y), X(w, y + 0.05), r * 0.10, c_, n=5, dry=0.05)
    for k in range(9):
        a = 2 * np.pi * k / 9 + 2 * t
        p.line(
            X(0, 0.82),
            X(0.17 * np.cos(a), 0.82 + 0.17 * np.sin(a)),
            r * 0.06,
            [HOT, ORA, PNK][k % 3],
            n=3,
            dry=0,
        )
