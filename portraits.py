"""Painted portraits of string theorists, one brush stroke at a time.

``portrait`` draws anyone in ``PEOPLE``. A portrait is a set of features
(hair, brows, glasses, nose, beard, clothes) laid over one common head, whose
units are: eyes at y=0.1, chin at y=-1.05, crown at about y=1.4.
These are affectionate caricatures drawn by hand, not processed photographs.
"""

from __future__ import annotations

import numpy as np

from painting import GRN, HOT, INK, ORA, PNK, RED, WHT, YEL, BLU, col, curve, poly

DEFAULTS = dict(
    skin="#e6b08a",
    hair=("#3a2c24", "#57453a", "#77645a"),
    style="short",
    line=1.02,
    recede=0.06,
    top=1.42,
    volume=0.5,
    width=0.66,
    jaw=0.56,
    chin=0.32,
    brow="#3a2c24",
    brow_w=0.09,
    brow_tilt=0.05,
    eye="#5a3a22",
    eye_h=0.072,
    glasses=None,
    nose=0.18,
    tip=-0.28,
    mouth="smile",
    mouth_w=0.26,
    lip="#c9705f",
    beard=None,
    shadow=0.0,
    lines=0.4,
    blush=0.25,
    wear=dict(kind="shirt", main="#d8dde6"),
)

LOOKS = dict(
    susskind=dict(
        skin="#d49a72",
        hair=("#8d8780", "#c4beb6", "#e6e2da"),
        style="bald",
        line=1.36,
        recede=-0.07,
        top=1.36,
        volume=0.1,
        width=0.63,
        jaw=0.52,
        chin=0.30,
        brow="#6b5a50",
        brow_w=0.075,
        eye="#4a3222",
        eye_h=0.055,
        nose=0.19,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.2,
        beard="full",
        lines=1.0,
        wear=dict(kind="shirt", main="#1c1a20", collar="#2a2830"),
    ),
    maldacena=dict(
        skin="#e2a987",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="short",
        line=1.10,
        recede=0.12,
        top=1.40,
        volume=0.35,
        width=0.64,
        jaw=0.52,
        chin=0.28,
        brow="#1c1411",
        brow_w=0.115,
        brow_tilt=0.02,
        eye="#2e1d14",
        nose=0.17,
        mouth="grin",
        mouth_w=0.24,
        shadow=0.35,
        lines=0.2,
        wear=dict(kind="sweater", main="#17161c", collar="#a9c3e2"),
    ),
    polchinski=dict(
        skin="#efb193",
        hair=("#6b4a30", "#8a6442", "#a37c56"),
        style="short",
        line=1.0,
        volume=0.3,
        width=0.66,
        jaw=0.58,
        chin=0.36,
        brow="#7a5638",
        brow_w=0.07,
        eye="#4f7086",
        eye_h=0.055,
        nose=0.17,
        tip=-0.24,
        mouth="grin",
        mouth_w=0.33,
        lines=0.5,
        blush=0.6,
        hat="cowboy",
        wear=dict(kind="shirt", main="#d0262c", collar="#e2474a"),
    ),
    schwarz=dict(
        skin="#dfa988",
        hair=("#b9b5b0", "#dedbd6", "#f3f1ec"),
        style="short",
        line=1.16,
        recede=0.10,
        top=1.40,
        volume=0.25,
        width=0.63,
        jaw=0.54,
        chin=0.33,
        brow="#8a7f78",
        brow_w=0.085,
        eye="#4a3a2c",
        eye_h=0.055,
        nose=0.20,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.24,
        lines=0.9,
        wear=dict(kind="suit", main="#6f6a68", shirt="#f1eee6"),
    ),
    green=dict(
        skin="#dda585",
        hair=("#85807b", "#b7b2ab", "#dad6cf"),
        style="wavy",
        line=0.98,
        recede=0.05,
        top=1.56,
        volume=0.75,
        width=0.62,
        jaw=0.50,
        chin=0.27,
        brow="#6a5f58",
        brow_w=0.075,
        eye="#4c5a62",
        eye_h=0.055,
        nose=0.18,
        tip=-0.30,
        mouth="closed",
        mouth_w=0.25,
        lines=1.0,
        wear=dict(kind="shirt", main="#6f94c4", collar="#8db0da"),
    ),
    veneziano=dict(
        skin="#cf8f6b",
        hair=("#bdbab6", "#e4e1dc", "#faf8f4"),
        style="side",
        line=1.0,
        top=1.54,
        volume=0.75,
        width=0.65,
        jaw=0.55,
        chin=0.32,
        brow="#8f8078",
        brow_w=0.075,
        eye="#3a261a",
        eye_h=0.05,
        nose=0.18,
        mouth="grin",
        mouth_w=0.32,
        lines=0.8,
        wear=dict(
            kind="suit",
            main="#17171d",
            shirt="#f3f1ec",
            tie="#22222a",
            ribbon=("#1f7a4c", "#c02a35"),
        ),
    ),
    vafa=dict(
        skin="#dca081",
        hair=("#7a5f4c", "#9d8068", "#b99d84"),
        style="side",
        line=1.10,
        recede=0.10,
        top=1.44,
        volume=0.45,
        width=0.71,
        jaw=0.66,
        chin=0.42,
        brow="#5a4436",
        brow_w=0.08,
        eye="#3a2820",
        eye_h=0.055,
        glasses="oval",
        nose=0.20,
        tip=-0.27,
        mouth="smile",
        mouth_w=0.29,
        lines=0.4,
        wear=dict(kind="shirt", main="#e9ebf1", collar="#f7f8fb", check="#8f9fc0"),
    ),
    strominger=dict(
        skin="#e5a382",
        hair=("#1f1814", "#35291f", "#54412f"),
        style="side",
        line=0.92,
        top=1.48,
        volume=0.6,
        width=0.66,
        jaw=0.59,
        chin=0.36,
        brow="#2a1e17",
        brow_w=0.09,
        eye="#4d5f52",
        eye_h=0.055,
        nose=0.17,
        tip=-0.26,
        mouth="grin",
        mouth_w=0.31,
        lines=0.5,
        blush=0.4,
        wear=dict(kind="sweater", main="#34383e", collar="#8a8069", check="#4a4234"),
    ),
    gross=dict(
        skin="#e0a586",
        hair=("#b39a78", "#d6c4a4", "#efe6d2"),
        style="fringe",
        line=1.32,
        recede=-0.07,
        top=1.38,
        volume=0.45,
        width=0.62,
        jaw=0.53,
        chin=0.33,
        brow="#b09474",
        brow_w=0.055,
        eye="#5a7486",
        eye_h=0.055,
        glasses="square",
        nose=0.17,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.27,
        lines=0.9,
        wear=dict(kind="suit", main="#262c3a", shirt="#c4dcee", tie="#e2c257"),
    ),
    seiberg=dict(
        skin="#d99c7a",
        hair=("#1a1411", "#30251f", "#473a32"),
        style="short",
        line=1.20,
        recede=0.12,
        top=1.40,
        volume=0.3,
        width=0.63,
        jaw=0.55,
        chin=0.33,
        brow="#1f1612",
        brow_w=0.09,
        brow_tilt=0.03,
        eye="#2e1f16",
        nose=0.19,
        tip=-0.29,
        mouth="smile",
        mouth_w=0.23,
        shadow=0.25,
        lines=0.3,
        wear=dict(kind="shirt", main="#f0eee6", collar="#ffffff"),
    ),
    greene=dict(
        skin="#e2a680",
        hair=("#4c3a2c", "#75604c", "#9c8871"),
        style="back",
        line=1.04,
        recede=0.10,
        top=1.60,
        volume=0.45,
        width=0.60,
        jaw=0.48,
        chin=0.26,
        brow="#33251b",
        brow_w=0.085,
        brow_tilt=0.08,
        eye="#3d2a1c",
        nose=0.17,
        tip=-0.30,
        mouth="smile",
        mouth_w=0.23,
        lines=0.4,
        wear=dict(kind="suit", main="#4a4a4e", shirt="#1a1a1e"),
    ),
    polyakov=dict(
        skin="#d9a081",
        hair=("#b8b4ae", "#dcd8d2", "#f7f5f0"),
        style="wavy",
        line=1.0,
        recede=0.06,
        top=1.58,
        volume=0.7,
        width=0.65,
        jaw=0.57,
        chin=0.35,
        brow="#8d847c",
        brow_w=0.10,
        brow_tilt=0.02,
        eye="#5f7f92",
        eye_h=0.055,
        nose=0.21,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.25,
        lines=1.0,
        wear=dict(kind="vest", main="#25262c", collar="#17171b"),
    ),
    nambu=dict(
        skin="#d8a478",
        hair=("#6d6a68", "#94908c", "#bdb9b4"),
        style="side",
        line=0.98,
        top=1.46,
        volume=0.55,
        width=0.69,
        jaw=0.62,
        chin=0.38,
        brow="#6a625c",
        brow_w=0.06,
        brow_tilt=0.0,
        eye="#231812",
        eye_h=0.038,
        nose=0.18,
        tip=-0.24,
        mouth="smile",
        mouth_w=0.24,
        lines=0.7,
        wear=dict(
            kind="suit",
            main="#15151a",
            shirt="#f6f4ee",
            bow="#1c1c22",
            ribbon=("#2a56b0", "#e6b93a"),
        ),
    ),
)


class _Head:
    """Head coordinates (x, y) to canvas pixels, plus the two strokes used most."""

    def __init__(self, p, c, r, rot):
        self.p, self.c, self.r, self.rot = p, c, r, rot
        self.lw = max(2.4, r * 0.045)

    def __call__(self, x, y):
        return self.c + self.r * (x + 1j * y) * np.exp(1j * self.rot)

    def path(self, *v, n=44):
        return curve([self(*q) for q in v], n)

    def stroke(self, points, width, colour, **k):
        k.setdefault("dry", 0.08)
        k.setdefault("jit", 0.03)
        self.p.stroke(self.path(*points), max(2.0, self.r * width), colour, **k)

    def fill(self, points, colour, dab=0.2, outline=1.0, ang=0.0):
        poly(self.p, self.path(*points), self.r * dab, colour, self.lw * outline, self.rot + ang)


def _tint(colour, k):
    return np.clip(np.asarray(colour) * k, 0, 1)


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


def _hair_back(h, s, hair):
    if s["style"] in ("bald", "fringe"):
        for sd in (-1, 1):  # only the sides and the back of the head
            v = 0.10 + 0.14 * s["volume"]
            h.fill(
                [
                    (sd * (s["width"] - 0.06), 0.12),
                    (sd * (s["width"] + v), 0.28),
                    (sd * (s["width"] + v), 0.72),
                    (sd * (s["width"] - 0.02), 1.02),
                    (sd * (s["width"] - 0.16), 0.9),
                    (sd * (s["width"] - 0.06), 0.12),
                ],
                hair[0],
                0.14,
            )
        return
    w, v, top = s["width"], 0.10 + 0.16 * s["volume"], s["top"]
    h.fill(
        [
            (-w, 0.08),
            (-w - v, 0.34),
            (-w - v, 0.74),
            (-w * 0.98, 1.12),
            (-0.36, top - 0.07),
            (0, top),
            (0.36, top - 0.07),
            (w * 0.98, 1.12),
            (w + v, 0.74),
            (w + v, 0.34),
            (w, 0.08),
            (0, 0.5),
            (-w, 0.08),
        ],
        hair[0],
        0.2,
    )


def _hair_front(h, s, hair, q):
    w, line, top, style = s["width"], s["line"], s["top"], s["style"]
    sides = np.linspace(0.18, 0.95, 9)
    v = 0.05 + 0.15 * s["volume"]
    for sd in (-1, 1):
        for k, y in enumerate(sides):
            x = w * (1.0 - 0.22 * max(0, y - 0.62)) + q.uniform(0, v)
            h.stroke(
                [(sd * x, y + 0.10), (sd * (x + 0.035), y), (sd * (x + 0.01), y - 0.12)],
                0.075,
                hair[k % 3],
            )
    if style == "bald":
        return
    if style == "fringe":  # a few pale wisps combed over a bare forehead
        for k, x in enumerate(np.linspace(-0.42, 0.30, 7)):
            h.stroke(
                [
                    (x - 0.12, top - 0.17 - 0.25 * x * x),
                    (x + 0.08, top - 0.05 - 0.2 * x * x),
                    (x + 0.30, top - 0.13 - 0.3 * x * x),
                ],
                0.05,
                hair[1 + k % 2],
            )
        return
    xs = np.linspace(-w * 0.86, w * 0.86, 15)
    for row, (lift, wd) in enumerate(((0.0, 0.10), (0.5, 0.10), (1.0, 0.09))):
        for k, x in enumerate(xs):
            u = x / w
            edge = line + s["recede"] * np.sin(np.pi * min(1, abs(u) * 1.25)) - 0.34 * abs(u) ** 3
            crown = top - 0.04 - 0.36 * u * u
            y = edge + (crown - edge) * lift * 0.75
            c, n = hair[(k + 2 * row) % 3], q.uniform(-0.02, 0.02)
            if style == "side":
                pts = [
                    (x - 0.10, y - 0.02),
                    (x + 0.05, y + 0.10 + n),
                    (x + 0.24, y + 0.06 - 0.12 * max(0, u)),
                ]
            elif style == "wavy":
                pts = [
                    (x, y - 0.02),
                    (x * 1.04 - 0.05, y + 0.07),
                    (x * 1.08 + 0.05, y + 0.14 + n),
                    (x * 1.14, y + 0.21),
                ]
            elif style == "back":
                pts = [(x, y - 0.02), (x * 0.98 + 0.02, y + 0.13), (x * 0.92 + 0.05, y + 0.24 + n)]
            else:
                pts = [(x, y), (x * 1.02 + n, y + 0.06), (x * 1.04, y + 0.12)]
            pts = [(a, min(b, crown + 0.07)) for a, b in pts]
            h.stroke(pts, wd * (0.8 if style == "short" else 1), c)


def _beard(h, s, q, t):
    pale = [col("#f2efe8"), col("#d5d0c8"), col("#b1aaa2"), col("#e6e2da")]
    j, ch = s["jaw"], s["chin"]
    h.fill(
        [
            (-s["width"], -0.10),
            (-j - 0.02, -0.62),
            (-ch - 0.02, -1.04),
            (0, -1.24),
            (ch + 0.02, -1.04),
            (j + 0.02, -0.62),
            (s["width"], -0.10),
            (0.50, -0.42),
            (0.30, -0.40),
            (0, -0.385),
            (-0.30, -0.40),
            (-0.50, -0.42),
            (-s["width"], -0.10),
        ],
        pale[1],
        0.16,
        1.0,
        1.4,
    )
    for k, a in enumerate(np.linspace(np.pi * 1.02, np.pi * 1.98, 34)):
        x, y = np.cos(a), np.sin(a)
        sway = 0.02 * np.sin(2.2 * t + k)
        for i, rad in enumerate((0.62, 0.86)):
            h.stroke(
                [
                    (x * (j + 0.02) * rad * 1.1, -0.36 + y * 0.62 * rad),
                    (x * (j + 0.05) * (rad + 0.13) + sway, -0.40 + y * 0.60 * (rad + 0.1)),
                    (
                        x * (j + 0.03) * (rad + 0.22) + 1.6 * sway,
                        -0.42 + y * (0.56 + 0.16 * abs(y)) * (rad + 0.2),
                    ),
                ],
                0.05,
                pale[(k + i) % 4],
            )


def _moustache(h):
    for sd in (-1, 1):
        for k in range(5):
            h.stroke(
                [
                    (sd * 0.02, -0.40 - 0.008 * k),
                    (sd * (0.14 + 0.02 * k), -0.43 - 0.01 * k),
                    (sd * (0.27 + 0.02 * k), -0.54 - 0.03 * k),
                ],
                0.05,
                col(("#f2efe8", "#cfc9c0", "#e6e2da")[k % 3]),
            )


def _mouth(h, s, gap):
    g, w, lip, y = np.clip(gap - 0.10, 0, 0.3), s["mouth_w"], col(s["lip"]), -0.56
    if s["mouth"] == "grin":
        d = 0.10 + 0.45 * g
        poly(
            h.p,
            h.path(
                (-w, y + 0.05),
                (-0.1, y + 0.005),
                (0.1, y + 0.005),
                (w, y + 0.05),
                (0.55 * w, y - d * 0.8),
                (0, y - d - 0.02),
                (-0.55 * w, y - d * 0.8),
                (-w, y + 0.05),
            ),
            h.r * 0.07,
            lip * 0.55,
            h.lw * 0.8,
            h.rot,
        )
        h.stroke([(-0.80 * w, y + 0.01), (0, y - 0.035), (0.80 * w, y + 0.01)], 0.075, WHT, dry=0)
        h.stroke(
            [(-0.6 * w, y - d * 0.8 - 0.03), (0, y - d - 0.05), (0.6 * w, y - d * 0.8 - 0.03)],
            0.05,
            lip,
        )
        for sd in (-1, 1):
            h.stroke([(sd * (w + 0.03), y + 0.10), (sd * (w + 0.05), y + 0.02)], 0.025, INK, dry=0)
        return
    bend = 0.055 if s["mouth"] == "smile" else 0.012
    if g > 0.04:  # speaking: a small opening
        poly(
            h.p,
            h.path(
                (-w * 0.7, y), (0, y + 0.02), (w * 0.7, y), (0, y - 0.10 - 0.35 * g), (-w * 0.7, y)
            ),
            h.r * 0.06,
            lip * 0.45,
            0,
            h.rot,
        )
        h.stroke([(-0.45 * w, y - 0.005), (0, y), (0.45 * w, y - 0.005)], 0.04, WHT, dry=0)
    h.stroke(
        [
            (-w * 0.8, y + 0.02),
            (-0.07, y + 0.045),
            (0, y + 0.03),
            (0.07, y + 0.045),
            (w * 0.8, y + 0.02),
        ],
        0.05,
        lip * 0.9,
    )
    h.stroke(
        [
            (-w * 0.6, y - 0.07 - 0.30 * g),
            (0, y - 0.095 - 0.38 * g),
            (w * 0.6, y - 0.07 - 0.30 * g),
        ],
        0.065,
        lip,
    )
    h.stroke(
        [(-w, y + bend), (-0.4 * w, y), (0, y - 0.005), (0.4 * w, y), (w, y + bend)],
        0.028,
        INK,
        dry=0,
    )


def _nose(h, s, skin, shade):
    n, tip = s["nose"], s["tip"]
    h.stroke([(-0.09, 0.10), (-0.10, -0.08), (-n * 0.85, tip + 0.04)], 0.07, shade)
    h.stroke([(0, 0.18), (0, -0.05), (0, tip + 0.02)], 0.15, _tint(skin, 1.09), dry=0.05)
    h.p.blob(h(0, tip), h.r * n * 0.72, _tint(skin, 1.05), w=h.r * 0.1, jit=0.03)
    k = dict(dry=0)
    h.stroke(
        [
            (0.09, 0.12),
            (0.09, -0.08),
            (n * 0.65, tip + 0.10),
            (n + 0.02, tip + 0.01),
            (n * 0.85, tip - 0.075),
            (0.08, tip - 0.065),
        ],
        0.036,
        INK,
        **k,
    )
    h.stroke(
        [
            (-n * 0.65, tip + 0.10),
            (-n - 0.02, tip + 0.01),
            (-n * 0.85, tip - 0.075),
            (-0.08, tip - 0.065),
        ],
        0.036,
        INK,
        **k,
    )
    h.stroke([(-0.08, tip - 0.07), (0, tip - 0.12), (0.08, tip - 0.07)], 0.036, INK, **k)


def _eyes(h, s, look, shade):
    e = s["eye_h"]
    for sd in (-1, 1):
        h.stroke(
            [(sd * 0.52, 0.28), (sd * 0.33, 0.28), (sd * 0.13, 0.17)],
            0.11,
            _tint(shade, 1.02),
            dry=0.2,
        )
        poly(
            h.p,
            [h(0.315 * sd + 0.15 * np.cos(a), 0.10 + e * np.sin(a)) for a in np.linspace(0, 6, 12)],
            max(4, h.r * 0.07),
            WHT,
            max(2, h.r * 0.022),
            h.rot,
        )
        g = h(0.315 * sd, 0.10) + h.r * complex(look.real * 0.06, look.imag * 0.02)
        h.p.blob(g, h.r * min(0.066, e + 0.012), col(s["eye"]), w=max(3, h.r * 0.055))
        h.p.blob(g, h.r * 0.030, INK, w=max(2.5, h.r * 0.03))
        h.p.line(
            g + h.r * (-0.03 + 0.025j),
            g + h.r * (-0.01 + 0.03j),
            max(2, h.r * 0.02),
            np.ones(3),
            n=3,
        )
        h.stroke(
            [
                (sd * 0.155, 0.10 + e * 0.3),
                (sd * 0.31, 0.10 + e * 1.15),
                (sd * 0.48, 0.10 + e * 0.25),
            ],
            0.042,
            INK,
            dry=0,
        )
        h.stroke(
            [(sd * 0.18, 0.10 - e * 1.5), (sd * 0.32, 0.10 - e * 2.1), (sd * 0.46, 0.10 - e * 1.4)],
            0.025,
            _tint(shade, 0.85),
        )


def _glasses(h, kind):
    wire = max(2.4, h.r * 0.020)
    k = 5 if kind == "square" else 2
    for sd in (-1, 1):
        a = np.linspace(0, 6.6, 30)
        x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / k)
        y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / k)
        z = np.array([h(0.325 * sd + 0.235 * u, 0.075 + 0.155 * v) for u, v in zip(x, y)])
        h.p.stroke(z, wire * 1.6, INK, dry=0)
        h.p.line(h(sd * 0.55, 0.13), h(sd * 0.76, 0.18), wire * 1.3, INK, n=4, dry=0)
        h.stroke(
            [(0.18 * sd + 0.05, 0.17), (0.18 * sd + 0.10, 0.19), (0.18 * sd + 0.15, 0.195)],
            0.025,
            np.ones(3),
            dry=0,
        )
    h.p.stroke(h.path((-0.10, 0.10), (0, 0.15), (0.10, 0.10)), wire * 1.5, INK, dry=0)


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


def _generic(p, c, r, rot, gap, look, t, name, body):
    s = {**DEFAULTS, **LOOKS[name]}
    h, q = _Head(p, c, r, rot), np.random.default_rng(5)
    skin, hair = col(s["skin"]), [col(x) for x in s["hair"]]
    shade, warm = _tint(skin, 0.76), np.clip(skin * 0.6 + RED * 0.35, 0, 1)
    w, j, ch, line, rec = s["width"], s["jaw"], s["chin"], s["line"], s["recede"]
    drop = (
        0.30 if s["style"] in ("bald", "fringe") else 0.10
    )  # a bare skull is rounder than a hairline
    if body:
        _clothes(h, s["wear"], skin)
    _hair_back(h, s, hair)
    for sd in (-1, 1):
        h.fill(
            [
                (sd * (w - 0.04), 0.26),
                (sd * (w + 0.13), 0.28),
                (sd * (w + 0.15), 0.02),
                (sd * (w + 0.04), -0.28),
                (sd * (w - 0.06), -0.22),
                (sd * (w - 0.04), 0.26),
            ],
            _tint(skin, 0.93),
            0.12,
            0.9,
        )
        h.stroke(
            [(sd * (w + 0.06), 0.18), (sd * (w + 0.09), 0.02), (sd * (w + 0.02), -0.12)], 0.05, warm
        )
    h.fill(
        [
            (-w, 0.30),
            (-w * 0.97, 0.70),
            (-w * 0.74, line - drop),
            (-0.28, line + rec),
            (0, line),
            (0.28, line + rec),
            (w * 0.74, line - drop),
            (w * 0.97, 0.70),
            (w, 0.30),
            (w * 0.98, -0.25),
            (j, -0.66),
            (ch, -0.98),
            (0, -1.06),
            (-ch, -0.98),
            (-j, -0.66),
            (-w * 0.98, -0.25),
            (-w, 0.30),
        ],
        skin,
        0.22,
        1.1,
        0.25,
    )
    for x0, x1, y, b in ((-0.34, 0.30, min(0.98, line - 0.10), 1.10), (-0.40, 0.34, 0.76, 1.06)):
        p.line(h(x0, y), h(x1, y + 0.03), r * 0.12, _tint(skin, b), n=8, dry=0.35, jit=0.03)
    h.stroke([(w * 0.87, 0.8), (w * 0.9, 0.3), (w * 0.85, -0.2)], 0.12, shade, dry=0.3)
    for sd in (-1, 1):
        p.blob(
            h(sd * 0.42, -0.20),
            r * 0.14,
            np.clip(skin * (1 - s["blush"]) + PNK * s["blush"], 0, 1),
            w=r * 0.11,
            jit=0.03,
        )
    if s["shadow"]:
        grey = skin * 0.45 + col("#5d5a5c") * 0.55
        for d in (0, 0.13, 0.25):
            h.stroke(
                [
                    (-j - 0.03 + d, -0.25),
                    (-j + 0.06 + d, -0.64 + 0.3 * d),
                    (-ch + 0.08 + 0.5 * d, -0.93 + 0.9 * d),
                    (0, -0.98 + 0.9 * d),
                    (ch - 0.08 - 0.5 * d, -0.93 + 0.9 * d),
                    (j - 0.06 - d, -0.64 + 0.3 * d),
                    (j + 0.03 - d, -0.25),
                ],
                0.16,
                grey,
                dry=0.25,
                a=s["shadow"],
            )
    if s["beard"]:
        _beard(h, s, q, t)
    _hair_front(h, s, hair, q)
    k = s["lines"]
    if k > 0.25:
        for y, x in ((0.58, 0.24), (0.72, 0.30), (0.86, 0.26))[: 1 + int(2.4 * k)]:
            h.stroke([(-x, y), (-0.05, y + 0.035), (x, y - 0.01)], 0.022, shade, dry=0.2)
        for sd in (-1, 1):
            h.stroke(
                [(sd * 0.25, -0.24), (sd * 0.34, -0.37), (sd * (s["mouth_w"] + 0.10), -0.54)],
                0.034 * (0.6 + 0.5 * k),
                shade * 0.85,
            )
            for i in range(int(3 * k)):
                h.stroke(
                    [(sd * 0.52, 0.06 - 0.02 * i), (sd * 0.60, 0.10 - 0.08 * i)], 0.02, shade * 0.85
                )
    _eyes(h, s, look, shade)
    _nose(h, s, skin, shade)
    _mouth(h, s, gap)
    if s["beard"]:
        _moustache(h)
    for sd in (-1, 1):
        tilt = s["brow_tilt"]
        h.stroke(
            [
                (sd * 0.11, 0.27 - tilt),
                (sd * 0.25, 0.325 - 0.3 * tilt),
                (sd * 0.40, 0.345),
                (sd * 0.56, 0.275),
            ],
            s["brow_w"],
            col(s["brow"]),
            taper=0.35,
        )
    if s["glasses"]:
        _glasses(h, s["glasses"])
    if s.get("hat") == "cowboy":
        _cowboy_hat(h)


def _witten(p, c, r, rot, gap, look, t, body=True):
    """The professor from life: bare high forehead, grey curls at the temples, heavy brows, thin oval glasses, long nose, shaven shadow."""
    e = np.exp(1j * rot)
    X = lambda x, y: c + r * (x + 1j * y) * e
    C = lambda *v: curve([X(*q) for q in v], 48)
    lw = max(2.4, r * 0.045)
    q_ = np.random.default_rng(5)
    SK, SH, PK, OL, H1, H2, H3 = map(
        col, ("#dfa477", "#a97c5c", "#cf7a64", "#a08a72", "#3d312a", "#6f6156", "#9a8f84")
    )
    SW, PUR, TRIM = map(col, ("#7a5a22", "#3a1838", "#e0762a"))
    if body:
        poly(
            p,
            C(
                (-0.50, -0.80),
                (-1.15, -1.12),
                (-1.55, -2.1),
                (0, -2.25),
                (1.55, -2.1),
                (1.15, -1.12),
                (0.50, -0.80),
                (0, -1.3),
                (-0.50, -0.80),
            ),
            r * 0.3,
            SW,
            lw * 1.4,
            rot,
        )
        for i in range(9):  # knitted sweater: rows of coloured stitches
            for j in range(4):
                x, y = -1.2 + 0.3 * i + 0.15 * (j % 2), -1.45 - 0.19 * j
                if abs(x) < 1.36 - 0.1 * (3 - j):
                    p.line(
                        X(x - 0.05, y - 0.04),
                        X(x + 0.05, y + 0.04),
                        r * 0.06,
                        [RED * 0.8, GRN * 0.8, ORA][(i + j) % 3],
                        n=3,
                        dry=0.1,
                    )
        poly(
            p,
            C(
                (-0.46, -0.62),
                (-0.60, -0.86),
                (-0.3, -1.22),
                (0, -1.32),
                (0.3, -1.22),
                (0.60, -0.86),
                (0.46, -0.62),
                (0, -0.8),
                (-0.46, -0.62),
            ),
            r * 0.2,
            PUR,
            lw,
            rot,
        )
        p.stroke(
            C((-0.64, -0.84), (-0.36, -1.24), (0, -1.38), (0.36, -1.24), (0.64, -0.84)),
            r * 0.08,
            TRIM,
            dry=0.05,
        )
        poly(
            p,
            [X(-0.36, -0.7), X(0.36, -0.7), X(0.16, -1.08), X(-0.05, -1.16), X(-0.2, -1.05)],
            r * 0.2,
            SK * 0.82,
            0,
            rot,
        )

    def curls(pts, s):
        for k, (x, y) in enumerate(pts):
            a = q_.uniform(0, 6.28)
            p.stroke(
                X(x, y) + r * s * q_.uniform(0.8, 1.25) * np.exp(1j * (a + np.linspace(0, 2.9, 7))),
                r * 0.058,
                [H2, H1, H3, H1 * 1.25][k % 4],
                dry=0.08,
                jit=0.02,
            )

    mass = C(
        (-0.70, 0.10),
        (-0.86, 0.34),
        (-0.86, 0.72),
        (-0.70, 1.08),
        (-0.40, 1.34),
        (0, 1.44),
        (0.40, 1.34),
        (0.70, 1.08),
        (0.86, 0.72),
        (0.86, 0.34),
        (0.70, 0.10),
        (0, 0.5),
        (-0.70, 0.10),
    )
    poly(p, mass, r * 0.22, H1 * 0.9, lw, rot)
    for s_ in (-1, 1):
        poly(
            p,
            C(
                (0.62 * s_, 0.26),
                (0.80 * s_, 0.30),
                (0.82 * s_, 0.02),
                (0.70 * s_, -0.28),
                (0.60 * s_, -0.22),
                (0.62 * s_, 0.26),
            ),
            r * 0.12,
            SK * 0.92,
            lw * 0.9,
            rot,
        )
        p.stroke(
            C((0.72 * s_, 0.18), (0.75 * s_, 0.02), (0.68 * s_, -0.12)),
            r * 0.05,
            PK * 0.8,
            dry=0.05,
        )
    poly(
        p,
        C(
            (-0.66, 0.30),
            (-0.64, 0.72),
            (-0.46, 1.06),
            (-0.12, 1.20),
            (0.12, 1.20),
            (0.46, 1.06),
            (0.64, 0.72),
            (0.66, 0.30),
            (0.64, -0.25),
            (0.57, -0.66),
            (0.33, -0.98),
            (0, -1.06),
            (-0.33, -0.98),
            (-0.57, -0.66),
            (-0.64, -0.25),
            (-0.66, 0.30),
        ),
        r * 0.22,
        SK,
        lw * 1.1,
        rot + 0.25,
    )
    for x0, y0, x1, y1, w, k in (
        (-0.34, 0.98, 0.30, 1.02, 0.13, 1.13),
        (-0.42, 0.80, 0.36, 0.84, 0.12, 1.09),
    ):
        p.line(
            X(x0, y0), X(x1, y1), r * w, np.clip(SK * k, 0, 1), n=8, dry=0.35
        )  # light on the forehead
    p.stroke(C((0.56, 0.85), (0.58, 0.3), (0.55, -0.2)), r * 0.13, SH, dry=0.3)
    for d, a_ in ((0.0, 0.50), (0.13, 0.42), (0.25, 0.30)):
        p.stroke(
            C(
                (-0.60 + d, -0.22),
                (-0.50 + d, -0.62 + d * 0.3),
                (-0.24 + d * 0.5, -0.93 + d * 0.9),
                (0, -0.98 + d * 0.9),
                (0.24 - d * 0.5, -0.93 + d * 0.9),
                (0.50 - d, -0.62 + d * 0.3),
                (0.60 - d, -0.22),
            ),
            r * 0.16,
            OL,
            dry=0.25,
            jit=0.03,
            a=a_,
        )
    p.stroke(
        C((-0.24, -0.33), (0, -0.375), (0.24, -0.33)), r * 0.07, OL, dry=0.25, jit=0.03, a=0.6
    )  # five o'clock shadow
    p.stroke(
        C(
            (-0.65, 0.05),
            (-0.64, -0.25),
            (-0.57, -0.66),
            (-0.33, -0.98),
            (0, -1.06),
            (0.33, -0.98),
            (0.57, -0.66),
            (0.64, -0.25),
            (0.65, 0.05),
        ),
        lw * 1.1,
        INK,
        dry=0,
    )
    for k in range(34):
        a = q_.uniform(3.4, 6.0)
        q = X(0.50 * np.cos(a), -0.32 + 0.58 * np.sin(a))
        p.line(q, q + r * 0.035 * (1 - 1j), max(1.6, r * 0.014), H1, n=3, dry=0)
    curls(
        [
            (x * s_, y)
            for s_ in (-1, 1)
            for x, y in (
                (0.74, 0.22),
                (0.78, 0.28),
                (0.86, 0.42),
                (0.78, 0.48),
                (0.86, 0.62),
                (0.78, 0.64),
                (0.80, 0.80),
                (0.68, 0.84),
                (0.72, 0.98),
                (0.60, 1.0),
                (0.60, 1.18),
                (0.45, 1.17),
                (0.80, 0.36),
                (0.70, 0.40),
                (0.84, 0.52),
                (0.73, 0.56),
                (0.82, 0.70),
                (0.71, 0.74),
                (0.76, 0.88),
                (0.64, 0.92),
                (0.66, 1.06),
                (0.52, 1.10),
                (0.52, 1.24),
                (0.38, 1.22),
            )
        ],
        0.075,
    )
    curls(
        [(x, 1.32 + 0.06 * np.cos(3 * x) - 0.28 * x * x) for x in np.linspace(-0.34, 0.34, 9)], 0.07
    )
    curls([(-0.12, 1.18), (0.02, 1.16), (0.14, 1.19)], 0.05)  # the thin forelock
    for y, h in ((0.62, 0.24), (0.74, 0.30)):
        p.stroke(C((-h, y), (-0.05, y + 0.035), (h, y - 0.01)), max(2, r * 0.025), SH, dry=0.2)
    for s_ in (-1, 1):
        p.stroke(
            C((0.52 * s_, 0.30), (0.33 * s_, 0.30), (0.13 * s_, 0.18)),
            r * 0.13,
            SH * 0.95,
            dry=0.15,
        )  # deep sockets
    for s_ in (-1, 1):  # small pale eyes under heavy lids
        q = X(0.315 * s_, 0.10)
        poly(
            p,
            [
                X(0.315 * s_ + 0.15 * np.cos(a), 0.10 + 0.072 * np.sin(a))
                for a in np.linspace(0, 6, 12)
            ],
            max(4, r * 0.07),
            WHT,
            max(2, r * 0.022),
            rot,
        )
        g = q + r * complex(look.real * 0.06, look.imag * 0.02)
        p.blob(g, r * 0.066, col("#5f8fb8"), w=max(3, r * 0.06))
        p.blob(g, r * 0.030, INK, w=max(2.5, r * 0.03))
        p.stroke(
            C((0.155 * s_, 0.12), (0.31 * s_, 0.185), (0.48 * s_, 0.12)), r * 0.045, H1 * 0.7, dry=0
        )
        p.stroke(
            C((0.18 * s_, -0.02), (0.32 * s_, -0.055), (0.46 * s_, -0.01)),
            max(2, r * 0.025),
            SH * 0.8,
            dry=0.1,
        )
    p.stroke(C((-0.10, 0.10), (-0.11, -0.08), (-0.17, -0.24)), r * 0.07, SH, dry=0.1, jit=0.03)
    p.stroke(
        C((0, 0.18), (0.0, -0.05), (0.0, -0.26)),
        r * 0.15,
        np.clip(SK * 1.10, 0, 1),
        dry=0.05,
        jit=0.03,
    )
    p.blob(X(0, -0.28), r * 0.135, np.clip(SK * 1.04 + PK * 0.06, 0, 1), w=r * 0.1, jit=0.03)
    p.stroke(
        C(
            (0.10, 0.12),
            (0.10, -0.10),
            (0.13, -0.18),
            (0.205, -0.27),
            (0.17, -0.355),
            (0.08, -0.345),
        ),
        lw * 0.8,
        INK,
        dry=0,
    )
    p.stroke(
        C((-0.13, -0.18), (-0.205, -0.27), (-0.17, -0.355), (-0.08, -0.345)), lw * 0.8, INK, dry=0
    )
    p.stroke(
        C((-0.08, -0.35), (0, -0.405), (0.08, -0.35)), lw * 0.8, INK, dry=0
    )  # long nose, broad round tip
    for s_ in (-1, 1):
        p.stroke(
            C((0.25 * s_, -0.24), (0.33 * s_, -0.36), (0.34 * s_, -0.50)),
            lw * 0.8,
            SH * 0.65,
            dry=0.05,
        )
    g = 0.5 * np.clip(gap, 0.05, 0.3)
    m = -0.55
    poly(
        p,
        C(
            (-0.25, m + 0.015),
            (-0.08, m + 0.05),
            (0.0, m + 0.035),
            (0.08, m + 0.05),
            (0.25, m + 0.015),
            (0.13, m - 0.07 - g),
            (0, m - 0.09 - g),
            (-0.13, m - 0.07 - g),
            (-0.25, m + 0.015),
        ),
        r * 0.07,
        PK * 0.85,
        lw * 0.75,
        rot,
    )
    p.stroke(
        C((-0.19, m - 0.005), (0, m - 0.03 - 0.2 * g), (0.19, m - 0.005)),
        r * (0.045 + 0.35 * g),
        RED * 0.35,
        dry=0,
    )
    p.stroke(C((-0.16, m + 0.0), (0, m - 0.012), (0.16, m + 0.0)), r * 0.048, WHT, dry=0)
    p.stroke(C((-0.10, -0.79), (0, -0.76), (0.10, -0.79)), max(2, r * 0.03), OL * 0.6, dry=0.1)
    for s_ in (-1, 1):  # brows: thick, dark, sloping to the nose
        p.stroke(
            C((0.10 * s_, 0.235), (0.25 * s_, 0.315), (0.40 * s_, 0.345), (0.56 * s_, 0.27)),
            r * 0.10,
            H1 * 0.62,
            dry=0.04,
            taper=0.35,
        )
        [
            p.line(
                X(x * s_, 0.27 + 0.05 * (x > 0.2)),
                X((x + 0.05) * s_, 0.36 + 0.03 * (x > 0.2)),
                max(2, r * 0.022),
                H1 * 0.5,
                n=3,
                dry=0,
            )
            for x in (0.12, 0.2, 0.28, 0.36, 0.44)
        ]
    wire = max(2.4, r * 0.020)
    for s_ in (-1, 1):
        a = np.linspace(0, 6.6, 26)
        z = np.array(
            [
                X(
                    0.325 * s_ + 0.235 * np.cos(b) * (1 + 0.05 * np.cos(2 * b)),
                    0.075 + 0.165 * np.sin(b),
                )
                for b in a
            ]
        )
        p.stroke(z, wire * 1.5, INK, dry=0)
        p.stroke(z + r * 0.006 * (1j - 1), wire * 0.55, H3 * 1.2, dry=0.1)
        p.line(X(0.55 * s_, 0.13), X(0.76 * s_, 0.18), wire * 1.2, INK, n=4, dry=0)
        p.stroke(
            C((0.18 * s_ + 0.05, 0.18), (0.18 * s_ + 0.09, 0.205), (0.18 * s_ + 0.15, 0.215)),
            max(2, r * 0.025),
            np.ones(3),
            dry=0,
        )
    p.stroke(C((-0.10, 0.10), (0, 0.15), (0.10, 0.10)), wire * 1.4, INK, dry=0)


def portrait(p, c, r, rot, gap, look, t, name, body=True):
    """Paint ``name`` with the head centred at pixel ``c`` (complex) and radius ``r``.

    ``gap`` opens the mouth, ``look`` is a complex gaze direction and ``t`` the time.
    """
    if name == "witten":
        _witten(p, c, r, rot, gap, look, t, body)
    else:
        _generic(p, c, r, rot, gap, look, t, name, body)


PORTRAITS = ("witten", *LOOKS)
