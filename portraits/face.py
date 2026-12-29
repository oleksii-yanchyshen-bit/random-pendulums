"""The features of a face, and anybody's portrait made of them."""

from __future__ import annotations

import numpy as np

from .hair import _beard, _flowing, _hair_back, _hair_front, _mane, _moustache, _stache
from .head import _Head, _tint
from .people import CHARACTER, DEFAULTS, LOOKS
from .wear import _clothes, _cowboy_hat, _headwear, _jabot, _turban
from painting import INK, ORA, PNK, RED, WHT, YEL, col, poly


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
    full = s["lips"]
    bend = {"smile": 0.055, "frown": -0.05, "line": 0.0}.get(s["mouth"], 0.012)
    left, right = (0.0, 0.10) if s["mouth"] == "smirk" else (bend, bend)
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
        0.05 * full,
        lip * 0.9,
    )
    h.stroke(
        [
            (-w * 0.6, y - 0.045 - 0.025 * full - 0.30 * g),
            (0, y - 0.06 - 0.035 * full - 0.38 * g),
            (w * 0.6, y - 0.045 - 0.025 * full - 0.30 * g),
        ],
        0.065 * full,
        lip,
    )
    h.stroke(
        [(-w, y + left), (-0.4 * w, y), (0, y - 0.005), (0.4 * w, y), (w, y + right)],
        0.028,
        INK,
        dry=0,
    )
    if s["mouth"] == "smirk":
        h.stroke(
            [(w + 0.02, y + 0.17), (w + 0.07, y + 0.10), (w + 0.03, y + 0.03)], 0.026, INK, dry=0
        )
    if s["mouth"] == "frown":
        for sd in (-1, 1):
            h.stroke([(sd * w, y - 0.05), (sd * (w + 0.03), y - 0.16)], 0.026, INK, dry=0)


def _nose(h, s, skin, shade):
    n, tip, bulb = s["nose"], s["tip"], s["bulb"]
    hook, bump, side = s["hook"], s["bump"], 1 if s["turn"] >= 0 else -1
    k = dict(dry=0)
    b, low = 0.72 * n * bulb, tip - hook - 0.05 * (bulb - 1)
    h.stroke(
        [(-side * 0.09, 0.10), (-side * 0.10, -0.08), (-side * n * 0.85, tip + 0.04)], 0.07, shade
    )
    ridge = [(side * 0.02, 0.18), (side * (0.02 + bump), 0.02), (side * 0.02, tip + 0.06)]
    h.stroke(ridge, 0.15, _tint(skin, 1.09), dry=0.05)
    h.p.blob(h(side * 0.015, low), h.r * b, _tint(skin, 1.05), w=h.r * 0.1, jit=0.03)
    if bulb > 1.25:
        h.p.blob(
            h(side * 0.02, low - 0.01),
            h.r * b * 0.6,
            np.clip(_tint(skin, 0.98) + 0.08 * RED, 0, 1),
            w=h.r * 0.08,
        )
    # the side the head is turned to shows the profile of the bridge, bump and all
    m = 1 + 0.7 * abs(s["turn"])
    h.stroke(
        [
            (side * 0.10, 0.15),
            (side * (0.085 + 1.1 * bump * m), 0.03 - 0.3 * bump),
            (side * (0.08 + 0.9 * bump * m), -0.08),
            (side * (n * 0.62 * bulb), tip + 0.10),
            (side * (n * bulb + 0.02), low + 0.01),
            (side * n * 0.80 * bulb, low - 0.08 * bulb),
            (side * 0.06, low - 0.10 * bulb),
        ],
        0.040,
        INK,
        **k,
    )
    h.stroke(
        [
            (-side * n * 0.65, tip + 0.09),
            (-side * (n + 0.02), tip + 0.005),
            (-side * n * 0.85, tip - 0.075),
            (-side * 0.08, tip - 0.065),
        ],
        0.036,
        INK,
        **k,
    )
    h.stroke(
        [(-0.08, tip - 0.07), (0, low - 0.09 * bulb - 0.02), (0.08, tip - 0.07 - 0.5 * hook)],
        0.036,
        INK,
        **k,
    )


def _eyes(h, s, look, shade):
    skin = col(s["skin"])
    for sd in (-1, 1):
        e = s["eye_h"] * (0.45 if s["squint"] and sd == 1 else 1)
        w, x0 = s["eye_w"], s["eye_x"]
        w *= 1 - 0.16 * sd * s["turn"]  # the far eye is narrower
        x = lambda u: sd * (x0 + u * w)  # u: -1 at the nose, 1 at the temple
        y = lambda u, v: 0.10 + e * v + s["slant"] * u
        h.stroke(
            [(x(1.4), 0.28), (x(0.1), 0.28), (x(-1.2), 0.17)], 0.11, _tint(shade, 1.02), dry=0.2
        )
        a = np.linspace(0, 2 * np.pi, 18)[:-1]
        lids = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.8
        poly(
            h.p,
            [h(x(np.cos(b)), y(np.cos(b), v)) for b, v in zip(a, lids)],
            max(4, h.r * 0.07),
            WHT,
            max(2, h.r * 0.022),
            h.rot,
        )
        g = h(x(0.0), y(0, -0.12 * s["lid"])) + h.r * complex(look.real * 0.06, look.imag * 0.02)
        iris = min(0.082, e + 0.012)
        h.p.blob(g, h.r * iris, col(s["eye"]), w=max(3, h.r * 0.055))
        h.p.blob(g, h.r * 0.45 * iris, INK, w=max(2.5, h.r * 0.03))
        h.p.line(
            g + h.r * (-0.03 + 0.025j),
            g + h.r * (-0.01 + 0.03j),
            max(2, h.r * 0.02),
            np.ones(3),
            n=3,
        )
        k = 1.15 - 1.1 * s["lid"]  # where the upper lid hangs
        if s["lid"] > 0.05:
            up = [h(x(u), y(u, 1.35 * (1 - u * u) + 0.15)) for u in np.linspace(-1.05, 1.05, 9)]
            low = [h(x(u), y(u, k * (1 - 0.8 * u * u))) for u in np.linspace(1.05, -1.05, 9)]
            poly(h.p, up + low, max(3, h.r * 0.05), _tint(skin, 0.86), 0, h.rot)
        h.stroke(
            [
                (x(-1.06), y(-1, 0.1)),
                (x(-0.4), y(-0.4, k * 0.85)),
                (x(0.15), y(0.1, k)),
                (x(1.14), y(1, 0.12)),
            ],
            0.045,
            INK,
            dry=0,
        )
        h.stroke(
            [(x(-0.9), y(-1, -1.4)), (x(0), y(0, -2.0)), (x(0.95), y(1, -1.3))],
            0.025,
            _tint(shade, 0.85),
        )
        if s["bags"]:
            for i in range(1 + int(1.5 * s["bags"])):
                d = 0.035 * i
                h.stroke(
                    [
                        (x(-0.85), 0.02 - e - d),
                        (x(0.1), -0.055 - e - d * 1.3),
                        (x(1.0), 0.015 - e - d),
                    ],
                    0.028 * (0.6 + 0.6 * s["bags"]),
                    shade * 0.82,
                )


def _glasses(h, kind):
    wire = max(2.4, h.r * 0.020) * (1.35 if kind == "horn" else 1)
    k = 5 if kind in ("square", "horn") else 2
    for sd in (-1, 1):
        a = np.linspace(0, 6.6, 30)
        x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / k)
        y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / k)
        z = np.array(
            [h((h.s["eye_x"] + 0.01) * sd + 0.235 * u, 0.075 + 0.155 * v) for u, v in zip(x, y)]
        )
        h.p.stroke(z, wire * 1.6, INK, dry=0)
        h.p.line(h(sd * 0.55, 0.13), h(sd * 0.76, 0.18), wire * 1.3, INK, n=4, dry=0)
        h.stroke(
            [(0.18 * sd + 0.05, 0.17), (0.18 * sd + 0.10, 0.19), (0.18 * sd + 0.15, 0.195)],
            0.025,
            np.ones(3),
            dry=0,
        )
    h.p.stroke(h.path((-0.10, 0.10), (0, 0.15), (0.10, 0.10)), wire * 1.5, INK, dry=0)


def _generic(p, c, r, rot, gap, look, t, name, body):
    s = {**DEFAULTS, **LOOKS[name], **CHARACTER[name]}
    h, q = _Head(p, c, r, rot + s["tilt"], s), np.random.default_rng(5)
    skin, hair = col(s["skin"]), [col(x) for x in s["hair"]]
    shade, warm = _tint(skin, 0.76), np.clip(skin * 0.6 + RED * 0.35, 0, 1)
    w, j, ch, line, rec = s["width"], s["jaw"], s["chin"], s["line"], s["recede"]
    drop = (
        0.30 if s["style"] in ("bald", "fringe", "shaven") else 0.10
    )  # a bare skull is rounder than a hairline
    if body:
        _clothes(h, s["wear"], skin)
        if "jabot" in s["wear"]:
            _jabot(h, col(s["wear"]["jabot"]))
        if s.get("ruff"):  # a pleated collar
            for a in np.linspace(np.pi * 0.96, np.pi * 2.04, 24):
                x, y = np.cos(a), np.sin(a)
                h.stroke(
                    [(0.42 * x, -0.86 + 0.18 * y), (0.98 * x, -0.92 + 0.42 * y)],
                    0.13,
                    WHT,
                    dry=0.05,
                )
                h.stroke([(0.5 * x, -0.86 + 0.2 * y), (1.0 * x, -0.92 + 0.42 * y)], 0.025, INK * 2)
    if s["mane"]:
        _mane(h, s, hair, t, front=False)
    if s.get("bun"):
        h.fill(
            [(-0.27, 1.40), (-0.24, 1.70), (0, 1.80), (0.24, 1.70), (0.27, 1.40), (-0.27, 1.40)],
            hair[1],
            0.14,
        )
        for k in (-1, 0, 1):
            h.stroke(
                [(-0.2, 1.5 + 0.09 * k), (0, 1.56 + 0.09 * k), (0.2, 1.5 + 0.09 * k)], 0.04, hair[2]
            )
    _hair_back(h, s, hair)
    for sd in (-1, 1):  # ears; the one we are turned away from hides
        big = s["ears"] * (1 + 0.35 * sd * -s["turn"])
        out = lambda x, y: (sd * (w + x * big), 0.02 + (y - 0.02) * (0.6 + 0.4 * big))
        h.fill(
            [
                out(-0.04, 0.26),
                out(0.13, 0.30),
                out(0.17, 0.05),
                out(0.05, -0.28),
                out(-0.06, -0.22),
                out(-0.04, 0.26),
            ],
            _tint(skin, 0.93),
            0.12,
            0.9,
        )
        h.stroke([out(0.06, 0.18), out(0.10, 0.02), out(0.03, -0.12)], 0.05, warm)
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
    if s["cheekbones"]:
        for sd in (-1, 1):
            h.stroke(
                [(sd * w * 0.95, -0.16), (sd * 0.50, -0.34), (sd * 0.42, -0.58)],
                0.07 + 0.03 * s["cheekbones"],
                _tint(shade, 0.98 - 0.08 * s["cheekbones"]),
                dry=0.25,
            )
    if s["double"]:
        h.stroke(
            [(-0.40, -0.92), (0, -1.0 - 0.13 * s["double"]), (0.40, -0.92)], 0.045, shade * 0.75
        )
        h.stroke([(-0.24, -0.93), (0, -0.955), (0.24, -0.93)], 0.03, shade * 0.75)
    if s["jowl"]:
        for sd in (-1, 1):
            h.stroke(
                [(sd * 0.40, -0.48), (sd * 0.47, -0.68), (sd * 0.36, -0.84)],
                0.03 + 0.012 * s["jowl"],
                shade * 0.8,
            )
    if s["cleft"]:
        h.stroke([(0.01, -0.84), (0, -0.96)], 0.035, shade * 0.72, dry=0)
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
        if s.get("flow"):
            _flowing(h, s, t)
        _beard(h, s, q, t)
    _hair_front(h, s, hair, q)
    if s["mane"]:
        _mane(h, s, hair, t, front=True)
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
    if s["cheeks"]:  # laughing folds from the nose around the mouth
        for sd in (-1, 1):
            m = s["mouth_w"]
            h.stroke(
                [
                    (sd * (s["nose"] + 0.04), -0.26),
                    (sd * (m + 0.12), -0.42),
                    (sd * (m + 0.11), -0.66),
                ],
                0.026 + 0.012 * s["cheeks"],
                shade * 0.78,
            )
    _eyes(h, s, look, shade)
    _nose(h, s, skin, shade)
    _mouth(h, s, gap)
    if s["beard"]:
        _moustache(h, s["beard"])
    if s["stache"]:
        _stache(h, s, t)
    if s.get("goatee"):
        for k in range(5):
            x = 0.05 * (k - 2)
            h.stroke([(x, -0.80), (0.9 * x, -0.95), (0.5 * x, -1.14)], 0.06, col(s["goatee"]))
    for sd in (-1, 1):
        tilt, x0, y0 = s["brow_tilt"], s["eye_x"] - 0.315, s["brow_y"]
        h.stroke(
            [
                (sd * (0.11 + x0), 0.27 - tilt + y0),
                (sd * (0.25 + x0), 0.325 - 0.3 * tilt + y0 + 0.6 * s["arch"]),
                (sd * (0.40 + x0), 0.345 + y0 + s["arch"]),
                (sd * (0.56 + x0), 0.275 + y0),
            ],
            s["brow_w"],
            col(s["brow"]),
            taper=0.35,
        )
    if s["fuzz"]:  # a faint down on the lip
        for x in np.linspace(-0.17, 0.17, 8):
            h.stroke([(x, -0.42), (1.2 * x, -0.47)], 0.018, _tint(skin, 0.5), dry=0)
    if s.get("unibrow"):
        h.stroke([(-0.16, 0.24), (0, 0.215), (0.16, 0.24)], 0.06, col(s["brow"]), dry=0.1)
    if s.get("waxed"):  # the points of the moustache quiver
        for sd in (-1, 1):
            q_ = 0.03 * np.sin(5 * t + sd)
            h.stroke(
                [(0, -0.42), (sd * 0.22, -0.47), (sd * 0.44, -0.34), (sd * (0.50 + q_), 0.02 + q_)],
                0.055,
                INK,
                dry=0,
                taper=0.7,
            )
    if s.get("cigarette"):
        h.stroke([(0.16, -0.57), (0.52, -0.68)], 0.06, WHT, dry=0)
        h.stroke([(0.50, -0.675), (0.56, -0.69)], 0.06, ORA, dry=0)
        u = np.linspace(0, 1, 12)
        h.stroke(
            list(zip(0.56 + 0.07 * np.sin(7 * u - 3 * t), -0.62 + 0.9 * u)),
            0.035,
            WHT * 0.9,
            dry=0.4,
        )
    if s.get("pipe"):
        h.stroke([(0.14, -0.57), (0.40, -0.66), (0.62, -0.80)], 0.055, INK * 1.4, dry=0)
        bowl = [(0.54, -0.60), (0.80, -0.60), (0.78, -0.90), (0.66, -0.97), (0.56, -0.88)]
        h.fill([*bowl, (0.54, -0.60)], col("#7a4424"), 0.10, 0.8)
        h.stroke([(0.57, -0.60), (0.77, -0.60)], 0.05, ORA, dry=0)
        u = np.linspace(0, 1, 14)
        smoke = 0.68 + (0.03 + 0.08 * u) * np.sin(7 * u - 2.6 * t)
        h.stroke(list(zip(smoke, -0.54 + 1.1 * u)), 0.05, WHT * 0.9, dry=0.4)
    if s["glasses"]:
        _glasses(h, s["glasses"])
    if s.get("crown_flowers"):
        colours = [col(x) for x in s["crown_flowers"]]
        for k, x in enumerate(np.linspace(-0.52, 0.52, 5)):
            z = h(x, s["top"] + 0.06 - 0.55 * x * x)
            for a in np.arange(6) * np.pi / 3 + 0.2 * np.sin(1.5 * t + k):
                p.blob(
                    z + 0.11 * r * np.exp(1j * a), 0.085 * r, colours[k % len(colours)], w=0.08 * r
                )
            p.blob(z, 0.07 * r, YEL, w=0.06 * r)
    if s.get("hat") == "cowboy":
        _cowboy_hat(h)
    if s.get("hat") == "turban":
        _turban(h, t)
    if s.get("hat") in ("straw", "panama", "beret", "scarf", "cap", "headband"):
        _headwear(h, s, t)
