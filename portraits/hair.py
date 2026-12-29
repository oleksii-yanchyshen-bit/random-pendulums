"""Hair, beards and moustaches."""

from __future__ import annotations

import numpy as np

from painting import col


def _hair_back(h, s, hair):
    if s["style"] == "shaven":
        return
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
    if s["style"] == "shaven":
        return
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


def _mane(h, s, hair, t, front):
    """Hair beyond the head: "wild" flies outwards, "long" and "curls" fall to the
    shoulders, "collar" only to the collar."""
    q, w, kind = np.random.default_rng(11), s["width"], s["mane"]
    if kind == "wild":
        for k, a in enumerate(np.linspace(-0.12 * np.pi, 1.12 * np.pi, 46)):
            if front:
                break
            x, y = np.cos(a), 0.62 + 0.80 * np.sin(a)
            n = q.uniform(0.24, 0.50) * (1.15 - 0.45 * np.sin(a) ** 4)
            sway, curl = 0.04 * np.sin(2.4 * t + k), 0.10 * (-1) ** k
            h.stroke(
                [
                    (0.62 * x, y - 0.10),
                    (x * (0.70 + 0.5 * n), y + 0.06 + 0.45 * n * np.sin(a) + curl * 0.5),
                    (x * (0.72 + n) + sway, y + 0.10 + 0.8 * n * np.sin(a) + curl + sway),
                ],
                0.12,
                hair[k % 3],
                taper=0.5,
            )
        return
    if kind == "wings":  # white tufts over the ears
        for sd in (-1, 1):
            for k in range(9 if front else 0):
                y, n = 0.05 + 0.10 * k, 0.30 + 0.10 * np.sin(2 * k)
                sway = 0.02 * np.sin(2.2 * t + k)
                h.stroke(
                    [(sd * w, y), (sd * (w + 0.6 * n), y + 0.10), (sd * (w + n + sway), y + 0.30)],
                    0.11,
                    hair[k % 3],
                    taper=0.6,
                )
        return
    if kind == "dreads":  # they stand up and point every way
        for k, a in enumerate(np.linspace(0.02 * np.pi, 0.98 * np.pi, 15)):
            if front:
                break
            n, sway = 0.42 + 0.16 * np.sin(5 * k), 0.05 * np.sin(2.2 * t + 1.3 * k)
            x, y = np.cos(a), np.sin(a)
            h.stroke(
                [
                    (0.55 * x, 0.55 + 0.72 * y),
                    ((0.72 + 0.4 * n) * x + sway, 0.62 + (0.8 + 0.5 * n) * y),
                    ((0.70 + n) * x + 2.2 * sway, 0.62 + (0.82 + n) * y),
                ],
                0.16,
                hair[k % 3],
                dry=0.02,
            )
        return
    if kind == "ringlets":
        for sd in (-1, 1):
            for k in range(3 if front else 0):
                y = np.linspace(0.62, -0.50 + 0.08 * k, 22)
                x = w - 0.02 + 0.10 * k + 0.05 * np.sin(17 * y + k + 0.4 * np.sin(1.8 * t + k))
                h.stroke(list(zip(sd * x, y)), 0.10, hair[k % 3], dry=0.05)
        return
    columns = range(2) if front else range(6)
    for sd in (-1, 1):
        for k in columns:
            x0 = 0.30 + 0.09 * k if not front else w - 0.02 + 0.09 * k
            y0 = s["top"] - 0.10 - 0.05 * k if not front else 0.72 - 0.10 * k
            x1 = w + 0.02 + 0.07 * k
            end = (-0.92 if kind != "collar" else -0.12) - 0.07 * ((k * 2) % 5)
            ys = np.linspace(min(y0 - 0.25, 0.75), end, 9)
            wave = (0.075 if kind == "curls" else 0.035) * np.sin(
                (13 if kind == "curls" else 6) * ys + 1.7 * k + 0.4 * np.sin(1.8 * t + k)
            )
            spread = 0.10 * np.clip(-ys, 0, 1)
            top = (
                [(sd * x0, y0), (sd * (x0 + 0.72 * (x1 - x0)), y0 - 0.16)]
                if not front
                else [(sd * x0, y0)]
            )
            pts = top + [(sd * (x1 + a + b), y) for a, b, y in zip(wave, spread, ys)]
            h.stroke(pts, 0.19 if not front else 0.12, hair[(k + (sd > 0)) % 3], dry=0.1)
            if kind == "curls":  # ringlets
                for y, a in zip(ys[2::2], wave[2::2]):
                    h.stroke(
                        [
                            (sd * (x1 + a - 0.07), y + 0.05),
                            (sd * (x1 + a + 0.07), y + 0.07),
                            (sd * (x1 + a + 0.09), y - 0.05),
                        ],
                        0.05,
                        hair[2],
                    )


def _stache(h, s, t):
    """A bushy moustache in the person's own colours."""
    size = s["stache_size"]
    for sd in (-1, 1):
        for k in range(7 if size > 0.6 else 4):
            u = k / 6
            h.stroke(
                [
                    (sd * (0.02 + 0.03 * k), -0.385 - 0.01 * k),
                    (sd * (0.12 + 0.18 * u), -0.44 - 0.04 * size * u),
                    (
                        sd * (0.13 + 0.24 * u * max(1, 0.62 * size)),
                        -0.45 - min(size, 1.9) * (0.13 - 0.03 * u) + 0.01 * np.sin(3 * t + k),
                    ),
                ],
                0.085 * (0.5 + 0.5 * min(size, 1.8)),
                col(s["stache"][k % 3]),
                dry=0.1,
            )


def _beard(h, s, q, t):
    pale = ("#f2efe8", "#d5d0c8", "#b1aaa2", "#e6e2da")  # or the person's own colours
    pale = [col(c) for c in (pale if s["beard"] == "full" else s["beard"])]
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


def _flowing(h, s, t):
    """A beard that goes on below the chin, by ``flow`` head units."""
    n, j = s["flow"], s["jaw"]
    for k in range(26):
        u = (k / 25 * 2 - 1) * 0.95
        end = -1.16 - n * (1 - 0.75 * u * u) - 0.05 * (k % 3)
        sway = 0.03 * np.sin(2.0 * t + 0.5 * k)
        h.stroke(
            [
                (u * j, -0.86),
                (u * j * 0.9 + 0.03 * (-1) ** k, (end - 0.86) / 2),
                (u * j * 0.55 + sway, end),
            ],
            0.085,
            col(s["beard"][(5 * k) % 4]),
            taper=0.4,
        )


def _moustache(h, beard):
    tones = ("#f2efe8", "#cfc9c0", "#e6e2da") if beard == "full" else beard
    for sd in (-1, 1):
        for k in range(5):
            h.stroke(
                [
                    (sd * 0.02, -0.40 - 0.008 * k),
                    (sd * (0.14 + 0.02 * k), -0.43 - 0.01 * k),
                    (sd * (0.27 + 0.02 * k), -0.54 - 0.03 * k),
                ],
                0.05,
                col(tones[k % 3]),
            )
