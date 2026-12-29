"""Winter holidays and the puppet theatre: motion and painting."""

from __future__ import annotations

import numpy as np

from .base import FLESH, Scene, _unit
from painting import (
    BLU,
    BRN,
    CC,
    FACES,
    GRN,
    INK,
    ORA,
    RED,
    TUR,
    W,
    WHT,
    YEL,
    bauble,
    boot,
    curve,
    face,
    poly,
    spring,
)


def dance(rng):
    """A ring of heads on springs, spinning around a big one."""
    s, k, n, R = Scene(d=0.01, half=5.0), 2.3 * rng.uniform(0.85, 1.2), 8, 2.55
    spin = rng.choice((-1, 1)) * rng.uniform(1.3, 1.6)
    c = s.node((0, 0), 0.4)
    s.drive[c] = ((0.3, 0.3), (rng.uniform(0.45, 0.55), rng.uniform(0.65, 0.75)), (0, 0))
    ring = [s.node(R * _unit(np.pi / 2 + 2 * np.pi * i / n), 0.3, 0.4) for i in range(n)]
    for i, q in enumerate(ring):
        s.edge(c, q, 42 * k, "spoke")
        s.edge(q, ring[(i + 1) % n], 60 * k, "web")
        s.pendulum(q, rng.uniform(0.5, 0.62), rng.uniform(-1.5, 1.5), (0.16, 0.24))
        p = s.pts[q]
        s.vel[q] = spin * np.array([-p[1], p[0]]) + 1.8 * (-1) ** i / R * p
    s.rep = {"range": 0.3, "stiffness": 200.0}
    return s


def puppet(rng):
    """A marionette with an accordion: the head is on springs, limbs are double pendulums."""
    s, f = Scene(d=0.03, half=5.0, cy=0.6), rng.uniform(0.5, 0.6)
    s.names = q = {
        k: s.node((x, y), 0.2, m)
        for k, x, y, m in (
            ("TL", -1.5, 4.7, 1),
            ("TR", 1.5, 4.7, 1),
            ("SL", -0.95, 1.1, 0.3),
            ("SR", 0.95, 1.1, 0.3),
            ("HL", -0.6, -0.75, 0.35),
            ("HR", 0.6, -0.75, 0.35),
            ("M", 0, 0.2, 0.3),
            ("H", 0, 2.35, 0.55),
        )
    }
    s.drive[q["TL"]] = ((0.45, 0.5), (f, f * 1.31), (0, 0))
    s.drive[q["TR"]] = ((0.45, 0.5), (f, f * 1.31), (0, np.pi))
    for pairs, kappa, look in (
        ("TL-SL TR-SR", 48, "string"),
        ("SL-SR SL-HL SR-HR HL-HR SL-M SR-M HL-M HR-M", 260, "body"),
        ("H-SL H-SR", 75, "neck"),
        ("H-M", 45, "neck"),
    ):
        for pair in pairs.split():
            a, b = pair.split("-")
            s.edge(q[a], q[b], kappa, look)
    s.pendulum(q["SL"], 0.82, rng.uniform(-0.9, -0.6), (0.16, 0.2))
    s.pendulum(q["SR"], 0.82, rng.uniform(0.6, 0.9), (0.16, 0.2))
    s.pendulum(q["HL"], 0.85, rng.uniform(-1.2, -0.6), (0.22, 0.3), -3)
    s.pendulum(q["HR"], 0.85, rng.uniform(0.6, 1.2), (0.22, 0.3), 3)
    s.tip = [(q["SL"], q["SR"], 26, 1.35)]
    return s


GARLAND_K = 0.5


def _candles(p, t, xs):
    for k, (x, h, w, c) in enumerate(xs):
        for y in np.arange(8, h, 13):
            p.line(
                x - w / 2 + 1j * (y - 5),
                x + w / 2 + 1j * (y + 4),
                15,
                c * (0.8 if y < h / 2 else 1),
                n=5,
                dry=0.1,
            )
        p.stroke(
            [
                x - w / 2 - 5j,
                x - w / 2 + 3 + 0.5j * h,
                x - w / 2 + 1j * h,
                x + 1j * (h + 5),
                x + w / 2 + 1j * (h - 4),
                x + w / 2 - 2 + 0.5j * h,
                x + w / 2 - 5j,
            ],
            5,
            INK,
            dry=0.03,
            wob=1,
        )
        hh = 58 * (1 + 0.16 * np.sin(11 * t + 2 * k) + 0.1 * np.sin(17 * t + 5 * k))
        lean = 7 * np.sin(6 * t + 1.7 * k)
        y0 = h + 10
        for s_, c_ in ((1, RED), (0.72, ORA), (0.42, YEL)):
            p.stroke(
                [
                    x + 1j * y0,
                    x - 3 + 1j * (y0 + 0.3 * hh * s_),
                    x + 0.5 * lean + 1j * (y0 + 0.65 * hh * s_),
                    x + lean * s_ + 1j * (y0 + hh * s_),
                ],
                34 * s_,
                c_,
                dry=0.1,
                taper=0.92,
            )


def paint_dance(st, p, f, t):
    c = st.Z(st.node[0, f])
    for k in range(26):
        a = 2 * np.pi * k / 26 + 0.12 * t
        q = (1 + 1j) * W / 2 + 505 * np.exp(1j * a)
        p.blob(q, 17, [YEL, WHT, BLU][k % 3], w=11)
        p.ring(q, 17, 3.5, INK)
    st.smears(p, f, 13)
    for k, (a, b) in enumerate(st.s.edges):
        spring(
            p,
            st.Z(st.node[a, f]),
            st.Z(st.node[b, f]),
            st.rest[k],
            5 if st.s.look[k] == "web" else 4,
            9,
            15 if st.s.look[k] == "web" else 11,
            YEL if st.s.look[k] == "web" else WHT,
        )
    for i, n in enumerate(st.pend):  # legs with boots, a skirt, and the head on top
        st.rods(p, n, f, 9, FACES[i % 6][0] * 0.75)
        bauble(p, st.Z(st.J[n][1, f]), 13, CC[(i + 3) % 8], WHT)
        boot(p, st.Z(st.J[n][-1, f]), st.unit(n, f), CC[i % 8], 0.33 * st.px, 1 if i % 2 else -1)
    for i, n in enumerate(st.pend):
        z = st.node[n, f]
        web = [
            st.strain(k, f) for k, e in enumerate(st.s.edges) if n in e and st.s.look[k] == "web"
        ]
        v = st.node[n, min(f + 2, st.T - 1)] - st.node[n, max(f - 2, 0)]
        face(
            p,
            st.Z(z),
            0.52 * st.px,
            np.clip(-1.6 * v.real, -0.6, 0.6),
            0.2 + 0.9 * np.mean(web),
            i,
            st.look(z, f),
            t,
        )
    face(
        p,
        c,
        0.95 * st.px,
        0.2 * np.sin(2.2 * t),
        0.22
        + 0.8
        * np.mean([st.strain(k, f) for k in range(len(st.s.edges)) if st.s.look[k] == "spoke"])
        + 0.1 * np.sin(5 * t),
        3,
        st.look(st.node[0, f], f),
        t,
    )


def paint_puppet(st, p, f, t):
    q = st.s.names
    P_ = lambda k: st.Z(st.node[q[k], f])
    sL, sR, hL, hR = (P_(k) for k in ("SL", "SR", "HL", "HR"))
    st.smears(p, f, 14)
    for k in range(9):  # curtain folds
        for sd in (0, 1):
            x = (18 + 25 * k) if not sd else W - 18 - 25 * k
            yb = 250 + 65 * k + 10 * np.sin(1.5 * t + k)
            p.stroke(
                curve([x + 1j * W, x + 5 + 0.5j * (W + yb), x - 4 + 1j * yb, x + 1j * yb], 12),
                24,
                [RED * 0.55, RED * 0.85, RED * 0.7][k % 3],
                dry=0.08,
            )
    bar = [P_("TL") - 40, (P_("TL") + P_("TR")) / 2, P_("TR") + 40]
    p.stroke(bar, 26, INK, dry=0)
    p.stroke(bar, 17, BRN * 1.3, dry=0.02)
    E_ = {
        l: [(a, b, k) for k, ((a, b), lk) in enumerate(zip(st.s.edges, st.s.look)) if lk == l]
        for l in ("string", "neck")
    }
    for a, b, k in E_["string"]:
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 5, 13, 13, WHT)
    for j, (n, c) in enumerate(((q["HL"], BLU), (q["HR"], BLU * 0.9))):  # legs
        for m in (0, 1):
            z = [
                st.Z(st.J[n][m, f]),
                st.Z((st.J[n][m, f] + st.J[n][m + 1, f]) / 2),
                st.Z(st.J[n][m + 1, f]),
            ]
            p.stroke(z, 40 - 6 * m, INK, dry=0)
            p.stroke(z, 30 - 6 * m, c, dry=0.03)
        p.blob(st.Z(st.J[n][1, f]), 19, c, w=14)
        boot(p, st.Z(st.J[n][2, f]), st.unit(n, f), INK + RED * 0.3, 0.5 * st.px, 1 if j else -1)
    o = (sL + sR + hL + hR) / 4
    g_ = lambda z, s: o + (z - o) * s
    body = curve(
        [
            g_(sL, 1.15),
            g_((sL + sR) / 2, 1.1) + 10j,
            g_(sR, 1.15),
            g_((sR + hR) / 2, 1.0),
            g_(hR, 1.25),
            g_((hL + hR) / 2, 1.2),
            g_(hL, 1.25),
            g_((sL + hL) / 2, 1.0),
            g_(sL, 1.15),
        ],
        40,
    )
    poly(p, body, 30, WHT * 0.95, 7, 0.1)
    for u in np.linspace(0.12, 0.88, 6):
        a_, b_ = g_(sL + (sR - sL) * u, 1.0), g_(hL + (hR - hL) * u, 1.12)
        p.line(a_, b_, 9, RED, n=7, dry=0.1)
    for a, b, k in E_["neck"]:
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 6, 7, 15, YEL)
    nL, nR = q["SL"], q["SR"]
    tL, tR = st.Z(st.J[nL][2, f]), st.Z(st.J[nR][2, f])  # the accordion lives between the hands
    d = tR - tL
    L = abs(d)
    u = d / L
    v = 1j * u * (62 + 900 / (L / 10 + 10))
    K = 9
    top = [tL + d * (0.5 + j) / K * 1.0 + v * (1.0 if j % 2 else 0.84) for j in range(K)]
    bot = [tL + d * (0.5 + j) / K - v * (1.0 if j % 2 else 0.84) for j in range(K)]
    for j in range(K - 1):
        poly(
            p,
            [top[j], top[j + 1], bot[j + 1], bot[j]],
            15,
            [RED, RED * 0.65][j % 2],
            4,
            np.angle(v),
        )
    for e_, s in ((tL, -1), (tR, 1)):
        a_ = e_ + (0 if L > 60 else 0)
        poly(
            p,
            [a_ + v * 1.1, a_ + v * 1.1 + s * u * 34, a_ - v * 1.1 + s * u * 34, a_ - v * 1.1],
            15,
            TUR * 0.9,
            6,
            np.angle(v),
        )
        for y in np.linspace(-0.8, 0.8, 6):
            p.blob(a_ + s * u * 18 + v * y, 7, WHT, w=6)
    for n in (nL, nR):
        for m in (0, 1):
            z = [
                st.Z(st.J[n][m, f]),
                st.Z((st.J[n][m, f] + st.J[n][m + 1, f]) / 2),
                st.Z(st.J[n][m + 1, f]),
            ]
            p.stroke(z, 32 - 5 * m, INK, dry=0)
            p.stroke(z, 23 - 5 * m, RED * 0.9 if m == 0 else WHT, dry=0.03)
        p.blob(st.Z(st.J[n][2, f]), 21, FLESH, w=13)
        p.ring(st.Z(st.J[n][2, f]), 21, 5, INK)
    n_, h = st.node[q["M"], f], st.node[q["H"], f]
    gap = 0.24 + 0.9 * (L / st.px / 1.35 - 1) * 0.3
    a_ = np.angle(h - n_) - np.pi / 2
    hz = st.Z(h) + 26 * 1j
    face(p, hz, 98, 0.8 * a_, np.clip(gap, 0.1, 0.42), 3, st.look(h, f), t)
    X = lambda x, y: hz + 98 * (x + 1j * y) * np.exp(0.8j * a_)
    poly(
        p,
        [X(-1.15, 0.78), X(1.2, 0.84), X(0.85, 1.55), X(-0.7, 1.62)],
        26,
        INK * 1.6 + BLU * 0.15,
        7,
    )
    p.line(X(-1.25, 0.78), X(1.45, 0.84), 20, INK, n=7)
    fl = X(0.72, 1.2)
    for k in range(5):
        p.blob(fl + 17 * np.exp(1.2566j * k), 11, RED, w=9)
    p.blob(fl, 8, YEL, w=7)
    _candles(
        p, t, ((60, 96, 40, WHT), (124, 66, 38, RED), (956, 70, 40, GRN), (1020, 104, 40, WHT))
    )
