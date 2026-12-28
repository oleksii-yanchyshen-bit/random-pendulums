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
    LIL,
    ORA,
    RED,
    TUR,
    W,
    WHT,
    YEL,
    bauble,
    boot,
    col,
    curve,
    face,
    fish,
    mushroom,
    poly,
    sausage,
    spring,
)


def tree(rng):
    """A Christmas tree built as a mobile of four swinging tiers."""
    s, k = Scene(half=6.4, cy=-0.45), 0.45 * rng.uniform(0.9, 1.35)
    apex, prev = np.array([0, 4.6]), None
    for w, h, n in ((1.05, 1.0, 2), (1.6, 1.2, 2), (2.2, 1.4, 4), (2.8, 1.5, 4)):
        idx = {
            (i, j): s.node(
                apex + [w * (2 * j - i) / n, -h * i / n],
                0.2 if i == n else 0.36 if prev is None and i == 0 else 0.17,
            )
            for i in range(n + 1)
            for j in range(i + 1)
        }
        for (i, j), a in idx.items():
            for b in ((i, j + 1), (i + 1, j), (i + 1, j + 1)):
                if b in idx:
                    s.edge(a, idx[b], 700 * k)
        if prev is None:
            s.drive[idx[0, 0]] = (
                (0.5, 0.2),
                (rng.uniform(0.55, 0.68), rng.uniform(0.8, 1.0)),
                (0, 0),
            )
        else:
            s.edge(prev, idx[0, 0], 1600, "rod")
        for q in (0, n):
            s.pendulum(idx[n, q], rng.uniform(0.38, 0.55), rng.uniform(-1, 1), (0.17, 0.25))
        prev, base = idx[n, n // 2], apex + [0, -h]
        apex = base + [0, -0.28]
    s.edge(prev, s.node(base + [0, -0.45], 0.42), 1600, "rod")
    swing = rng.choice((-1, 1)) * rng.uniform(0.55, 0.8)
    for n, p in enumerate(s.pts):
        s.vel[n] = (swing * (4.6 - p[1]), 0)
    return s


def garland(rng):
    """Three elastic garlands with ornaments on double pendulums."""
    s, n = Scene(half=5.5, cy=-0.35), 18
    k = GARLAND_K * rng.uniform(0.9, 1.25)
    for r, (y, sag) in enumerate(((4.0, 1.0), (1.7, 1.1), (-0.6, 1.0))):
        u = np.linspace(-1, 1, n + 1)
        ids = [
            s.node((4.7 * v, y - sag * (1 - v * v)), 0.13 if abs(v) < 1 else 0.22, 0.07) for v in u
        ]
        for a, b in zip(ids, ids[1:]):
            s.edge(a, b, 330 * k)
        for end, phase in ((0, 0), (-1, np.pi)):
            f = rng.uniform(0.6, 1.0)
            s.drive[ids[end]] = ((0.15, 0.55), (f, f), (0, phase))
        for i in ((3, 7, 11, 15) if r % 2 == 0 else (2, 6, 9, 12, 16)):
            s.pendulum(
                ids[i],
                rng.uniform(0.4, 0.6),
                rng.uniform(-1.6, 1.6),
                (0.16, rng.uniform(0.25, 0.34)),
                rng.uniform(-4, 4),
            )
    return s


def sleigh(rng):
    """Three galloping deer and a sleigh; every leg is a double pendulum."""
    s, f = Scene(d=0.03, half=5.4, cy=0.2), rng.uniform(0.45, 0.55)

    def add(origin, spec):
        return {k: s.node(np.array(origin) + v[:2], *v[2:]) for k, v in spec.items()}

    def tie(ids, pairs, kappa=420, look="coil"):
        for pair in pairs.split():
            a, b = pair.split("-")
            s.edge(ids[a], ids[b], kappa, look)

    def gallop(*ids):  # a wave travelling along the team
        for n in ids:
            lag = -0.55 * s.pts[n][0]
            s.drive[n] = ((0.1, 0.5), (f, f), (lag, lag))

    s.deer = []
    for m, x in enumerate((-0.55, 1.6, 3.75)):
        d = add(
            (x, 1.1),
            dict(
                D=(0, 0.3, 0.2),
                R=(-0.5, 0.24, 0.2),
                C=(0.42, 0.26, 0.2),
                a=(-0.52, -0.14, 0.16),
                b=(-0.2, -0.17, 0.17),
                c=(0.16, -0.17, 0.17),
                e=(0.44, -0.12, 0.16),
                N=(0.66, 0.68, 0.16, 0.05),
                H=(0.98, 0.92, 0.19, 0.05),
                O=(1.25, 0.8, 0.1, 0.025),
                A=(0.62, 1.5, 0.1, 0.025),
                B=(1.08, 1.55, 0.1, 0.025),
                T=(-0.8, 0.4, 0.1, 0.025),
            ),
        )
        tie(d, "R-D D-C R-a a-b b-c c-e C-e R-b D-b D-c C-c T-R T-a T-D")
        tie(d, "C-N D-N N-H C-H D-H H-O N-O", 3000)
        tie(d, "H-A H-B N-A N-B A-B", 1200)
        gallop(d["R"], d["C"])
        for q in "abce":
            s.pendulum(d[q], 0.36, rng.uniform(-1.2, 1.2), (0.09, 0.11), rng.uniform(-6, 6))
        s.deer.append(d)
    s.sled = q = add(
        (-3.0, 0.9),
        dict(
            P=(0, 0.42, 0.2),
            u=(-0.95, 0.75, 0.22),
            v=(-0.5, 0.4, 0.2),
            w=(0.5, 0.36, 0.2),
            y=(0.95, 0.6, 0.2),
            z=(1.15, 0.95, 0.16),
            f=(-0.85, 0, 0.2),
            g=(-0.3, -0.08, 0.2),
            h=(0.3, -0.08, 0.2),
            i=(0.8, 0.08, 0.2),
            j=(-0.95, -0.5, 0.1),
            k=(-0.2, -0.52, 0.1),
            l=(0.55, -0.5, 0.1),
            m=(1.2, -0.28, 0.1),
            s=(-0.12, 0.88, 0.3, 0.1),
            t=(-0.05, 1.3, 0.2, 0.05),
            o=(-0.12, 1.66, 0.2, 0.03),
        ),
    )
    tie(
        q,
        "u-v v-P P-w w-y y-z u-f v-f v-g P-g P-h w-h w-i y-i f-g g-h h-i z-w u-P z-i v-s P-s w-s s-t v-t w-t t-o "
        "s-o w-o v-o f-j g-j g-k h-k h-l i-l i-m y-m j-k k-l l-m",
    )
    gallop(q["v"], q["w"])
    for a, b in (
        (q["y"], s.deer[0]["R"]),
        (s.deer[0]["C"], s.deer[1]["R"]),
        (s.deer[1]["C"], s.deer[2]["R"]),
    ):
        s.edge(a, b, 6, "rein")
    s.pendulum(q["u"], 0.5, rng.uniform(-1.6, -0.6), (0.24, 0.2, 0.27), -2)
    s.pendulum(q["f"], 0.45, rng.uniform(-1.2, -0.3), (0.2, 0.25), 3)
    return s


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


def paint_tree(st, p, f, t):
    st.snow(p, t, 12)
    r = p.r
    for k, ((a, b), lk) in enumerate(
        zip(st.s.edges, st.s.look)
    ):  # fir branches: brush marks hanging from every spring
        if lk != "coil":
            continue
        A_, B_ = st.Z(st.node[a, f]), st.Z(st.node[b, f])
        sw = 0.5 * np.sin(2 * t + k)
        for u in (0.12, 0.32, 0.52, 0.72, 0.92):
            o = A_ + (B_ - A_) * u
            d = (o.real - st.Z(st.node[0, f]).real) / 420
            L = r.uniform(30, 48)
            p.stroke(
                [o, o + L * (0.35 * d + 0.05 * sw - 0.5j), o + L * (d + 0.12 * sw - 1j)],
                r.uniform(13, 20),
                [GRN * 0.55, GRN * 0.8, TUR * 0.6, GRN * 1.05][(k + int(u * 9)) % 4],
                dry=0.35,
            )
    for k, (a, b) in enumerate(st.s.edges):
        if st.s.look[k] == "coil":
            spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 3.4, 4, 8, YEL)
        else:
            p.line(st.Z(st.node[a, f]), st.Z(st.node[b, f]), 9, BRN * 0.7, n=5)
    for n in range(1, len(st.node) - 1):
        bauble(p, st.Z(st.node[n, f]), st.s.size[n] * st.px * 0.95, CC[(n * 5) % 8], WHT)
    q = st.Z(st.node[len(st.node) - 1, f])
    up = st.Z(st.node[st.s.edges[-1][0], f]) - q
    X = lambda x, y: q + 52 * (x + 1j * y) * (up / abs(up)) / 1j
    poly(p, [X(-0.95, 0.75), X(0.95, 0.75), X(0.65, -0.85), X(-0.65, -0.85)], 15, RED * 0.85, 6)
    p.line(X(-1.05, 0.75), X(1.05, 0.72), 13, YEL, n=6)
    st.smears(p, f, 9, 60)
    for i, n in enumerate(st.pend):
        st.rods(p, n, f, 4.5)
        u = st.unit(n, f)
        q = st.Z(st.J[n][-1, f])
        [fish, mushroom, sausage][i % 3](p, q, u, [ORA, RED, RED, TUR, YEL][i % 5], 0.40 * st.px)
    c = st.Z(st.node[0, f])
    for k in range(12):
        a = k * np.pi / 6 + 0.5 * t
        p.stroke(
            [c + 46 * np.exp(1j * a), c + (92 + 12 * np.sin(7 * t + k)) * np.exp(1j * a)],
            17,
            YEL if k % 2 else ORA,
            dry=0.1,
            taper=0.85,
        )
    face(
        p, c, 50, 0.12 * np.sin(2 * t), 0.22 + 0.12 * np.sin(3 * t), 1, st.look(st.node[0, f], f), t
    )


def paint_garland(st, p, f, t):
    for x in range(-1, 7):  # crude wallpaper flowers
        for y in range(6):
            q = 95 + 180 * x + 90 * (y % 2) + 1j * (120 + 185 * y)
            for k in range(5):
                p.blob(q + 17 * np.exp(1.2566j * k), 9, [RED * 0.8, LIL][(x + y) % 2], w=8, a=0.5)
            p.blob(q, 7, YEL, w=6, a=0.6)
    st.smears(p, f, 10, 70)
    for k, (a, b) in enumerate(st.s.edges):
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 4.6, 4, 10, GRN)
    for n in range(len(st.node)):
        bauble(
            p,
            st.Z(st.node[n, f]),
            st.s.size[n] * st.px * (1.05 if st.s.size[n] < 0.2 else 1.2),
            CC[(n * 3) % 8],
            WHT,
        )
    for i, n in enumerate(st.pend):
        st.rods(p, n, f, 4.5)
        u = st.unit(n, f)
        q = st.Z(st.J[n][-1, f])
        kind = i % 4
        if kind == 3:
            face(
                p,
                q,
                0.40 * st.px,
                np.angle(u) + np.pi / 2,
                0.22 + 0.15 * np.sin(4 * t + i),
                i // 2,
                st.look(st.J[n][0, f], f),
                t,
            )
        else:
            [fish, sausage, mushroom][kind](p, q, u, [TUR, RED, RED, ORA, BLU][i % 5], 0.47 * st.px)


def paint_sleigh(st, p, f, t):
    st.snow(p, t, 190)
    for L_, (c, base, am, speed, sd) in enumerate(
        (("#a9bfe0", 330, 60, 60, 1), ("#cfdcec", 235, 46, 130, 2), ("#f4f1e6", 130, 30, 250, 3))
    ):
        rr_ = np.random.default_rng(sd)
        hy = (
            lambda x: base
            + am * np.sin(0.0065 * (x + speed * t) + sd)
            + 0.4 * am * np.sin(0.017 * (x + speed * t))
        )
        wx = 1400
        xs = rr_.uniform(0, wx, 150)
        dy = rr_.uniform(0, 1, 150) ** 1.3 * (base if L_ == 2 else 150)
        for j in np.argsort(-dy)[::-1]:
            x = (xs[j] - speed * t) % wx - 150
            h = np.linspace(-70, 70, 8)
            p.stroke(
                x + h + 1j * (hy(x + h) - dy[j]),
                34,
                np.clip(col(c) * (1 - 0.22 * ((j * 7) % 5) / 5), 0, 1),
                dry=0.3,
                jit=0.03,
            )
        x = np.arange(-20, W + 40, 24.0)
        p.stroke(x + 1j * (hy(x) + 14), 4, INK, a=0.8, dry=0)
    G = st.s.deer + [st.s.sled]
    P_ = lambda g, k: st.Z(st.node[g[k], f])
    for k, (a, b) in enumerate(st.s.edges):
        if st.s.look[k] == "rein":
            p.stroke(
                curve(
                    [
                        st.Z(st.node[a, f]),
                        (st.Z(st.node[a, f]) + st.Z(st.node[b, f])) / 2 - 16j,
                        st.Z(st.node[b, f]),
                        st.Z(st.node[b, f]),
                    ],
                    14,
                ),
                6,
                RED * 0.8,
                dry=0.05,
            )
    for m, g in enumerate(G[:3]):
        fur = [BRN * 1.15, ORA * 0.75, FLESH * 0.85][m]
        for k in "abce":
            n = g[k]
            for j in (0, 1):
                p.stroke(
                    [
                        st.Z(st.J[n][j, f]),
                        st.Z((st.J[n][j, f] + st.J[n][j + 1, f]) / 2),
                        st.Z(st.J[n][j + 1, f]),
                    ],
                    15 - 4 * j,
                    INK,
                    dry=0,
                )
                p.stroke(
                    [
                        st.Z(st.J[n][j, f]),
                        st.Z((st.J[n][j, f] + st.J[n][j + 1, f]) / 2),
                        st.Z(st.J[n][j + 1, f]),
                    ],
                    9 - 3 * j,
                    fur,
                    dry=0,
                )
            p.blob(st.Z(st.J[n][2, f]), 10, INK, w=8)
        poly(p, [P_(g, "C"), P_(g, "N") + 14j, P_(g, "H"), P_(g, "e")], 16, fur, 5, 0.8)
        m_ = (P_(g, "R") + P_(g, "C") + P_(g, "a") + P_(g, "e")) / 4
        o = lambda k: m_ + (P_(g, k) - m_) * 1.28
        body = curve(
            [o("a"), o("R"), o("D"), o("C"), o("e"), o("b") * 0.5 + o("c") * 0.5, o("a")], 30
        )
        poly(p, body, 20, fur, 6, np.angle(P_(g, "C") - P_(g, "R")))
        for d in (0.25, 0.5, 0.75):
            p.blob(o("R") * (1 - d) + o("e") * d, 7, WHT, w=7)
        p.stroke([o("R"), P_(g, "T"), P_(g, "T") + 8j], 10, WHT, dry=0.1)
        h, a_, b_ = P_(g, "H"), P_(g, "A"), P_(g, "B")
        for q, s in ((a_, -1), (b_, 1)):
            p.stroke([h + 12j, (h + q) / 2 + 6 * s, q], 7, YEL * 0.85, dry=0)
            v = (q - h) * 0.38
            p.line(h + v * 1.3, h + v * 1.3 + abs(v) * (s * 0.9 + 0.5j), 6, YEL * 0.85, n=4)
            p.line(h + v * 2, h + v * 2 + abs(v) * (-s * 0.6 + 0.5j), 5, YEL * 0.85, n=4)
        face(
            p,
            h,
            33,
            np.angle(P_(g, "O") - h) + 0.35,
            0.2 + 0.16 * np.sin(6 * t + 2 * m),
            [3, 1, 5][m],
            np.exp(0.2j),
            t,
        )
        p.blob(P_(g, "O"), 12, RED if m == 2 else INK, w=9)
        p.ring(P_(g, "O"), 12, 3.5, INK)
    g = G[3]
    for a, c in (("u", BLU), ("f", GRN)):  # flying gifts
        n = g[a]
        for j in range(1, len(st.J[n])):
            p.line(st.Z(st.J[n][j - 1, f]), st.Z(st.J[n][j, f]), 5, INK, n=4)
        for j in range(1, len(st.J[n])):
            q = st.Z(st.J[n][j, f])
            e = st.J[n][j, f] - st.J[n][j - 1, f]
            e = e / abs(e) * 24
            poly(
                p,
                [q + e * (1 + 1j), q + e * (-1 + 1j), q + e * (-1 - 1j), q + e * (1 - 1j)],
                13,
                CC[(j * 3 + (a == "f")) % 8],
                5,
            )
            p.line(q - e, q + e, 7, WHT, n=4)
            p.line(q - 1j * e, q + 1j * e, 7, WHT, n=4)
    for a, b in ("fj", "gk", "hl", "im"):
        p.line(P_(g, a), P_(g, b), 6, INK, n=4)
    p.stroke(
        curve([P_(g, "j") - 14, P_(g, "k"), P_(g, "l"), P_(g, "m"), P_(g, "m") + 18 + 26j], 24),
        13,
        YEL * 0.9,
        dry=0,
    )
    p.stroke(
        curve([P_(g, "j") - 14, P_(g, "k"), P_(g, "l"), P_(g, "m"), P_(g, "m") + 18 + 26j], 24)
        - 8j,
        4,
        INK,
        dry=0,
    )
    s = P_(g, "s")
    poly(p, s + 58 * np.exp(1j * np.linspace(0, 6, 14)) * (0.85 + 0j), 24, RED, 6)
    poly(
        p,
        [
            P_(g, "u") + 12j - 10,
            P_(g, "v") + 6j,
            P_(g, "P") + 4j,
            P_(g, "w") + 4j,
            P_(g, "y") + 10j,
            P_(g, "z") + 14j,
            P_(g, "z") + 22,
            P_(g, "i") + 14 - 8j,
            P_(g, "h") - 14j,
            P_(g, "g") - 14j,
            P_(g, "f") - 14 - 10j,
        ],
        22,
        RED * 0.72 + LIL * 0.15,
        7,
    )
    p.stroke(
        curve([P_(g, "u"), P_(g, "v") - 12j, P_(g, "w") - 12j, P_(g, "y"), P_(g, "z")], 24),
        8,
        YEL,
        dry=0.1,
    )
    h = P_(g, "t") + 8j
    up = P_(g, "o") - s
    up /= abs(up)
    face(
        p,
        h,
        44,
        np.angle(up) - np.pi / 2,
        0.25 + 0.15 * np.sin(4 * t),
        0,
        st.look(st.node[g["t"], f], f),
        t,
    )
    X = lambda x, y: h + 44 * (x + 1j * y) * up / 1j
    for x in np.linspace(-0.8, 0.8, 9):
        p.stroke(
            [
                X(x, -0.55 - 0.15 * (1 - abs(x))),
                X(x * 1.05, -1.1),
                X(x * 0.8, -1.75 + 0.5 * abs(x)),
            ],
            15,
            WHT * (0.9 + 0.1 * (abs(x) < 0.4)),
            dry=0.25,
        )
    poly(
        p,
        [
            X(-1.0, 0.62),
            X(1.0, 0.62),
            X(0.55, 1.5),
            X(-0.5 - 0.5 * np.sin(3 * t) * 0.4, 2.0),
            X(-1.25, 1.45),
            X(-0.75, 1.35),
        ],
        17,
        RED,
        6,
    )
    p.line(X(-1.1, 0.66), X(1.1, 0.66), 17, WHT, n=7)
    p.blob(X(-1.3, 1.4), 13, WHT, w=9)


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
