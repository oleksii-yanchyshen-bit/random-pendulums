"""Debord cut up a map of Paris and joined the pieces with red arrows: "The Naked City", a guide to drifting, where one walks wherever the slopes of
the city lead. Here his own face is printed over the plan before it is cut. Every arrondissement is a mass on
springs, pulled by the arrows, and they drift apart and close up again, never quite as they were; the drifters
jump from piece to piece, and their legs are double pendulums."""

import numpy as np
from scipy.spatial import cKDTree

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, INK, RED, MAP = col("#f0e9d8"), col("#1b1a1c"), col("#d62a1e"), col("#fbf6e8")
RIVER, PARK = col("#a9c0c4"), col("#cdd2b0")
N = 42
WALK = 34


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _plan(dice):
    """Streets in black hairlines, boulevards, the river, and the face printed over them in dots."""
    sh = Sheet(_byte(np.ones((W, W, 3)) * MAP))
    hub = dice.uniform(60, 1020, 26) + 1j * dice.uniform(60, 1020, 26)
    for i in range(7):
        q = dice.uniform(80, 1000) + 1j * dice.uniform(80, 1000)
        sh.fill(loop([q + dice.uniform(30, 85) * np.exp(1.05j * k) for k in range(6)], 30), PARK)
    for q in hub:
        a = dice.uniform(0, 1)
        for r in np.arange(16, 190, 21):  # blocks round every place
            z = q + r * np.exp(1j * (a + np.linspace(0, 2 * np.pi, 9)))
            sh.line(z, 1.5, INK, 0.45)
        for k in range(8):
            sh.line(
                [q + 10 * np.exp(1j * (a + 0.785 * k)), q + 185 * np.exp(1j * (a + 0.785 * k))],
                1.8,
                INK,
                0.5,
            )
    tree = cKDTree(np.c_[hub.real, hub.imag])
    for i, q in enumerate(hub):
        for j in tree.query([q.real, q.imag], 5)[1][1:]:
            sh.line([q, hub[j]], 9, INK, 0.6), sh.line([q, hub[j]], 6, MAP)
        sh.dot(q, 13, MAP, 1, 1, 0, INK, 3)
    z = curve(
        [
            1100 + 250j,
            860 + 330j,
            640 + 500j,
            380 + 520j,
            190 + 360j,
            240 + 180j,
            60 + 60j,
            -40 + 90j,
        ],
        70,
    )
    sh.line(z, 48, INK), sh.line(z, 42, RIVER)
    for k in range(5, 64, 5):
        n = 1j * (z[k + 1] - z[k - 1]) / abs(z[k + 1] - z[k - 1])
        sh.line([z[k] - 27 * n, z[k] + 27 * n], 7, INK), sh.line(
            [z[k] - 27 * n, z[k] + 27 * n], 3.5, MAP
        )
    return sh


def _face(sh):
    """Short dark hair combed down over the brow, rimless round glasses, a fleshy face, a cigarette held at the mouth."""
    q = 540 + 560j
    k = 1.55
    P = lambda *v: np.array([q + k * (x + 1j * y) for x, y in v])
    C = lambda z, w, c=INK: sh.line(curve(z, 20), w * k, c)
    sh.fill(
        loop(P((-250, -330), (-214, -190), (-90, -138), (90, -138), (214, -190), (250, -330)), 60),
        INK,
    )
    sh.fill(P((-50, -120), (50, -120), (0, -230)), MAP), sh.fill(
        P((-13, -146), (13, -146), (17, -240), (-17, -240)), RED
    )
    for s in (-1, 1):
        sh.fill(
            loop(P((104 * s, 22), (124 * s, 30), (120 * s, -24), (102 * s, -36)), 24),
            MAP,
            1,
            INK,
            5,
        )
    face = loop(
        P(
            (-108, 50),
            (-110, -24),
            (-92, -90),
            (-46, -140),
            (46, -140),
            (92, -90),
            (110, -24),
            (108, 50),
            (66, 112),
            (-66, 112),
        ),
        80,
    )
    sh.fill(face, MAP, 0.80, INK, 8)
    sh.fill(
        loop(
            P(
                (108, 50),
                (110, -24),
                (92, -90),
                (46, -140),
                (20, -140),
                (62, -80),
                (78, -10),
                (76, 50),
            ),
            50,
        ),
        RED,
        0.85,
    )
    sh.fill(
        loop(
            P(
                (-114, 34),
                (-126, 92),
                (-88, 150),
                (-10, 168),
                (76, 152),
                (122, 96),
                (114, 32),
                (98, 70),
                (74, 84),
                (52, 68),
                (28, 90),
                (0, 70),
                (-26, 90),
                (-52, 68),
                (-78, 84),
                (-98, 66),
            ),
            90,
        ),
        INK,
    )
    for i in range(6):
        C(P((-84 + 30 * i, 146 - 3 * abs(i - 2)), (-78 + 30 * i, 118), (-88 + 30 * i, 92)), 3, MAP)
    for s in (-1, 1):
        e = q + k * (46 * s + 16j)
        sh.line(oval(e, 38 * k, 33 * k, 0, True), 7 * k, INK), sh.line(
            [e + 38 * s * k, e + (62 * s + 6j) * k], 6 * k, INK
        )
        sh.fill(
            loop([e + k * v for v in (-25, -8 + 13j, 10 + 13j, 25 - 1j, -12j)], 30),
            MAP,
            1,
            INK,
            5 * k,
        ), sh.dot(e + k * (5 + 1j), 9 * k, INK), sh.dot(e + k * (8 + 5j), 2.6 * k, MAP)
        sh.tape(
            curve([e + k * (-32 + 40j), e + 50j * k, e + k * (33 + 40j)], 14),
            13 * k * np.sin(np.linspace(0.6, 2.6, 14)),
            INK,
        )
        C(P((28 * s, -36), (62 * s, -64), (56 * s, -96)), 5)
    sh.line(P((-9, 22), (9, 22)), 6 * k, INK)
    C(P((-10, 8), (-26, -28), (-10, -40), (14, -39), (26, -26)), 6)
    sh.fill(
        loop(P((-36, -78), (-10, -70), (0, -74), (12, -70), (38, -80), (12, -94), (-14, -93)), 34),
        RED,
        1,
        INK,
        4 * k,
    ), C(P((-38, -79), (0, -81), (40, -81)), 5)
    sh.line(P((14, -82), (92, -98)), 12 * k, INK), sh.line(
        P((16, -82), (90, -98)), 7 * k, MAP
    ), sh.line(P((84, -97), (92, -98)), 8 * k, RED)
    for i in range(2):  # two fingers
        z = curve(P((66 + 16 * i, -190), (62 + 17 * i, -140), (56 + 18 * i, -86)), 14)
        sh.line(z, 22 * k, INK), sh.line(z, 15 * k, MAP)


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    sh = _plan(dice)
    _face(sh)
    st.plan = sh.image
    # cut along crooked lines: the cells of scattered points
    p = dice.uniform(90, 990, 4000) + 1j * dice.uniform(90, 990, 4000)
    home = p[:1]
    for q in p:
        if abs(home - q).min() > 118 and len(home) < N:
            home = np.append(home, q)
    n = len(home)
    st.n, st.home = n, home
    y, x = np.mgrid[0:W, 0:W]
    y = W - 1 - y
    rough = 26 * noise(21, 34) + 9 * noise(22, 9)
    rough2 = 26 * noise(23, 34) + 9 * noise(24, 9)
    pts = np.c_[(x + 0.5 * rough).ravel(), (y + 0.5 * rough2).ravel()]
    d, own = cKDTree(np.c_[home.real, home.imag]).query(pts, 2)
    edge = (d[:, 1] - d[:, 0]).reshape(W, W)
    own = own[:, 0].reshape(W, W)
    border = (x < 60) | (x > 1020) | (y < 60) | (y > 1020)
    st.cut = []
    for k in range(n):
        m = (own == k) & (edge > 5) & ~border
        yy, xx = np.where(m)
        r = int(np.hypot(xx - home[k].real, W - 1 - yy - home[k].imag).max()) + 3 if len(xx) else 4
        st.cut.append((m, min(r, 230)))
    st.dark = edge < 11
    # masses, springs to the neighbours, arrows that push
    tree = cKDTree(np.c_[home.real, home.imag])
    pairs = tree.query_pairs(225, output_type="ndarray")
    a, b = pairs.T
    st.arrow = [
        (int(i), int(j)) if dice.random() < 0.5 else (int(j), int(i))
        for i, j in pairs[dice.permutation(len(pairs))[:23]]
    ]
    st.bend = dice.choice([-1, 1], len(st.arrow)) * dice.uniform(0.25, 0.6, len(st.arrow))
    z, v = home.copy(), np.zeros(n, complex)
    ang, w = np.zeros(n), np.zeros(n)
    rest = abs(home[a] - home[b])
    st.z, st.a = np.zeros((T, n), complex), np.zeros((T, n))
    i, j = np.array(st.arrow).T
    ph = dice.uniform(0, 6.28, len(i))
    h, sub = 1 / 192, 8
    for f in range(T):
        st.z[f], st.a[f] = z, ang
        for s in range(sub):
            t = f / 24 + s * h
            drift = np.interp(
                t,
                [0.8, 2.2, 6.2, 7.6, 8.6, 10, 13.2, 14.4],
                [0, 1, 1, 0.05, 0.05, 1.15, 1.15, 0.35],
            )
            d = z[b] - z[a]
            r = np.maximum(abs(d), 1)
            F = np.zeros(n, complex)
            G = 9 * (r - rest * (1 + 0.13 * drift)) * d / r
            np.add.at(F, a, G), np.add.at(F, b, -G)
            d = z[j] - z[i]
            u = d / np.maximum(abs(d), 1)
            push = (
                drift
                * 620
                * (0.55 + 0.45 * np.sin(1.3 * t + ph))
                * u
                * np.exp(0.7j * np.sign(ph - 3))
            )
            np.add.at(F, i, push), np.add.at(F, j, -0.4 * push)
            F += (1 - 0.86 * drift) * 13 * (home - z) - 1.1 * v
            F += 16 * (np.maximum(90 - z.real, 0) - np.maximum(z.real - 990, 0)) + 16j * (
                np.maximum(90 - z.imag, 0) - np.maximum(z.imag - 990, 0)
            )
            G = (F * np.conj(np.exp(1j * ph[0]))).real
            v = v + h * F
            z = z + h * v
            w = w + h * (0.0065 * G * drift - (3 + 26 * (1 - drift)) * ang - 0.9 * w)
            ang = ang + h * w
    # drifters: each stands on a piece, and leaves along an arrow
    st.man, st.up = np.zeros((T, WALK), complex), np.zeros((T, WALK))
    to = {
        k: [q for p_, q in st.arrow if p_ == k] + [p_ for p_, q in st.arrow if q == k]
        for k in range(n)
    }
    for m in range(WALK):
        k = int(dice.integers(0, n))
        spot = 40 * (dice.normal() + 1j * dice.normal()) * 0.6
        leave, long = dice.uniform(0.8, 3.5), 0.7
        nxt, spot2 = k, spot
        for f in range(T):
            t = f / 24
            if t >= leave + long:
                k, spot = nxt, spot2
                leave = t + dice.uniform(0.3, 2.2)
            if t < leave:
                st.man[f, m] = st.z[f, k] + spot * np.exp(1j * st.a[f, k])
                nxt = int(dice.choice(to[k])) if to[k] else int(np.argsort(abs(home - home[k]))[1])
                spot2 = 24 * (dice.normal() + 1j * dice.normal())
            else:
                u = (t - leave) / long
                p0, p1 = st.z[f, k] + spot, st.z[f, nxt] + spot2
                st.up[f, m] = 4 * u * (1 - u)
                st.man[f, m] = p0 + (p1 - p0) * u + 90j * st.up[f, m]
    hip = np.concatenate([st.man + 25j - 4, st.man + 25j + 4], 1)
    t = np.arange(T)[:, None] / 24
    st.leg = dangle(
        hip,
        dice.uniform(-0.6, 0.6, (2, 2 * WALK)),
        (14, 13),
        0.0,
        g=9.0,
        drag=0.06,
        px=40,
        extra=11 * np.sin(8 * t + np.pi * np.repeat([0, 1], WALK) + np.tile(np.arange(WALK), 2)),
    )
    return _byte(np.ones((W, W, 3)) * PAPER)


def bow(a, b, c):
    """One smooth bend from a to c, drawn towards b."""
    u = np.linspace(0, 1, 26)
    return a * (1 - u) ** 2 + 2 * b * u * (1 - u) + c * u * u


def paint(sh, st, f, t):
    im = sh.im
    for shade in (True, False):
        for k in range(st.n):
            m, r = st.cut[k]
            q = st.z[f, k] + (7 - 9j if shade else 0)
            cx, cy = int(round(q.real)), int(round(W - 1 - q.imag))
            x0, x1, y0, y1 = max(cx - r, 0), min(cx + r + 1, W), max(cy - r, 0), min(cy + r + 1, W)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            c, s = np.cos(st.a[f, k]), np.sin(st.a[f, k])
            dx, dy = xx - q.real, (W - 1 - yy) - q.imag
            u = np.rint(st.home[k].real + c * dx + s * dy).astype(int)
            v = np.rint(W - 1 - (st.home[k].imag - s * dx + c * dy)).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < W)
            u, v = np.clip(u, 0, W - 1), np.clip(v, 0, W - 1)
            ok &= m[v, u]
            box = im[y0:y1, x0:x1]
            if shade:
                box[ok, :3] = (box[ok, :3] * 0.80).astype(np.uint8)
            else:
                box[ok, :3] = st.plan[v[ok], u[ok]]
                rim = ok & st.dark[v, u]
                box[rim, :3] = (255 * INK).astype(np.uint8)
    show = np.clip((t - 0.7) / 0.6, 0, 1)
    for n, (i, j) in enumerate(st.arrow if show > 0 else ()):  # his red arrows
        a, b = st.z[f, i], st.z[f, j]
        d = b - a
        z = bow(a + 0.12 * d, 0.5 * (a + b) + 0.8j * st.bend[n] * d, a + 0.86 * d)
        k = max(int(26 * show), 3)
        z = z[:k]
        e = (z[-1] - z[-3]) / max(abs(z[-1] - z[-3]), 1e-6)
        w = np.linspace(7, 17, len(z))
        sh.tape(z, w + 6, MAP), sh.tape(z, w, RED)
        head = z[-1] + e * np.array([-4 + 22j, 32, -4 - 22j])
        sh.fill(head, RED, 1, MAP, 3)
    for m in range(WALK):
        q = st.man[f, m]
        for s in (0, 1):
            z = st.leg[:, f, m + s * WALK]
            sh.line(z, 8.5, MAP), sh.line(z, 5, INK), sh.line([z[2] - 1, z[2] + 6], 4, INK)
        c = q + 25j
        body = [c - 8, c + 8, c + 10 + 25j, c - 10 + 25j]
        sh.fill(body, INK, 1, MAP, 2)
        arm = 16 * st.up[f, m]
        for s in (-1, 1):
            sh.line([c + 9 * s + 22j, c + 19 * s + (12 + arm) * 1j], 5, INK)
        if m % 3 == 0:  # with a bottle
            b = c + 20 + (12 + arm) * 1j
            sh.fill(
                [
                    b - 4 - 6j,
                    b + 4 - 6j,
                    b + 4 + 7j,
                    b + 1.5 + 11j,
                    b + 1.5 + 17j,
                    b - 1.5 + 17j,
                    b - 1.5 + 11j,
                    b - 4 + 7j,
                ],
                RED,
                1,
                MAP,
                1.5,
            )
        sh.dot(c + 34j, 8, MAP, 1, 1, 0, INK, 3)
        if m % 2:
            sh.fill([c - 12 + 38j, c + 12 + 38j, c + 7 + 47j, c - 7 + 47j], INK)
        else:
            sh.fill(loop([c - 9 + 34j, c - 8 + 43j, c + 8 + 43j, c + 9 + 34j, c + 38j], 14), RED)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 18)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
