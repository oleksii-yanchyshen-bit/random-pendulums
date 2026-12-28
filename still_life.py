"""Things on a table by a window, ray-marched in plain numpy: television case, microphone, cup, ashtray, ball, coil."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

F = np.float32
norm = lambda v: np.asarray(v, F) / F(np.linalg.norm(v))
WIN = norm((-0.62, 0.50, 0.60))  # towards the window
UPW = norm(np.array((0, 1, 0), F) - WIN * WIN[1])
RTW = np.cross(UPW, WIN)
smooth = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


# ------------------------------------------------------------------ shapes
def box(p, c, b, r):
    q = np.abs(p - np.asarray(c, F)) - (np.asarray(b, F) - F(r))
    return np.sqrt((np.maximum(q, 0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0) - F(r)


def capsule(p, a, b, r0, r1=None):
    a, b = np.asarray(a, F), np.asarray(b, F)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    r = F(r0) if r1 is None else F(r0) + F(r1 - r0) * h
    return np.sqrt(((pa - h[..., None] * ba) ** 2).sum(-1)) - r


def lathe(p, line, thick, c=(0, 0, 0)):
    """A bent sheet of the given half thickness, turned about the upright axis."""
    q = p - np.asarray(c, F)
    x, y = np.hypot(q[..., 0], q[..., 2]), q[..., 1]
    d = np.full(x.shape, 1e9, F)
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        ex, ey = F(x1 - x0), F(y1 - y0)
        h = np.clip(((x - F(x0)) * ex + (y - F(y0)) * ey) / (ex * ex + ey * ey + 1e-9), 0, 1)
        d = np.minimum(d, (x - F(x0) - h * ex) ** 2 + (y - F(y0) - h * ey) ** 2)
    return np.sqrt(d) - F(thick)


def solid(p, line, r, c=(0, 0, 0)):
    """A turned solid: ``line`` is half of its outline, from the axis back to the axis."""
    q = p - np.asarray(c, F)
    x, y = np.hypot(q[..., 0], q[..., 2]), q[..., 1]
    d, inside = np.full(x.shape, 1e9, F), np.zeros(x.shape, bool)
    pts = list(line)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        ex, ey = F(x1 - x0), F(y1 - y0)
        h = np.clip(((x - F(x0)) * ex + (y - F(y0)) * ey) / (ex * ex + ey * ey + 1e-9), 0, 1)
        if not (abs(x0) < 1e-6 and abs(x1) < 1e-6):
            d = np.minimum(d, (x - F(x0) - h * ex) ** 2 + (y - F(y0) - h * ey) ** 2)
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < ex * (y - F(y0)) / ey + F(x0))
    return np.sqrt(d) * np.where(inside, -1, 1) - F(r)


def arc(p, c, R, a0, a1, r, squash=1.0):
    """A bent rod in the plane of the picture."""
    q = p - np.asarray(c, F)
    a = np.arctan2(q[..., 1], q[..., 0])
    m = F((a0 + a1) / 2)
    a = np.clip((a - m + np.pi) % (2 * np.pi) - np.pi, F((a0 - a1) / 2), F((a1 - a0) / 2)) + m
    return np.sqrt(
        (q[..., 0] - R * np.cos(a)) ** 2
        + (q[..., 1] - R * np.sin(a)) ** 2
        + (q[..., 2] * F(squash)) ** 2
    ) - F(r)


# ------------------------------------------------------------------ light
def room(r, rough):
    """What a ray that leaves the thing meets: pale walls, a dark floor, one tall window with a cross."""
    y = r[..., 1]
    k = F(0.05 + 0.5 * rough)
    w = 0.02 + 0.5 * rough
    sky = np.interp(
        y,
        [-1, -0.45, -0.10 - w, -0.10 + w, 0.30, 0.62 - w, 0.62 + w, 1],
        [0.030, 0.055, 0.115, 0.40, 0.46, 0.36, 0.66, 0.74],
    ).astype(F)
    c = sky[..., None] * np.array([1.0, 0.955, 0.93], F)
    c *= (1 - 0.35 * smooth((r[..., 0] + 0.1) / 0.9))[..., None]
    f = r @ WIN
    a, b = (r @ RTW) / np.maximum(f, 0.05), (r @ UPW) / np.maximum(f, 0.05)
    edge = lambda v, w: smooth((w - np.abs(v)) / k / 2 + 0.5)
    pane = edge(a, 0.40) * edge(b, 0.58) * (f > 0.05)
    bars = 1 - (1 - min(1.0, 0.05 / k * 1.0) * 0.0) * np.maximum(
        np.exp(-((a / (0.028 + k * 0.6)) ** 2)), np.exp(-(((b - 0.10) / (0.028 + k * 0.6)) ** 2))
    ) * (0.92 / (1 + 6 * rough))
    c += (4.6 / (1 + 1.6 * rough) * pane * bars)[..., None] * np.array([0.90, 0.97, 1.08], F)
    side = (
        smooth((r[..., 0] - 0.30) / (0.06 + rough))
        * smooth((0.62 - r[..., 0]) / (0.06 + rough))
        * (np.abs(y - 0.12) < 0.22 + rough)
        * (r[..., 2] > 0)
    )
    c *= (1 - 0.62 * side)[..., None]
    door = np.exp(-((((r[..., 0] - 0.80) / 0.13) ** 2 + ((y - 0.10) / 0.42) ** 2) ** 2)) * (
        r[..., 2] > -0.4
    )
    return c + (0.75 * door)[..., None] * np.array([1.15, 0.92, 0.72], F)


# ------------------------------------------------------------------ marching
def view(pitch=0.0, yaw=0.0):
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    right = np.array([cy, 0, -sy])
    fwd = -np.array([sy * cp, sp, cy * cp])
    up = np.cross(right, fwd)
    return right.astype(F), up.astype(F), fwd.astype(F)


def shoot(
    parts,
    size,
    span,
    pitch=0.0,
    yaw=0.0,
    centre=(0, 0, 0),
    aa=2,
    steps=90,
    reach=6.0,
    near=3.0,
    eps=2e-3,
    turn=0.0,
    paints=None,
):
    """Premultiplied RGBA picture of ``parts``: (distance, material) pairs."""
    w_, h_ = (size, size) if np.isscalar(size) else size
    nx, ny = w_ * aa, h_ * aa
    g = lambda m: (np.arange(m) + 0.5) / m * 2 - 1
    u, v = np.meshgrid(g(nx) * span, -g(ny) * span * h_ / w_)
    ct, st = np.cos(turn), np.sin(turn)
    right, up, fwd = view(pitch, yaw)
    o = np.asarray(centre, F) + (u[..., None] * right + v[..., None] * up).astype(F) - F(near) * fwd
    P = o.reshape(-1, 3)
    dist = lambda q: np.min([d(q) for d, _ in parts], 0)
    t = np.zeros(len(P), F)
    live = np.arange(len(P))
    hit = np.zeros(len(P), bool)
    for _ in range(steps):
        d = dist(P[live] + t[live, None] * fwd)
        t[live] += 0.92 * d
        done = d < eps
        hit[live[done]] = True
        live = live[~done & (t[live] < reach)]
        if not len(live):
            break
    at = np.flatnonzero(hit)
    p = P[at] + t[at, None] * fwd
    h = F(1.5e-3)
    e = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], F)
    nn = sum(k * dist(p + h * k)[:, None] for k in e)
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9
    which = np.argmin([d(p) for d, _ in parts], 0)
    # the light can be turned, so that a thing drawn at a slant still faces the same window
    spin = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]], F)
    turned = lambda q: q @ spin.T
    sun = WIN @ spin
    q = p + nn * F(6e-3)
    ao = np.ones(len(p), F)
    for i in range(1, 5):
        s = F(0.045 * i * i)
        ao -= np.clip(s - dist(p + nn * s), 0, None) / s * F(0.34 / i)
    ao = np.clip(ao, 0.08, 1)
    sh, s = np.ones(len(p), F), np.full(len(p), 0.02, F)
    for _ in range(22):
        d = dist(q + s[:, None] * sun)
        sh = np.minimum(sh, 0.5 + 0.5 * d / (0.16 * s))
        s += np.clip(d, 0.02, 0.22)
    sh = smooth(np.clip(sh, 0, 1))
    rgb, dye = np.zeros((len(p), 3), F), np.zeros((len(p), 3), F)
    for k, (_, mat) in enumerate(parts):
        w = np.flatnonzero(which == k)
        if not len(w):
            continue
        m = mat(p[w], nn[w])
        N, alb = m.get("n", nn[w]), m["albedo"]
        cosv = np.clip(-(N @ fwd), 0, 1)
        r = fwd + 2 * cosv[:, None] * N
        tN, tr = turned(N), turned(r)
        rough, metal = m.get("rough", 0.1), m.get("metal", 0.0)
        f0 = np.asarray(m.get("f0", 0.045), F)
        fres = f0 + (1 - f0) * ((1 - cosv) ** 5 * (1 - 0.7 * min(1, rough * 2)))[:, None]
        up_ = 0.5 + 0.5 * tN[:, 1]
        lam = np.clip(tN @ WIN * 0.88 + 0.12, 0, 1)
        E = (
            (0.13 + 0.30 * up_)[:, None] * np.array([1.0, 0.95, 0.92], F) * ao[w, None]
            + (1.02 * lam * sh[w])[:, None] * np.array([0.93, 0.98, 1.06], F)
            + (0.13 * np.clip(tN[:, 0], 0, 1) * ao[w])[:, None] * np.array([1.2, 0.9, 0.7], F)
        )
        spec = room(tr, rough) * (0.25 + 0.75 * ao[w])[:, None]
        # its own body hides part of the window from a mirror too
        body = alb * E * (1 - metal) * (1 - fres)
        rgb[w] = spec * fres * m.get("spec", 1.0) + m.get("glow", 0)
        (dye if m.get("dyed") else rgb)[w] += body
    pics = []
    for c in [None] if paints is None else paints:
        out = np.zeros((nx * ny, 4), F)
        light = rgb + dye * (1 if c is None else np.asarray(c, F))
        out[at, :3] = np.clip(1 - np.exp(-1.30 * light), 0, 1) ** (1 / 2.2)
        out[at, 3] = 1
        pics.append(out.reshape(h_, aa, w_, aa, 4).mean((1, 3)))
    return pics[0] if paints is None else pics


# ------------------------------------------------------------------ materials
def grain(seed, n=256, s=1.0):
    g = gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), s, mode="wrap").astype(F)
    return g / g.std()


def speck(g, a, b, k):
    n = len(g)
    return map_coordinates(g, [(a * k) % n, (b * k) % n], order=1, mode="wrap")


def plain(colour, **kw):
    c = np.asarray(colour, F)
    return lambda p, n: dict(albedo=np.broadcast_to(c, p.shape), **kw)


CHROME = dict(albedo=(0.0, 0.0, 0.0), metal=1.0, f0=(0.78, 0.80, 0.83), rough=0.05)
G1, G2, G3 = grain(1, 256, 1.2), grain(2, 256, 4), grain(3, 256, 0.7)


def project(points, size, span, pitch=0.0, yaw=0.0):
    """Where points of the thing land in its picture: column, row."""
    right, up, _ = view(pitch, yaw)
    q = np.asarray(points, F)
    return np.stack([(q @ right / span + 1) / 2 * size, (1 - q @ up / span) / 2 * size], -1)


def ball():
    def steel(p, n):
        s = 1 + 0.03 * speck(G2, p[:, 0], p[:, 1], 60)
        return dict(
            albedo=np.zeros_like(p),
            metal=1.0,
            f0=np.array([0.74, 0.755, 0.78], F) * s[:, None],
            rough=0.03,
        )

    return [
        (lambda p: np.sqrt((p * p).sum(-1)) - F(0.80), steel),
        (
            lambda p: np.minimum(
                capsule(p, (0, 0.78, 0), (0, 0.90, 0), 0.10),
                arc(p, (0, 0.98, 0), 0.075, -np.pi, np.pi, 0.028),
            ),
            plain(**{"colour": (0, 0, 0)}, metal=1.0, f0=(0.6, 0.62, 0.66), rough=0.12),
        ),
    ]


def cup():
    a = np.linspace(0, 1, 15)
    wall = [(0.0, -0.60), (0.20, -0.60)] + [
        (0.30 + 0.33 * np.sin(1.5708 * q**0.62) ** 0.9, -0.585 + 1.03 * q**1.25) for q in a
    ]
    china = plain((0.80, 0.785, 0.745), f0=0.05, rough=0.03)

    def coffee(p, n):
        r = np.hypot(p[:, 0], p[:, 2])
        rim = smooth((r - 0.47) / 0.10)
        froth = np.clip(0.5 + 0.8 * speck(G2, p[:, 0], p[:, 2], 90), 0, 1) * smooth(
            (r - 0.36) / 0.2
        )
        return dict(
            albedo=np.array([0.030, 0.011, 0.004], F)
            + (0.22 * rim + 0.10 * froth)[:, None] * np.array([0.62, 0.33, 0.13], F),
            f0=0.022,
            rough=0.02,
        )

    return [
        (lambda p: lathe(p, wall, 0.028), china),
        (
            lambda p: np.maximum(
                np.hypot(p[..., 0], p[..., 2]) - F(0.605), np.abs(p[..., 1] - F(0.27)) - F(0.01)
            ),
            coffee,
        ),
        (
            lambda p: np.maximum(
                arc(p, (0.60, 0.0, 0), 0.255, -2.45, 1.95, 0.050, 0.62),
                F(0.585)
                - np.hypot(p[..., 0], p[..., 2])
                + F(0.10) * (p[..., 1] - F(0.25)) * (p[..., 1] < 0.25),
            ),
            china,
        ),
    ]


def ashtray():
    side = [
        (0.0, -0.30),
        (0.62, -0.30),
        (0.74, -0.20),
        (0.80, 0.10),
        (0.78, 0.17),
        (0.68, 0.17),
        (0.63, 0.08),
        (0.58, -0.12),
        (0.0, -0.14),
    ]

    def dish(p):
        d = solid(p, side, 0.022)
        for k in range(3):  # rests for the cigarettes
            c = np.array([np.cos(0.5 + 2.094 * k), 0, np.sin(0.5 + 2.094 * k)], F)
            q = p - np.array([0, 0.19, 0], F)
            along = q @ c
            off = np.sqrt(np.maximum((q * q).sum(-1) - along * along, 0))
            d = np.maximum(d, np.where(along > 0, F(0.085) - off, -9))
        return d

    def amber(p, n):
        # thick brown glass: thin places glow, facets are dark
        thin = np.clip(
            0.30
            + 0.9 * np.abs(n[:, 1])
            + 0.35 * np.sin(p[:, 0] * 9 + p[:, 2] * 5) * (1 - np.abs(n[:, 1])),
            0,
            1.4,
        )
        c = np.array([0.085, 0.026, 0.005], F) * (0.4 + 0.8 * thin)[:, None]
        r_, th = np.hypot(p[:, 0], p[:, 2]), np.arctan2(p[:, 2], p[:, 0])
        caustic = (
            np.clip(
                0.42
                + 0.55 * speck(G2, th * 0.55, p[:, 1] * 0.5 + r_ * 0.4, 60)
                + 0.25 * speck(G1, th, r_, 45),
                0,
                2.2,
            )
            * (0.35 + 0.65 * smooth((r_ - 0.45) / 0.3))
            * (0.55 + 0.45 * np.clip(-p[:, 0] * 0.6 + p[:, 2] * 0.5 + 0.5, 0, 1.4))
        )
        near = (
            0.42
            - np.hypot(p[:, 0] + 0.10, 1.25 * (p[:, 2] - 0.05))
            + 0.075 * speck(G2, p[:, 0], p[:, 2], 40)
            + 0.03 * speck(G1, p[:, 0], p[:, 2], 80)
        )
        ash = np.clip(
            smooth(near / 0.17) * (0.86 + 0.16 * speck(G1, p[:, 0], p[:, 2], 120))
            + (speck(G1, p[:, 0], p[:, 2], 110) > 2.1) * 0.8 * (near > -0.18),
            0,
            1,
        ) * (n[:, 1] > 0.7)
        c = (
            c
            + (
                np.array([0.30, 0.292, 0.285], F)
                * np.clip(
                    0.72
                    + 0.20 * speck(G3, p[:, 0], p[:, 2], 190)
                    + 0.20 * speck(G2, p[:, 0], p[:, 2], 95),
                    0.15,
                    1.5,
                )[:, None]
                - c
            )
            * ash[:, None]
        )
        return dict(
            albedo=c,
            f0=0.065 * (1 - 0.95 * ash[:, None]),
            rough=0.02,
            spec=1.25,
            glow=(np.array([0.235, 0.066, 0.009], F) * (caustic * (1 - ash))[:, None]),
        )

    a, b = np.array((-0.16, -0.015, 0.02)), np.array((0.86, 0.255, 0.42))
    ax = norm(b - a)

    def paper(p, n):
        s = (p - a.astype(F)) @ ax
        tex = 1 + 0.03 * speck(G3, s, p[:, 1], 400)
        c = np.array([0.80, 0.785, 0.75], F) * tex[:, None]
        tip = smooth((s - 0.76) / 0.012)[:, None]
        c = (
            c
            + (
                np.array([0.62, 0.33, 0.10], F) * (1 + 0.10 * speck(G1, s, p[:, 2], 260))[:, None]
                - c
            )
            * tip
        )
        burnt = smooth((0.20 + 0.018 * speck(G2, p[:, 1], p[:, 2], 300) - s) / 0.02)[:, None]
        c = (
            c
            + (
                np.array([0.30, 0.29, 0.285], F)
                * (0.75 + 0.42 * speck(G1, s, p[:, 1], 420))[:, None]
                - c
            )
            * burnt
        )
        line = np.exp(-(((s - 0.212) / 0.012) ** 2))[:, None]
        glow = (
            line
            * np.array([1.5, 0.36, 0.05], F)
            * np.clip(0.8 + 0.6 * speck(G1, p[:, 1], p[:, 2], 300), 0, 2)[:, None]
        )
        return dict(albedo=c * (1 - 0.7 * line), f0=0.03, rough=0.6, glow=glow)

    def rod(p):
        s = (p - a.astype(F)) @ ax
        off = np.sqrt(np.maximum(((p - a.astype(F)) ** 2).sum(-1) - s * s, 0))
        long = F(np.linalg.norm(b - a))
        bumps = F(0.006) * np.sin(s * 95) * (s < 0.2) * np.sin(p[..., 1] * 120)
        return np.maximum(off - F(0.060) - bumps, np.abs(s - long / 2) - long / 2)

    return [(dish, amber), (rod, paper)]


def microphone():
    body = [
        (0, -0.98),
        (0.105, -0.98),
        (0.125, -0.95),
        (0.155, -0.2),
        (0.215, 0.14),
        (0.235, 0.20),
        (0, 0.20),
    ]

    def black(p, n):
        s = 0.030 + 0.006 * speck(G1, p[:, 1], np.arctan2(p[:, 0], p[:, 2]), 180)
        return dict(albedo=np.repeat(s[:, None], 3, 1), f0=0.045, rough=0.34)

    def mesh(p, n):
        # woven wire: two families of threads round the ball
        q = p - np.array([0, 0.52, 0], F)
        lon = np.arctan2(q[:, 0], q[:, 2]) * 17
        lat = q[:, 1] / 0.36 * 15
        a, b = lon + lat, lon - lat
        ha, hb = np.abs(np.sin(a * 1.5708)), np.abs(np.sin(b * 1.5708))
        wire = np.maximum(ha, hb)
        hole = smooth((0.80 - wire) / 0.30)
        t1 = np.stack(
            [
                np.cos(np.arctan2(q[:, 0], q[:, 2])),
                np.zeros(len(q)),
                -np.sin(np.arctan2(q[:, 0], q[:, 2])),
            ],
            -1,
        ).astype(F)
        up = np.cross(n, t1)
        ga, gb = np.cos(a * 1.5708) * np.sign(np.sin(a * 1.5708)) * (ha >= hb), np.cos(
            b * 1.5708
        ) * np.sign(np.sin(b * 1.5708)) * (hb > ha)
        N = n + 0.75 * ((ga + gb)[:, None] * t1 + (ga - gb)[:, None] * up)
        N = (N / np.linalg.norm(N, axis=-1, keepdims=True)).astype(F)
        lit = (1 - 0.93 * hole)[:, None]
        return dict(
            albedo=np.full_like(p, 0.02),
            n=N,
            metal=0.0,
            f0=np.array([0.50, 0.51, 0.53], F) * lit,
            rough=0.22,
            spec=lit,
        )

    ring = plain((0, 0, 0), metal=1.0, f0=(0.66, 0.68, 0.71), rough=0.10)
    return [
        (lambda p: solid(p, body, 0.012), black),
        (
            lambda p: np.sqrt(
                ((p - np.array([0, 0.52, 0], F)) * np.array([1, 0.94, 1], F)) ** 2 @ np.ones(3, F)
            )
            - F(0.36),
            mesh,
        ),
        (lambda p: lathe(p, [(0.255, 0.205), (0.262, 0.275)], 0.022), ring),
        (lambda p: lathe(p, [(0.355, 0.50), (0.355, 0.545)], 0.016), ring),
        (
            lambda p: box(p, (0, -0.22, 0.165), (0.030, 0.085, 0.03), 0.014),
            plain((0.05, 0.05, 0.055), f0=0.05, rough=0.2),
        ),
    ]


def round_rect(p, c, b, r):
    """Signed distance to a rounded rectangle in the plane of the picture."""
    qx, qy = np.abs(p[..., 0] - F(c[0])) - F(b[0] - r), np.abs(p[..., 1] - F(c[1])) - F(b[1] - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - F(r)


SET = 0.685, 0.583  # half width and half height of the case; the sprite spans 1.0 each way
GLASS = (-0.120, 0.0), (0.500, 0.500)


def television():
    """A portable set of the sixties: glossy shell, chrome round the screen, two knobs, a grille."""
    kn = ((0.541, 0.360), (0.541, 0.150))
    slot = lambda p: np.maximum(
        np.abs(p[..., 0] - F(0.541)) - F(0.076),
        np.abs((p[..., 1] + F(0.222) + F(0.0175)) % F(0.035) - F(0.0175)) - F(0.0085),
    ) + 9 * (np.abs(p[..., 1] + F(0.222)) > 0.206)

    def shell(p):
        d = box(p, (0, 0, -0.30), (SET[0], SET[1], 0.30), 0.075)
        d = np.maximum(d, -box(p, (0, 0, 0.04), (SET[0] - 0.040, SET[1] - 0.040, 0.075), 0.045))
        hole = np.maximum(round_rect(p, *GLASS, 0.155), F(-0.16) - p[..., 2])
        d = np.maximum(d, -hole)
        return np.maximum(d, -np.maximum(slot(p), F(-0.10) - p[..., 2]))

    def gloss(p, n):
        wear = 1 + 0.035 * speck(G2, p[:, 0], p[:, 1], 55) + 0.02 * speck(G3, p[:, 0], p[:, 1], 260)
        dark = np.where((p[:, 2] < -0.055) & (n[:, 2] > 0.5) & (p[:, 2] > -0.12), 0.10, 1.0)
        dust = (speck(G1, p[:, 0], p[:, 1], 210) > 3.1) * 0.10
        smear = 0.05 + 0.05 * np.clip(speck(G2, p[:, 0], p[:, 1], 16), 0, 2)
        return dict(
            albedo=(np.ones(3, F) * (wear * dark + dust)[:, None]),
            dyed=True,
            f0=0.052,
            rough=float(np.mean(smear)),
            spec=np.where(dark < 1, 0.1, 1.0)[:, None],
        )

    def ring(z, r, grow):
        return lambda p: np.hypot(
            round_rect(p, GLASS[0], (GLASS[1][0] + grow, GLASS[1][1] + grow), 0.155 + grow),
            p[..., 2] - F(z),
        ) - F(r)

    def knob(p):
        d = np.full(p.shape[:-1], 9, F)
        for x, y in kn:
            q0, q1 = p[..., 0] - F(x), p[..., 1] - F(y)
            rr = np.hypot(q0, q1)
            a = np.arctan2(q1, q0)
            side = rr - F(0.074) - F(0.0016) * np.cos(44 * a)
            d = np.minimum(
                d,
                np.hypot(
                    np.maximum(side + 0.012, 0),
                    np.maximum(np.abs(p[..., 2] - F(0.005)) - F(0.043), 0),
                )
                + np.minimum(np.maximum(side + 0.012, np.abs(p[..., 2] - F(0.005)) - F(0.043)), 0)
                - F(0.012),
            )
        return d

    def turned_metal(p, n):
        c = np.array(kn, F)
        i = (np.abs(p[:, 1] - c[1, 1]) < 0.1).astype(int)
        q = p[:, :2] - c[i]
        rr, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
        face = n[:, 2] > 0.9
        tone = (
            0.44
            + 0.46 * np.cos(2 * a - 1.7) ** 2 * (0.8 + 0.2 * speck(G3, a * 40, rr * 0 + 3, 1))
            + 0.05 * speck(G3, rr * 900, a * 0 + 5, 1)
        )
        tone = np.where(face, tone, 0.62)
        tone = tone * (1 - 0.35 * np.exp(-(((rr - 0.052) / 0.0025) ** 2)))
        t = np.array([2.2, 2.75])[i]
        along, off = q[:, 0] * np.cos(t) + q[:, 1] * np.sin(t), -q[:, 0] * np.sin(t) + q[
            :, 1
        ] * np.cos(t)
        mark = face * smooth((0.005 - np.abs(off)) / 0.003) * (along > 0.014) * (along < 0.047)
        tone = tone * (1 - 0.92 * mark)
        return dict(
            albedo=np.repeat((0.42 * tone * face)[:, None], 3, 1),
            metal=np.where(face, 0.0, 1.0)[:, None] * 1.0,
            f0=np.where(face, 0.10, 0.70)[:, None] * tone[:, None] * np.ones(3, F),
            rough=0.10,
        )

    chrome = lambda p, n: dict(
        albedo=np.zeros_like(p), metal=1.0, f0=np.array([0.80, 0.82, 0.85], F), rough=0.03
    )
    black = plain((0.012, 0.012, 0.013), f0=0.04, rough=0.25)
    feet = lambda p: np.minimum(
        capsule(p, (-0.50, -0.56, -0.18), (-0.515, -0.665, -0.18), 0.038, 0.026),
        capsule(p, (0.50, -0.56, -0.18), (0.515, -0.665, -0.18), 0.038, 0.026),
    )
    rods = lambda p: np.minimum.reduce(
        [
            capsule(p, (-0.20, 0.58, -0.25), (-0.60, 0.95, -0.30), 0.0085, 0.006),
            capsule(p, (-0.12, 0.58, -0.25), (0.26, 0.95, -0.30), 0.0085, 0.006),
            np.sqrt(((p - np.array([-0.60, 0.95, -0.30], F)) ** 2).sum(-1)) - F(0.018),
            np.sqrt(((p - np.array([0.26, 0.95, -0.30], F)) ** 2).sum(-1)) - F(0.018),
        ]
    )
    base = lambda p: np.sqrt(
        (((p - np.array([-0.16, 0.565, -0.25], F)) / np.array([1.9, 1, 1], F)) ** 2).sum(-1)
    ) - F(0.055)
    tube = lambda p: np.maximum(
        round_rect(p, *GLASS, 0.155) - F(0.004), np.abs(p[..., 2] + F(0.13)) - F(0.03)
    )
    return [
        (shell, gloss),
        (ring(-0.040, 0.017, 0.012), chrome),
        (ring(-0.062, 0.020, -0.018), black),
        (knob, turned_metal),
        (feet, black),
        (rods, chrome),
        (base, black),
        (tube, plain((0.004, 0.004, 0.005), f0=0.03, rough=0.05)),
    ]


def coil(length, R=0.085, wire=0.0185, n=11, lean=0.0):
    """A steel spring lying along x: the spiral narrows into a straight end on both sides."""
    e = F(0.045)

    def d(p):
        x = p[..., 0]
        u = np.clip((x + length / 2 - e) / (length - 2 * e), 0, 1)
        rim = R * smooth(np.minimum(u, 1 - u) * n / 0.9)
        th = 2 * np.pi * n * u
        a = np.arctan2(p[..., 2], p[..., 1])
        rho = np.hypot(p[..., 1], p[..., 2])
        off = (a - th + np.pi) % (2 * np.pi) - np.pi
        pitch = (length - 2 * e) / n
        dx = off / (2 * np.pi) * pitch
        k = 2 * np.pi * rim / np.sqrt((2 * np.pi * rim) ** 2 + pitch**2)
        turns = np.hypot(rho - rim, dx * k)
        turns = np.where((x < -length / 2 + e) | (x > length / 2 - e), 9, turns)
        ends = np.minimum(
            capsule(p, (-length / 2, 0, 0), (-length / 2 + e, 0, 0), 0),
            capsule(p, (length / 2 - e, 0, 0), (length / 2, 0, 0), 0),
        )
        return (np.minimum(turns, ends) - F(wire)) * F(0.80)

    def steel(p, n_):
        s = 1 + 0.05 * speck(G1, p[:, 0], p[:, 1], 120)
        return dict(
            albedo=np.zeros_like(p),
            metal=1.0,
            f0=np.array([0.66, 0.68, 0.71], F) * s[:, None],
            rough=0.09,
        )

    return [(d, steel)]
