"""Entropy as a pinball machine: red balls on the left, blue on the right, then the gate
opens. The counter shows the true S = k log W of the table: it climbs, with small steps back."""

import numpy as np
from scipy.special import gammaln

from artists import (
    K,
    SNOW,
    Sheet,
    bobs,
    helix,
    oval,
    springs,
    zigzag,
    _blur,
    _byte,
)
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

RED, BLUE, GOLD, NIGHT, MINT = (
    col(c) for c in ("#f0403a", "#3a8cf0", "#ffc63a", "#1b1440", "#3ad0b0")
)
X0, X1, Y0, Y1, OPEN = 62, 1018, 62, 640, 1.4
R = 15.0


def motion(rng):
    s, k = Scene(g=1.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.seed = int(rng.integers(1 << 30))
    s.bumpers = []
    for x, y in ((-3.1, -0.9), (-1.7, -3.0), (1.7, -3.0), (3.1, -0.9), (0.0, -1.5)):
        q = s.node((x, y), 0.4, 0.5)
        _home(s, q, 9, 2.0)
        s.vel[q] = rng.normal(0, 3.2, 2)
        s.bumpers.append(q)
    for a, b in ((0, 1), (1, 4), (4, 2), (2, 3), (0, 4), (4, 3)):
        s.edge(s.bumpers[a], s.bumpers[b], 9 * k, "coil")
    s.hero = s.node((0, 3.0), 0.4, 2.4)
    _home(s, s.hero, 24)
    s.vel[s.hero] = (rng.uniform(1.0, 1.6), 0.2)
    for x in (-4.0, 4.0):  # lamps of the back box
        top = s.node((x, 5.2), 0.1)
        s.drive[top] = _sway(rng, 0.15, 0.1, 0.3, 0.6)
        s.bob(top, rng, 0.75, 2.5)
        s.edge(top, s.hero, 4, "coil")
    return s


def _entropy(P, kind):
    """log of the number of ways to deal the balls into the cells as they lie."""
    i = np.clip(((P.real - X0) / (X1 - X0) * 6).astype(int), 0, 5) + 6 * np.clip(
        ((P.imag - Y0) / (Y1 - Y0) * 3).astype(int), 0, 2
    )
    total = 0.0
    for c in (0, 1):
        n = np.bincount(i[kind == c], minlength=18)
        total += gammaln(n.sum() + 1) - gammaln(n + 1).sum()
    return total


def ground(st):
    s, r, n = st.s, np.random.default_rng(st.s.seed), 24
    x, y = np.meshgrid(np.linspace(110, 480, 6), np.linspace(110, 590, 4))
    left = (x + 1j * y).ravel()[:n]
    P = np.concatenate([left, W - left.conj()])
    V = r.normal(0, 260, 2 * n) + 1j * r.normal(0, 260, 2 * n)
    kind = np.repeat([0, 1], n)
    B = st.Z(st.node[s.bumpers])
    st.balls, st.hits, st.S, sub = [], np.zeros((len(s.bumpers), st.T)), [], 6
    for f in range(st.T):
        st.balls.append(P.copy())
        st.S.append(_entropy(P, kind))
        for q in range(sub):
            P = P + V / 24 / sub
            for lo, hi, part in ((X0 + R, X1 - R, 0), (Y0 + R, Y1 - R, 1)):
                v = P.real if part == 0 else P.imag
                w = V.real if part == 0 else V.imag
                flip = ((v < lo) & (w < 0)) | ((v > hi) & (w > 0))
                V = np.where(flip, -V.conj() if part == 0 else V.conj(), V)
            if f / 24 < OPEN:  # the gate is still shut
                side = np.where(kind == 0, -1, 1)
                bad = ((P.real - 540) * side < R + 5) & (V.real * side < 0)
                V = np.where(bad, -V.conj(), V)
            D = P[:, None] - P[None]  # balls against balls
            far = abs(D) + np.eye(len(P)) * 1e9
            for i, j in zip(*np.nonzero(np.triu(far < 2 * R))):
                e = D[i, j] / far[i, j]
                u = ((V[i] - V[j]) * np.conj(e)).real
                if u < 0:
                    V[i] -= u * e
                    V[j] += u * e
            for m in range(len(s.bumpers)):  # bumpers give and take
                d = P - B[m, f]
                a = abs(d)
                e = d / (a + 1e-6)
                move = (B[m, min(f + 1, st.T - 1)] - B[m, f]) * 24 * 0.35
                u = ((V - move) * np.conj(e)).real
                hit = (a < R + 50) & (u < 0)
                V = np.where(hit, V - 2 * u * e, V)
                P = np.where(a < R + 50, B[m, f] + e * (R + 50), P)
                if hit.any():
                    st.hits[m, f] = 1
        V *= 260 * np.sqrt(2) / np.sqrt(np.mean(abs(V) ** 2))
    st.kind, st.S = kind, np.array(st.S)
    im = np.stack([NIGHT * (1.15 - 0.35 * v) for v in np.linspace(0, 1, W)])[:, None] * np.ones(
        (1, W, 1)
    )
    sh = Sheet(_byte(im))
    c = 540 + 350j
    for k in range(24):  # the painted table
        a, b = np.pi * k / 12, np.pi * (k + 0.5) / 12
        sh.fill([c, c + 900 * np.exp(1j * a), c + 900 * np.exp(1j * b)], col("#4a2a8a"), 0.35)
    for q, v in (((X0, Y0, 540, Y1), RED), ((540, Y0, X1, Y1), BLUE)):
        sh.fill([q[0] + 1j * q[1], q[2] + 1j * q[1], q[2] + 1j * q[3], q[0] + 1j * q[3]], v, 0.22)
    r = np.random.default_rng(1)
    for _ in range(26):
        q = r.uniform(90, 990) + 1j * r.uniform(90, 610)
        a = np.arange(10) * np.pi / 5
        sh.fill(
            q + r.uniform(8, 17) * np.where(np.arange(10) % 2, 0.45, 1) * np.exp(1j * a), GOLD, 0.28
        )
    sh.fill([0 + 668j, W + 668j, W + W * 1j, 0 + W * 1j], col("#7a1f4a"))
    for k in range(18):
        a, b = np.pi * k / 9, np.pi * (k + 0.5) / 9
        P0 = 540 + 840j
        fan = np.array([P0, P0 + 700 * np.exp(1j * a), P0 + 700 * np.exp(1j * b)])
        sh.fill(fan.real + 1j * np.maximum(fan.imag, 668), GOLD, 0.30)
    rail = [
        X0 - 16 + 1j * (Y0 - 16),
        X1 + 16 + 1j * (Y0 - 16),
        X1 + 16 + 1j * (Y1 + 16),
        X0 - 16 + 1j * (Y1 + 16),
        X0 - 16 + 1j * (Y0 - 16),
    ]
    sh.line(rail, 24, col("#2a1a10"))
    sh.line(rail, 15, col("#c8782c"))
    sh.line(rail, 4, GOLD)
    return sh.image


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 10, 13), 8, K)
        sh.line(helix(a, b, 10, 13), 4.5, col("#d8dce8"))
    for k in range(34):  # bulbs chase each other round the table
        u = k / 34
        side = u * 4
        q = [
            X0 - 16 + (X1 - X0 + 32) * (side % 1) + 1j * (Y0 - 16),
            X1 + 16 + 1j * (Y0 - 16 + (Y1 - Y0 + 32) * (side % 1)),
            X1 + 16 - (X1 - X0 + 32) * (side % 1) + 1j * (Y1 + 16),
            X0 - 16 + 1j * (Y1 + 16 - (Y1 - Y0 + 32) * (side % 1)),
        ][int(side)]
        on = (k + int(7 * t)) % 3 == 0
        sh.dot(q, 9, SNOW if on else GOLD * 0.55, 1, 1, 0, K, 2)
    gate = np.clip((t - OPEN) / 0.35, 0, 1)  # it folds up on its own spring
    y = Y0 + (Y1 - Y0) * gate
    if gate < 1:
        sh.line(zigzag(540 + 1j * y, 540 + 1j * Y1, 22, 13), 9, K)
        sh.line(zigzag(540 + 1j * y, 540 + 1j * Y1, 22, 13), 5, GOLD)
    for m, q in enumerate(s.bumpers):
        hot = max(
            (np.exp(-(f - g) / 3.0) for g in range(max(0, f - 9), f + 1) if st.hits[m, g]),
            default=0,
        )
        p, v = z[q], (MINT, GOLD, MINT, GOLD, col("#ff6ab0"))[m]
        sh.glow(oval(p, 78, 78), v, 22, 0.75 * hot)
        sh.dot(p, 50 + 5 * hot, K)
        sh.dot(p, 46 + 5 * hot, SNOW)
        sh.dot(p, 37 + 5 * hot, v + (1 - v) * 0.6 * hot, 1, 1, 0, K, 3)
        sh.text(("S", "=", "log", "W", "k")[m], p - 11j, 26, K, 1, 0, "DejaVu Serif")
    P, old = st.balls[f], st.balls[max(0, f - 2)]
    for p, q, kind in zip(P, old, st.kind):
        v = (RED, BLUE)[kind]
        sh.line([q, p], 13, v, 0.4)
        sh.dot(p, R, v, 1, 1, 0, K, 2.5)
        sh.dot(p - 5 + 5j, 4.5, SNOW, 0.9)
    c = z[s.hero]  # the back box
    sh.dot(c + 6j, 176, NIGHT, 1, 1, 0, GOLD, 9)
    for a in np.arange(28) * np.pi / 14:
        on = (int(a * 14 / np.pi) + int(6 * t)) % 2
        sh.dot(c + 6j + 176 * np.exp(1j * a), 8, SNOW if on else RED, 1, 1, 0, K, 2)
    _sit(sh, st, c, 118, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), False)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, GOLD)
        sh.dot(joints[1], 9, SNOW)
        a = np.angle(up) + np.arange(10) * np.pi / 5
        star = joints[-1] + 42 * np.where(np.arange(10) % 2, 0.48, 1) * np.exp(1j * a)
        sh.glow(star, GOLD, 16, 0.6)
        sh.fill(star, GOLD, 1, K, 4)
    lit = col("#ff7a2c")
    now, best = st.S[f], st.S[: f + 1].max()
    for q, text, n in ((205 + 748j, "S / k", now), (875 + 748j, "RECORD", best)):
        box = [q + v for v in (-128 - 52j, 128 - 52j, 128 + 58j, -128 + 58j)]
        sh.fill(box, col("#170a0a"), 1, GOLD, 5)
        sh.text(f"{n:05.1f}", q - 36j, 62, lit, 1, 0, "DejaVu Sans Mono")
        sh.text(text, q + 30j, 21, GOLD)


def finish():
    def go(im):
        v = im.astype(np.float32) / 255
        hot = np.clip(v.max(-1) - 0.92, 0, 1)[..., None] * v * 5
        soft = np.stack([_blur(hot[..., i], 14) for i in range(3)], -1)
        return _byte(v + 0.5 * soft)

    return go
