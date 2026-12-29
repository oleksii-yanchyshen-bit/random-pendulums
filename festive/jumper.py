"""The reindeer on the jumper have stood in rows since autumn. Now they have had enough: twenty of them get loose, turn
somersaults on eighty legs that are double pendulums, bump into one another and tread on the snowflakes,
which spin. When somebody looks they are standing in their rows again. Knitted, stitch by stitch."""

import numpy as np

from artists import Sheet, loop, noise, _byte
from festive.base import dice_of, ease, motion  # noqa: F401
from oscillators import dangle
from painting import W, col

RED, WHITE, NAVY, GREEN = col("#b8202c"), col("#f7f0e2"), col("#1c2b52"), col("#2f6b4a")
GOLD, NOSE = col("#e9b23c"), col("#ff3b30")
YARN = (RED, WHITE, NAVY, GREEN, GOLD, NOSE)
PLACE = np.array([x + 1j * y for y in (842, 648, 454, 260) for x in (108, 324, 540, 756, 972)])
N = len(PLACE)
LOOSE, HOME = 1.5, 12.6
HX, HY = 8.0, 8.0


def ground(st):
    T, dice = st.T, dice_of(st)
    z, v = PLACE.astype(complex), np.zeros(N, complex)
    a, w = np.zeros(N), np.zeros(N)
    start = LOOSE + 0.13 * dice.permutation(N)
    st.z, st.a = np.zeros((T, N), complex), np.zeros((T, N))
    sub = 12
    h = 1 / 24 / sub
    kick = 330 * np.exp(1j * dice.uniform(0, 2 * np.pi, N))
    done = np.zeros(N, bool)
    for f in range(T):
        st.z[f], st.a[f] = z, a
        for i in range(sub):
            t = f / 24 + i * h
            free = t > start
            fresh = free & ~done
            v = np.where(fresh, kick, v)
            w = np.where(fresh, dice.uniform(-5, 5, N), w)
            done |= free
            back = ease((t - HOME + 1.6) / 1.6)
            F = -(3.0 + 90 * back) * (z - PLACE) - (0.12 + 14 * back) * v
            d = z[:, None] - z[None]
            r = abs(d) + 1e4 * np.eye(N)
            push = np.where(r < 175, 42 * (175 - r), 0) * d / r
            F += push.sum(1) * (1 - back)
            F += 1j * np.where(z.imag > 850, 30 * (850 - z.imag), 0) + 1j * np.where(
                z.imag < 240, 30 * (240 - z.imag), 0
            )
            F += np.where(z.real < 80, 30 * (80 - z.real), 0) + np.where(
                z.real > 1000, 30 * (1000 - z.real), 0
            )
            G = 0.030 * (push.sum(1) * np.exp(-1j * a)).real - 0.05 * w
            G -= back * (60 * np.sin(a) + 13 * w)
            v = np.where(free, v + h * F, 0)
            w = np.where(free, w + h * G, 0)
            z, a = z + h * v, a + h * w
    turn = np.exp(1j * st.a)
    st.roots = (-47 - 26j, -31 - 28j, 27 - 28j, 43 - 26j)
    hook = np.concatenate([st.z + turn * r for r in st.roots], 1)
    b = np.stack([np.zeros(4 * N) + dice.normal(0, 0.02, 4 * N), np.zeros(4 * N)])
    t = np.arange(T)[:, None] / 24
    shake = 11 * np.sin(9 * t + dice.uniform(0, 6, 4 * N)) * ((t > LOOSE) & (t < HOME - 0.6))
    st.legs = dangle(hook, b, (32, 32), 0.0, g=8.0, drag=0.35, px=95, extra=shake)
    st.start = start
    sh = Sheet(_byte(np.ones((W, W, 3)) * RED))
    for y, c in ((1062, NAVY), (962, NAVY), (150, NAVY), (24, NAVY)):
        sh.line([1j * y, W + 1j * y], 40, c)
    for y in (1012, 88):  # bands of zigzag and dots
        x = np.arange(-24, W + 60, 48)
        sh.line([v + 1j * (y + (16 if i % 2 else -16)) for i, v in enumerate(x)], 16, WHITE)
        for v in x:
            sh.dot(v + 1j * y + (0 if y < 500 else 0), 7, GOLD)
    for y in (1062, 962, 150, 24):
        for x in range(12, W, 48):
            sh.dot(x + 1j * y, 9, WHITE)
    return sh.image


def _flake(sh, q, r, a):
    for k in range(4):
        e = r * np.exp(1j * (a + k * np.pi / 4))
        sh.line([q - e, q + e], 9, WHITE)
        for m in (-1, 1):
            if k % 2 == 0:
                for u in (-0.6, 0.6):
                    sh.line(
                        [q + u * e, q + u * e + 0.42 * m * 1j * e * np.sign(u) + 0.3 * u * e],
                        8,
                        WHITE,
                    )


def paint(sh, st, f, t):
    for k, q in enumerate(x + 1j * y for y in (745, 551, 357) for x in (216, 432, 648, 864)):
        d = abs(st.z[f] - q)
        near = int(np.argmin(d))
        push = st.a[f, near] * 0.8 + (st.z[f, near] - PLACE[near]).real / 60
        _flake(sh, q - 6j, 33, push if t > LOOSE else 0.0)
    for k in np.argsort(-st.z[f].imag):
        q, e = st.z[f, k], np.exp(1j * st.a[f, k])
        face = 1 if k % 2 == 0 else -1
        P = lambda *v: [q + e * (face * x + 1j * y) for x, y in v]
        c = WHITE
        for i in range(4):
            sh.line(st.legs[:, f, i * N + k], 14, NAVY if i in (1, 2) else c)
        sh.fill(P((-56, 12), (-50, -32), (46, -32), (54, 14), (20, 20), (-40, 22)), c)
        sh.fill(P((-56, 10), (-72, 30), (-52, 24)), c)
        nod = 6 * np.sin(8 * t + k) * (st.start[k] < t < HOME)
        sh.fill(P((26, 6), (54, 12), (66, 62 + nod), (44, 62 + nod)), c)
        sh.fill(
            loop(
                P((40, 58 + nod), (52, 80 + nod), (84, 66 + nod), (94, 52 + nod), (70, 48 + nod)),
                24,
            ),
            c,
        )
        for x, lean in ((46, -14), (58, 6)):
            sh.line(P((x, 76 + nod), (x + lean, 104 + nod), (x + lean - 16, 122 + nod)), 9, GOLD)
            sh.line(P((x + lean, 104 + nod), (x + lean + 16, 122 + nod)), 9, GOLD)
        sh.dot(P((62, 68 + nod))[0], 6, NAVY)
        sh.dot(P((95, 54 + nod))[0], 10, NOSE if k == 7 else NAVY)
        sh.line(P((-20, -30), (-20, 20)), 9, GREEN), sh.line(P((2, -30), (2, 20)), 9, RED)


def finish():
    """One colour to a stitch, and a stitch is two leaning drops of wool."""
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    cx, cy = np.floor(x / HX), np.zeros_like(x)
    u = x / HX - cx - 0.5
    lift = abs(u) * 2 * 6.0
    cy = np.floor((y + lift) / HY)
    v = (y + lift) / HY - cy - 0.5
    ix = np.clip((cx + 0.5) * HX, 0, W - 1).astype(int)
    iy = np.clip((cy + 0.5) * HY - 3, 0, W - 1).astype(int)
    round_ = 1 - 0.55 * (2 * abs(abs(u) - 0.25) * 2) ** 2.4 - 0.50 * (2 * abs(v)) ** 2.6
    fibre = 0.05 * np.sin(2.2 * y + 9 * abs(u)) + 0.05 * noise(4, 0.8) + 0.03 * noise(5, 14)
    shade = np.clip(0.62 + 0.46 * np.clip(round_, 0, 1) + fibre, 0.3, 1.2).astype(np.float32)[
        ..., None
    ]
    table = np.array(YARN, np.float32)

    def knit(im):
        s = im.astype(np.float32) / 255
        s = s[3::8, 4::8]
        d = ((s[:, :, None] - table[None, None]) ** 2).sum(-1)
        s = table[d.argmin(-1)]
        return _byte(s[np.clip(iy // 8, 0, 134), np.clip(ix // 8, 0, 134)] * shade)

    return knit
