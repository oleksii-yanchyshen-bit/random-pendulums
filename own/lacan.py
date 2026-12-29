"""The child feels itself in pieces and meets in the mirror somebody whole. A photomontage of cut
paper: the pieces hang on springs, the reflection does not even tremble. Three rings above; cut
one and all are free."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, noise, oval, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit

RED, PAPER = col("#d2281e"), col("#e9dfc6")
NX, NY = 4, 5
C0, R0 = 292 + 560j, 172  # the portrait before it fell apart


def _cells():
    r = np.random.default_rng(12)
    x = np.linspace(-250, 250, NX + 1)
    y = np.linspace(-330, 290, NY + 1)
    P = x[None, :] + 1j * y[:, None]
    P = P + (r.uniform(-30, 30, P.shape) + 1j * r.uniform(-30, 30, P.shape))
    out = []
    for j in range(NY):
        for i in range(NX):
            out.append(C0 + np.array([P[j, i], P[j, i + 1], P[j + 1, i + 1], P[j + 1, i]]))
    return out


def motion(rng):
    s, k = Scene(g=2.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.bits = []
    for z in _cells():
        c = z.mean()
        q = s.node(((c.real - 540) / 100, (c.imag - 540) / 100), 0.2, 0.4)
        _home(s, q, 1.5)
        out = (c - C0) / 100
        s.vel[q] = tuple(
            np.array([out.real, out.imag]) * rng.uniform(0.7, 1.2) + rng.normal(0, 0.9, 2)
        )
        s.bits.append(q)
    for j in range(NY):
        for i in range(NX):
            q = s.bits[j * NX + i]
            if i + 1 < NX:
                s.edge(q, s.bits[j * NX + i + 1], 4 * k, "coil")
            if j + 1 < NY:
                s.edge(q, s.bits[j * NX + i + NX], 4 * k, "coil")
    for x, l in ((-0.1, 0.6), (4.7, 0.6)):
        top = s.node((x, 5.1), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.05, 0.3, 0.6)
        s.pendulum(top, l, rng.uniform(0.5, 0.9) * rng.choice((-1, 1)), (0.15, 0.24), 0)
    return s


NEWS = (
    "l'inconscient est structuré comme un langage — il n'y a pas de rapport sexuel — le désir "
    "de l'homme est le désir de l'Autre — je pense où je ne suis pas — "
).split()


def ground(st):
    im = PAPER * (1 + 0.02 * noise(2, 1, 40))[..., None]
    sh = Sheet(_byte(im))
    r, n = np.random.default_rng(4), 0
    for x in range(6):  # columns of a newspaper
        y = 1060
        while y > 10:
            if r.random() < 0.07:
                sh.fill(
                    [
                        20 + 178 * x + 1j * (y - 62),
                        180 + 178 * x + 1j * (y - 62),
                        180 + 178 * x + 1j * (y + 8),
                        20 + 178 * x + 1j * (y + 8),
                    ],
                    col("#a59d88"),
                    0.55,
                )
                y -= 84
                continue
            line = ""
            while len(line) < 20:
                line += NEWS[n % len(NEWS)] + " "
                n += 1
            sh.text(
                line[:23].strip(),
                100 + 178 * x + 1j * y,
                12.5,
                col("#5b5548"),
                0.6,
                0,
                "DejaVu Serif",
            )
            y -= 17
    sh.fill([0j, 610, 520 + 1080j, 1080j], RED, 0.92)  # the torn red half
    edge = np.linspace(610, 520 + 1080j, 60) + r.normal(0, 5, 60)
    sh.line(edge, 9, SNOW)
    for k in range(9):  # sheets of the wall he stands at
        q = complex(r.uniform(40, 500), r.uniform(60, 1000))
        a, b, w = r.uniform(50, 120), r.uniform(20, 60), r.uniform(-0.6, 0.6)
        z = q + np.array([-a - 1j * b, a - 1j * b, a + 1j * b, -a + 1j * b]) * np.exp(1j * w)
        sh.fill(z, (K, PAPER, col("#8f1a14"))[k % 3], 0.9)
    st.cells = _cells()
    return sh.image


def _grey(v):
    return np.repeat(np.clip(1.12 * np.dot(v, (0.35, 0.5, 0.15)) + 0.02, 0, 1), 3)


def _photo(st, c, r, t, look):
    """The portrait alone, with its white edge: picture and coverage."""
    green = np.array([0, 255, 0], np.uint8)
    sh = Sheet(np.tile(green, (W, W, 1)))
    _sit(sh, st, c, r, 0, t, look, True, _grey)
    im = sh.im[..., :3].astype(np.float32)
    full = np.clip((im[..., 1] - im[..., 0]) / 255, 0, 1)
    return im, 1 - full


def _circle(sh, q, r, c, a0=0.0, a1=2 * np.pi, cut=False):
    z = q + r * np.exp(1j * np.linspace(a0, a1, 60))
    sh.line(z, 22, K, 1, "butt" if cut else "round")
    sh.line(z, 13, c, 1, "butt" if cut else "round")


def _borromean(sh, q, r, turn, colours, cut):
    p = [q + 0.62 * r * np.exp(1j * (turn + k * 2 * np.pi / 3)) for k in range(3)]
    for k in range(3):
        _circle(sh, p[k], r, colours[k])
    for k in range(3):  # k passes over k + 1 at both crossings
        a, b = p[k], p[(k + 1) % 3]
        d = b - a
        w = np.arccos(np.clip(abs(d) / (2 * r), -1, 1))
        for m in (-1, 1):
            x = np.angle(d) + m * w
            _circle(sh, a, r, colours[k], x - 0.22, x + 0.22, True)


def paint(sh, st, f, t):
    s = st.s
    look = 0.8 + 0.05j
    im, cover = _photo(st, C0, R0, t, look)
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, max(3, int(abs(b - a) / 20)), 11), 6, K)
        sh.line(helix(a, b, max(3, int(abs(b - a) / 20)), 11), 2.5, SNOW)
    now, rest = st.Z(st.node[s.bits, f]), np.array([z.mean() for z in st.cells])
    move = 1.25 * (now - rest)
    for k, z in enumerate(st.cells):
        c0 = rest[k]
        d = move[k] + 0.16 * (c0 - C0)
        turn = 0.010 * d.real - 0.007 * d.imag + 0.10 * np.sin(5.0 * k)
        e = np.exp(1j * turn)
        q = c0 + d
        inner = q + (z - c0) * e * 0.99
        bx, cv = sh._box(inner, 2)
        if bx is None:
            continue
        x = np.arange(bx[1].start, bx[1].stop)[None, :] - q.real
        y = (W - np.arange(bx[0].start, bx[0].stop))[:, None] - q.imag
        src = (x + 1j * y) * np.conj(e) + c0
        i, j = np.clip(W - src.imag, 0, W - 1).astype(int), np.clip(src.real, 0, W - 1).astype(int)
        there = cover[i, j]
        if there.mean() < 0.12:
            continue
        sh.glow(inner + 7 - 9j, K, 6, 0.45)
        sh.fill(q + (z - c0) * e * 1.05, SNOW)  # the scissors left some white
        pic = np.where(
            there[..., None] > 0.5,
            im[i, j],
            np.array([214.0, 205.0, 184.0]) if k % 3 else np.array([28.0, 26.0, 26.0]),
        )
        sh._mix(bx, cv, pic / 255)
    # the mirror
    m = 806 + 545j
    frame = oval(m, 246, 338)
    sh.glow(frame + 12 - 16j, K, 16, 0.5)
    sh.fill(frame, K)
    for k in range(34):  # a baroque frame of printed ornaments
        w = 2 * np.pi * k / 34
        q = m + 232 * np.cos(w) + 324j * np.sin(w)
        sh.dot(q, 25, col("#cfc4a4"), 1, 1, 0, K, 4)
        sh.ring(q, 13, 5, K)
        sh.dot(q, 5, RED)
    glass = oval(m, 208, 300)
    sh.fill(glass, col("#c9d3d2"), 1, K, 7)
    whole, seen = _photo(st, m - 25j, 176, t, -look.conjugate())
    box, cv = sh._box(oval(m, 204, 296), 1)
    flip = np.clip(int(2 * m.real) - np.arange(box[1].start, box[1].stop), 0, W - 1)
    sh._mix(box, cv * seen[box[0]][:, flip], whole[box[0]][:, flip] / 255)
    for d, w in ((-90, 26), (-40, 10)):
        z = [m + d - 40 - 190j, m + d - 40 + w - 190j, m + d + 90 + w + 235j, m + d + 90 + 235j]
        sh.fill(z, SNOW, 0.22)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, K)
        sh.dot(joints[1], 8, RED, 1, 1, 0, K, 3)
        q = joints[-1]
        if k == 0:
            _borromean(sh, q, 58, np.angle(up) + 0.0, (SNOW, RED, col("#e8b21c")), 0)
        else:  # scissors
            w = 0.25 + 0.2 * np.sin(6 * t)
            for m2 in (-1, 1):
                d = np.exp(1j * m2 * w)
                sh.line([q, q - 92 * up * d], 15, K)
                sh.line([q, q - 86 * up * d], 8, col("#c8c8c8"))
                sh.ring(q + 48 * up * d, 19, 10, K)
            sh.dot(q, 6, RED)


def finish():
    g = (0.045 * noise(6, 0.8) + 0.02 * noise(7, 2.5))[..., None].astype(np.float32)
    u, v = (_COLS + _ROWS) * 0.72, (_COLS - _ROWS) * 0.72
    dots = (0.045 * (np.cos(u * 1.6) + np.cos(v * 1.6)))[..., None].astype(np.float32)

    def go(im):
        x = im.astype(np.float32) / 255
        mid = 4 * x.mean(-1, keepdims=True) * (1 - x.mean(-1, keepdims=True))
        return _byte((x + dots * mid + g * 0.8) * np.array([1.0, 0.985, 0.95]))

    return go
