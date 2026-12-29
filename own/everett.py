"""Whenever the pendulum could have gone either way, it went both, and so did he. A crowd of worlds hangs on
springs, a scrap of the picture in each, and as long as they swing together there is only one
of him. Then they lose touch; in a single one of them Bohr agrees. Home movies, tinted."""

import numpy as np
from PIL import Image

from artists import Flat, Sheet, bobs, loop, noise, oval, zigzag, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway

BLACK, IVORY = col("#120f10"), col("#f6ecd6")
TINTS = [
    col(c)
    for c in (
        "#e8b04a #5fa8a0 #d9694f #7f8fd0 #93b85a #d884a6 #57a6cf #e59a5a "
        "#a884cc #cfc35a #63b98c #c9785a #6f9ad8 #d9a07a #8fc0b0 #e0706a"
    ).split()
]
N = 5  # so many worlds along the side
EDGE = 58  # the perforated margins
CELL = (W - 2 * EDGE) // N
PART, JOIN = 5.6, 12.6  # they lose touch, and find it again
KEY = np.array([0.0, 1.0, 0.0])  # stands for the tint while the great picture is drawn


def motion(rng):
    s, k = Scene(g=5.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.tile = []
    turn = rng.uniform(0, 2 * np.pi)
    for j in range(N):
        row = []
        for i in range(N):
            x, y = (i - (N - 1) / 2) * CELL / 100, ((N - 1) / 2 - j) * CELL / 100
            q = s.node((x, y), 0.1, 0.5)
            _home(s, q, 1.7)
            wave = 1.5 * np.sin(1.25 * i + 0.9 * j + turn)
            s.vel[q] = (wave + rng.normal(0, 0.3), 1.2 * np.cos(1.1 * i - 1.3 * j + turn))
            if i:
                s.edge(row[-1], q, 11 * k, "hide")
            if j:
                s.edge(s.tile[-1][i], q, 11 * k, "hide")
            row.append(q)
        s.tile.append(row)
    top = s.node((0, 0), 0.1)  # it decides, and it is never settled
    s.drive[top] = _sway(rng, 0.10, 0.03, 0.4, 0.7)
    s.pendulum(top, 1.0, rng.uniform(2.0, 2.5) * rng.choice((-1, 1)), (0.2, 0.3), 0)
    return s


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * BLACK))
    return sh.image


def _cat(sh, q, r, awake, t):
    if awake:
        sh.fill(
            loop(
                [
                    q - 0.5 * r,
                    q - 0.45 * r + 0.7j * r,
                    q + 0.8j * r,
                    q + 0.45 * r + 0.5j * r,
                    q + 0.5 * r,
                ],
                30,
            ),
            BLACK,
        )
        h = q - 0.2 * r + (1.15 + 0.05 * np.sin(4 * t)) * 1j * r
        sh.line(
            curve(
                [
                    q + 0.4 * r,
                    q + 1.0 * r + 0.1j * r,
                    q + (1.0 + 0.2 * np.sin(5 * t)) * r + 0.9j * r,
                ],
                12,
            ),
            0.18 * r,
            BLACK,
        )
    else:
        sh.fill(
            loop(
                [
                    q - 0.95 * r,
                    q - 0.7 * r + 0.55j * r,
                    q + 0.68j * r,
                    q + 0.8 * r + 0.5j * r,
                    q + 0.95 * r,
                ],
                30,
            ),
            BLACK,
        )
        h = q - 0.75 * r + 0.42j * r
        v = (0.5 * t) % 1
        sh.text("z", h + r * (0.2 + 0.5 * v + 1j * (0.6 + v)), r * (0.4 + 0.4 * v), BLACK)
    sh.dot(h, 0.42 * r, BLACK, 1, 0.9)
    for m in (-1, 1):
        sh.fill(
            [h + r * (0.38 * m + 0.08j), h + r * (0.34 * m + 0.62j), h + r * (0.05 * m + 0.35j)],
            BLACK,
        )
        if awake:
            sh.dot(h + r * (0.16 * m + 0.04j), 0.11 * r, col("#ffd84a"))
        else:
            z = h + r * (0.16 * m + 0.04j)
            sh.line([z - 0.1 * r, z + 0.1 * r], 0.05 * r, IVORY)


def _world(sh, st, box, bits, n, t, pend, look, final, tint):
    """One world: every bit of its history has left something in it."""
    x, y, w, h = box
    c = x + w / 2 + 1j * (y + h / 2)
    u = min(1.12 * w, h)
    c = x + w / 2 + 1j * (y + u / 2)
    b = lambda k: k < len(bits) and bits[k]
    sky = tint
    sh.fill([x + 1j * y, x + w + 1j * y, x + w + 1j * (y + h), x + 1j * (y + h)], sky)
    # window: sun or rain
    q = c + u * (0.30 + 0.30j)
    r = 0.13 * u
    sh.fill(
        [q + r * v for v in (-1 - 1.1j, 1 - 1.1j, 1 + 1.1j, -1 + 1.1j)],
        tint * 0.35 if b(1) else IVORY,
        1,
        BLACK,
        0.012 * u + 1.5,
    )
    if b(1):
        for k in range(6):
            v = (1.7 * t + 0.37 * k) % 1
            z = q + r * (-0.75 + 0.3 * k + 1j * (0.95 - 1.7 * v))
            sh.line([z, z - 0.08 * r - 0.25j * r], 0.09 * r, IVORY)
    else:
        sh.dot(q, 0.45 * r, tint * 0.75)
        for a in np.arange(8) * np.pi / 4 + 0.6 * t:
            sh.line(
                [q + 0.58 * r * np.exp(1j * a), q + 0.8 * r * np.exp(1j * a)], 0.09 * r, tint * 0.75
            )
    sh.line([q - 1.1j * r, q + 1.1j * r], 0.05 * r + 1, BLACK)
    # the pendulum, mirrored where the first choice fell the other way
    d = pend if not b(0) else -np.conj(pend)
    o = c + u * (-0.31 + 0.42j)
    z = o + 0.13 * u * np.concatenate([[0], np.cumsum(d)])
    sh.line(z, 0.013 * u + 1, BLACK)
    sh.dot(z[0], 0.014 * u, BLACK)
    sh.dot(z[1], 0.024 * u, BLACK)
    sh.dot(z[2], 0.042 * u, IVORY, 1, 1, 0, BLACK, 0.012 * u)

    def tone(v):
        g = float(np.dot(np.clip(v, 0, 1), (0.35, 0.5, 0.15)))
        g = np.round(np.clip(1.25 * g - 0.08, 0, 1) * 5) / 5
        return BLACK + (IVORY - BLACK) * g

    who = "bohr" if final and n == YES else None
    face = c + u * (0.0 - 0.10j)
    rock = 0.10 * np.sin(2.3 * t + 1.7 * n)
    if b(2) and b(0) and not final:
        rock *= 2
    flip = 0.0
    if final and n == HEAD:
        flip = np.pi  # it takes all sorts
        face = c + 0.12j * u
    portrait(
        Flat(sh, tone, 1.0),
        face,
        0.215 * u,
        rock + flip,
        0.13 + 0.10 * np.sin(5 * t + n),
        look,
        t,
        st.person or "everett",
        True,
    )
    X = lambda p, q: face + 0.215 * u * np.exp(1j * (rock + flip)) * (p + 1j * q)
    if b(2):  # a hat
        sh.fill([X(-1.35, 0.98), X(1.35, 0.98), X(1.35, 1.12), X(-1.35, 1.12)], BLACK)
        sh.fill([X(-0.8, 1.05), X(0.8, 1.05), X(0.72, 1.9), X(-0.72, 1.9)], BLACK)
        sh.fill([X(-0.79, 1.14), X(0.79, 1.14), X(0.77, 1.36), X(-0.77, 1.36)], tint)
    if b(3):  # a flower in the buttonhole, or a bow tie
        for m in (-1, 1):
            sh.fill(
                [X(0, -1.45), X(0.55 * m, -1.15), X(0.55 * m, -1.75)], tint, 1, BLACK, 0.01 * u + 1
            )
        sh.dot(X(0, -1.45), 0.025 * u, tint, 1, 1, 0, BLACK, 0.01 * u + 1)
    if len(bits) >= 1:
        _cat(sh, c + u * (0.31 - 0.47j), 0.13 * u, bits[0], t + n)
    if who:  # Copenhagen comes round, once
        portrait(
            Flat(sh, tone, 1.0),
            c + u * (-0.30 - 0.16j),
            0.15 * u,
            0.12 * np.sin(6 * t),
            0.2,
            1 + 0.1j,
            t,
            "bohr",
            True,
        )
        q = c + u * (-0.18 + 0.24j)
        sh.fill(
            [q + u * (-0.04 - 0.06j), q + u * (-0.10 - 0.18j), q + u * (0.03 - 0.06j)],
            IVORY,
            1,
            BLACK,
            4,
        )
        sh.fill(oval(q, 0.17 * u, 0.09 * u), IVORY, 1, BLACK, 4)
        sh.fill(
            [q + u * (-0.035 - 0.06j), q + u * (-0.085 - 0.15j), q + u * (0.025 - 0.06j)], IVORY
        )
        sh.text("JA!", q - 0.042j * u, 0.125 * u, BLACK, 1, 0, "poster")


YES, HEAD = 13, 7  # where Bohr agrees; where it all came out upside down
FATE = [int(v) for v in np.random.default_rng(2).permutation(32)[: N * N]]


def _bits(n):
    return [(FATE[n] >> k) & 1 for k in range(4)]


def _put(new, tile, q, a, squeeze, h):
    """The picture ``tile`` with its middle at ``q``, turned by ``a`` and narrowed as a card is."""
    size = len(tile)
    half = int(0.5 * size * (abs(np.cos(a)) + abs(np.sin(a)))) + 4
    x0, y0 = int(q.real) - half, int(W - q.imag) - half
    c, s, m = np.cos(a), np.sin(a), max(0.03, squeeze) * h
    dx, dy = q.real - x0, W - q.imag - y0
    A = (
        c / m,
        -s / m,
        size / 2 - (c * dx - s * dy) / m,
        s / h,
        c / h,
        size / 2 - (s * dx + c * dy) / h,
    )
    card = np.dstack([tile, np.full((size, size), 255, np.uint8)])
    out = Image.fromarray(card).transform((2 * half, 2 * half), Image.AFFINE, A, Image.BILINEAR)
    out = np.asarray(out).astype(np.float32)
    l, r = max(0, -x0), min(2 * half, W - x0)
    u, d = max(0, -y0), min(2 * half, W - y0)
    if r <= l or d <= u:
        return
    part, box = out[u:d, l:r], np.s_[y0 + u : y0 + d, x0 + l : x0 + r]
    v = part[..., 3:] / 255
    new[box] = part[..., :3] * v + new[box] * (1 - v)


def paint(sh, st, f, t):
    s = st.s
    for joints, up, _ in bobs(st, f):
        d = np.diff(joints)
        pend = d / abs(d)
    all_ = st.node[np.array(s.tile)]
    home = st.Z(np.array([s.pts[n] @ (1, 1j) for row in s.tile for n in row]))
    d = (st.Z(all_[..., f]) - st.Z(all_[..., 0])).ravel()
    Q = home + d - 0.95j * d.imag.mean()  # the sagging of the whole crowd taken off
    G = Q.reshape(N, N)
    i, j = np.meshgrid(np.arange(N), np.arange(N))
    far = (abs(i - 3) + abs(j - 1)).ravel() * 0.42  # the news travels along the springs
    own = np.clip((t - PART - far) / 0.55, 0, 1) - np.clip((t - JOIN - 0.55 * far) / 0.4, 0, 1)
    page, side, big = Sheet(st.black), CELL - 14, CELL * N
    one = {}
    if own.min() < 0.5:  # the one picture, as three of the worlds would have it
        for v, bits in enumerate(([0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 0, 0])):
            look = np.exp(1j * 0.9 * t)
            _world(page, st, (EDGE, EDGE, big, big), bits, 0, t, pend, look, False, KEY)
            a = page.im[EDGE : EDGE + big, EDGE : EDGE + big, :3].astype(np.float32)
            green = np.clip(a[..., 1] - 0.98 * a[..., 0], 0, None)[..., None]
            a[..., 1] = np.minimum(a[..., 1], 0.98 * a[..., 0])
            one[v] = a, green
    new = np.ones((W, W, 3), np.float32) * 255 * _byte(BLACK) / 255
    rope = Sheet(new.astype(np.uint8))
    for a, b in [((j, i), (j, i + 1)) for j in range(N) for i in range(N - 1)] + [
        ((j, i), (j + 1, i)) for j in range(N - 1) for i in range(N)
    ]:
        for m in (-0.22, 0.22):  # two springs on every side
            a1, b1 = G[a], G[b]
            e = (b1 - a1) / abs(b1 - a1)
            p, q = a1 + (0.40 * e + 1j * m * e) * side, b1 + (-0.40 * e + 1j * m * e) * side
            rope.line(zigzag(p, q, 5, 9), 3.2, IVORY)
    H = home.reshape(N, N)
    for k in range(N):  # and to the frame
        for a, h, d in (
            (G[k, 0], H[k, 0], -1),
            (G[k, -1], H[k, -1], 1),
            (G[0, k], H[0, k], 1j),
            (G[-1, k], H[-1, k], -1j),
        ):
            rope.line(zigzag(a + 0.4 * side * d, h + (side / 2 + 62) * d, 5, 9), 3.2, IVORY)
    new[:] = rope.im[..., :3]
    final = t > PART + 2.6
    for n in np.argsort(abs(own - 0.5))[::-1]:
        v = own[n]
        tint = TINTS[(7 * n) % 16]
        if v < 0.5:
            a, green = one[(n * 5 + n // N) % 3]
            y, x = (n // N) * CELL + 7, (n % N) * CELL + 7
            box = np.s_[y : y + side, x : x + side]
            tile = np.clip(a[box] + green[box] * tint, 0, 255).astype(np.uint8)
        else:
            look = np.exp(1j * (0.9 * t + n))
            _world(page, st, (100, 100, side, side), _bits(n), n, t, pend, look, final, tint)
            tile = page.im[W - 100 - side : W - 100, 100 : 100 + side, :3].copy()
        tile[:5], tile[-5:], tile[:, :5], tile[:, -5:] = (_byte(IVORY),) * 4  # a print
        # out of touch they go each their own way
        q = Q[n] + (Q[n] - home[n]) * (0.9 * np.clip(v, 0, 1))
        lean = 0.0022 * (Q[n] - home[n]).real * (1 + 1.5 * v)
        flip = abs(np.cos(np.pi * v))
        _put(new, tile, q, lean, flip, 1 + 0.16 * np.sin(np.pi * v))
    sh.im[..., :3] = np.clip(new + 0.5, 0, 255).astype(np.uint8)
    run = (150 * t) % 60
    for x in (0, W - EDGE + 8):
        sh.fill([x + 0j, x + EDGE - 8, x + EDGE - 8 + 1j * W, x + 1j * W], BLACK)
    for k in range(20):  # the film runs
        y = 60 * k - run
        for x in (EDGE / 2 - 4, W - EDGE / 2 + 4):
            z = np.array([-14, 14, 14 + 33j, -14 + 33j])
            sh.fill(x + 1j * y + z, IVORY)
    for cut in (PART, JOIN):
        if 0 <= t - cut < 0.12:  # a splice flashes
            sh.fill([0, W, W + 1j * W, 1j * W], IVORY, 0.6 * (1 - (t - cut) / 0.12))
    r = np.random.default_rng(f)
    for _ in range(3):  # dust and scratches
        q = r.uniform(EDGE, W - EDGE) + 1j * r.uniform(0, W)
        sh.line(
            curve([q, q + complex(*r.normal(0, 14, 2)), q + complex(*r.normal(0, 24, 2))], 8),
            2.5,
            BLACK if r.random() < 0.5 else IVORY,
            0.8,
        )
    seen = sh.im[..., :3].astype(np.float32) / 255
    sh.im[..., :3] = _byte(seen * st.dark + 0.035 * st.grain[f % 3])  # the grain of frame f


_ground = ground


def ground(st):
    st.black = _ground(st)
    st.grain = [noise(40 + k, 0.8).astype(np.float32)[..., None] for k in range(3)]
    far = ((_COLS - W / 2) ** 2 + (_ROWS - W / 2) ** 2) / (2 * (W / 2) ** 2)
    st.dark = (1.04 - 0.30 * far**1.6).astype(np.float32)[..., None]
    return st.black
