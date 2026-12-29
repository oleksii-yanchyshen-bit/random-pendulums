"""The first colour photograph, 1861: three black-and-white slides of a tartan ribbon, thrown on one wall
through a red, a green and a blue glass. His demon sorts the quick from the slow, until one half
of the room boils and the other freezes, and Maxwell, who sits in the middle, does so by halves."""

import numpy as np
from PIL import Image

from artists import Sheet, bobs, loop, oval, _byte, _COLS, _ROWS
from oscillators import FPS, hang, membrane, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

WHITE, BLACK = col("#fffaf0"), col("#0a0a0c")
RED, GREEN, BLUE, YELLOW = col("#ff3b2a"), col("#1fa34a"), col("#2f63ff"), col("#ffd21f")
ICE, SKIN, HAIR = col("#8fd4ff"), col("#ffb488"), col("#4a2416")
X0, X1, Y0, Y1, MID, HOLE = 150, 930, 118, 392, 540, 254  # the vessel, its wall and the hatch
N, SUB, R, GAP = 76, 8, 13.0, 50
STRANDS = 26


def motion(rng):
    s = Scene(g=4.0, d=0.006, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 2.05), 0.4, 1.6)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(1.0, 1.5) * rng.choice((-1, 1)), 0.8)
    for x in (-1.2, 0.0, 1.2):  # the three lanterns hang on their cords
        top = s.node((x, 5.2), 0.1)
        s.drive[top] = _sway(rng, 0.06, 0.02, 0.3, 0.6)
        s.pendulum(top, 1.5, rng.uniform(0.35, 0.6) * rng.choice((-1, 1)), (0.2, 0.3), 0)
    return s


def _gas(st):
    """Balls that knock against each other, and a demon at the hatch between the two rooms."""
    r = np.random.default_rng(st.s.seed)
    rows = [
        (x, y)
        for y in np.linspace(Y0 + 28, Y1 - 28, 7)
        for x in np.linspace(X0 + 30, X1 - 30, 14)
        if abs(x - MID) > 34
    ]
    spot = r.permutation(len(rows))[:N]
    q = np.array([complex(*rows[i]) for i in spot]) + r.uniform(-5, 5, N)
    v = r.normal(0, 170, N) + 1j * r.normal(0, 170, N)
    st.where, st.fast, st.gate = np.zeros((st.T, N), complex), np.zeros((st.T, N)), np.zeros(st.T)
    dt, opened = 1 / FPS / SUB, 0.0
    a, b = np.triu_indices(N, 1)
    for f in range(st.T):
        st.where[f], st.fast[f], st.gate[f] = q, abs(v), opened
        mean = np.median(abs(v))
        for _ in range(SUB):
            d = q[b] - q[a]
            near = np.flatnonzero((abs(d.real) < 2 * R) & (abs(d.imag) < 2 * R))
            for k in near:
                i, j = a[k], b[k]
                e = q[j] - q[i]
                far = abs(e)
                if 0 < far < 2 * R:
                    e = e / far
                    push = ((v[i] - v[j]) * e.conjugate()).real
                    if push > 0:
                        v[i] -= push * e
                        v[j] += push * e
                    q[i] -= 0.5 * (2 * R - far) * e
                    q[j] += 0.5 * (2 * R - far) * e
            at = (
                (abs(q.real - MID) < 52)
                & (abs(q.imag - HOLE) < GAP)
                & ((q.real - MID) * v.real < 0)
            )
            good = at & ((abs(v) > mean) == (q.real < MID))  # quick ones go right, slow ones left
            opened = float(np.clip(opened + (18 if good.any() else -14) * dt, 0, 1))
            new = q + v * dt
            inside = abs(q.imag - HOLE) < GAP - 4
            cross = ((q.real - MID) * (new.real - MID) < 0) | (abs(new.real - MID) < 12)
            wall = cross & ~(inside & (good | (abs(q.real - MID) < 12)))
            v = np.where(wall & ((MID - q.real) * v.real > 0), -v.conj(), v)
            v = np.where(
                ((new.real < X0 + 17) & (v.real < 0)) | ((new.real > X1 - 17) & (v.real > 0)),
                -v.conj(),
                v,
            )
            v = np.where(
                ((new.imag < Y0 + 17) & (v.imag < 0)) | ((new.imag > Y1 - 17) & (v.imag > 0)),
                v.conj(),
                v,
            )
            q = q + v * dt
            q = np.clip(q.real, X0 + 15, X1 - 15) + 1j * np.clip(q.imag, Y0 + 15, Y1 - 15)
    left = st.where.real < MID
    mean = np.median(st.fast)
    heat = lambda side: np.array(
        [(x[m] ** 2).mean() if m.any() else 0 for x, m in zip(st.fast, side)]
    ) / (mean**2 * 1.4)
    cold, warm = heat(left), heat(~left)
    ease = np.minimum(np.arange(st.T) / max(st.T - 1, 1) * 1.5, 1)
    st.heat = np.stack(
        [
            np.clip(0.5 - ease * 0.5 + 0.12 * (cold - 1), 0, 1),
            np.clip(0.5 + ease * 0.4 + 0.25 * (warm - 1), 0, 1),
        ]
    )


def ground(st):
    _gas(st)
    r = np.random.default_rng(st.s.seed + 1)
    p = r.uniform(0, 6.28, 6)
    wind = lambda t, x, y: 620 * (
        np.sin(3.1 * t + 7 * x + p[0]) * np.sin(6 * y - 2.0 * t + p[1])
        + 1j * np.sin(2.6 * t + 8 * y + p[2]) * np.sin(5 * x + 2.4 * t + p[3])
    )
    st.cloth = membrane(st.T, 18, wind)  # the ribbon is a net of springs, and it is windy
    # the beard: every strand a double pendulum, shaken as hard as its side of the room is hot
    x = np.linspace(-1, 1, STRANDS)
    c = st.Z(st.node[st.s.hero])
    st.root = c[:, None] + 112 * x + 1j * (-78 - 58 * np.sqrt(1 - 0.92 * x * x))
    acc = (
        np.gradient(np.gradient(st.root, axis=0), axis=0) * FPS**2 / 100
        if st.T > 2
        else 0 * st.root
    )
    t = np.arange(st.T)[:, None] / FPS
    hot = np.where(x < 0, st.heat[0][:, None], st.heat[1][:, None])
    boil = (
        34
        * np.clip(hot - 0.45, 0, 1) ** 1.2
        * (np.sin(17 * t + 5 * x) + 1j * np.sin(13 * t + 9 * x))
    )
    ang = swarm(st.T, np.stack([0.35 * x, 0.2 * x]), 0.0, (0.40, 0.40), 9.0, 0.6, 1.0, acc + boil)
    st.one, st.two = hang(st.root, ang, 38, 38)
    u, w = _COLS, _ROWS
    im = np.ones((W, W, 3)) * col("#1f7a3a")  # the tartan
    for v in ((u + w) / np.sqrt(2), (u - w) / np.sqrt(2)):
        z = v % 150
        for a, b, cc, k in (
            (0, 46, "#c8202c", 0.62),
            (60, 72, "#ffd21f", 0.8),
            (84, 92, "#fffaf0", 0.8),
            (104, 134, "#1c2f8c", 0.62),
        ):
            on = np.clip(np.minimum(z - a, b - z) + 0.5, 0, 1)[..., None] * k
            im = im + (col(cc) - im) * on
    twill = 1 - 0.13 * ((u + w).astype(int) // 3 % 2)
    st.tartan = (im * twill[..., None]).astype(np.float32)
    return np.zeros((W, W, 3), np.uint8)


def _wide(z):
    """A small field of displacements at every pixel."""
    f = lambda x: np.asarray(Image.fromarray(x.astype(np.float32)).resize((W, W), Image.BICUBIC))
    return f(z.real), f(z.imag)


def _demon(sh, q, t, busy):
    q = q + 5j * np.sin(6 * t)
    for m in (-1, 1):
        sh.fill(
            loop(
                [
                    q + 20 * m + 40j,
                    q + 82 * m + 1j * (92 + 16 * np.sin(13 * t)),
                    q + 92 * m + 48j,
                    q + 52 * m + 30j,
                ],
                30,
            ),
            RED * 0.72,
            1,
            BLACK,
            5,
        )
        sh.line(curve([q + 13 * m + 4j, q + 32 * m - 22j, q + 26 * m - 48j], 12), 14, RED)
    sh.fill(loop([q - 34, q - 24 + 56j, q + 24 + 56j, q + 34, q - 8j], 40), RED, 1, BLACK, 5)
    h = q + 84j
    for m in (-1, 1):
        sh.fill([h + 18 * m + 22j, h + 38 * m + 58j, h + 34 * m + 14j], YELLOW, 1, BLACK, 5)
    sh.dot(h, 38, RED, 1, 0.92, 0, BLACK, 5)
    look = 8 * np.exp(1j * (2.2 * t))
    for m in (-1, 1):
        sh.dot(h + 14 * m + 6j, 12, WHITE)
        sh.dot(h + 14 * m + 6j + 0.6 * look, 5, BLACK)
    sh.line(h - 6j + 17 * np.exp(1j * np.linspace(np.pi * 1.1, np.pi * 1.9, 10)), 5, BLACK)
    sh.line(curve([q + 24 + 40j, q + 58 + 22j, q + 30 + 1j * (-34 - 30 * busy)], 14), 11, RED)
    sh.line(curve([q - 30 + 6j, q - 84 + 2j, q - 74 + 40j, q - 100 + 60j], 20), 8, RED)
    sh.fill([q - 112 + 52j, q - 104 + 82j, q - 84 + 62j], RED)


def _maxwell(sh, st, c, f, t, look):
    """Made like his demon: flat colour, a fat line, round eyes."""
    cold, hot = 1 - 2 * st.heat[0, f], np.clip(2 * st.heat[1, f] - 1, 0, 1)
    cold = float(np.clip(cold, 0, 1))
    shiver = 4 * cold * np.sin(46 * t)
    c = c + 0.5 * shiver
    skin = (SKIN + (ICE - SKIN) * 0.75 * cold, SKIN + (RED - SKIN) * 0.6 * hot)
    P = lambda x, y: c + x + 1j * y
    coat = [P(-70, -100), P(-215, -190), P(-262, -390), P(262, -390), P(215, -190), P(70, -100)]
    sh.fill(loop(coat, 60), col("#3a4a8c"), 1, BLACK, 7)
    for m in (-1, 1):
        sh.fill(
            loop([P(112 * m, 26), P(152 * m, 36), P(146 * m, -28), P(110 * m, -40)], 24),
            skin[m > 0],
            1,
            BLACK,
            6,
        )
    face = loop(
        [
            P(0, 132),
            P(88, 112),
            P(122, 30),
            P(112, -60),
            P(62, -124),
            P(0, -140),
            P(-62, -124),
            P(-112, -60),
            P(-122, 30),
            P(-88, 112),
        ],
        80,
    )
    sh.fill(face, skin[0], 1, BLACK, 7)
    half = np.where(face.real > c.real, face.real, c.real) + 1j * face.imag
    sh.fill(half, skin[1])
    sh.line(np.append(face, face[:2]), 7, BLACK)
    # curls: on one side icicles and snow, on the other flames
    for k, a in enumerate(np.linspace(0.93 * np.pi, 0.07 * np.pi, 13)):
        q = P(126 * np.cos(a), 58 + 92 * np.sin(a))
        wild = hot * (a < np.pi / 2)
        q += 13 * wild * (np.sin(19 * t + 2 * k) + 1j * np.sin(23 * t + k))
        sh.dot(q, 33 + 8 * wild, HAIR, 1, 1, 0, BLACK, 6)
        sh.line(
            q + (14 - 1.6 * np.linspace(0, 6, 14)) * np.exp(1j * (np.linspace(0, 6, 14) + k)),
            4,
            YELLOW if wild > 0.3 else col("#8a4a2a"),
        )
        if a > np.pi / 2 and cold > 0.2:
            sh.fill(oval(q + 15j, 27 * cold, 13 * cold), WHITE)
    for m in (-1, 1):
        o = P(46 * m, 22)
        sh.dot(o, 33, WHITE, 1, 1, 0, BLACK, 6)
        lid = 0.12 if t % 2.9 < 0.12 else 1
        sh.dot(o + 15 * look, 12, BLACK, 1, lid)
        up = (6 * cold if m < 0 else 16 * hot) + 62
        sh.line(curve([P(14 * m, up - 6), P(46 * m, up + 8), P(82 * m, up - 8)], 14), 16, HAIR)
    sh.fill(
        loop([P(-10, 14), P(12, 14), P(26, -26), P(0, -38), P(-26, -26)], 30),
        (skin[0] + skin[1]) / 2 * 0.93,
        1,
        BLACK,
        5,
    )
    # the beard, strand by strand
    for k in range(STRANDS):
        side = k >= STRANDS // 2
        a, b, d = st.root[f, k], st.one[f, k], st.two[f, k]
        z = curve([a + 20j, a, b, d], 16)
        for w, cc in ((30, BLACK), (20, HAIR if (k % 2) else col("#7a3d20"))):
            sh.tape(z, np.linspace(w, w * 0.45, 16), cc)
        if not side and cold > 0.25:  # icicles
            sh.fill([d - 6, d + 6, d - 34j * cold], ICE, 1, BLACK, 3)
        if side and hot > 0.35:  # sparks
            sh.dot(d, 7 + 5 * abs(np.sin(15 * t + k)), YELLOW, hot)
    o = 5 + 7 * abs(np.sin(6 * t))
    sh.fill(
        loop(
            [
                P(-74, -52),
                P(-30, -40),
                P(0, -50),
                P(30, -40),
                P(74, -52),
                P(36, -72),
                P(0, -64),
                P(-36, -72),
            ],
            40,
        ),
        HAIR,
        1,
        BLACK,
        6,
    )
    sh.fill(oval(P(0, -82), 30, o), RED * 0.6, 1, BLACK, 5)
    if cold > 0.3:  # teeth that chatter
        for i in range(-2, 0):
            sh.fill(
                [
                    P(9 * i, -82 + 3 * np.sin(50 * t)) + z
                    for z in (-4 - 5j, 4 - 5j, 4 + 5j, -4 + 5j)
                ],
                WHITE,
            )


def _picture(sh, st, f, t):
    ribbon = [0 + 545j, 230 + 1040j, 850 + 1040j, 1080 + 545j, 830 + 400j, 250 + 400j]
    dx, dy = _wide(0.85 * st.cloth[f])
    a = np.clip(_ROWS + dy, 0, W - 1).astype(np.int32), np.clip(_COLS + dx, 0, W - 1).astype(
        np.int32
    )
    lit = 1 + 0.010 * (np.gradient(dx, axis=1) + np.gradient(dy, axis=0)) * 30
    edge = loop(ribbon, 80)
    i = np.clip((edge.imag / W * 17).astype(int), 0, 17), np.clip(
        (edge.real / W * 17).astype(int), 0, 17
    )
    sh.texture(
        edge + 0.8 * st.cloth[f][17 - i[0], i[1]].conj(),
        st.tartan[a] * np.clip(lit, 0.7, 1.25)[..., None],
    )
    c = st.Z(st.node[st.s.hero, f])
    sh.dot(c - 6j, 232, col("#fff1cf"), 1, 1.02)
    d = MID + 1j * Y1 - c
    _maxwell(sh, st, c, f, t, d / abs(d))
    q, v = st.where[f], st.fast[f] / (np.median(st.fast) + 1e-9)
    sh.fill([X0 + 1j * Y0, X1 + 1j * Y0, X1 + 1j * Y1, X0 + 1j * Y1], col("#123a56"), 1, WHITE, 10)
    sh.fill(
        [MID + 1j * Y0, X1 - 5 + 1j * (Y0 + 5), X1 - 5 + 1j * (Y1 - 5), MID + 1j * (Y1 - 5)],
        col("#5a1d16"),
    )
    warm = np.stack([col("#6fc3ff"), col("#e8f0d0"), YELLOW, col("#ff8a1f"), RED])
    for k in range(N):
        u = np.clip((v[k] - 0.35) / 1.5, 0, 1) * 4
        i = min(int(u), 3)
        cc = warm[i] + (warm[i + 1] - warm[i]) * (u - i)
        if v[k] > 1.25:
            sh.line([q[k] - 1.1 * (q[k] - st.where[max(0, f - 2), k]), q[k]], 11, cc, 0.5)
        sh.dot(q[k], R, cc, 1, 1, 0, BLACK, 3)
    busy = st.gate[f]
    for a, b in ((Y0, HOLE - GAP), (HOLE + GAP, Y1)):
        sh.line([MID + 1j * a, MID + 1j * b], 22, WHITE, 1, "butt")
    lift = 92 * busy
    sh.line(
        [MID + 1j * (HOLE - GAP + lift), MID + 1j * (HOLE + GAP + 0.45 * lift)],
        15,
        YELLOW,
        1,
        "butt",
    )
    _demon(sh, MID + 1j * (Y1 + 4), t, busy)
    hot = np.clip(2 * st.heat[1, f] - 1, 0, 1)
    for x in (196, 884):  # a kettle on the right, and a snowman on the left
        z = x + 1j * (Y1 + 8)
        if x < MID:
            for h, rr in ((30, 32), (76, 23)):
                sh.dot(z + 1j * h, rr, WHITE, 1, 1, 0, BLUE, 4)
            sh.fill([z + 80j, z + 34 + 74j, z + 70j], col("#ff8a1f"))
            for m in (-8, 8):
                sh.dot(z + m + 84j, 3.5, BLACK)
        else:
            z += 5 * hot * np.sin(38 * t)
            sh.line(z + 62j + 34 * np.exp(1j * np.linspace(0.2, np.pi - 0.2, 14)), 9, YELLOW)
            sh.fill([z - 44, z + 44, z + 34 + 62j, z - 34 + 62j], YELLOW, 1, BLACK, 5)
            sh.fill([z + 38 + 18j, z + 74 + 58j, z + 62 + 62j, z + 36 + 40j], YELLOW, 1, BLACK, 4)
            sh.fill(
                [
                    z - 20 + 1j * (66 + 14 * hot * abs(np.sin(21 * t))) + g
                    for g in (0, 40, 34 + 10j, 6 + 10j)
                ],
                YELLOW,
                1,
                BLACK,
                4,
            )
            for k in range(6):
                u = (0.9 * t + k / 6) % 1
                sh.dot(
                    z + 74 + 30 * u + 9 * np.sin(6 * t + k) + 1j * (68 + 130 * u),
                    9 + 20 * u,
                    WHITE,
                    0.8 * hot * (1 - u),
                )


def paint(sh, st, f, t):
    wall = Sheet(np.zeros((W, W, 3), np.uint8))
    _picture(wall, st, f, t)
    im = wall.image.astype(np.float32) / 255
    out = np.zeros((W, W, 3), np.float32)
    calm = 0.05 + 0.4 * np.cos(np.pi * t / 5.0) ** 4  # now and then they agree
    for k, (joints, _, _) in enumerate(bobs(st, f)):
        d = 0.75 * calm * (joints[-1] - joints[0]).real
        up = 14 * calm * np.sin(1.7 * t + 2.1 * k)
        dx, dy = int(np.clip(round(d), -70, 70)), int(round(up))
        lit = np.roll(im[..., k], (dy, dx), (0, 1))
        spot = np.clip(
            (545 + 10 * np.sin(t + k) - np.hypot(_COLS - W / 2 - 2.0 * dx, _ROWS - W / 2 - dy)) / 7,
            0,
            1,
        )
        out[..., k] = (0.055 + 0.945 * lit) * spot
    sh.im[..., :3] = _byte(out)
