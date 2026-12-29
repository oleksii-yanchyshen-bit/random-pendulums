"""The world is one line, and Dirac is a bend in it. He goes fishing in the sea of negative energy, pulls out an
electron, and the hole it leaves behaves just like a particle. The electron kicks out another, that one
two more, until each has fallen into a hole, and there is light. He says a single word about it. After the cartoons of Osvaldo Cavandoli, drawn with one line.
"""

import numpy as np

from artists import SNOW, bobs, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway

BLUE, NIGHT, FLASH = col("#1f7fc4"), col("#0f4f8a"), col("#f2662b")
SEA, FEET, HOOK, SIZE = 452, 250, 2.6, 0.80  # the level of the line, where he stands, when it bites
MEET = 10.6
# the ones that get kicked out: when, where, how far they rove, how high they hop, and when they fall back
PAIRS = (
    (3.7, 590, 120, 330, 9.9),
    (4.5, 880, -150, 240, 9.3),
    (5.2, 700, 250, 420, 10.1),
    (5.8, 980, -330, 190, 8.8),
    (6.3, 470, 210, 470, 10.3),
    (6.7, 800, -260, 300, 9.6),
    (7.1, 620, 330, 380, 8.4),
    (7.4, 930, -400, 520, 10.2),
    (7.7, 520, 280, 260, 9.1),
)


def motion(rng):
    s, k = Scene(g=5.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.sea = [s.node((-1.6 + 0.62 * i, -0.88), 0.1, 0.2) for i in range(12)]
    for i, q in enumerate(s.sea):
        if i in (0, 11):
            s.drive[q] = _sway(rng, 0.0, 0.08, 0.4, 0.7)
        else:
            _home(s, q, 1.4)
            s.vel[q] = (0, rng.uniform(0.7, 1.2) * np.sin(2 * np.pi * i / 11) + rng.normal(0, 0.3))
    for a, b in zip(s.sea, s.sea[1:]):
        s.edge(a, b, 40 * k, "sea")
    s.rod = s.node((0.9, 3.05), 0.1)  # of the rod
    s.drive[s.rod] = _sway(rng, 0.10, 0.14, 0.5, 0.8)
    s.pendulum(s.rod, 1.45, rng.uniform(0.25, 0.4) * rng.choice((-1, 1)), (0.08, 0.10), 0)
    return s


def ground(st):
    y = np.linspace(1, 0, W)[:, None, None]
    im = (
        np.broadcast_to(BLUE * (0.93 + 0.12 * y), (W, W, 3))
        * (1 + 0.012 * noise(4, 0.9))[..., None]
    )
    return _byte(im)


def _where(t, k=None):
    """One electron in the air, its hole in the sea, and how far it has got in falling back."""
    if k is None:
        born, x0, rove, high, dies = HOOK, 700, 210, 250, MEET
        u = np.clip(t - born, 0, None)
        x = x0 + rove * np.sin(1.05 * u)
        hole = x + 1j * (SEA - 92 + 7 * np.sin(5 * t))
    else:
        born, x0, rove, high, dies = PAIRS[k]
        u = np.clip(t - born, 0, None)
        x = np.clip(x0 + rove * np.sin((1.3 + 0.13 * k) * u), 60, 1030)
        hole = x0 + 140 * np.sin(1.1 * u + k) * min(1, u) - 1j * (92 + 75 * (k % 4) - SEA)
        hole = complex(np.clip(hole.real, 60, 1020), hole.imag)
    hop = abs(np.sin((2.9 + 0.17 * (k or 0)) * u + 0.4 * (k is None)))
    e = x + 1j * (SEA + 32 + high * hop * min(1, u / (0.7 if k is None else 0.3)))
    home = float(np.clip((t - dies + 0.55) / 0.55, 0, 1))
    return e + (hole.real + 1j * (SEA - 120) - e) * home**2, hole, home


def _him(t, awe, lean, blink):
    """His outline from heel to toe, looking to the right: thin, wavy hair, a long nose, a moustache."""
    nod = 0.10 * awe + 0.03 * np.sin(1.7 * t)
    neck = 12 + 392j
    H = lambda p: neck + (p - neck) * np.exp(1j * (nod - 0.35 * lean)) + 30 * lean
    B = lambda p: p + 30 * lean * (p.imag / 390) ** 2
    back = curve(
        [B(-46 + 0j), B(-52 + 130j), B(-66 + 270j), B(-46 + 350j), H(-6 + 388j), H(-14 + 420j)], 30
    )
    skull = curve([H(p) for p in (-14 + 420j, -48 + 462j, -62 + 530j, -40 + 596j)], 20)
    lift = 26 * awe
    waves = [
        H(-40 + 596j + v + 1j * lift * abs(np.sin(5 * t + k)))
        for k, v in enumerate(
            (0, -4 + 32j, 22 + 30j, 30 + 50j, 60 + 38j, 72 + 54j, 102 + 26j, 92 + 2j)
        )
    ]
    face = curve([H(p) for p in (52 + 598j, 62 + 566j, 60 + 542j, 70 + 528j)], 14)
    nose = curve([H(p) for p in (70 + 528j, 92 + 500j, 128 + 476j, 124 + 462j, 98 + 460j)], 16)
    stache = curve([H(p) for p in (98 + 460j, 122 + 450j, 118 + 436j, 92 + 440j)], 12)
    jaw = 16 * awe
    mouth = curve(
        [
            H(p)
            for p in (
                92 + 440j,
                82 + 432j,
                98 + (422 - jaw) * 1j,
                92 + (404 - jaw) * 1j,
                66 + (388 - jaw) * 1j,
                30 + 396j,
            )
        ],
        16,
    )
    chest = curve(
        [H(30 + 396j), B(28 + 372j), B(56 + 336j), B(66 + 250j), B(56 + 120j), B(58 + 0j)], 30
    )
    eye = [H(p) for p in ((44 + 520j) if not blink else (44 + 516j), 50 + 545j + 14j * awe)]
    ear = H(-2 + 494j)
    return np.concatenate([back, skull, waves, face, nose, stache, mouth, chest]), eye, ear, H, B


def _spark(sh, q, r, sign, t, wide=1.0, hollow=False):
    """An electron, or the place where it is not."""
    if hollow:
        sh.dot(q, r, NIGHT, 1, 1, 0, SNOW, 6)
    else:
        sh.dot(q, r, SNOW, 1, wide)
    ink = SNOW if hollow else BLUE * 0.75
    for m in (-1, 1):
        sh.dot(q + r * (0.34 * m + 0.26j), 0.11 * r, ink)
    sh.line(
        q + r * (0.42 * np.exp(1j * np.linspace(np.pi + 0.5, 2 * np.pi - 0.5, 8)) + 0.02j),
        0.10 * r,
        ink,
    )
    top = q + r * (1.45j + 0.05 * np.sin(6 * t))
    sh.line([top - 0.30 * r, top + 0.30 * r], 6, SNOW)
    if sign > 0:
        sh.line([top - 0.30j * r, top + 0.30j * r], 6, SNOW)


def paint(sh, st, f, t):
    s = st.s
    since = t - MEET
    hot = float(np.clip((1.5 - since) * 2.5, 0, 1)) if since > 0 else 0.0
    if hot > 0.01:  # the whole sheet changes colour, as it used to
        sh.im[..., :3] = _byte(sh.im[..., :3] / 255.0 * (1 - 0.95 * hot) + FLASH * 0.95 * hot)
    caught = HOOK <= t < MEET
    e, hole, u = _where(t)
    hx = hole.real
    mob = [(k, *_where(t, k)) for k, v in enumerate(PAIRS) if v[0] <= t < v[4]]
    out = [hole] * caught + [v[2] for v in mob]
    x = np.linspace(FEET + 48, W + 30, 220)
    wave = st.Z(st.node[s.sea, f])
    y = SEA + 0.8 * (np.interp(x, wave.real, wave.imag) - SEA)
    k = np.ones(21) / 21
    y = np.convolve(np.pad(y, 10, "edge"), k, "valid")
    if caught and u == 0:
        low = max(0.0, 1 - (e.imag - SEA - 32) / 90)  # the line gives way under it
        y -= 34 * low * np.exp(-(((x - e.real) / 70) ** 2))
    for _, q, _, w in mob:
        low = max(0.0, 1 - (q.imag - SEA - 32) / 70) * (w == 0)
        y -= 30 * low * np.exp(-(((x - q.real) / 55) ** 2))
    y += min(1.0, len(mob) / 6) * 13 * np.sin(x / 23 + 11 * t) * np.sin(x / 190 - 3 * t)
    if since > 0:
        for m in (-1, 1):
            y += (
                60
                * np.exp(-2.2 * since)
                * np.exp(-(((x - hx - m * 420 * since) / 60) ** 2))
                * np.sin((x - hx) / 16)
            )
    y[:12] = SEA + (y[:12] - SEA) * np.linspace(0, 1, 12)
    awe = float(np.clip((t - HOOK) * 3, 0, 1) * np.clip((MEET + 2.2 - t) * 2, 0, 1)) * (
        0.55 + 0.45 * np.sin(3 * t) ** 2
    )
    pull = float(np.exp(-(((t - HOOK) / 0.28) ** 2)))
    body, eye, ear, H, B = _him(t, awe, -0.8 * pull + 0.25 * np.sin(0.9 * t), t % 3.3 < 0.12)
    body = SIZE * body
    crowd = min(1.0, len(mob) / 5)
    hopping = 46 * crowd * abs(np.sin(6.5 * t))  # he takes his feet off the floor
    left = np.linspace(-30, FEET - 38, 30) + 1j * (
        SEA + 5 * np.sin(np.linspace(0, 5, 30) + 2 * t) * np.linspace(1, 0, 30)
    )
    world = np.concatenate([left, FEET + 1j * (SEA + hopping) + body, x + 1j * y])
    # the sea is full: every place is taken, but for one
    for j in range(5):
        for i in range(11):
            q = 60 + 98 * i + 1j * (SEA - 74 - 84 * j)
            ripple = 0.8 * (np.interp(q.real, wave.real, wave.imag) - SEA) * 0.6**j
            q += 1j * ripple + 5 * np.sin(1.3 * t + 0.8 * i + 1.7 * j)
            q += min(1.0, len(mob) / 5) * 11 * np.exp(1j * (9 * t + 2.3 * i + 4.1 * j))
            for o in out:  # they make room for whoever is missing
                d = q - o
                if abs(d) < 62:
                    q += d / (abs(d) + 1e-6) * (62 - abs(d)) * 0.8
            sh.dot(q, 13 - 1.2 * j, SNOW, 0.92 - 0.13 * j)
    if caught:
        _spark(sh, hole, 40, 1, t, 1, True)
    for k, _, o, _ in mob:
        _spark(sh, o, 27, 1, t + k, 1, True)
    sh.line(world, 11, SNOW)
    F = FEET + 1j * (SEA + hopping)
    sh.dot(F + SIZE * eye[0], 7.5 + 4 * awe, SNOW)
    sh.line([F + SIZE * eye[1] - 11 - 2j, F + SIZE * eye[1] + 9 + 3j], 7, SNOW)
    sh.line(F + SIZE * ear + 12 * np.exp(1j * np.linspace(-1.9, 1.9, 14)) * (-0.8 + 0.6j), 7, SNOW)
    # the arm and the rod grow out of the same line
    tip = st.Z(st.node[s.rod, f]) + 1j * 120 * pull
    hand = F + SIZE * B(160 + 262j) + 26j * pull
    sh.line(curve([F + SIZE * B(-8 + 318j), F + SIZE * B(54 + 250j), hand], 20), 11, SNOW)
    rod = curve([hand - 34 - 22j, hand, hand + 0.6 * (tip - hand) + (30 + 40 * pull) * 1j, tip], 30)
    sh.line(rod, 8, SNOW)
    for joints, up, _ in bobs(st, f):
        z = joints + (tip - joints[0])
        if HOOK - 0.15 < t < HOOK + 0.5:  # up it comes
            z = np.array([tip, (tip + e) / 2 + 20, e])
        sh.line(z, 4, SNOW)
        if not HOOK - 0.15 < t < HOOK + 0.5:
            hook = z[-1] + 13 * np.exp(1j * np.linspace(0.3, -3.6, 14)) - 13
            sh.line(hook, 5, SNOW)
    if caught:
        squash = 1 - 0.25 * max(0.0, 1 - (e.imag - SEA - 32) / 60)
        _spark(sh, e, 40, -1, t, squash)
        for m in range(3):
            if u == 0:
                sh.dot(e - 1j * 0 + 8 * np.exp(1j * (3 * t + 2.1 * m)) * 7, 4, SNOW, 0.8)
    for k, q, _, w in mob:
        _spark(sh, q, 27, -1, t + k, 1 - 0.25 * max(0.0, 1 - (q.imag - SEA - 32) / 60))
        if w == 0:
            for m in range(3):
                sh.dot(q + 40 * np.exp(1j * (4 * t + 2.1 * m + k)), 3.5, SNOW, 0.8)
    for k, v in enumerate(PAIRS):  # small flashes, one after another
        z = t - v[4]
        if 0 <= z < 0.9:
            q = _where(v[4] - 1e-3, k)[1].real + 1j * (SEA - 70)
            for a in np.arange(12) * np.pi / 6 + k:
                d = np.exp(1j * a)
                sh.line(
                    [q + (30 + 210 * z) * d, q + (30 + 210 * z + 55 * np.exp(-3 * z)) * d],
                    7,
                    SNOW,
                    float(np.exp(-3 * z)),
                )
            for m in (-1, 1):
                r = np.linspace(0, 120, 40)
                g = np.exp(1j * (0.5 + 0.7 * k)) * m
                sh.line(
                    q
                    + g
                    * (
                        40
                        + 620 * z
                        + r
                        + 1j * 15 * np.sin(r / 8 - 20 * t) * np.sin(np.pi * r / 120)
                    ),
                    6,
                    SNOW,
                    1 - z / 0.9,
                )
    if 0 <= since < 2.6:  # two photons, back to back
        q = hx + 1j * (SEA - 60)
        ray = 90 * np.exp(-3 * since)
        for a in np.arange(16) * np.pi / 8:
            d = np.exp(1j * a)
            sh.line(
                [q + (50 + 260 * since) * d, q + (50 + 260 * since + ray) * d],
                9,
                SNOW,
                float(np.exp(-2.5 * since)),
            )
        for m in (-1, 1):
            r = np.linspace(0, 190, 60)
            p = (
                q
                + m * (60 + 520 * since + r)
                + 1j
                * (190 * since + 0.36 * r + 24 * np.sin(r / 11 - 20 * t) * np.sin(np.pi * r / 190))
            )
            sh.line(p, 8, SNOW)
    if t > MEET + 1.5:  # his word for the hour
        q = F + SIZE * H(100 + 470j) + 190 + 120j
        z = oval(q, 104, 58, 0, True, 60)
        r = min(1.0, (t - MEET - 1.5) * 5)
        sh.line(
            np.concatenate(
                [
                    q + r * (z[36:] - q),
                    q + r * (z[:32] - q),
                    [q + r * (-122 - 74j)],
                    [q + r * (z[36] - q)],
                ]
            ),
            7,
            SNOW,
        )
        if r == 1:
            sh.text("Yes.", q - 18j, 60, SNOW)
