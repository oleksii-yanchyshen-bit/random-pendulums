"""Five string theories hang on the wall like five prints from one screen, and with them the sixth, in eleven
dimensions: each has its own colours and swears that it is the real one. Springs of duality pull
them together, and they turn out to be one picture. After Warhol, tin of soup included."""

import numpy as np

from artists import loop, noise, oval, zigzag, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, SILVER = col("#141216"), col("#c9ccd2")
# name, ground, skin, second skin, hair, shirt
PRINTS = (
    ("TYPE I", "#ff5fa2", "#ffe14d", "#ff9a3c", "#1f4fd8", "#19b5a5"),
    ("TYPE IIA", "#17b8c4", "#ff8fc0", "#e8407e", "#ffe14d", "#e8432e"),
    ("TYPE IIB", "#ffd21f", "#7fe0d2", "#2aa79b", "#e8407e", "#6b3fd0"),
    ("SO(32)", "#7a4fe0", "#ffb35c", "#ff6f3c", "#8ee04f", "#ffe14d"),
    ("E8 × E8", "#f2542d", "#c7f06a", "#6fbf3f", "#2b2f8f", "#ff9fd0"),
    ("11D", "#1f8a5b", "#fdf6e3", "#e9c9a8", "#ff5fa2", "#1f4fd8"),
)
SPOTS = [(-3.55, 2.6), (0.0, 2.6), (3.55, 2.6), (3.55, -2.6), (0.0, -2.6), (-3.55, -2.6)]
CLAIM = ("I'M REAL!", "NO, ME!", "ME!", "ME!", "ME, TWICE!", "ONE MORE...")
JOIN, PART = 6.4, 11.6


def motion(rng):
    s, k = Scene(g=0.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.cards = []
    for i, (x, y) in enumerate(SPOTS):
        q = s.node((x, y), 0.3, 1.0)
        _home(s, q, 9.0)
        a = rng.uniform(0, 2 * np.pi)
        s.vel[q] = tuple(rng.uniform(1.0, 1.4) * np.array([np.cos(a), np.sin(a)]))
        s.cards.append(q)
    for i in range(6):  # the web of dualities
        s.edge(s.cards[i], s.cards[(i + 1) % 6], 6 * k, "dual")
    top = s.node((0.0, 6.4), 0.1)
    s.drive[top] = _sway(rng, 0.1, 0.05, 0.4, 0.6)
    s.pendulum(
        top, 1.2, rng.uniform(0.6, 0.9), (0.1, 0.3), 0
    )  # a lamp, out of sight: it only moves the shadows
    return s


def ground(st):
    im = np.ones((W, W, 3)) * col("#efeae2")
    return _byte(im * (1 + 0.02 * noise(4, 0.8))[..., None])


def _blend(t):
    ease = lambda u: u * u * (3 - 2 * u)
    a, b = np.clip((t - JOIN) / 1.1, 0, 1), np.clip((t - PART) / 0.7, 0, 1)
    return float(ease(a) - ease(b))


def _tones(p):
    skin, dark, hair, shirt = (col(c) for c in p[2:])

    def tone(v):
        v = np.clip(v, 0, 1)
        g = float(np.dot(v, (0.35, 0.5, 0.15)))
        if v[0] - v[2] > 0.11 and g > 0.38:
            return skin if g > 0.60 else dark
        return INK if g < 0.20 else (hair if g < 0.55 else shirt)

    return tone


def _string(sh, q, i, t, c):
    """What each theory is made of: an open string, closed ones, two halves, or a skin."""
    a = np.linspace(0, 2 * np.pi, 60)
    if i == 0:
        x = np.linspace(-1, 1, 40)
        z = q + 40 * x + 16j * np.sin(3 * np.pi * x + 6 * t)
        sh.line(z, 9, INK)
        sh.dot(z[0], 9, c), sh.dot(z[-1], 9, c)
    elif i == 5:
        u = np.linspace(-1, 1, 5)
        at = lambda x, y: q + 42 * x + 10 * y + 1j * (20 * y + 9 * np.sin(3 * x + 5 * t + 2 * y))
        for v in u:
            sh.line([at(x, v) for x in u], 5, INK)
            sh.line([at(v, y) for y in u], 5, INK)
    else:
        n = i + 1
        z = q + (27 + 9 * np.sin(n * a + 5 * t)) * np.exp(1j * a)
        sh.line(z, 9, INK)
        if i == 4:
            sh.line(z + 22, 9, c)


def _card(sh, st, f, t, i, c, u, big=1.0):
    name, *_ = PRINTS[i]
    p = PRINTS[i]
    turn = 0.05 * np.sin(1.3 * t + i) * (1 - u) + 2 * _tilt(st, st.s.cards[i], f, 0.03)
    e = big * np.exp(1j * turn)
    box = np.array([-165 - 245j, 165 - 245j, 165 + 245j, -165 + 245j])
    sh.fill(c + e * box + 9 - 11j, INK, 0.28)
    sh.fill(c + e * box, col(p[1]))
    shift = (5 + 3 * np.sin(1.1 * t + 2 * i)) * np.exp(
        1j * (i + 0.4 * t)
    )  # printed a little beside itself
    h = c + e * (0 - 78j)
    head = loop(
        [
            h + e * 80 * complex(*v)
            for v in (
                (0, 1.62),
                (0.8, 1.3),
                (0.92, 0.2),
                (0.6, -0.9),
                (0, -1.25),
                (-0.6, -0.9),
                (-0.92, 0.2),
                (-0.8, 1.3),
            )
        ],
        60,
    )
    sh.fill(head + 2.4 * shift, col(p[4]), 0.9)
    _sit(
        sh,
        st,
        h + shift,
        80 * big,
        turn + 0.10 * np.sin(1.6 * t + 1.1 * i),
        t,
        0.8 * np.exp(1j * (0.7 * t + i)),
        True,
        _tones(p),
        1.5,
    )
    edge = np.append(c + e * box, c + e * box[0])
    sh.line(edge, 7, INK)
    if big == 1:
        sh.text(name, c + e * 196j, 38, INK, 1, turn)
        _string(sh, c + e * (98 + 118j), i, t, col(p[2]))


def _tin(sh, q, h, t):
    """Condensed."""
    e = h * np.exp(0.10j * np.sin(4 * t))
    a = np.linspace(0, np.pi, 24)
    cap = lambda y, m: [complex(0.36 * np.cos(v), y + m * 0.09 * np.sin(v)) for v in a]
    low, top = cap(-0.5, -1), cap(0.5, -1)
    mid = cap(0.02, -1)
    side = lambda u, v, c: sh.fill(q + e * np.array(u + v[::-1]), c, 1, INK, 5)
    side(low, mid, col("#fbf7ee"))
    side(mid, top, col("#d8202c"))
    sh.fill(oval(q + e * 0.5j, 0.36 * h, 0.09 * h, np.angle(e)), SILVER, 1, INK, 5)
    sh.dot(q + e * -0.06j, 0.115 * h, col("#e6b73c"), 1, 1, 0, INK, 4)
    sh.text("M", q + e * (-0.105j), 0.15 * h, INK, 1, np.angle(e))
    sh.text("theory", q + e * 0.17j, 0.155 * h, col("#fbf7ee"), 1, np.angle(e), "DejaVu Serif")
    sh.text("CONDENSED", q + e * (-0.38j), 0.075 * h, col("#d8202c"), 1, np.angle(e))


def paint(sh, st, f, t):
    s = st.s
    u = _blend(t)
    spots = st.Z(st.node[s.cards, f])
    c = spots + (540 + 540j - spots) * u
    shake = 9 * np.sin(38 * t) * np.exp(-3 * abs(t - JOIN - 1.05)) if t > JOIN + 1.0 else 0
    for i in range(6):  # coils of duality
        a, b = c[i], c[(i + 1) % 6]
        if abs(b - a) > 60:
            z = zigzag(a, b, 10, 20)
            sh.line(z, 15, INK)
            sh.line(z, 7, col(PRINTS[i][1]))
    if u < 0.97:
        for i in range(6):
            _card(sh, st, f, t, i, c[i], u)
        if u < 0.02:
            for i in range(6):  # each one swears that it is the real one
                w = (t * 0.62 + i * 0.41) % 2.4
                if w < 1.0 and (t < JOIN - 0.3 or t > PART + 1.0):
                    g = min(1.0, w * 7)
                    q = c[i] + 1j * -205 + (0 if i in (1, 4) else 0)
                    half = 40 + 12.5 * len(CLAIM[i])
                    sh.fill(oval(q, half * g, 34 * g, 0.03, True), col("#fbf7ee"), 1, INK, 6)
                    if g == 1:
                        sh.text(CLAIM[i], q - 11j, 31, INK)
    if u >= 0.97:
        since = t - JOIN - 1.05
        sh.im[..., :3] = _byte(np.ones(3) * SILVER)
        r = np.arange(24) * np.pi / 12 + 0.25 * t  # all the colours at once
        for k in range(24):
            sh.fill(
                540
                + 540j
                + 900 * np.array([0, np.exp(1j * r[k]), np.exp(1j * (r[k] + np.pi / 12))]),
                col(PRINTS[k % 6][1]),
            )
        pop = 1 + 0.12 * np.exp(-4 * since) * np.cos(20 * since)
        h = 540 + 505j + shake
        for k in range(6):  # six screens, one over another
            d = (26 * np.exp(-1.2 * since) + 9) * np.exp(1j * (np.pi * k / 3 + 1.2 * t))
            z = (
                h
                + d
                + 215
                * pop
                * (1.18 * np.exp(1j * np.linspace(0, 2 * np.pi, 60)) * np.array([0.86]) + 0.18j)
            )
            sh.fill(z, col(PRINTS[k][1]), 0.92)
        _sit(
            sh, st, h, 215 * pop, 0.06 * np.sin(2.2 * t), t, 0.7 * np.exp(1.2j * t), True, None, 1.6
        )
        words = ("MAGIC?", "MYSTERY?", "MEMBRANE?")
        for k, (w, q) in enumerate(zip(words, (200 + 965j, 850 + 975j, 245 + 850j))):
            if since > 0.6 + 0.75 * k:
                q = q + 6 * np.exp(1j * (3 * t + k))
                sh.text(w, q + 4 - 5j, 66, INK, 1, 0.08 * (-1) ** k)
                sh.text(w, q, 66, col("#fbf7ee"), 1, 0.08 * (-1) ** k)
        _tin(sh, 885 + 300j + 40j * abs(np.sin(4 * t)), 330 * pop, t)


def finish():
    y, x = np.mgrid[:W, :W]
    dots = 0.5 + 0.25 * (np.cos((x + y) * 0.62) + np.cos((x - y) * 0.62))
    grain = noise(5, 0.7)
    dry = np.clip(noise(7, 2, 18) - 1.7, 0, 1) * 0.35  # where the squeegee ran dry
    k = (1 - 0.055 * dots + 0.022 * grain).astype(np.float32)[..., None]
    dry = dry.astype(np.float32)[..., None]

    def done(im):
        v = im.astype(np.float32) / 255 * k
        return _byte(v + (0.93 - v) * dry)

    return done
