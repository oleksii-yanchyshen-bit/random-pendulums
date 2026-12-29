"""Hawking's party for time travellers: the invitations went out afterwards, nobody came,
and one of the balloons is a black hole that bends the picture behind it."""

import numpy as np
from scipy.ndimage import map_coordinates

from artists import K, SNOW, Sheet, bobs, loop, noise, oval, ramp, springs, zigzag, _UP, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

WORDS = "WELCOME TIME TRAVELLERS"
HUES = [col(c) for c in ("#ff5d6c", "#ffc94a", "#4fd0c0", "#ff8f3c", "#b78cff")]


def motion(rng):
    s, k = Scene(g=4.0, d=0.012, half=5.4), rng.uniform(0.85, 1.2)
    n = len(WORDS)
    x = np.linspace(-4.75, 4.75, n)
    s.cards = [s.node((u, 3.75 + 0.022 * u * u), 0.1, 0.12) for u in x]
    ends = [s.node((v, 4.6), 0.1) for v in (-5.5, 5.5)]
    for q in ends:
        s.drive[q] = _sway(rng, 0.12, 0.3, 0.5, 0.9)
    chain = [ends[0], *s.cards, ends[1]]
    for a, b in zip(chain, chain[1:]):
        s.edge(a, b, 95 * k, "thread")
    for i, q in enumerate(s.cards):
        s.vel[q] = (0, 2.2 * np.sin(3 * np.pi * i / n + rng.uniform(0, 1)))
        if i % 5 == 2:
            top = s.node((s.pts[q][0], 5.6), 0.1)
            s.drive[top] = ((0, 0), (1, 1), (0, 0))
            s.edge(top, q, 9, "hide")
    s.hole = s.node((2.3, 1.0), 0.4, 1.0)  # the black hole, a balloon like any other
    peg = s.node((3.0, -2.35), 0.1)
    s.drive[peg] = ((0, 0), (1, 1), (0, 0))
    s.edge(peg, s.hole, 7, "string")
    _home(s, s.hole, 5)
    s.vel[s.hole] = (rng.choice((-1, 1)) * rng.uniform(4.0, 5.5), rng.uniform(2, 3.5))
    s.balloons = []
    for j, (u, v) in enumerate(((-4.4, 1.7), (-3.2, 2.35), (-2.3, 1.2), (4.6, 0.5), (0.2, 2.35))):
        q = s.node((u, v), 0.3, 0.35)
        foot = s.node((u * 0.85, -2.35), 0.1)
        s.drive[foot] = ((0, 0), (1, 1), (0, 0))
        s.edge(foot, q, 5, "string")
        _home(s, q, 3.0)
        s.vel[q] = rng.normal(0, 2.6, 2)
        s.balloons.append(q)
    for a, b in ((0, 1), (1, 2), (0, 2)):
        s.edge(s.balloons[a], s.balloons[b], 6, "hide")
    s.hero = s.node((0, -0.75), 0.4, 2.0)
    _home(s, s.hero, 26)
    s.vel[s.hero] = (rng.uniform(1, 2), 0)
    for i in (3, 9, 13, 19):  # glasses and canapes hang from the banner
        s.bob(s.cards[i], rng, 0.62, 3)
    return s


def ground(st):
    n = noise(4, 60)[..., None]
    im = ramp(_UP, ((0, "#3a1650"), (0.45, "#5b2470"), (1, "#22103e"))) + 0.02 * n
    sh = Sheet(_byte(im))
    for x in range(-40, W + 80, 72):  # striped wallpaper with little hourglasses
        sh.fill([x, x + 34, x + 34 + 1080j, x + 1080j], col("#ffffff"), 0.035)
        for y in range(330, W, 96):
            z = x + 17 + 1j * (y + (x // 72 % 2) * 48)
            sh.fill([z - 9 + 13j, z + 9 + 13j, z - 9 - 13j, z + 9 - 13j], col("#ffd98a"), 0.20)
    door = np.array([40 + 250j, 215 + 250j, 215 + 640j, 40 + 640j])
    sh.fill(door + (-12 + 0j), col("#2a0f3a"))  # the door is open, and nobody is there
    sh.glow(door, col("#ffe9b0"), 60, 0.5)
    sh.fill(door, col("#ffeec4"))
    sh.fill([40 + 250j, 215 + 250j, 330 + 60j, -40 + 60j], col("#ffeec4"), 0.25)
    sh.fill([215 + 250j, 290 + 215j, 290 + 690j, 215 + 640j], col("#7a3a8c"), 1, col("#2a0f3a"), 5)
    sh.dot(275 + 440j, 9, col("#ffc94a"))
    c = 855 + 640j  # the clock stopped at noon, UT
    sh.dot(c, 70, col("#f7ecd2"), 1, 1, 0, col("#2a0f3a"), 9)
    for a in np.arange(12) * np.pi / 6:
        sh.line([c + 52 * np.exp(1j * a), c + 60 * np.exp(1j * a)], 5, K)
    return sh.image


def _lens(sh, c, r):
    """Light from behind passes the hole on curved paths: the real deflection, 1/r."""
    R = 3.4 * r
    x0, x1 = int(max(0, c.real - R)), int(min(W, c.real + R))
    y0, y1 = int(max(0, W - c.imag - R)), int(min(W, W - c.imag + R))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = x - c.real, y - (W - c.imag)
    d2 = dx * dx + dy * dy + 1
    d = np.sqrt(d2)
    ein = (1.55 * r) ** 2 * np.clip((R - d) / (0.55 * R), 0, 1)
    k = 1 - ein / d2
    src = [np.clip(W - c.imag + dy * k, 0, W - 1), np.clip(c.real + dx * k, 0, W - 1)]
    old = sh.im[..., :3].copy()
    bright = 1 + 0.9 * np.exp(-(((d - 1.5 * r) / (0.28 * r)) ** 2))
    for j in range(3):
        v = map_coordinates(old[..., j].astype(np.float32), src, order=1) * bright
        sh.im[y0:y1, x0:x1, j] = np.clip(v, 0, 255).astype(np.uint8)


def _balloon(sh, z, c, foot):
    up = (z - foot) / abs(z - foot)
    X = lambda x, y: z + up * (y - 1j * x)
    skin = loop(
        [X(x, y) for x, y in ((0, 74), (58, 34), (46, -34), (0, -72), (-46, -34), (-58, 34))], 60
    )
    sh.volume(skin, c, 0.9, c * 0.45)
    sh.fill([X(0, -68), X(-12, -88), X(12, -88)], c * 0.7)
    sh.dot(X(-24, 32), 15, SNOW, 0.55, 0.55, np.angle(up) + 0.7)


def _treat(sh, q, up, kind):
    X = lambda x, y: q + up * (y - 1j * x)
    if kind % 2 == 0:  # champagne that nobody drinks
        sh.fill([X(-15, 32), X(15, 32), X(9, -14), X(-9, -14)], col("#fff3c8"), 0.55, SNOW, 3)
        sh.fill([X(-13, 18), X(13, 18), X(8, -12), X(-8, -12)], col("#ffd25a"))
        sh.line([X(0, -14), X(0, -40)], 4, SNOW)
        sh.line([X(-14, -41), X(14, -41)], 5, SNOW)
        for j in range(3):
            sh.dot(X(5 * (j - 1), 2 + 6 * j), 2.4, SNOW)
    else:  # an hourglass
        for m in (-1, 1):
            sh.fill([X(-20, 30 * m), X(20, 30 * m), X(0, 0)], col("#d8f0ff"), 0.6, SNOW, 3)
            sh.line([X(-24, 32 * m), X(24, 32 * m)], 8, col("#c98a3c"))
        sh.fill([X(-16, -28), X(16, -28), X(0, -10)], col("#ffc94a"))


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    c = 855 + 640j
    for a, l, w in ((np.pi / 2 - 0.5 * t, 48, 5), (np.pi / 2 - 0.06 * t, 34, 9)):
        sh.line([c, c + l * np.exp(1j * a)], w, K)
    feet = {b: a for (a, b), look in zip(s.edges, s.look) if look == "string"}
    for q in s.balloons:
        a, b = z[feet[q]], z[q] - 80j
        sh.line(zigzag(a, b, 13, 9, 0.3), 3.2, col("#e8c8ff"))
    for j, q in enumerate(s.balloons):
        _balloon(sh, z[q], HUES[j % 5], z[feet[q]])
    for a, b, u in springs(st, f, "thread"):
        sh.line(zigzag(a, b, 3, 7, 0.1), 3.5, col("#ffe2a0"))
    for i, q in enumerate(s.cards):
        if WORDS[i] == " ":
            continue
        d = z[s.cards[min(i + 1, len(WORDS) - 1)]] - z[s.cards[max(i - 1, 0)]]
        e = d / abs(d)
        flag = [z[q] + e * v for v in (-21 + 2j, 21 + 2j, 21 - 46j, -21 - 46j)]
        sh.fill(flag, HUES[i % 5], 1, col("#2a0f3a"), 2.5)
        sh.text(WORDS[i], z[q] - 37j * e, 34, col("#2a0f3a"), 1, np.angle(e), "DejaVu Serif")
    for joints, up, i in bobs(st, f):
        sh.line(joints, 4, col("#ffe2a0"))
        sh.dot(joints[1], 8, col("#ff8f3c"))
        _treat(sh, joints[-1], up, i)
    b = z[s.hole]
    a = z[feet[s.hole]]
    sh.line(zigzag(a, b, 13, 9, 0.3), 3.2, col("#e8c8ff"))
    R = 74 * (1 + 0.02 * np.sin(9 * t))
    _lens(sh, b, R)
    disc = oval(b, 2.05 * R, 0.40 * R, 0.22, True, 90)
    sh.glow(oval(b, 1.5 * R, 1.5 * R), col("#ff9a3c"), 26, 0.35)
    sh.ring(b, 1.27 * R, 15, col("#ff9a3c"), 0.9)
    sh.ring(b, 1.22 * R, 6, col("#fff0c0"))
    sh.dot(b, 1.12 * R, np.zeros(3))
    front = disc[45:]
    thin = np.sin(np.linspace(0, np.pi, len(front))) ** 0.6
    sh.tape(front, 24 * thin, col("#ff8a2c"))
    sh.tape(front, 11 * thin, col("#fff0c0"))
    for j in range(7):  # pairs at the horizon: one falls, one leaves
        life = (0.33 * t + j / 7) % 1
        ang = 2.4 * j + 1.7 * int(0.33 * t + j / 7)
        e = np.exp(1j * ang)
        out, into = b + e * R * (1.15 + 3.0 * life), b + e * R * max(0.3, 1.15 - 1.3 * life)
        fade = min(1, 3 * (1 - life))
        if life < 0.35:
            sh.line(zigzag(into, out, 5, 6), 2.5, SNOW, 1 - life / 0.35)
        sh.dot(out, 8, col("#8ff0ff"), fade)
        sh.dot(into, 6, col("#ff6a8a"), max(0, 1 - 1.6 * life))
    # the man at the far side of the table, in his chair
    h = z[s.hero]
    r, rot = 128, _tilt(st, s.hero, f)
    for m in (-1, 1):  # the posts of the headrest
        sh.line([h + r * (0.55 * m - 0.6j), h + r * (0.55 * m + 0.6j)], 13, col("#9aa0b4"))
    seat = loop(
        [
            h + r * v
            for v in (-1.45 - 2.4j, -1.5 - 0.9j, -0.8 - 0.55j, 0.8 - 0.55j, 1.5 - 0.9j, 1.45 - 2.4j)
        ],
        50,
    )
    sh.fill(seat, col("#1c1a26"), 1, col("#0c0a12"), 5)
    sh.fill(
        loop(
            [
                h + r * v
                for v in (
                    -0.95 + 0.1j,
                    -0.8 + 0.7j,
                    0.2 + 0.95j,
                    0.9 + 0.5j,
                    0.85 - 0.3j,
                    -0.7 - 0.4j,
                )
            ],
            40,
        ),
        col("#2b2838"),
    )
    _sit(sh, st, h, r, rot, t, st.look(st.node[s.hero, f], f))
    # the table, with a place laid for everybody
    sh.fill([-20 + 0j, W + 20, W + 20 + 268j, -20 + 268j], col("#f6ead6"))
    sh.fill([-20 + 256j, W + 20 + 256j, W + 20 + 276j, -20 + 276j], col("#fffaf0"))
    for x in range(-10, W, 60):
        sh.fill(loop([x + 256j, x + 60 + 256j, x + 30 + 222j], 20), col("#fffaf0"))
    for j, x in enumerate((130, 335, 760, 960)):
        q = x + 178j
        sh.dot(q, 82, col("#d8c4e4"), 0.8, 0.32)
        sh.dot(q + 6j, 78, SNOW, 1, 0.32, 0, col("#b48cc8"), 4)
        name = [q + v for v in (-46 + 12j, 46 + 12j, 40 + 58j, -40 + 58j)]
        sh.fill(name, SNOW, 1, col("#5b2470"), 3)
        sh.text("?", q + 20j, 36, col("#5b2470"), 1, 0, "DejaVu Serif")
    q = 215 + 62j  # a cake for the guests who are late
    sh.dot(q - 20j, 105, SNOW, 1, 0.25, 0, col("#b48cc8"), 4)
    for w, y, c in ((84, 0, "#ff8fa8"), (56, 38, "#fff0d8")):
        sh.fill(
            loop([q + 1j * y + v for v in (-w - 18j, w - 18j, w + 22j, -w + 22j)], 60),
            col(c),
            1,
            col("#5b2470"),
            4,
        )
        for x in np.linspace(-w + 14, w - 14, 5):
            sh.dot(q + x + 1j * (y + 16), 7, SNOW)
    for x in (-24, 0, 24):
        sh.line([q + x + 58j, q + x + 84j], 6, HUES[2])
        sh.dot(q + x + 1j * (94 + 2 * np.sin(11 * t + x)), 7, HUES[1], 1, 1.7)
    q = 872 + 72j  # his computer says what he picks
    sh.fill(
        [q + v for v in (-128 - 48j, 128 - 48j, 128 + 58j, -128 + 58j)],
        col("#1c1a26"),
        1,
        col("#5b2470"),
        4,
    )
    sh.fill([q + v for v in (-114 - 36j, 114 - 36j, 114 + 46j, -114 + 46j)], col("#0e3a5c"))
    said = "Is anybody here?"[: int(9 * (t % 5))]
    sh.text(
        "> " + said + ("_" if int(3 * t) % 2 else ""),
        q - 6j,
        20,
        col("#8ff0ff"),
        1,
        0,
        "DejaVu Sans Mono",
    )
    card = np.array([-150 - 60j, 150 - 60j, 150 + 60j, -150 + 60j]) * np.exp(0.03j) + 545 + 80j
    sh.glow(card - 6j, K, 8, 0.4)
    sh.fill(card, SNOW, 1, col("#c98a3c"), 5)
    sh.text("28 June 2009", 545 + 92j, 32, col("#3a1650"), 1, 0.03, "DejaVu Serif")
    sh.text("12:00 UT · no RSVP required", 546 + 54j, 18, col("#3a1650"), 1, 0.03, "DejaVu Serif")
