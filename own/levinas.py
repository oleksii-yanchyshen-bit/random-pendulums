"""Ethics begins with "after you": a shadow theatre where two people bow at a door for ever.
Everything is black paper but the face, and the face of the Other is never the same."""

import numpy as np

from artists import Flat, Sheet, bobs, loop, noise, oval, springs, zigzag, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home, _sway

DARK = col("#0d0a10")
OTHERS = ("arendt", "ramanujan", "kahlo", "skovoroda", "curie", "turing", "weil", "han")


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.hips, s.heads, s.hands = [], [], []
    push = rng.uniform(5.6, 6.6)
    for m in (-1, 1):
        hip = s.node((2.95 * m, -2.3), 0.3, 1.5)
        _home(s, hip, 60)
        head = s.node((2.75 * m, 0.75), 0.4, 1.4)
        s.edge(hip, head, 90, "hide")
        for x, k in ((5.8, 16), (-0.6, 10)):  # muscles that let the back sway
            post = s.node((x * m, 0.9), 0.1)
            s.drive[post] = ((0, 0), (1, 1), (0, 0))
            s.edge(post, head, k, "hide")
        s.vel[head] = (-push, 0.0) if m < 0 else (-push, 0.0)  # one bows, the other rises
        hand = s.node((1.6 * m, -1.2), 0.15, 0.25)
        s.edge(hip, hand, 26, "hide")
        s.edge(head, hand, 26, "hide")
        s.pendulum(hand, 0.42, rng.uniform(-1.2, 1.2), (0.12, 0.2), rng.uniform(-4, 4))
        s.hips.append(hip), s.heads.append(head), s.hands.append(hand)
    s.edge(*s.heads, 6.5, "face")  # what ties them, and never lets them merge
    s.lamp = s.node((0, 5.3), 0.2)
    s.drive[s.lamp] = _sway(rng, 0.12, 0.03, 0.2, 0.35)
    s.pendulum(s.lamp, 0.62, rng.choice((-1, 1)) * rng.uniform(0.25, 0.45), (0.15, 0.25), 0)
    s.bells = []
    for x in (-4.3, 4.3):
        q = s.node((x, 4.3), 0.15, 0.4)
        top = s.node((x, 5.4), 0.1)
        s.drive[top] = _sway(rng, 0.15, 0.2)
        s.edge(top, q, 30, "coil")
        s.bob(q, rng, 0.6, 4)
    return s


def _doorway(k):
    w, y0, y1 = 158 * k, 470 - 330 * k, 470 + 335 * k
    top = 540 + 1j * (y1 - w) + w * np.exp(1j * np.linspace(0, np.pi, 40))
    return np.concatenate([[540 + w + 1j * y0], top, [540 - w + 1j * y0]])


def ground(st):
    n = noise(9, 2, 30)
    d = np.hypot(_COLS - 540, (W - _ROWS) - 520) / W
    im = col("#8a4a1e") * (1.05 - 1.25 * d)[..., None] + 0.018 * n[..., None]
    sh = Sheet(_byte(im))
    tones = [np.array([1.0, 0.72, 0.36]), np.array([1.0, 0.95, 0.78])]
    for j in range(9):  # door behind door: totality has no last one
        k, u = 0.72**j, j / 8
        q = _doorway(k)
        sh.fill(q, DARK * (1 - u) + col("#c87a34") * u)
        inner = 540 + 1j * 470 + (q - 540 - 470j) * 0.90
        sh.glow(inner, tones[0] * (1 - u) + tones[1] * u, max(1, 9 * k), 1)
        sh.fill(inner, (tones[0] * (0.62 + 0.38 * u)) * (1 - u) + tones[1] * u)
    return sh.image


def _person(sh, hip, head, hand, m, st, name, t, talk, look, light):
    """A paper puppet: coat, arm, hat in the hand; only the face takes the light."""
    e = (head - hip) / abs(head - hip)
    X = lambda x, y: hip + e * (y - 1j * x * m)  # x>0 is away from the door
    L = abs(head - hip)
    for x, y in ((-46, 150), (52, 118)):  # legs
        foot = hip + m * x + 0j
        foot = foot.real + 1j * 140
        sh.line([X(-8 if x < 0 else 18, 10), (hip.real + m * (x * 0.7)) + 1j * 236, foot], 48, DARK)
        sh.fill(
            loop([foot + m * v for v in (24 + 0j, 24 + 24j, -20 + 26j, -66 + 4j, -66 + 0j)], 30),
            DARK,
        )
    coat = [
        X(-58, L - 118),
        X(-74, 110),
        X(-50, -30),
        X(-70, -92),
        X(96, -112),
        X(74, -20),
        X(92, 90),
        X(74, L - 112),
        X(0, L - 80),
    ]
    sh.fill(loop(coat, 90), DARK)
    arm = curve([X(10, L - 140), X(-40, L - 215), hand], 24)
    sh.tape(arm, np.linspace(52, 30, 24), DARK)
    sh.dot(hand, 19, DARK)
    if name is None:
        return
    r = 104
    warm = np.array([1.08, 0.92, 0.68])
    lit = lambda c: warm * (0.12 + 0.55 * np.asarray(c) + 0.45 * np.dot(c, (0.3, 0.55, 0.15)))
    g = lambda c: np.clip(DARK + (lit(c) - DARK) * light, 0, 1)
    sh.glow(
        loop([head + 1.25 * r * v for v in (1, 1j, -1, -1j)], 30), col("#ffd48a"), 34, 0.55 * light
    )
    portrait(Flat(sh, g, 1.0), head, r, np.angle(e) - np.pi / 2, talk, look, t, name, False)


def _hat(sh, joints, up, m):
    sh.line(joints, 6, DARK)
    X = lambda x, y: joints[-1] + 34 * up * (y - 1j * x)
    sh.fill(loop([X(-1.7, 0.55), X(1.7, 0.55), X(1.7, 0.25), X(-1.7, 0.25)], 30), DARK)
    sh.fill(
        [X(-0.95, 0.4), X(0.95, 0.4), X(0.85, -1.0), X(0.3, -0.8), X(-0.3, -0.8), X(-0.85, -1.0)],
        DARK,
    )
    sh.line([X(-0.93, 0.12), X(0.93, 0.12)], 8, col("#c8642a"))


def paint(sh, st, f, t):
    s, z = st.s, st.Z(st.node[:, f])
    links = list(bobs(st, f))
    joints, up, _ = links[2]  # the lamp; its light goes where it swings
    tip, d = joints[-1], -up
    cone = [
        tip + 16j * d,
        tip + d * 1500 * np.exp(0.42j),
        tip + d * 1500 * np.exp(-0.42j),
        tip - 16j * d,
    ]
    sh.fill(cone, col("#ffe6a8"), 0.17)
    sh.fill([0, W, W + 140j, 0 + 140j], DARK)
    pool = tip + d * (tip.imag - 80) / max(0.3, -d.imag)
    sh.glow(oval(pool, 300, 34), col("#b8743a"), 22, 0.55)
    sh.line(joints, 6, DARK)
    sh.dot(joints[1], 10, DARK)
    sh.fill(loop([tip - 26 * d, tip + 44j * d + 22 * d, tip - 44j * d + 22 * d], 30), DARK)
    sh.dot(tip + 20 * d, 17, col("#fff4cc"))
    heads = z[s.heads]
    for a, b, u in springs(st, f, "face"):  # face to face
        e = (b - a) / abs(b - a)
        q = zigzag(a + 118 * e, b - 118 * e, 13, 24 - 14 * np.clip(u, -0.5, 0.6))
        sh.line(q, 9, DARK)
        sh.line(q, 4, col("#ffcf7a"))
    # whoever leans to the door is the one who says it
    X = np.array([st.node[q] for q in s.heads]).real
    lean = np.array([X[0] - X[0].mean(), X[1].mean() - X[1]])
    who = bool(lean[0, f] > lean[1, f])
    y = lean[1]  # a new Other with every deepest bow
    turns = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 0.35)) + 1
    turns = turns[np.diff(turns, prepend=-99) > 40]
    dim = np.clip(np.abs(turns - f).min() / 4, 0, 1) if len(turns) else 1.0
    other = OTHERS[(np.searchsorted(turns, f, "right")) % len(OTHERS)]
    for j, m in enumerate((-1, 1)):
        speaks = who == (j == 0)
        name = (st.person or "levinas") if j == 0 else other
        look = complex(0.8 * -m, 0.05)
        _person(
            sh,
            z[s.hips[j]],
            heads[j],
            z[s.hands[j]],
            m,
            st,
            name,
            t,
            (0.12 + 0.12 * np.sin(9 * t)) if speaks else 0.02,
            look,
            1.0 if j == 0 else dim,
        )
        _hat(sh, *links[j][:2], m)
    for a, b, u in springs(st, f, "coil"):
        sh.line(zigzag(a, b, 6, 12), 6, DARK)
    for (joints, up, k), c in zip(links[3:], ("#ffcf7a", "#c8642a")):  # paper birds
        sh.line(joints, 5, DARK)
        sh.dot(joints[1], 10, DARK)
        B = lambda x, y: joints[-1] + 40 * up * (y - 1j * x)
        flap = 0.5 * np.sin(5 * t + k)
        sh.fill(
            loop(
                [
                    B(-1.3, 0),
                    B(-0.2, 0.35),
                    B(0.9, 0.3),
                    B(1.45, 0.1),
                    B(0.8, -0.2),
                    B(-0.3, -0.35),
                ],
                40,
            ),
            DARK,
        )
        sh.fill([B(-0.5, 0.1), B(0.55, 0.1), B(-0.35, 1.6 + 1.5 * flap)], DARK)
        sh.fill([B(-0.9, 0), B(-1.9, 0.45), B(-1.8, -0.25)], DARK)
        sh.dot(B(0.9, 0.12), 4, col(c))
    j = 0 if who else 1
    amount = np.clip(abs(lean[0, f] - lean[1, f]) * 1.6 - 0.2, 0, 1)
    q = heads[j].real * 0.55 + 540 * 0.45 + 1j * (heads[j].imag + 175)
    sh.text(
        "Après vous…" if j == 0 else "Non, après vous!",
        q,
        44,
        col("#fff0c4"),
        float(amount),
        0.0,
        "DejaVu Serif",
    )


def finish():
    y, x = _ROWS / W - 0.5, _COLS / W - 0.5
    edge = np.clip(1.25 - 1.5 * (x * x + y * y), 0, 1)[..., None]
    grain = 0.012 * noise(1, 1.1)[..., None]

    def go(im):
        return _byte((im / 255.0) * edge + grain)

    return go
