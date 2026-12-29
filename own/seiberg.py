"""One portrait, two theories. It can be wound of red thread, which is electric, or of blue, which is
magnetic: rays of a charge, rings of a current. When one is a hopeless tangle, the other is calm, and it is
the same face. Each kitten has its own thread to pull. Thread on nails."""

import numpy as np

from artists import Sheet, loop, noise, oval, _blur, _byte
from oscillators import hang, network, swarm
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit

CLOTH, RED, BLUE, INK = col("#f6eddb"), col("#cf1f2e"), col("#1748b0"), col("#1c1822")
MID, HOOP = 540 + 590j, 448
SWAP = 3.75
RAYS, RINGS = 210, 62
KNOTS = 13
CATS = (150 + 118j, 930 + 118j)


def motion(rng):
    s = Scene(g=4.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 0.4), 0.4, 1.4)
    _home(s, s.hero, 10)
    s.vel[s.hero] = (rng.uniform(0.7, 1.2) * rng.choice((-1, 1)), 0.8)
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    plate = Sheet(255)
    _sit(plate, st, 540 + 575j, 300, 0.0, 0.6, 0.15 + 0.05j, True, None, 2.4)
    p = plate.im[..., :3].astype(np.float32) / 255
    g = p @ np.array([0.4, 0.45, 0.15], np.float32)
    g = np.where(p.min(-1) > 0.985, 0.93, 0.80 * g)  # what is not he, stays light
    st.dark = _blur(np.clip(1.12 * (1 - g) - 0.02, 0, 1), 1.0)
    st.way = [r.uniform(0, 6.28, (3, n)) for n in (RAYS, RINGS)]
    st.mode = r.integers(1, 4, RAYS), r.integers(3, 9, RINGS)
    # beads on double rods between the threads
    a = np.linspace(0.15, 0.85, KNOTS) * np.pi
    st.pin = MID + HOOP * np.exp(1j * a)
    ang = swarm(
        st.T,
        r.uniform(0.8, 2.9, (2, KNOTS)) * r.choice((-1, 1), KNOTS),
        r.uniform(-3, 3, (2, KNOTS)),
        (0.9, 0.9),
        9.0,
        0.0,
    )
    long = r.uniform(80, 135, KNOTS)
    st.one, st.two = hang(st.pin, ang, long, long)
    # loose ends in the paws of the kittens
    z, edges, held = [], [], []
    for k, q in enumerate(CATS):
        m = len(z)
        end = MID + HOOP * np.exp(1j * (np.pi * (1.22 if k == 0 else 1.78)))
        z += list(q + 40j + (end - q - 40j) * np.linspace(0, 1, 16))
        edges += [(m + i, m + i + 1) for i in range(15)]
        held += [m, m + 15]
    base = np.array(z)
    phase = r.uniform(0, 6.28, len(z))

    def tug(t, q, v):
        w = np.repeat([_wild(t, 0), _wild(t, 1)], 16)
        return w * (9000 * np.sin(9 * t + 1.3 * phase) + 9000j * np.sin(7 * t + phase))

    st.yarn = network(st.T, base, edges, 1500.0, 12.0, 1.0, 0, 200.0, 1.0, held, tug, 24)
    im = CLOTH * (1 + 0.02 * noise(3, 0.8) + 0.02 * noise(4, 40))[..., None]
    return _byte(im)


def _wild(t, k):
    """How badly the thread k is being pulled, 0 to 1: the two take turns."""
    s = np.sin(np.pi * t / SWAP) * (1 if k == 0 else -1)
    return float(np.clip(0.5 + 3.2 * s, 0.0, 1.0))


def _threads(sh, st, f, t, k, c):
    """Rays, the field of a charge, or rings, the field of a current; as thick as his face is dark."""
    w = _wild(t, k)
    p, mode = st.way[k], st.mode[k][:, None]
    if k == 0:
        a = 2 * np.pi * np.arange(RAYS)[:, None] / RAYS
        r = np.linspace(16, HOOP, 150)[None]
        z, gap = r * np.exp(1j * a), 2 * np.pi * r / RAYS
        side = 1j * np.exp(1j * a)
        swing = np.sin(np.pi * mode * (r - 16) / (HOOP - 16))
    else:
        r = np.linspace(6, HOOP - 3, RINGS)[:, None]
        a = np.linspace(0, 2 * np.pi, 420)[None]
        z, gap = r * np.exp(1j * a), np.full((RINGS, 420), (HOOP - 9) / (RINGS - 1))
        side = np.exp(1j * a)
        swing = np.sin(mode * a + 2 * t * np.sin(p[1])[:, None]) * np.clip(r / 200, 0, 1)
    here = MID + z
    x, y = np.clip(here.real, 0, W - 1).astype(int), np.clip(W - 1 - here.imag, 0, W - 1).astype(
        int
    )
    wide = st.dark[y, x] * gap * (1.12 - 0.42 * w)
    beat = np.sin((9 + 5 * p[2]) * t + p[0])[:, None]
    here = here + side * swing * beat * (0.8 + 44 * w)
    for q, s in [(v, 34.0) for v in st.two[f]] + [(v, 20.0) for v in st.one[f]]:  # beads part them
        e = here - q
        far = abs(e)
        here = here + e / (far + 1e-6) * 0.8 * s * np.exp(-((far / s) ** 2))
    out = here - MID
    here = MID + out * np.minimum(1, HOOP / (abs(out) + 1e-6))
    for line, thick in zip(here, wide):
        sh.tape(line, np.maximum(thick, 0.55), c, 1 - 0.28 * w)


def _kitten(sh, q, c, m, wild, t):
    """Pulls when it is its turn, and otherwise sleeps."""
    P = lambda x, y: q + 62 * (m * x + 1j * y)
    awake = wild > 0.5
    hop = 0.18 * abs(np.sin(9 * t)) * awake
    sh.line(
        curve(
            [P(-1.0, -1.0), P(-1.9, -0.9), P(-2.1, 0.0 + 0.3 * np.sin((9 if awake else 1.5) * t))],
            16,
        ),
        21,
        c,
    )
    sh.fill(
        loop(
            [
                P(-1.25, -1.7),
                P(-1.35, -0.7),
                P(-0.6, -0.05 + hop),
                P(0.6, -0.05 + hop),
                P(1.2, -0.8),
                P(1.2, -1.7),
            ],
            50,
        ),
        c,
    )
    h = P(0.15, (0.45 if awake else -0.35) + hop + 0.03 * np.sin(2 * t))
    e = 62 * np.exp(1j * (0.18 * np.sin(8 * t) * awake - 0.12 * m * (not awake)))
    for i in (-1, 1):
        sh.fill(
            [h + e * (0.92 * i + 0.1j), h + e * (0.86 * i + 1.22j), h + e * (0.12 * i + 0.72j)], c
        )
        sh.fill(
            [h + e * (0.76 * i + 0.4j), h + e * (0.74 * i + 0.95j), h + e * (0.36 * i + 0.68j)],
            CLOTH,
            0.85,
        )
    sh.dot(h, 61, c, 1, 0.84)
    for i in (-1, 1):
        o = h + e * (0.40 * i + 0.08j)
        if awake:
            sh.dot(o, 17, CLOTH)
            sh.dot(o + 5 * np.exp(1j * (1.4 + np.sin(7 * t))), 11, INK)
            sh.dot(o + 8j - 3, 3.5, CLOTH)
        else:
            sh.line(o + 13 * np.exp(1j * np.linspace(np.pi * 1.1, np.pi * 1.9, 9)), 4.5, CLOTH)
        for y in (-0.12, -0.26):
            sh.line(
                [h + e * (0.42 * i + 1j * y), h + e * (1.25 * i + 1j * (1.7 * y + 0.05))], 2.5, INK
            )
    sh.fill([h + e * (-0.09 - 0.14j), h + e * (0.09 - 0.14j), h - 0.25j * e], CLOTH)
    for i in (-1, 1):
        sh.line(
            h + e * (0.12 * i - 0.27j) + 8 * np.exp(1j * np.linspace(np.pi, 2 * np.pi, 7)),
            3.5,
            CLOTH,
        )
    if awake:
        for i in (-1, 1):
            paw = q + 34j + 74 * i + 15j * np.sin(12 * t + 1.6 * i) + 10j
            sh.line([P(0.45 * i, -0.4), paw], 33, c)
            sh.dot(paw, 20, c, 1, 1, 0, CLOTH, 3)
    else:
        for i in (-1, 1):
            sh.dot(P(0.15 + 0.5 * i, -1.2), 22, c, 1, 0.7, 0, CLOTH, 3)


def paint(sh, st, f, t):
    for k in sorted((0, 1), key=lambda k: -_wild(t, k)):  # the calm one on top
        _threads(sh, st, f, t, k, (RED, BLUE)[k])
    sh.line(oval(MID, HOOP + 13, HOOP + 13, 0, True), 27, INK)
    sh.line(oval(MID, HOOP + 13, HOOP + 13, 0, True), 19, col("#c58b4c"))
    sh.line(oval(MID, HOOP + 17, HOOP + 17, 0, True), 4, col("#e4b67c"))
    for a in np.linspace(0, 2 * np.pi, 91)[:-1]:
        sh.dot(MID + (HOOP + 6) * np.exp(1j * a), 4, INK)
    for k in range(KNOTS):
        z = [st.pin[k], st.one[f, k], st.two[f, k]]
        sh.line(z, 4.5, INK)
        c = (RED, BLUE)[k % 2]
        sh.dot(z[1], 10, CLOTH, 1, 1, 0, INK, 4)
        sh.dot(z[2], 19, c, 1, 1, 0, INK, 5)
        sh.line([z[2] - 8, z[2] + 8], 4, CLOTH)
        if k % 2 == 0:
            sh.line([z[2] - 8j, z[2] + 8j], 4, CLOTH)
    for k, (q, c, m) in enumerate(((CATS[0], RED, 1), (CATS[1], BLUE, -1))):
        sh.line(curve(st.yarn[f, 16 * k : 16 * k + 16], 80), 6, c)
        _kitten(sh, q, c, m, _wild(t, k), t)
