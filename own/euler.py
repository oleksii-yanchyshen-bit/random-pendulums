"""Seven bridges of Königsberg and a walk that would cross each of them once. He shows that it
does not exist: after six the walker is stuck. An old engraved map, coloured by hand."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, noise, _COLS, _ROWS, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, PAPER, SEA, LAND, RED = (
    col(c) for c in ("#3a2818", "#efe2bf", "#a9c7bf", "#e6cf93", "#c23b22")
)
# land -> its place; bridges as (from, to, x or y of the bridge)
HOME = {"north": 430 + 950j, "south": 430 + 250j, "isle": 420 + 600j, "east": 950 + 600j}
BRIDGES = [  # in the order of the walk; the last one is left over
    ("north", "isle", 330 + 836j, 330 + 684j),
    ("isle", "south", 330 + 516j, 330 + 372j),
    ("south", "isle", 520 + 372j, 520 + 516j),
    ("isle", "north", 520 + 684j, 520 + 836j),
    ("north", "east", 930 + 836j, 930 + 716j),
    ("east", "south", 930 + 484j, 930 + 346j),
    ("isle", "east", 652 + 600j, 808 + 600j),
]


def motion(rng):
    s, k = Scene(g=0.0, d=0.004, half=5.4), rng.uniform(0.9, 1.1)
    s.g = 7.0
    s.land = {}
    for name, q in HOME.items():
        n = s.node(
            ((q.real - 540) / 100, (q.imag - 540) / 100), 0.4, 1.0 if name == "isle" else 2.0
        )
        _home(s, n, 44 if name in ("north", "south") else 18)
        s.vel[n] = tuple(
            rng.choice((-1, 1), 2)
            * rng.uniform(0.7, 1.1, 2)
            * (0.9 if name in ("isle", "east") else 0.4)
        )
        s.land[name] = n
    for a, b, _, _ in BRIDGES:
        s.edge(s.land[a], s.land[b], 3 * k, "bridge")
    s.hero = s.node((-3.15, -3.45), 0.4, 2.0)
    _home(s, s.hero, 26)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2), 0)
    top = s.node((2.6, -2.35), 0.1)
    s.drive[top] = _sway(rng, 0.12, 0.05, 0.3, 0.5)
    s.pendulum(top, 0.62, rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), (0.15, 0.24), 0)
    return s


SHAPES = {
    "north": [
        (-60, 1140),
        (-60, 836),
        (120, 850),
        (330, 832),
        (520, 834),
        (700, 856),
        (930, 832),
        (1140, 850),
        (1140, 1140),
    ],
    "south": [
        (-60, -60),
        (-60, 380),
        (140, 366),
        (330, 376),
        (520, 374),
        (720, 350),
        (930, 350),
        (1140, 336),
        (1140, -60),
    ],
    "isle": [
        (185, 600),
        (250, 510),
        (420, 512),
        (600, 512),
        (655, 600),
        (600, 690),
        (420, 688),
        (250, 690),
    ],
    "east": [
        (804, 600),
        (850, 500),
        (1000, 482),
        (1140, 480),
        (1140, 722),
        (1000, 718),
        (850, 704),
    ],
}


def ground(st):
    im = SEA * (1 + 0.03 * noise(2, 3, 60))[..., None]
    sh = Sheet(_byte(im))
    r = np.random.default_rng(5)
    for y in range(340, 880, 9):  # the engraver's water
        x = r.uniform(-60, 0)
        while x < W:
            n = r.uniform(40, 170)
            u = np.linspace(x, x + n, 12)
            sh.line(u + 1j * (y + 3 * np.sin(u / 40 + y)), 1.5, INK, 0.38)
            x += n + r.uniform(12, 50)
    st.shape = {}
    for k, v in SHAPES.items():
        z = np.array([complex(*p) for p in v])
        st.shape[k] = (
            loop(z, 160)
            if k in ("isle", "east")
            else np.concatenate([curve(z[1:-1], 120), z[-1:], z[:1]])
        )
    # the walk: a line through all bridges, and which part of it is a bridge
    P, part = [170 + 905j], [-1]
    via = {
        0: [330 + 880j],
        1: [330 + 600j],
        2: [345 + 320j, 505 + 320j],
        3: [520 + 600j],
        4: [540 + 890j, 905 + 890j],
        5: [930 + 600j],
    }
    for i, (_, _, a, b) in enumerate(BRIDGES[:6]):
        for q in via[i]:
            P.append(q)
            part.append(-1)
        P += [a, b]
        part += [-1, i]
    P += [925 + 320j, 760 + 300j]
    part += [-1, -1]
    P, part = np.array(P), np.array(part)
    L = np.append(0, np.cumsum(np.abs(np.diff(P))))
    u = np.linspace(0, L[-1], st.T - st.T // 5)
    st.walk = np.append(
        np.interp(u, L, P.real) + 1j * np.interp(u, L, P.imag), np.full(st.T // 5, P[-1])
    )
    seg = np.clip(np.searchsorted(L, u, "left"), 1, len(P) - 1)
    st.on = np.append(part[seg], np.full(st.T // 5, -1))
    return sh.image


def _house(sh, q, r, roof, tower=False):
    h = 1.5 if tower else 0.8
    X = lambda x, y: q + r * (x + 1j * y)
    sh.fill([X(-0.6, 0), X(0.6, 0), X(0.6, h), X(-0.6, h)], PAPER, 1, INK, 3)
    sh.fill([X(0.15, 0), X(0.6, 0), X(0.6, h), X(0.15, h)], INK, 0.25)
    sh.fill([X(-0.75, h), X(0.75, h), X(0, h + (1.6 if tower else 0.75))], roof, 0.9, INK, 3)
    for x in (-0.35, 0.05):
        sh.fill([X(x, 0.3), X(x + 0.2, 0.3), X(x + 0.2, 0.6), X(x, 0.6)], INK)


def _off(st, name, f):
    n = st.s.land[name]
    return st.Z(st.node[n, f]) - HOME[name]


def paint(sh, st, f, t):
    s = st.s
    off = {k: _off(st, k, f) for k in HOME}
    for name, z in st.shape.items():
        z = z + off[name]
        for w, a in ((44, 0.16), (30, 0.24), (16, 0.34)):  # waterlines along the shore
            sh.line(np.append(z, z[0]), w, INK, a * 0.5)
            sh.line(np.append(z, z[0]), w - 4, SEA, 0.8)
        sh.fill(z, LAND, 1, INK, 5)
        sh.line(np.append(z, z[0]) * 1.0, 2, SNOW, 0.5)
    r = np.random.default_rng(8)
    o = off["north"]
    for k in range(15):
        x = 40 + 72 * k
        _house(
            sh,
            x + 1j * (985 + 12 * np.sin(4.0 * k)) + o,
            34,
            RED if k % 3 else col("#7f8f6a"),
            k in (3, 10),
        )
    for k in range(7):
        (
            _house(sh, 90 + 0 + 60 * k + 1j * (905 + 6 * np.sin(5.0 * k)) + o, 24, RED)
            if k not in (0, 1, 3, 4, 5)
            else None
        )
    o = off["isle"]
    _house(sh, 425 + 585j + o, 62, col("#6f8f8a"), True)  # the cathedral, Kant's grave at its wall
    for x in (242, 285, 385, 470, 590):
        _house(sh, x + 1j * 618 + o if x not in (385, 470) else x + 535j + o, 27, RED)
    o = off["east"]
    for x, y in ((880, 632), (985, 645), (1040, 540), (1000, 530)):
        _house(sh, x + 1j * y + o, 32, RED if x != 985 else col("#7f8f6a"), x == 985)
    o = off["south"]
    for k in range(9):
        x = 610 + 58 * k
        _house(
            sh,
            x + 1j * (218 + 9 * np.sin(3.0 * k)) + o,
            30,
            RED if k % 2 else col("#7f8f6a"),
            k == 6,
        )
    for k in range(34):  # trees
        q = complex(r.uniform(440, 1060), r.uniform(20, 170)) + o
        sh.line([q, q + 14j], 4, INK)
        sh.dot(q + 24j, 13, col("#8a9a5a"), 1, 1, 0, INK, 2.5)
    done = int(st.on[: f + 1].max(initial=-1))
    here = int(st.on[f])
    done = done if here < 0 else here - 1
    man = st.walk[f]
    where = np.zeros(1, complex)
    for i, (a, b, p, q) in enumerate(BRIDGES):
        p, q = p + off[a], q + off[b]
        d = (q - p) / abs(q - p)
        u = np.linspace(0, 1, 24)
        beat = 0.0
        if i == here:
            along = np.clip(((man - BRIDGES[i][2]) / (BRIDGES[i][3] - BRIDGES[i][2])).real, 0, 1)
            beat = 1.0
        over = i == 6 and t > 12
        shake = (9 * np.sin(17 * t) if over else 0) * np.sin(np.pi * u)
        deck = p + (q - p) * u + 1j * d * shake
        if beat:
            deck = deck + 1j * d * 10 * np.sin(17 * t) * np.exp(
                -(((u - along) / 0.3) ** 2)
            ) * np.sin(np.pi * u)
            where = p + (q - p) * along
        used = i <= done or i == here
        paint_c = RED if used else PAPER
        sh.line(deck, 44, INK, 1, "butt")
        sh.line(deck, 36, paint_c, 1, "butt")
        for v in u[1:-1:2]:
            z = p + (q - p) * v
            sh.line([z - 17j * d, z + 17j * d], 2.5, INK, 0.7)
        for m in (-1, 1):  # railings are springs
            z = helix(p + 24j * m * d, q + 24j * m * d, 9, 7) + 1j * d * np.interp(
                np.linspace(0, 1, 9 * 22), u, shake
            )
            sh.line(z, 6, INK)
            sh.line(z, 2.5, SNOW)
        if i == 6 and not over or i < 6:
            mid = (p + q) / 2 + (52 if i not in (6,) else 0) + (0 if i != 6 else 52j)
            sh.dot(mid, 19, PAPER, 1, 1, 0, INK, 3)
            sh.text(str(i + 1), mid - 9j, 25, RED if used else INK, 1, 0, "DejaVu Serif")
    trail = st.walk[: f + 1 : 6]
    for q in trail[-46:]:
        sh.dot(q, 4, RED, 0.8)
    # the walker
    m = man if here < 0 else complex(where)
    lands = np.array(list(HOME.values()))
    if here < 0:
        m = (
            m
            + list(off.values())[
                int(np.abs(lands.imag - m.imag + 0.25 * (lands.real - m.real)).argmin())
            ]
        )
    step = np.sin(11 * t) * (f < st.T - st.T // 5)
    X = lambda x, y: m + 30 * (x + 1j * y)
    for e in (-1, 1):
        sh.line([X(0.2 * e, 0.8), X(0.35 * e * (1 + step * e), 0)], 8, INK)
    sh.fill([X(-0.65, 0.6), X(0.65, 0.6), X(0.4, 2.1), X(-0.4, 2.1)], RED, 1, INK, 4)
    sh.dot(X(0, 2.6), 17, col("#eec39c"), 1, 1, 0, INK, 4)
    sh.fill([X(-0.95, 2.85), X(0.95, 2.85), X(0, 3.7)], INK)
    if f >= st.T - st.T // 5:
        sh.text(
            "?", X(1.6, 2.6) + 4j * np.sin(9 * t), 64, RED, 1, 0.1 * np.sin(7 * t), "DejaVu Serif"
        )
    # the cartouche
    c = st.Z(st.node[s.hero, f])
    q = 225 + 195j
    for w, cc in ((206, INK), (198, col("#c9a24a")), (180, INK), (174, col("#d8e4d6"))):
        sh.dot(q, w, cc, 1, 0.98)
    for k in range(30):
        a = 2 * np.pi * k / 30
        sh.dot(q + 189 * np.exp(1j * a), 6, INK)

    def tone(v):
        return np.clip(0.55 * v + 0.45 * (INK + (PAPER - INK) * np.dot(v, (0.35, 0.5, 0.15))), 0, 1)

    keep = sh.im[..., :3].copy()
    d = m - c
    _sit(sh, st, c - 6j, 116, _tilt(st, s.hero, f), t, d / abs(d), True, tone)
    y, x = np.ogrid[:W, :W]
    outside = (x - q.real) ** 2 + (W - y - q.imag) ** 2 > 176**2
    outside &= W - y < q.imag + 40  # the wig may look over the rim, the coat may not
    sh.im[..., :3][outside] = keep[outside]
    for joints, up, _ in bobs(st, f):  # a pair of compasses
        sh.line(joints, 5, INK)
        sh.dot(joints[0], 8, INK)
        X = lambda x, y: joints[-1] + 48 * up * (y - 1j * x)
        for e in (-1, 1):
            sh.fill(
                [X(0.05 * e, 0.8), X(0.28 * e, 0.7), X(0.75 * e, -1.5), X(0.62 * e, -1.4)],
                col("#c9a24a"),
                1,
                INK,
                3,
            )
        sh.dot(X(0, 0.8), 13, col("#c9a24a"), 1, 1, 0, INK, 4)


def finish():
    tooth = noise(3, 0.8, 3)
    stain = noise(4, 90)
    folds = np.zeros((W, W))
    for p in (360, 720):
        folds += 0.10 * np.exp(-(((_COLS - p) / 3.0) ** 2)) + 0.05 * np.exp(
            -(((_ROWS - p) / 3.0) ** 2)
        )
    m = np.minimum(np.minimum(_COLS, W - 1 - _COLS), np.minimum(_ROWS, W - 1 - _ROWS))
    k = (1 + 0.03 * tooth + 0.035 * stain - folds)[..., None] * np.array([1.0, 0.985, 0.94])
    k = k.astype(np.float32)
    rim = ((m > 14) & (m < 19) | (m > 26) & (m < 28))[..., None]
    out = (m < 26)[..., None]

    def go(im):
        v = np.where(out, PAPER, im / 255.0)
        return _byte(np.where(rim, INK, v) * k)

    return go
