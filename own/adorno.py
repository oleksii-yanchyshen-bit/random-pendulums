"""Twelve tones under twelve equal hats: none may speak again before all the others have had their
turn. Adorno beats time. Then a red cat brings a saxophone, and what he thought of jazz is known.
A page of printed music, black, with one red."""

import numpy as np

from artists import Sheet, loop, noise, oval, _byte
from oscillators import hang, network, swarm
from painting import col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

PAPER, INK, RED = col("#f6efdd"), col("#17151a"), col("#d8262c")
ROW = (4, 9, 1, 7, 11, 2, 6, 0, 8, 3, 10, 5)  # a row uses every tone once
PITCH = (0, 2, 5, 3, 6, 1, 4, 7, 2, 5, 3, 6)
BEAT = 0.42
TICKS = 5


def motion(rng):
    s, k = Scene(g=0.0, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.staff = []
    for j in range(5):  # the lines are strings
        line = [s.node((-1.75 + 0.86 * i, 0.95 + 0.62 * j), 0.1, 0.16) for i in range(9)]
        for i, q in enumerate(line):
            if i in (0, 8):
                s.drive[q] = ((0, 0), (1, 1), (0, 0))
            else:
                s.vel[q] = (
                    0,
                    2.6 * np.sin(np.pi * i * rng.integers(1, 4) / 8) * rng.choice((-1, 1)),
                )
        for a, b in zip(line, line[1:]):
            s.edge(a, b, 34 * k, "string")
        s.staff.append(line)
    s.hero = s.node((-3.2, -1.25), 0.4, 2.0)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), rng.uniform(0.7, 1.0))
    s.seed = int(rng.integers(1_000_000))
    return s


def _jazz(t):
    """How far the cat has got with them, from 0 to 1."""
    return float(np.interp(t, (2.0, 3.0, 6.2, 6.9, 8.3, 9.4), (0, 0.75, 0.75, 0, 0, 1)))


def ground(st):
    r = np.random.default_rng(st.s.seed)
    # twelve notes and twelve hats on springs; every hat holds to its head, every note to its line
    p = r.uniform(0, 6.28, (4, 12))
    pairs = (
        [(24 + i, i) for i in range(12)]
        + [(i, 12 + i) for i in range(12)]
        + [(i, i + 1) for i in range(11)]
    )
    z = np.concatenate(
        [90.0 * np.arange(12), 90.0 * np.arange(12) + 40j, 90.0 * np.arange(12) - 40j]
    )
    k = np.r_[np.full(12, 46.0), np.full(12, 60.0), np.full(11, 12.0)]

    def blow(t, z, v):
        j = _jazz(t)
        F = np.zeros(36, complex)
        F[:12] = j * (
            3300 * np.sin(5.1 * t + p[0]) * np.sin(1.9 * t + p[2]) + 5200j * np.sin(7.4 * t + p[1])
        )
        F[12:24] = j * (2600 * np.sin(4.3 * t + p[2]) + 3600j * np.sin(6.1 * t + p[3])) - 40 * (
            z[12:24] - z[:12] - 40j
        )
        F[:12] += -30 * (z[:12] - 90.0 * np.arange(12))
        return F - 1.2 * v * (1 - j)

    q = network(st.T, z, pairs, k, None, 1.0, 0, 0, 0.8, tuple(range(24, 36)), blow, 16)
    st.shift, st.off = q[:, :12] - z[:12], q[:, 12:24] - q[:, :12] - 40j
    # metronomes: they begin as good ones, but each has a hidden joint
    acc = np.array(
        [
            (26 * _jazz(f / 24)) * np.sin(2 * np.pi * 1.9 * f / 24 + np.arange(TICKS))
            for f in range(st.T)
        ]
    )
    a = np.stack([np.full(TICKS, 0.55), np.full(TICKS, 0.55)]) + r.normal(0, 0.01, (2, TICKS))
    st.tick = swarm(st.T, a, 0.0, (0.5, 0.5), 9.0, 0.0, 0.5, acc.astype(complex))
    sh = Sheet(_byte(PAPER * (1 + 0.018 * noise(3, 1) + 0.02 * noise(4, 60))[..., None]))
    for y in (548, 796):
        sh.line([358 + 1j * y, 358 + 1j * y], 3, INK)
    r = np.random.default_rng(2)
    for y in range(3):  # small print below, an older system of the score
        for j in range(5):
            sh.line(
                [470 + 1j * (60 + 11 * j + 92 * y), 1050 + 1j * (60 + 11 * j + 92 * y)],
                1.3,
                INK,
                0.28,
            )
        for x in range(500, 1040, 38):
            q = x + 1j * (60 + 92 * y + 5.5 * r.integers(-1, 10))
            sh.dot(q, 6.5, INK, 0.28, 0.75, 0.4)
            sh.line([q + 6, q + 6 + 32j], 2, INK, 0.28)
    return sh.image


def _clef(sh, q, h):
    z = curve(
        [
            q + h * v
            for v in (
                0.05 - 0.10j,
                -0.12 + 0.02j,
                0.02 + 0.13j,
                0.17 - 0.02j,
                0.0 - 0.20j,
                -0.26 + 0.0j,
                -0.12 + 0.34j,
                0.13 + 0.62j,
                0.06 + 0.84j,
                -0.05 + 0.60j,
                0.06 + 0.0j,
                0.12 - 0.42j,
                0.0 - 0.52j,
                -0.10 - 0.42j,
            )
        ],
        90,
    )
    sh.tape(z, 5 + 9 * abs(np.sin(np.linspace(0.3, 7.5, 90))), INK)
    sh.dot(q + h * (-0.08 - 0.42j), 10, INK)


def _hat(sh, q, r, rot, c, lift=0.0):
    e = r * np.exp(1j * rot)
    z = [q + e * v for v in (-1.0 + 0.55j, -0.92 + 1.30j, 0.0 + 1.62j, 0.92 + 1.30j, 1.0 + 0.55j)]
    z = curve(z, 24) + 1j * lift
    sh.fill(z, c)
    sh.line([q + e * (-1.55 + 0.55j) + 1j * lift, q + e * (1.55 + 0.55j) + 1j * lift], 0.26 * r, c)
    sh.line(
        [q + e * (-0.93 + 0.78j) + 1j * lift, q + e * (0.93 + 0.78j) + 1j * lift], 0.10 * r, PAPER
    )


def _tone(sh, q, rot, sung, sing, glad, t, k, off=0):
    """A note with a face, a stem and a hat like everybody's."""
    r = 27
    sh.line([q + r * np.exp(1j * rot) * 0.95, q + r * np.exp(1j * rot) * 0.95 - 108j], 5, INK)
    sh.fill(oval(q, 1.14 * r, 0.98 * r, rot), INK if sung else PAPER, 1, INK, 5)
    ink = PAPER if sung else INK
    e = r * np.exp(1j * rot)
    for m in (-1, 1):
        if glad:
            sh.line(q + e * (0.42 * m + 0.12j) + 6 * np.exp(1j * np.linspace(0, np.pi, 7)), 3, ink)
        else:
            sh.dot(q + e * (0.40 * m + 0.18j), 4, ink)
    if sing > 0:
        sh.dot(q - 0.40j * e, 4 + 7 * sing, RED if glad else ink)
    elif glad:
        sh.line(q + 10 * np.exp(1j * np.linspace(np.pi * 1.1, np.pi * 1.9, 9)), 3.4, ink)
    else:
        sh.line([q + e * (-0.3 - 0.42j), q + e * (0.3 - 0.42j)], 3, ink)
    _hat(sh, q + 3j + off, 0.92 * r, rot + 0.012 * off.real, INK, 16 * sing)


def _cat(sh, q, t, blow):
    """The culture industry, and it swings."""
    sway = 0.10 * np.sin(2 * np.pi * t / BEAT / 2)
    X = lambda x, y: q + 72 * np.exp(1j * sway) * (x + 1j * y)
    sh.fill(
        loop(
            [
                X(-0.75, -1.9),
                X(-0.7, -0.7),
                X(-0.3, -0.1),
                X(0.3, -0.1),
                X(0.7, -0.7),
                X(0.75, -1.9),
            ],
            50,
        ),
        RED,
    )
    tail = curve([X(0.6, -1.6), X(1.5, -1.5), X(1.6 + 0.3 * np.sin(5 * t), -0.5), X(2.0, 0.1)], 24)
    sh.line(tail, 19, RED)
    h = X(0, 0.55)
    sh.dot(h, 62, RED, 1, 0.88)
    for m in (-1, 1):
        sh.fill([h + 55 * m + 14j, h + 52 * m + 84j, h + 10 * m + 48j], RED)
        sh.fill([h + 5 * m + 16j, h + 52 * m + 20j, h + 46 * m - 10j, h + 14 * m - 12j], INK)
        for k in range(3):
            sh.line([h + 28 * m - (16 + 8 * k) * 1j, h + 92 * m - (4 + 18 * k) * 1j], 3, INK)
    sh.line([h - 10 + 16j, h + 10 + 16j], 6, INK)
    horn = curve(
        [h - 22j, h - 40 - 42j, h - 62 - 120j, h - 92 - 168j, h - 138 - 140j, h - 150 - 84j], 40
    )
    sh.tape(horn, np.linspace(11, 34, 40), INK)
    sh.tape(horn, np.linspace(4, 24, 40), PAPER)
    sh.dot(horn[-1], 33, INK, 1, 0.42, 0.2)
    for k in range(4):
        sh.dot(horn[14 + 5 * k], 6, INK)
    for m, u in ((-1, 0.42), (1, 0.62)):
        sh.line([X(0.5 * m, -0.6), horn[int(40 * u)]], 22, RED)
    if blow:
        for k in range(5):  # notes that are in no row
            u = (0.9 * t + k / 5) % 1
            z = (
                horn[-1]
                + (-70 - 160 * u + 20 * k)
                + 1j * (30 + 250 * u)
                + 26 * np.sin(6 * t + 2 * k)
            )
            size = 15 * (1 - 0.35 * u)
            sh.dot(z, size, RED, 1, 0.75, 0.4)
            sh.line([z + size, z + size + 52j, z + size + 24 + 38j], 5, RED)


def paint(sh, st, f, t):
    s = st.s
    staff = [st.Z(st.node[line, f]) for line in s.staff]
    for line in staff:
        z = curve(line, 90)
        sh.line(z, 4, INK)
    sh.line([staff[0][0], staff[4][0]], 8, INK)
    sh.line([staff[0][-1] - 12, staff[4][-1] - 12], 4, INK)
    sh.line([staff[0][-1], staff[4][-1]], 13, INK)
    _clef(sh, staff[1][0] + 52, 205)
    swing = float(np.clip((t - 10.6) * 2, 0, 1))  # in the end nobody can help it
    here = float(
        np.clip((t - 1.8) * 3, 0, 1) * np.clip((6.4 - t) * 5, 0, 1) + np.clip((t - 8.1) * 3, 0, 1)
    )
    step = int(t / BEAT)
    turn, u = step % 12, t / BEAT - step
    at = {tone: i for i, tone in enumerate(ROW)}
    for k in range(12):
        x = 482 + 48.0 * k
        i = min(7, int((x - 365) / 86))
        base = (
            np.mean([line[i : i + 2].imag.mean() for line in staff]) - st.Z(1j * (0.95 + 1.24)).imag
        )
        y = st.Z(1j * (0.95 + 0.31 * PITCH[k])).imag + base
        sing = np.sin(np.pi * u) if at[k] == turn else 0.0
        jump = 58 * sing + swing * 24 * abs(np.sin(np.pi * t / BEAT + 0.5 * np.pi * (k % 2)))
        rot = swing * 0.28 * np.sin(np.pi * t / BEAT + k)
        q = x + 1j * (y + jump) + st.shift[f, k]
        q = complex(np.clip(q.real, 380, 1050), np.clip(q.imag, 130, 1010))
        rot += 0.006 * st.shift[f, k].real
        _tone(
            sh,
            q,
            rot,
            at[k] < turn or at[k] == turn,
            max(sing, 0.8 * swing * (np.sin(9 * t + k) > 0.3)),
            swing > 0.5,
            t,
            k,
        )
    if here > 0.01:
        _cat(sh, 790 + 1j * (-150 + 510 * here), t, here > 0.9)
    c = st.Z(st.node[s.hero, f])
    angry = here
    c += 5 * angry * np.sin(47 * t)

    def ink(v):
        v = np.clip(v, 0, 1)
        g = float(np.dot(v, (0.35, 0.5, 0.15)))
        base = INK if g < 0.40 else (PAPER * 0.80 if g < 0.62 else PAPER)
        return base + (RED - base) * 0.45 * angry * (v[0] - v[2] > 0.12 and g > 0.4)

    look = 1 + 0.4j if angry < 0.3 else 1.1 + 0.1j
    _sit(sh, st, c, 158, _tilt(st, s.hero, f), t, look, True, ink, 1.6)
    if angry > 0.5:  # steam
        for k in range(6):
            v = (1.3 * t + k / 6) % 1
            m = 1 if k % 2 else -1
            sh.line(
                oval(
                    c + m * (165 + 60 * v) + 1j * (20 + 70 * v), 10 + 20 * v, 10 + 16 * v, 0, True
                ),
                5,
                INK,
                1 - v,
            )
        for d in (0, 1):
            sh.line(curve([c + (-12 + 24 * d) * 5.2 + 74j, c + (-4 + 8 * d) * 4 + 52j], 6), 13, INK)
    beat = np.sin(np.pi * t / BEAT)  # the baton
    hand = c + 178 - 1j * (118 - 26 * beat)
    sh.line(curve([c + 118 - 225j, c + 195 - 205j, hand], 14), 46, INK)
    sh.dot(hand, 25, PAPER, 1, 1, 0, INK, 6)
    tip = hand + 150 * np.exp(1j * (0.95 + 0.42 * beat - 0.5 * angry))
    sh.line([hand, tip], 8, INK)
    sh.dot(tip, 6, INK)
    for k in range(TICKS):  # tick, tick
        q = 505 + 122 * k + 40j
        sh.fill([q - 40, q + 40, q + 21 + 128j, q - 21 + 128j], PAPER, 1, INK, 6)
        top = q + 92j
        a, b = hang(top, -np.pi + st.tick[f, :, k : k + 1], 50, 50)
        sh.line([top, a[0], b[0]], 6, INK)
        sh.dot(top, 8, INK)
        sh.dot(a[0], 8, INK)
        sh.dot(b[0], 14, RED if here > 0.5 else INK)
