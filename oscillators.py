"""Crowds of oscillators for the scenes in ``own/``: many equations at once, as numpy arrays.

``swarm`` moves any number of double pendulums, ``network`` point masses on springs. Both
return one row per frame of the film (24 a second).
"""

import numpy as np

FPS = 24


def _rk4(f, t, y, h):
    a = f(t, y)
    b = f(t + h / 2, y + h / 2 * a)
    c = f(t + h / 2, y + h / 2 * b)
    d = f(t + h, y + h * c)
    return y + h / 6 * (a + 2 * b + 2 * c + d)


def swarm(T, a, w=0.0, l=(1.0, 1.0), g=9.8, drag=0.0, ratio=1.0, shake=None, steps=16):
    """Double pendulums; angles from straight down, ``a`` and ``w`` have shape (2, n).

    ``shake`` holds the acceleration of the pivots at every frame, complex, (T, n).
    ``ratio`` is the mass of the lower bob over the upper one. Returns angles (T, 2, n).
    """
    a = np.asarray(a, float)
    y = np.stack([a, np.broadcast_to(np.asarray(w, float), a.shape)])
    l1, l2 = l
    m = ratio / (1 + ratio)
    out = np.zeros((T, *a.shape))

    def push(t):
        if shake is None:
            return 0.0, 0.0
        u = min(max(t * FPS, 0), T - 1)
        i = min(int(u), max(T - 2, 0))
        z = shake[i] + (u - i) * (shake[min(i + 1, T - 1)] - shake[i])
        return z.real, z.imag

    def f(t, y):
        (p, q), (u, v) = y
        ax, ay = push(t)
        s, c = np.sin(p - q), np.cos(p - q)
        f1 = -m * l2 * v * v * s - (g + ay) * np.sin(p) - ax * np.cos(p)
        f2 = l1 * u * u * s - (g + ay) * np.sin(q) - ax * np.cos(q)
        det = 1 - m * c * c
        up, vp = (f1 - m * c * f2) / (l1 * det), (f2 - c * f1) / (l2 * det)
        return np.stack([np.stack([u, v]), np.stack([up - drag * u, vp - drag * v])])

    h = 1 / FPS / steps
    for k in range(T):
        out[k] = y[0]
        for i in range(steps):
            y = _rk4(f, k / FPS + i * h, y, h)
    return out


def hang(top, angles, l1, l2):
    """Where the two bobs of every pendulum are, complex; ``top`` may move."""
    one = top - 1j * l1 * np.exp(1j * angles[..., 0, :])
    return one, one - 1j * l2 * np.exp(1j * angles[..., 1, :])


def dangle(top, a, l, w=0.0, g=9.8, drag=0.03, ratio=1.0, px=100.0, extra=0.0, steps=12):
    """Double pendulums on hooks that move: ``top`` (T, n) in pixels, ``px`` of them to a metre.

    ``extra`` is one more acceleration of the hooks, (T, n), such as 2ig for falling upwards.
    Returns the three joints, (3, T, n), in pixels.
    """
    top = np.asarray(top, complex)
    speed = np.gradient(top, axis=0) if len(top) > 1 else 0 * top
    push = np.gradient(speed, axis=0) if len(top) > 1 else 0 * top
    push = np.broadcast_to(push * FPS**2 / px + extra, top.shape)
    angles = swarm(len(top), a, w, (l[0] / px, l[1] / px), g, drag, ratio, push, steps)
    return np.array([top, *hang(top, angles, *l)])


def network(
    T, z, edges, k, rest=None, mass=1.0, v=0.0, g=0.0, drag=0.2, held=(), force=None, steps=40
):
    """Point masses ``z`` (complex) on springs; ``held`` ones do not move.

    ``force(t, z, v)`` may add anything else. Returns positions (T, n).
    """
    z = np.array(z, complex)
    v = np.zeros(len(z), complex) + v
    a, b = np.array(edges, int).reshape(-1, 2).T
    k = np.broadcast_to(np.asarray(k, float), a.shape)
    rest = abs(z[a] - z[b]) if rest is None else np.broadcast_to(np.asarray(rest, float), a.shape)
    mass = np.broadcast_to(np.asarray(mass, float), z.shape)
    free = np.ones(len(z))
    free[list(held)] = 0
    v = v * free
    out, h = np.zeros((T, len(z)), complex), 1 / FPS / steps
    for f in range(T):
        out[f] = z
        for i in range(steps):
            d = z[b] - z[a]
            r = np.maximum(abs(d), 1e-9)
            pull = k * (r - rest) * d / r
            F = np.bincount(a, pull.real, len(z)) - np.bincount(b, pull.real, len(z))
            F = F + 1j * (np.bincount(a, pull.imag, len(z)) - np.bincount(b, pull.imag, len(z)))
            if force is not None:
                F = F + force((f + i / steps) / FPS, z, v)
            v = (v + h * free * (F / mass - 1j * g)) / (1 + h * drag)
            z = z + h * v
    return out


def membrane(T, n, pull, stiff=70.0, home=9.0, hard=0.012, drag=0.9, steps=6, start=None):
    """A square net of ``n`` x ``n`` masses, moved in its plane; the springs harden.

    ``pull(t, x, y)`` is the force on each (complex), x and y run from 0 to 1. (T, n, n).
    """
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    d = np.zeros((n, n), complex) if start is None else np.array(start, complex)
    v = np.zeros((n, n), complex)
    out, h = np.zeros((T, n, n), complex), 1 / FPS / steps
    for f in range(T):
        out[f] = d
        for i in range(steps):
            q = np.pad(d, 1, mode="edge")
            lap = q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4 * d
            F = stiff * lap - home * d - hard * abs(d) ** 2 * d + pull((f + i / steps) / FPS, x, y)
            v = (v + h * F) / (1 + drag * h)
            d = d + h * v
    return out
