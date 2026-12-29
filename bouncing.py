"""Things that jump about: discs with weight that bounce off the walls, off each other and off
somebody in their way. For the scenes in ``own`` where a crowd has to get out of hand."""

import numpy as np

from artists import oval

FPS, FINE = 24, 6


def tumble(
    rng, q, r, box, frames, *, v=None, g=900.0, hop=(500, 900), lure=None, pull=0.0, wall=0.9
):
    """Positions and turns (frames x n) of ``n`` discs with radii ``r``, in pixels.

    ``hop`` is the range of speeds with which they leave the floor. ``lure(t)`` gives the centre
    and radius of a body they are drawn to (sideways, by ``pull``) and cannot enter.
    """
    q, r = np.array(q, complex), np.asarray(r, float)
    n, h = len(q), 1 / (FPS * FINE)
    v = (
        rng.uniform(-260, 260, n) + 1j * rng.uniform(-200, 500, n)
        if v is None
        else np.array(v, complex)
    )
    turn, spin = rng.uniform(-3, 3, n), rng.uniform(-4, 4, n)
    x0, x1, y0, y1 = box
    a, b = np.triu_indices(n, 1)
    Q, A = np.empty((frames, n), complex), np.empty((frames, n))
    for f in range(frames):
        Q[f], A[f] = q, turn
        for k in range(FINE):
            v = v - 1j * g * h
            if lure is not None:
                c, size = lure((f + k / FINE) / FPS)
                d = q - c
                v = v - pull * np.sign(d.real) * h
                near = np.abs(d) < size + r
                e = d / (np.abs(d) + 1e-6)
                inward = (v * e.conj()).real
                v = np.where(near & (inward < 0), v - 1.9 * inward * e, v)
                q = np.where(near, c + e * (size + r), q)
            d = q[a] - q[b]
            gap = r[a] + r[b] - np.abs(d)
            e = d / (np.abs(d) + 1e-6)
            for i in np.flatnonzero(gap > 0):  # they share the push by weight
                ma, mb = r[a[i]] ** 2, r[b[i]] ** 2
                u = ((v[a[i]] - v[b[i]]) * e[i].conjugate()).real
                q[a[i]] += e[i] * gap[i] * mb / (ma + mb)
                q[b[i]] -= e[i] * gap[i] * ma / (ma + mb)
                if u < 0:
                    j = 1.92 * u * ma * mb / (ma + mb)
                    v[a[i]] -= e[i] * j / ma
                    v[b[i]] += e[i] * j / mb
                    spin[a[i]], spin[b[i]] = spin[a[i]] + 0.004 * u, spin[b[i]] - 0.004 * u
            x, y, vx, vy = q.real, q.imag, v.real, v.imag
            vx = np.where(x < x0 + r, wall * abs(vx), np.where(x > x1 - r, -wall * abs(vx), vx))
            down = (y < y0 + r) & (vy < 0)
            vy = np.where(down, rng.uniform(*hop, n), np.where(y > y1 - r, -wall * abs(vy), vy))
            spin = np.where(down, -vx / 60, spin)
            v = np.clip(vx, -900, 900) + 1j * np.clip(vy, -1300, 1300)
            q = np.clip(x, x0 + r, x1 - r) + 1j * np.clip(y, y0 + r, y1 - r)
            q, turn = q + v * h, turn + spin * h
    return Q, A


class Through:
    """A sheet seen through a map of the plane: what is drawn on it comes out turned or bent."""

    def __init__(self, sheet, bend, turn=0.0):
        self.sheet, self.bend, self.turn = sheet, bend, turn

    def fill(self, z, c, a=1.0, edge=None, w=0.0):
        self.sheet.fill(self.bend(np.asarray(z, complex)), c, a, edge, w)

    def line(self, z, w, c, a=1.0, cap="round"):
        self.sheet.line(self.bend(np.asarray(z, complex)), w, c, a, cap)

    def tape(self, z, w, c, a=1.0):
        self.sheet.tape(self.bend(np.asarray(z, complex)), w, c, a)

    def dot(self, z, r, c, a=1.0, sq=1.0, rot=0.0, edge=None, w=0.0):
        self.fill(oval(z, r, r * sq, rot), c, a, edge, w)

    def ring(self, z, r, w, c, a=1.0):
        self.line(oval(z, r, r, 0, True), w, c, a)

    def text(self, s, z, size, c, a=1.0, rot=0.0, family="DejaVu Sans"):
        self.sheet.text(
            s, complex(self.bend(np.asarray(z, complex))), size, c, a, rot + self.turn, family
        )


def spun(sheet, centre, angle, size=1.0):
    """The sheet turned by ``angle`` about ``centre``."""
    e = size * np.exp(1j * angle)
    return Through(sheet, lambda z: centre + e * (z - centre), angle)
