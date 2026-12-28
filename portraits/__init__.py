"""Painted portraits of physicists and philosophers, one brush stroke at a time.

``portrait`` draws anyone in ``PORTRAITS``. A portrait is a set of features
(hair, brows, glasses, nose, beard, clothes) laid over one common head, whose
units are: eyes at y=0.1, chin at y=-1.05, crown at about y=1.4.
These are affectionate caricatures drawn by hand, not processed photographs.
"""

from .face import _generic
from .head import _Head
from .people import CHARACTER, DEFAULTS, LOOKS
from .wear import party_hat
from .witten import _witten

__all__ = ["CHARACTER", "DEFAULTS", "LOOKS", "PORTRAITS", "_Head", "party_hat", "portrait"]


def portrait(p, c, r, rot, gap, look, t, name, body=True):
    """Paint ``name`` with the head centred at pixel ``c`` (complex) and radius ``r``.

    ``gap`` opens the mouth, ``look`` is a complex gaze direction and ``t`` the time.
    """
    if name == "witten":
        _witten(p, c, r, rot, gap, look, t, body)
    else:
        _generic(p, c, r, rot, gap, look, t, name, body)


PORTRAITS = ("witten", *LOOKS)
