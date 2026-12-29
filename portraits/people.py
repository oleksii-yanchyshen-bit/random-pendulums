"""Everybody who has a portrait, from the five tables beside this file.

``LOOKS`` has the hair and the clothes. ``CHARACTER`` is what makes the face: the lengths
of its three parts (forehead, nose, below the nose), its widths from the skull down to
the chin, how the head is turned and tilted, and the features that a caricature should
exaggerate. What a person leaves out comes from ``DEFAULTS``.
"""

from . import ancients, mathematicians, painters, philosophers, physicists

DEFAULTS = dict(
    skin="#e6b08a",
    hair=("#3a2c24", "#57453a", "#77645a"),
    style="short",
    line=1.02,
    recede=0.06,
    top=1.42,
    volume=0.5,
    width=0.66,
    jaw=0.56,
    chin=0.32,
    brow="#3a2c24",
    brow_w=0.09,
    brow_tilt=0.05,
    eye="#5a3a22",
    eye_h=0.072,
    glasses=None,
    nose=0.18,
    tip=-0.28,
    mouth="smile",
    mouth_w=0.26,
    lip="#c9705f",
    beard=None,
    mane=None,
    stache=None,
    stache_size=1.0,
    shadow=0.0,
    lines=0.4,
    blush=0.25,
    wear=dict(kind="shirt", main="#d8dde6"),
    thirds=(1.0, 1.0, 1.0),
    build=(1.0, 1.0, 1.0, 1.0, 1.0),
    turn=0.0,
    tilt=0.0,
    eye_x=0.315,
    eye_w=0.15,
    slant=0.0,
    lid=0.0,
    bags=0.0,
    squint=0,
    brow_y=0.0,
    arch=0.0,
    bulb=1.0,
    hook=0.0,
    bump=0.0,
    lips=1.0,
    ears=1.0,
    cheeks=0.0,
    cheekbones=0.0,
    jowl=0.0,
    double=0.0,
    cleft=0,
    fuzz=0,
)

_GROUPS = (physicists, mathematicians, philosophers, painters, ancients)
LOOKS = {name: look for group in _GROUPS for name, look in group.LOOKS.items()}
CHARACTER = {name: face for group in _GROUPS for name, face in group.CHARACTER.items()}
