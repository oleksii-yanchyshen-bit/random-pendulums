"""Painted portraits of physicists and philosophers, one brush stroke at a time.

``portrait`` draws anyone in ``PEOPLE``. A portrait is a set of features
(hair, brows, glasses, nose, beard, clothes) laid over one common head, whose
units are: eyes at y=0.1, chin at y=-1.05, crown at about y=1.4.
These are affectionate caricatures drawn by hand, not processed photographs.
"""

from __future__ import annotations

import numpy as np

from painting import GRN, HOT, INK, ORA, PNK, RED, WHT, YEL, BLU, col, curve, poly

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

LOOKS = dict(
    susskind=dict(
        skin="#d49a72",
        hair=("#8d8780", "#c4beb6", "#e6e2da"),
        style="bald",
        line=1.36,
        recede=-0.07,
        top=1.36,
        volume=0.1,
        width=0.63,
        jaw=0.52,
        chin=0.30,
        brow="#6b5a50",
        brow_w=0.075,
        eye="#4a3222",
        eye_h=0.055,
        nose=0.19,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.2,
        beard="full",
        lines=1.0,
        wear=dict(kind="shirt", main="#1c1a20", collar="#2a2830"),
    ),
    maldacena=dict(
        skin="#e2a987",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="short",
        line=1.10,
        recede=0.12,
        top=1.40,
        volume=0.35,
        width=0.64,
        jaw=0.52,
        chin=0.28,
        brow="#1c1411",
        brow_w=0.115,
        brow_tilt=0.02,
        eye="#2e1d14",
        nose=0.17,
        mouth="grin",
        mouth_w=0.24,
        shadow=0.35,
        lines=0.2,
        wear=dict(kind="sweater", main="#17161c", collar="#a9c3e2"),
    ),
    polchinski=dict(
        skin="#efb193",
        hair=("#6b4a30", "#8a6442", "#a37c56"),
        style="short",
        line=1.0,
        volume=0.3,
        width=0.66,
        jaw=0.58,
        chin=0.36,
        brow="#7a5638",
        brow_w=0.07,
        eye="#4f7086",
        eye_h=0.055,
        nose=0.17,
        tip=-0.24,
        mouth="grin",
        mouth_w=0.33,
        lines=0.5,
        blush=0.6,
        hat="cowboy",
        wear=dict(kind="shirt", main="#d0262c", collar="#e2474a"),
    ),
    schwarz=dict(
        skin="#dfa988",
        hair=("#b9b5b0", "#dedbd6", "#f3f1ec"),
        style="short",
        line=1.16,
        recede=0.10,
        top=1.40,
        volume=0.25,
        width=0.63,
        jaw=0.54,
        chin=0.33,
        brow="#8a7f78",
        brow_w=0.085,
        eye="#4a3a2c",
        eye_h=0.055,
        nose=0.20,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.24,
        lines=0.9,
        wear=dict(kind="suit", main="#6f6a68", shirt="#f1eee6"),
    ),
    green=dict(
        skin="#dda585",
        hair=("#85807b", "#b7b2ab", "#dad6cf"),
        style="wavy",
        line=0.98,
        recede=0.05,
        top=1.56,
        volume=0.75,
        width=0.62,
        jaw=0.50,
        chin=0.27,
        brow="#6a5f58",
        brow_w=0.075,
        eye="#4c5a62",
        eye_h=0.055,
        nose=0.18,
        tip=-0.30,
        mouth="closed",
        mouth_w=0.25,
        lines=1.0,
        wear=dict(kind="shirt", main="#6f94c4", collar="#8db0da"),
    ),
    veneziano=dict(
        skin="#cf8f6b",
        hair=("#bdbab6", "#e4e1dc", "#faf8f4"),
        style="side",
        line=1.0,
        top=1.54,
        volume=0.75,
        width=0.65,
        jaw=0.55,
        chin=0.32,
        brow="#8f8078",
        brow_w=0.075,
        eye="#3a261a",
        eye_h=0.05,
        nose=0.18,
        mouth="grin",
        mouth_w=0.32,
        lines=0.8,
        wear=dict(
            kind="suit",
            main="#17171d",
            shirt="#f3f1ec",
            tie="#22222a",
            ribbon=("#1f7a4c", "#c02a35"),
        ),
    ),
    vafa=dict(
        skin="#dca081",
        hair=("#7a5f4c", "#9d8068", "#b99d84"),
        style="side",
        line=1.10,
        recede=0.10,
        top=1.44,
        volume=0.45,
        width=0.71,
        jaw=0.66,
        chin=0.42,
        brow="#5a4436",
        brow_w=0.08,
        eye="#3a2820",
        eye_h=0.055,
        glasses="oval",
        nose=0.20,
        tip=-0.27,
        mouth="smile",
        mouth_w=0.29,
        lines=0.4,
        wear=dict(kind="shirt", main="#e9ebf1", collar="#f7f8fb", check="#8f9fc0"),
    ),
    strominger=dict(
        skin="#e5a382",
        hair=("#1f1814", "#35291f", "#54412f"),
        style="side",
        line=0.92,
        top=1.48,
        volume=0.6,
        width=0.66,
        jaw=0.59,
        chin=0.36,
        brow="#2a1e17",
        brow_w=0.09,
        eye="#4d5f52",
        eye_h=0.055,
        nose=0.17,
        tip=-0.26,
        mouth="grin",
        mouth_w=0.31,
        lines=0.5,
        blush=0.4,
        wear=dict(kind="sweater", main="#34383e", collar="#8a8069", check="#4a4234"),
    ),
    gross=dict(
        skin="#e0a586",
        hair=("#b39a78", "#d6c4a4", "#efe6d2"),
        style="fringe",
        line=1.32,
        recede=-0.07,
        top=1.38,
        volume=0.45,
        width=0.62,
        jaw=0.53,
        chin=0.33,
        brow="#b09474",
        brow_w=0.055,
        eye="#5a7486",
        eye_h=0.055,
        glasses="square",
        nose=0.17,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.27,
        lines=0.9,
        wear=dict(kind="suit", main="#262c3a", shirt="#c4dcee", tie="#e2c257"),
    ),
    seiberg=dict(
        skin="#d99c7a",
        hair=("#1a1411", "#30251f", "#473a32"),
        style="short",
        line=1.20,
        recede=0.12,
        top=1.40,
        volume=0.3,
        width=0.63,
        jaw=0.55,
        chin=0.33,
        brow="#1f1612",
        brow_w=0.09,
        brow_tilt=0.03,
        eye="#2e1f16",
        nose=0.19,
        tip=-0.29,
        mouth="smile",
        mouth_w=0.23,
        shadow=0.25,
        lines=0.3,
        wear=dict(kind="shirt", main="#f0eee6", collar="#ffffff"),
    ),
    greene=dict(
        skin="#e2a680",
        hair=("#4c3a2c", "#75604c", "#9c8871"),
        style="back",
        line=1.04,
        recede=0.10,
        top=1.60,
        volume=0.45,
        width=0.60,
        jaw=0.48,
        chin=0.26,
        brow="#33251b",
        brow_w=0.085,
        brow_tilt=0.08,
        eye="#3d2a1c",
        nose=0.17,
        tip=-0.30,
        mouth="smile",
        mouth_w=0.23,
        lines=0.4,
        wear=dict(kind="suit", main="#4a4a4e", shirt="#1a1a1e"),
    ),
    polyakov=dict(
        skin="#d9a081",
        hair=("#b8b4ae", "#dcd8d2", "#f7f5f0"),
        style="wavy",
        line=1.0,
        recede=0.06,
        top=1.58,
        volume=0.7,
        width=0.65,
        jaw=0.57,
        chin=0.35,
        brow="#8d847c",
        brow_w=0.10,
        brow_tilt=0.02,
        eye="#5f7f92",
        eye_h=0.055,
        nose=0.21,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.25,
        lines=1.0,
        wear=dict(kind="vest", main="#25262c", collar="#17171b"),
    ),
    nambu=dict(
        skin="#d8a478",
        hair=("#6d6a68", "#94908c", "#bdb9b4"),
        style="side",
        line=0.98,
        top=1.46,
        volume=0.55,
        width=0.69,
        jaw=0.62,
        chin=0.38,
        brow="#6a625c",
        brow_w=0.06,
        brow_tilt=0.0,
        eye="#231812",
        eye_h=0.05,
        nose=0.18,
        tip=-0.24,
        mouth="smile",
        mouth_w=0.24,
        lines=0.7,
        wear=dict(
            kind="suit",
            main="#15151a",
            shirt="#f6f4ee",
            bow="#1c1c22",
            ribbon=("#2a56b0", "#e6b93a"),
        ),
    ),
    einstein=dict(
        skin="#dba47f",
        hair=("#bdb8b2", "#e4e0da", "#fbf9f5"),
        style="wavy",
        mane="wild",
        line=1.06,
        recede=0.10,
        top=1.52,
        volume=0.9,
        width=0.68,
        jaw=0.58,
        chin=0.34,
        brow="#8b837b",
        brow_w=0.10,
        brow_tilt=-0.03,
        eye="#4a2f1e",
        eye_h=0.066,
        nose=0.23,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.22,
        stache=("#8f8780", "#c9c3bb", "#6f6862"),
        lines=1.0,
        wear=dict(kind="sweater", main="#5b6270", collar="#6c7482"),
    ),
    newton=dict(
        skin="#e9bd9c",
        hair=("#8d8276", "#b5aa9c", "#d6cdc0"),
        style="back",
        mane="long",
        line=1.08,
        recede=0.05,
        top=1.44,
        volume=0.5,
        width=0.62,
        jaw=0.50,
        chin=0.26,
        brow="#7a6a58",
        brow_w=0.07,
        brow_tilt=0.06,
        eye="#5a5a4a",
        eye_h=0.075,
        nose=0.17,
        tip=-0.37,
        mouth="closed",
        mouth_w=0.19,
        lines=0.7,
        wear=dict(kind="suit", main="#6e3a22", shirt="#f4efe4", jabot="#fbf8f0"),
    ),
    # No portrait of Hooke is known to survive; this one follows the descriptions
    # by his friends Aubrey and Waller: pale, thin, grey-eyed, long brown hair.
    hooke=dict(
        skin="#ecd0b6",
        hair=("#3e281a", "#5c3d28", "#7a5638"),
        style="side",
        mane="long",
        line=1.12,
        recede=0.08,
        top=1.46,
        volume=0.4,
        width=0.63,
        jaw=0.44,
        chin=0.20,
        brow="#4a3222",
        brow_w=0.08,
        brow_tilt=0.0,
        eye="#8a949c",
        eye_h=0.082,
        nose=0.16,
        tip=-0.33,
        mouth="smile",
        mouth_w=0.27,
        blush=0.08,
        lines=0.9,
        wear=dict(kind="suit", main="#2f3a34", shirt="#e8e2d2", jabot="#efe9da"),
    ),
    huygens=dict(
        skin="#efc3a2",
        hair=("#2a1a12", "#452c1c", "#63422a"),
        style="wavy",
        mane="curls",
        line=1.02,
        recede=0.04,
        top=1.56,
        volume=0.8,
        width=0.67,
        jaw=0.58,
        chin=0.34,
        brow="#3a2518",
        brow_w=0.075,
        eye="#3f2a1c",
        eye_h=0.075,
        nose=0.19,
        tip=-0.32,
        mouth="smile",
        mouth_w=0.22,
        stache=("#3a2518", "#4a3020", "#2a1a12"),
        stache_size=0.45,
        lines=0.3,
        blush=0.35,
        wear=dict(kind="suit", main="#8a5a1e", shirt="#f6f1e6", jabot="#fffaf0"),
    ),
    foucault=dict(
        skin="#e8b996",
        hair=("#8a7a6c", "#a09080", "#b8a898"),
        style="shaven",
        line=1.34,
        recede=-0.07,
        top=1.36,
        width=0.62,
        jaw=0.52,
        chin=0.28,
        brow="#6a5442",
        brow_w=0.075,
        brow_tilt=0.03,
        eye="#5f7d96",
        eye_h=0.07,
        glasses="horn",
        nose=0.17,
        tip=-0.3,
        mouth="grin",
        mouth_w=0.25,
        lines=0.9,
        wear={"kind": "sweater", "main": "#f1eee6", "collar": "#f7f5ef"},
    ),
    baudrillard=dict(
        skin="#e39a7c",
        hair=("#8b8680", "#b3aea8", "#d8d4ce"),
        style="fringe",
        line=1.12,
        recede=-0.05,
        top=1.36,
        volume=1.0,
        width=0.72,
        jaw=0.68,
        chin=0.42,
        brow="#8b7f76",
        brow_w=0.1,
        eye="#4c4034",
        eye_h=0.058,
        glasses="square",
        nose=0.23,
        tip=-0.3,
        mouth="closed",
        mouth_w=0.25,
        lines=0.9,
        blush=0.45,
        wear={"kind": "sweater", "main": "#1d3a44", "collar": "#7f9cc4"},
    ),
    popper=dict(
        skin="#e6b595",
        hair=("#8f8d8a", "#bab7b3", "#e4e2de"),
        style="back",
        line=1.18,
        recede=0.12,
        top=1.4,
        volume=0.35,
        width=0.63,
        jaw=0.54,
        chin=0.3,
        brow="#5d5650",
        brow_w=0.1,
        brow_tilt=-0.03,
        eye="#6a7f8c",
        eye_h=0.06,
        nose=0.22,
        tip=-0.36,
        mouth="closed",
        mouth_w=0.24,
        lines=1.0,
        wear={"kind": "suit", "main": "#4a4f5a", "shirt": "#f0eee8", "tie": "#7a2f38"},
    ),
    kuhn=dict(
        skin="#e5ae8c",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.22,
        recede=0.14,
        top=1.4,
        volume=0.5,
        width=0.69,
        jaw=0.62,
        chin=0.36,
        brow="#2d241f",
        brow_w=0.09,
        eye="#4a3626",
        eye_h=0.06,
        glasses="horn",
        nose=0.23,
        tip=-0.32,
        mouth="smile",
        mouth_w=0.25,
        lines=0.6,
        wear={"kind": "suit", "main": "#8a8578", "shirt": "#f6f4ee", "tie": "#b08a3a"},
    ),
    lakatos=dict(
        skin="#e9bd9d",
        hair=("#6f675f", "#958c82", "#bab2a8"),
        style="fringe",
        line=1.24,
        recede=-0.04,
        top=1.42,
        volume=0.6,
        width=0.61,
        jaw=0.49,
        chin=0.24,
        brow="#4a4038",
        brow_w=0.08,
        eye="#54646e",
        eye_h=0.07,
        glasses="horn",
        nose=0.18,
        tip=-0.3,
        mouth="smile",
        mouth_w=0.22,
        lines=0.7,
        wear={"kind": "suit", "main": "#1f2126", "shirt": "#f4f2ec", "tie": "#aeb2b8"},
    ),
    feyerabend=dict(
        skin="#dfa27f",
        hair=("#6a625a", "#968e85", "#c0b9b0"),
        style="wavy",
        line=1.12,
        recede=0.12,
        top=1.48,
        volume=0.8,
        width=0.65,
        jaw=0.55,
        chin=0.28,
        brow="#5b5048",
        brow_w=0.09,
        brow_tilt=-0.05,
        eye="#4d6b82",
        eye_h=0.066,
        glasses="round",
        nose=0.2,
        tip=-0.33,
        mouth="grin",
        mouth_w=0.28,
        lines=1.0,
        wear={"kind": "sweater", "main": "#a83a2e", "collar": "#e8c24a"},
    ),
    rorty=dict(
        skin="#e9b697",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="side",
        line=1.04,
        recede=0.06,
        top=1.48,
        volume=0.6,
        width=0.68,
        jaw=0.62,
        chin=0.36,
        brow="#a39c94",
        brow_w=0.13,
        brow_tilt=-0.04,
        eye="#55707f",
        eye_h=0.055,
        nose=0.21,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.23,
        lines=1.0,
        wear={"kind": "suit", "main": "#6a7a62", "shirt": "#f5f2ea"},
    ),
    deleuze=dict(
        skin="#dda685",
        hair=("#7d756d", "#a29a91", "#c8c1b8"),
        style="side",
        line=1.16,
        recede=0.08,
        top=1.42,
        volume=0.9,
        mane="collar",
        width=0.64,
        jaw=0.53,
        chin=0.28,
        brow="#4e443c",
        brow_w=0.1,
        brow_tilt=-0.02,
        eye="#3d2c20",
        eye_h=0.062,
        nose=0.21,
        tip=-0.33,
        mouth="smile",
        mouth_w=0.22,
        lines=1.0,
        wear={"kind": "sweater", "main": "#25262b", "collar": "#e9e7e0"},
    ),
    derrida=dict(
        skin="#c98d68",
        hair=("#cfcbc5", "#ebe8e3", "#ffffff"),
        style="back",
        line=1.02,
        recede=0.05,
        top=1.68,
        volume=1.0,
        width=0.65,
        jaw=0.55,
        chin=0.32,
        brow="#4a3c32",
        brow_w=0.11,
        brow_tilt=0.02,
        eye="#2e2018",
        eye_h=0.062,
        nose=0.21,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.24,
        lines=0.8,
        wear={"kind": "suit", "main": "#8fa3bd", "shirt": "#23324e", "tie": "#141c2c"},
    ),
    nietzsche=dict(
        skin="#e7b492",
        hair=("#4b3220", "#6a4a30", "#8a6444"),
        style="back",
        line=1.12,
        recede=0.04,
        top=1.52,
        volume=0.5,
        width=0.64,
        jaw=0.54,
        chin=0.3,
        brow="#4a3120",
        brow_w=0.12,
        brow_tilt=0.09,
        eye="#4c4a3a",
        eye_h=0.068,
        nose=0.18,
        tip=-0.3,
        mouth="closed",
        mouth_w=0.2,
        stache=("#4b3220", "#6a4a30", "#38240f"),
        stache_size=2.7,
        lines=0.5,
        wear={"kind": "suit", "main": "#1c1c20", "shirt": "#f4f1ea", "bow": "#26262c"},
    ),
    wittgenstein=dict(
        skin="#e3b393",
        hair=("#33251b", "#4e3a2b", "#6b513c"),
        style="wavy",
        line=1.1,
        recede=0.02,
        top=1.6,
        volume=0.45,
        width=0.6,
        jaw=0.49,
        chin=0.27,
        brow="#33251b",
        brow_w=0.09,
        brow_tilt=0.06,
        eye="#5c7f96",
        eye_h=0.08,
        nose=0.17,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.19,
        lines=0.9,
        wear={"kind": "suit", "main": "#8a7a62", "shirt": "#ece8dc"},
    ),
    galileo=dict(
        skin="#dca27e",
        hair=("#8a7f74", "#aba096", "#cbc2b8"),
        style="fringe",
        line=1.26,
        recede=-0.05,
        top=1.38,
        volume=0.5,
        width=0.64,
        jaw=0.54,
        chin=0.3,
        brow="#8a7a6a",
        brow_w=0.09,
        brow_tilt=0.03,
        eye="#4a3626",
        eye_h=0.066,
        nose=0.2,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.2,
        beard=("#c9bfb2", "#a99e92", "#8a7f74", "#e0d8cc"),
        lines=1.0,
        wear={"kind": "sweater", "main": "#1a1819", "collar": "#f4f0e6"},
    ),
    leon_foucault=dict(
        skin="#e9b997",
        hair=("#7a5a3c", "#96714c", "#b08a60"),
        style="side",
        line=1.14,
        recede=0.1,
        top=1.44,
        volume=0.8,
        width=0.65,
        jaw=0.57,
        chin=0.3,
        brow="#6a4e34",
        brow_w=0.075,
        brow_tilt=-0.03,
        eye="#6c8494",
        eye_h=0.06,
        nose=0.18,
        tip=-0.28,
        mouth="closed",
        mouth_w=0.2,
        stache=("#7a5a3c", "#96714c", "#6a4c30"),
        stache_size=1.1,
        goatee="#7a5a3c",
        lines=0.5,
        wear={"kind": "suit", "main": "#6b5138", "shirt": "#f4f0e6", "bow": "#3a2a22"},
    ),
    poincare=dict(
        skin="#e7b391",
        hair=("#5e5146", "#7c6e62", "#9a8c80"),
        style="back",
        line=1.12,
        recede=0.08,
        top=1.46,
        volume=0.4,
        width=0.65,
        jaw=0.57,
        chin=0.32,
        brow="#5a4c40",
        brow_w=0.09,
        eye="#4a3a2c",
        eye_h=0.06,
        glasses="round",
        nose=0.21,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.2,
        beard=("#8c7e70", "#6e6054", "#54483e", "#a89a8c"),
        lines=0.7,
        wear={"kind": "suit", "main": "#23262e", "shirt": "#f6f3ea", "bow": "#1a1a1e"},
    ),
    lyapunov=dict(
        skin="#ecbd9c",
        hair=("#1e1713", "#33271f", "#46372c"),
        style="side",
        line=1.06,
        recede=0.05,
        top=1.52,
        volume=0.4,
        width=0.61,
        jaw=0.52,
        chin=0.28,
        brow="#1e1713",
        brow_w=0.1,
        brow_tilt=0.05,
        eye="#33241a",
        eye_h=0.072,
        nose=0.17,
        tip=-0.3,
        mouth="closed",
        mouth_w=0.18,
        beard=("#33271f", "#241b15", "#17110d", "#4a3a2e"),
        lines=0.3,
        wear={"kind": "suit", "main": "#24242a", "shirt": "#f2efe6", "tie": "#17171b"},
    ),
    lorenz=dict(
        skin="#ecb596",
        hair=("#c4c0ba", "#dedad4", "#f4f1ec"),
        style="fringe",
        line=1.28,
        recede=-0.06,
        top=1.42,
        volume=0.35,
        width=0.64,
        jaw=0.55,
        chin=0.32,
        brow="#a89e94",
        brow_w=0.08,
        eye="#5f8298",
        eye_h=0.055,
        nose=0.2,
        tip=-0.33,
        mouth="grin",
        mouth_w=0.29,
        lines=1.0,
        wear={"kind": "suit", "main": "#1e2128", "shirt": "#f8f6f0", "tie": "#3c5a80"},
    ),
    lagrange=dict(
        skin="#e8b898",
        hair=("#c8c2b8", "#e2ddd4", "#faf7f0"),
        style="back",
        line=1.2,
        recede=0.1,
        top=1.44,
        volume=0.9,
        width=0.61,
        jaw=0.5,
        chin=0.27,
        brow="#8a7c6c",
        brow_w=0.075,
        brow_tilt=-0.03,
        eye="#4c3c2e",
        eye_h=0.066,
        nose=0.2,
        tip=-0.36,
        mouth="closed",
        mouth_w=0.18,
        lines=0.8,
        wear={"kind": "suit", "main": "#4a3a24", "shirt": "#f6f2e8", "jabot": "#fbf8f0"},
    ),
    euler=dict(
        skin="#edb797",
        hair=("#8a7460", "#a48c76", "#bca690"),
        style="shaven",
        line=1.16,
        top=1.36,
        width=0.66,
        jaw=0.58,
        chin=0.32,
        brow="#7a6450",
        brow_w=0.075,
        eye="#5a7488",
        eye_h=0.06,
        nose=0.21,
        tip=-0.32,
        mouth="smile",
        mouth_w=0.23,
        lines=0.6,
        blush=0.55,
        hat="turban",
        wear={"kind": "suit", "main": "#2c6ca8", "shirt": "#f2eee4"},
    ),
    hamilton=dict(
        skin="#e4ab8c",
        hair=("#a89e94", "#c6bdb2", "#ded6cc"),
        style="bald",
        line=1.36,
        recede=-0.07,
        top=1.36,
        volume=1.0,
        width=0.67,
        jaw=0.6,
        chin=0.34,
        brow="#8c8074",
        brow_w=0.1,
        brow_tilt=0.03,
        eye="#5c7484",
        eye_h=0.058,
        nose=0.21,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.23,
        lines=0.9,
        blush=0.5,
        wear={"kind": "suit", "main": "#2a2c30", "shirt": "#f8f5ee", "jabot": "#fdfbf5"},
    ),
    gamow=dict(
        skin="#ecba9a",
        hair=("#8e7c62", "#ac987a", "#c8b496"),
        style="side",
        line=1.1,
        recede=0.1,
        top=1.46,
        volume=0.5,
        width=0.65,
        jaw=0.57,
        chin=0.32,
        brow="#8a765c",
        brow_w=0.075,
        eye="#5a86a4",
        eye_h=0.06,
        glasses="round",
        nose=0.21,
        tip=-0.33,
        mouth="smile",
        mouth_w=0.26,
        lines=0.7,
        wear={"kind": "suit", "main": "#2e3a52", "shirt": "#f4f1ea", "tie": "#c04a34"},
    ),
    bogolyubov=dict(
        skin="#e8b596",
        hair=("#6e6862", "#8e8882", "#aea8a2"),
        style="back",
        line=1.14,
        recede=0.1,
        top=1.42,
        volume=0.3,
        width=0.69,
        jaw=0.64,
        chin=0.38,
        brow="#5a524c",
        brow_w=0.09,
        eye="#4e5e66",
        eye_h=0.056,
        glasses="horn",
        nose=0.21,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.24,
        lines=0.8,
        wear={"kind": "suit", "main": "#33353c", "shirt": "#f6f4ee", "tie": "#22242a"},
    ),
    ostrogradsky=dict(
        skin="#e9b08f",
        hair=("#4a3a2c", "#64503e", "#7e6852"),
        style="side",
        line=1.18,
        recede=0.12,
        top=1.42,
        volume=0.35,
        width=0.74,
        jaw=0.73,
        chin=0.46,
        brow="#4a3a2c",
        brow_w=0.085,
        brow_tilt=0.02,
        eye="#54687a",
        eye_h=0.056,
        nose=0.2,
        tip=-0.3,
        mouth="closed",
        mouth_w=0.21,
        lines=0.7,
        blush=0.5,
        wear={"kind": "suit", "main": "#4c3320", "shirt": "#1f1f24", "bow": "#1f1f24"},
    ),
    noether=dict(
        skin="#efc0a2",
        hair=("#33261e", "#4a382c", "#604a3a"),
        style="back",
        line=1.04,
        recede=0.02,
        top=1.42,
        volume=0.35,
        bun=True,
        width=0.62,
        jaw=0.53,
        chin=0.29,
        brow="#33261e",
        brow_w=0.07,
        eye="#3c2c22",
        eye_h=0.072,
        nose=0.17,
        tip=-0.29,
        mouth="smile",
        mouth_w=0.2,
        lines=0.1,
        blush=0.6,
        wear={"kind": "suit", "main": "#f3efe6", "shirt": "#fdfbf6", "bow": "#24222a"},
    ),
    feynman=dict(
        skin="#e2a883",
        hair=("#2c211a", "#46362a", "#5e4a3a"),
        style="wavy",
        line=1.04,
        recede=0.1,
        top=1.6,
        volume=0.7,
        width=0.62,
        jaw=0.54,
        chin=0.31,
        brow="#2c211a",
        brow_w=0.095,
        brow_tilt=-0.03,
        eye="#4c5c50",
        eye_h=0.06,
        nose=0.19,
        tip=-0.32,
        mouth="grin",
        mouth_w=0.31,
        lines=0.8,
        wear={"kind": "suit", "main": "#4c4e58", "shirt": "#faf8f2", "tie": "#8a2c34"},
    ),
    dirac=dict(
        skin="#edbd9d",
        hair=("#241c18", "#3a2e26", "#504036"),
        style="wavy",
        line=1.18,
        recede=0.16,
        top=1.54,
        volume=0.6,
        width=0.61,
        jaw=0.5,
        chin=0.26,
        brow="#241c18",
        brow_w=0.075,
        brow_tilt=0.01,
        eye="#4c3c30",
        eye_h=0.072,
        nose=0.19,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.19,
        stache=("#241c18", "#3a2e26", "#241c18"),
        stache_size=0.35,
        lines=0.4,
        wear={"kind": "suit", "main": "#2e2c30", "shirt": "#f6f3ec", "tie": "#3c3436"},
    ),
    hawking=dict(
        skin="#ecb79a",
        hair=("#4b3220", "#6a4a30", "#8a6444"),
        style="side",
        line=0.98,
        top=1.44,
        volume=0.55,
        width=0.64,
        jaw=0.5,
        chin=0.27,
        brow="#5a3e28",
        brow_w=0.08,
        brow_tilt=-0.05,
        eye="#5a7a92",
        glasses="square",
        nose=0.18,
        mouth="grin",
        mouth_w=0.27,
        lines=0.5,
        wear=dict(kind="suit", main="#4a5a72", shirt="#dfe8f4", tie="#a83a3a"),
    ),
    boltzmann=dict(
        skin="#e8b090",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="wavy",
        line=1.14,
        recede=0.1,
        top=1.42,
        volume=0.7,
        width=0.7,
        jaw=0.62,
        chin=0.34,
        brow="#33271f",
        brow_w=0.1,
        eye="#4a5a5a",
        glasses="oval",
        nose=0.22,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.2,
        beard=("#33271f", "#4b3a2e", "#6a5444", "#3e3026"),
        lines=0.6,
        wear=dict(kind="suit", main="#26262c", shirt="#f4f1ea", bow="#26262c"),
    ),
    planck=dict(
        skin="#ecba9c",
        hair=("#8a857e", "#b0aaa2", "#d0cbc4"),
        style="fringe",
        line=1.32,
        recede=-0.05,
        top=1.38,
        volume=0.35,
        width=0.63,
        jaw=0.53,
        chin=0.29,
        brow="#7a7068",
        brow_w=0.075,
        eye="#4a5a66",
        glasses="oval",
        nose=0.19,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.2,
        stache=("#8a8178", "#b4aca2", "#6e665e"),
        stache_size=1.5,
        lines=0.9,
        wear=dict(kind="suit", main="#1c1c22", shirt="#f4f1ea", bow="#1c1c22"),
    ),
    maxwell=dict(
        skin="#e8b494",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="side",
        line=1.12,
        recede=0.08,
        top=1.46,
        volume=0.7,
        width=0.64,
        jaw=0.54,
        chin=0.3,
        brow="#2a201b",
        brow_w=0.1,
        eye="#3a2c22",
        nose=0.19,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.2,
        beard=("#2a201b", "#4a3a30", "#75665a", "#3a2c24"),
        lines=0.5,
        wear=dict(kind="suit", main="#3a3430", shirt="#f4f1ea", tie="#5a2a2a"),
    ),
    schrodinger=dict(
        skin="#e6b18f",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.2,
        recede=0.08,
        top=1.4,
        volume=0.3,
        width=0.62,
        jaw=0.52,
        chin=0.28,
        brow="#3a2c24",
        brow_w=0.075,
        eye="#4a6272",
        glasses="round",
        nose=0.19,
        tip=-0.31,
        mouth="smile",
        mouth_w=0.23,
        lines=0.6,
        wear=dict(kind="suit", main="#7a8a6a", shirt="#f4f1ea", bow="#8a2a3a"),
    ),
    heisenberg=dict(
        skin="#efbd9c",
        hair=("#9a6a34", "#b98a4a", "#d2a868"),
        style="back",
        line=1.06,
        recede=0.06,
        top=1.46,
        volume=0.4,
        width=0.65,
        jaw=0.56,
        chin=0.31,
        brow="#a07a48",
        brow_w=0.075,
        eye="#4f86b0",
        nose=0.18,
        mouth="grin",
        mouth_w=0.27,
        lines=0.2,
        blush=0.4,
        wear=dict(kind="suit", main="#4a5468", shirt="#f4f1ea", tie="#26303e"),
    ),
    bohr=dict(
        skin="#e3ab8a",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.14,
        recede=0.03,
        top=1.38,
        volume=0.25,
        width=0.68,
        jaw=0.64,
        chin=0.37,
        brow="#33271f",
        brow_w=0.15,
        brow_tilt=-0.03,
        eye="#4a5a66",
        eye_h=0.058,
        nose=0.24,
        tip=-0.33,
        mouth="closed",
        mouth_w=0.27,
        lines=1.0,
        wear=dict(kind="suit", main="#34343c", shirt="#f4f1ea", tie="#5a5a66"),
    ),
    curie=dict(
        skin="#eec2a6",
        hair=("#6a5a4c", "#8e7c6a", "#b0a08e"),
        style="wavy",
        line=1.02,
        recede=0.02,
        top=1.5,
        volume=0.95,
        bun=True,
        width=0.61,
        jaw=0.51,
        chin=0.27,
        brow="#6a5846",
        brow_w=0.065,
        brow_tilt=0.03,
        eye="#66808c",
        nose=0.17,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.2,
        lines=0.45,
        blush=0.35,
        wear=dict(kind="sweater", main="#17161c", collar="#2a2830"),
    ),
    chandrasekhar=dict(
        skin="#a86c48",
        hair=("#8a857e", "#b0aaa2", "#d0cbc4"),
        style="back",
        line=1.18,
        recede=0.12,
        top=1.4,
        volume=0.35,
        width=0.64,
        jaw=0.54,
        chin=0.3,
        brow="#4a4038",
        brow_w=0.09,
        eye="#2a1a12",
        nose=0.2,
        tip=-0.31,
        mouth="smile",
        mouth_w=0.23,
        lip="#9a5648",
        lines=0.7,
        blush=0.1,
        wear=dict(kind="suit", main="#3c4048", shirt="#f4f1ea", tie="#6a2a34"),
    ),
    gauss=dict(
        skin="#ebb596",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="side",
        line=1.12,
        recede=0.08,
        top=1.42,
        volume=0.7,
        mane="collar",
        hat="cap",
        width=0.65,
        jaw=0.56,
        chin=0.31,
        brow="#a39c94",
        brow_w=0.09,
        eye="#4f7a9a",
        nose=0.2,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.21,
        lines=0.8,
        wear=dict(kind="suit", main="#26242a", shirt="#f4f1ea", bow="#26242a"),
    ),
    ramanujan=dict(
        skin="#9a6240",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="side",
        line=1.06,
        top=1.44,
        volume=0.45,
        width=0.7,
        jaw=0.62,
        chin=0.35,
        brow="#17120f",
        brow_w=0.1,
        eye="#1c120c",
        eye_h=0.085,
        nose=0.2,
        mouth="closed",
        mouth_w=0.22,
        lip="#94504a",
        lines=0.1,
        blush=0.1,
        wear=dict(kind="suit", main="#5a5650", shirt="#f4f1ea", tie="#2a2a30"),
    ),
    penrose=dict(
        skin="#efb99c",
        hair=("#8a857e", "#b0aaa2", "#d0cbc4"),
        style="side",
        line=1.1,
        recede=0.1,
        top=1.46,
        volume=0.75,
        width=0.65,
        jaw=0.54,
        chin=0.3,
        brow="#8a7a6a",
        brow_w=0.1,
        brow_tilt=-0.03,
        eye="#5a7488",
        nose=0.19,
        mouth="smile",
        mouth_w=0.25,
        lines=0.9,
        blush=0.45,
        wear=dict(kind="sweater", main="#3f5a4a", collar="#cfe0f2"),
    ),
    lovelace=dict(
        skin="#f3cbb2",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        line=1.06,
        recede=-0.06,
        top=1.4,
        volume=0.35,
        bun=True,
        mane="ringlets",
        width=0.6,
        jaw=0.5,
        chin=0.26,
        brow="#2a201b",
        brow_w=0.06,
        eye="#3a2a20",
        eye_h=0.085,
        nose=0.15,
        tip=-0.26,
        mouth="closed",
        mouth_w=0.17,
        lip="#d0505a",
        lines=0.0,
        blush=0.6,
        crown_flowers=("#ee8f9b", "#f8f4ec"),
        wear=dict(kind="suit", main="#7a4a9a", shirt="#f3cbb2"),
    ),
    turing=dict(
        skin="#edba9a",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="side",
        line=1.04,
        top=1.42,
        volume=0.35,
        width=0.66,
        jaw=0.57,
        chin=0.32,
        brow="#241a15",
        brow_w=0.1,
        eye="#4a7aa0",
        nose=0.18,
        mouth="closed",
        mouth_w=0.23,
        lines=0.15,
        shadow=0.2,
        blush=0.4,
        wear=dict(kind="suit", main="#6a6258", shirt="#f4f1ea", tie="#3a4a6a"),
    ),
    banach=dict(
        skin="#e8b392",
        hair=("#9a6a34", "#b98a4a", "#d2a868"),
        style="back",
        line=1.1,
        recede=0.05,
        top=1.42,
        volume=0.4,
        width=0.71,
        jaw=0.65,
        chin=0.37,
        brow="#8a6a40",
        brow_w=0.085,
        eye="#4f86b0",
        nose=0.21,
        mouth="smile",
        mouth_w=0.26,
        lines=0.4,
        wear=dict(kind="suit", main="#5a6478", shirt="#f4f1ea", tie="#9a2a2a"),
    ),
    kepler=dict(
        skin="#e5b08c",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="short",
        line=1.1,
        recede=0.1,
        top=1.4,
        volume=0.35,
        width=0.62,
        jaw=0.5,
        chin=0.26,
        brow="#33271f",
        brow_w=0.08,
        eye="#3a2c22",
        nose=0.19,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.19,
        beard=("#3a2a1e", "#5a4430", "#7a6248", "#46341f"),
        lines=0.4,
        ruff=True,
        wear=dict(kind="suit", main="#2a2024", shirt="#f4f1ea"),
    ),
    kant=dict(
        skin="#eebc9e",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="back",
        mane="collar",
        line=1.2,
        recede=0.0,
        top=1.44,
        volume=0.6,
        width=0.61,
        jaw=0.47,
        chin=0.24,
        brow="#a89a88",
        brow_w=0.065,
        eye="#5a86aa",
        eye_h=0.08,
        nose=0.16,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.17,
        lines=0.5,
        blush=0.5,
        wear=dict(kind="suit", main="#7a5a3a", shirt="#f4f1ea", jabot="#fbf8f0"),
    ),
    spinoza=dict(
        skin="#dba681",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        mane="curls",
        line=1.02,
        top=1.46,
        volume=0.8,
        width=0.62,
        jaw=0.52,
        chin=0.28,
        brow="#17120f",
        brow_w=0.09,
        brow_tilt=0.02,
        eye="#2a1c14",
        eye_h=0.08,
        nose=0.2,
        tip=-0.33,
        mouth="closed",
        mouth_w=0.19,
        lines=0.1,
        stache=("#2a201b", "#3d302a", "#17120f"),
        stache_size=0.5,
        wear=dict(kind="sweater", main="#1c1a20", collar="#f4f0e6"),
    ),
    hume=dict(
        skin="#f0b596",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="shaven",
        line=1.2,
        top=1.4,
        width=0.74,
        jaw=0.7,
        chin=0.44,
        brow="#7a6450",
        brow_w=0.075,
        brow_tilt=-0.04,
        eye="#5a7488",
        nose=0.19,
        mouth="closed",
        mouth_w=0.22,
        lines=0.2,
        blush=0.65,
        hat="turban",
        wear=dict(kind="suit", main="#b8382e", shirt="#f4f1ea", jabot="#fbf8f0"),
    ),
    skovoroda=dict(
        skin="#e2a680",
        hair=("#4b3220", "#6a4a30", "#8a6444"),
        style="short",
        line=1.1,
        recede=0.0,
        top=1.36,
        volume=0.3,
        width=0.64,
        jaw=0.54,
        chin=0.29,
        brow="#4a3120",
        brow_w=0.1,
        brow_tilt=0.0,
        eye="#4a3422",
        eye_h=0.076,
        nose=0.19,
        tip=-0.31,
        mouth="smile",
        mouth_w=0.22,
        stache=("#4b3220", "#6a4a30", "#38240f"),
        stache_size=0.9,
        lines=0.6,
        wear=dict(kind="sweater", main="#f1eadb", collar="#c8463a", check="#1d0f12"),
    ),
    arendt=dict(
        skin="#e9b797",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="wavy",
        line=1.04,
        recede=0.03,
        top=1.48,
        volume=0.85,
        width=0.63,
        jaw=0.54,
        chin=0.3,
        brow="#2d241f",
        brow_w=0.075,
        eye="#2e2018",
        nose=0.21,
        tip=-0.32,
        mouth="closed",
        mouth_w=0.23,
        lip="#b84a48",
        lines=0.6,
        wear=dict(kind="suit", main="#6a3a4a", shirt="#e8ddd0"),
    ),
    camus=dict(
        skin="#e4ab86",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        line=1.12,
        recede=0.1,
        top=1.44,
        volume=0.35,
        width=0.63,
        jaw=0.54,
        chin=0.28,
        brow="#1c1411",
        brow_w=0.095,
        brow_tilt=0.0,
        eye="#5a6a5a",
        eye_h=0.06,
        nose=0.2,
        tip=-0.31,
        mouth="smile",
        mouth_w=0.24,
        lines=0.55,
        cigarette=True,
        wear=dict(kind="sweater", main="#6e6456", collar="#8a7e6c"),
    ),
    beauvoir=dict(
        skin="#eec0a4",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.06,
        recede=0.0,
        top=1.46,
        volume=0.45,
        hat="headband",
        width=0.61,
        jaw=0.51,
        chin=0.27,
        brow="#2d241f",
        brow_w=0.06,
        eye="#5a86a8",
        eye_h=0.078,
        nose=0.17,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.2,
        lip="#c0303a",
        lines=0.25,
        blush=0.4,
        wear=dict(kind="suit", main="#26406a", shirt="#f4efe4"),
    ),
    kierkegaard=dict(
        skin="#f0c3a6",
        hair=("#9a6a34", "#b98a4a", "#d2a868"),
        style="wavy",
        line=1.02,
        top=1.6,
        volume=0.95,
        width=0.6,
        jaw=0.48,
        chin=0.25,
        brow="#8a6a40",
        brow_w=0.07,
        eye="#4f86b0",
        eye_h=0.085,
        nose=0.18,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.2,
        lines=0.05,
        blush=0.4,
        wear=dict(kind="suit", main="#26303e", shirt="#f4f1ea", bow="#1c1c22"),
    ),
    schopenhauer=dict(
        skin="#ebb798",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="fringe",
        mane="wings",
        line=1.34,
        recede=-0.05,
        top=1.38,
        volume=0.9,
        width=0.64,
        jaw=0.56,
        chin=0.31,
        brow="#cfcac2",
        brow_w=0.1,
        brow_tilt=0.09,
        eye="#4f86b0",
        nose=0.2,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.25,
        lines=1.0,
        wear=dict(kind="suit", main="#1c1c22", shirt="#f4f1ea", bow="#f4f1ea"),
    ),
    latour=dict(
        skin="#e9b090",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="side",
        line=1.12,
        recede=0.1,
        top=1.44,
        volume=0.5,
        width=0.65,
        jaw=0.56,
        chin=0.31,
        brow="#2a201b",
        brow_w=0.17,
        brow_tilt=-0.06,
        eye="#3a2c22",
        glasses="round",
        nose=0.24,
        tip=-0.33,
        mouth="smile",
        mouth_w=0.26,
        lines=0.8,
        wear=dict(kind="suit", main="#6a5a44", shirt="#cfdcec", tie="#a8462e"),
    ),
    basquiat=dict(
        skin="#7a4a30",
        hair=("#120d0b", "#1f1714", "#2e231e"),
        style="short",
        mane="dreads",
        line=1.02,
        top=1.36,
        volume=0.4,
        width=0.62,
        jaw=0.51,
        chin=0.27,
        brow="#120d0b",
        brow_w=0.08,
        eye="#1c100a",
        eye_h=0.07,
        nose=0.21,
        mouth="closed",
        mouth_w=0.24,
        lip="#a05a50",
        lines=0.0,
        blush=0.05,
        wear=dict(kind="suit", main="#3a3c44", shirt="#f4f4f4", tie="#d8201f"),
    ),
    kandinsky=dict(
        skin="#e9b697",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.14,
        recede=0.05,
        top=1.38,
        volume=0.25,
        width=0.62,
        jaw=0.51,
        chin=0.27,
        brow="#4a3a2e",
        brow_w=0.075,
        eye="#4a6a72",
        glasses="oval",
        nose=0.19,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.21,
        lines=0.6,
        wear=dict(kind="suit", main="#3a4a6a", shirt="#f4f1ea", bow="#2a2a34"),
    ),
    malevich=dict(
        skin="#e3ab88",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="side",
        line=1.0,
        top=1.44,
        volume=0.45,
        width=0.71,
        jaw=0.65,
        chin=0.37,
        brow="#17120f",
        brow_w=0.12,
        brow_tilt=0.08,
        eye="#33241a",
        eye_h=0.06,
        nose=0.21,
        mouth="closed",
        mouth_w=0.23,
        lines=0.4,
        wear=dict(kind="suit", main="#f4f1ea", shirt="#1c1a20", tie="#d8201f"),
    ),
    vangogh=dict(
        skin="#e9b27e",
        hair=("#a8481a", "#c86424", "#e08838"),
        style="back",
        line=1.08,
        recede=0.04,
        top=1.4,
        volume=0.35,
        width=0.61,
        jaw=0.5,
        chin=0.26,
        brow="#b05020",
        brow_w=0.09,
        brow_tilt=0.07,
        eye="#3a9a8a",
        nose=0.18,
        tip=-0.31,
        mouth="closed",
        mouth_w=0.19,
        beard=("#a8481a", "#c86424", "#e08838", "#8a3814"),
        lines=0.6,
        hat="straw",
        wear=dict(kind="suit", main="#2c5a9a", shirt="#e4e8d8"),
    ),
    dali=dict(
        skin="#e6b08a",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        line=1.1,
        recede=0.08,
        top=1.42,
        volume=0.4,
        width=0.6,
        jaw=0.48,
        chin=0.25,
        brow="#17120f",
        brow_w=0.08,
        brow_tilt=-0.08,
        eye="#2a1c14",
        eye_h=0.105,
        nose=0.18,
        tip=-0.29,
        mouth="closed",
        mouth_w=0.18,
        waxed=True,
        lines=0.5,
        wear=dict(kind="suit", main="#7a1a34", shirt="#f4f1ea", tie="#f4cf1c"),
    ),
    klimt=dict(
        skin="#e6ac88",
        hair=("#8a857e", "#b0aaa2", "#d0cbc4"),
        style="fringe",
        mane=None,
        line=1.3,
        recede=-0.04,
        top=1.36,
        volume=0.9,
        width=0.7,
        jaw=0.62,
        chin=0.35,
        brow="#6a5a4c",
        brow_w=0.1,
        eye="#4a6272",
        nose=0.21,
        mouth="closed",
        mouth_w=0.2,
        beard=("#6a5a4c", "#8e7e70", "#b0a294", "#584a3e"),
        lines=0.7,
        wear=dict(kind="sweater", main="#2f4f9a", collar="#e8c24a"),
    ),
    prymachenko=dict(
        skin="#e4ad8a",
        hair=("#8a857e", "#b0aaa2", "#d0cbc4"),
        style="side",
        line=1.02,
        top=1.4,
        volume=0.2,
        hat="scarf",
        width=0.65,
        jaw=0.57,
        chin=0.32,
        brow="#6a5a4c",
        brow_w=0.075,
        brow_tilt=-0.03,
        eye="#5a4430",
        nose=0.2,
        mouth="smile",
        mouth_w=0.24,
        lines=1.0,
        blush=0.6,
        wear=dict(kind="sweater", main="#f4f1ea", collar="#d8201f", check="#1d0f12"),
    ),
    kahlo=dict(
        skin="#d99a70",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        line=1.02,
        recede=0.0,
        top=1.42,
        volume=0.35,
        bun=True,
        width=0.61,
        jaw=0.52,
        chin=0.28,
        brow="#17120f",
        brow_w=0.1,
        brow_tilt=0.0,
        unibrow=True,
        eye="#2a1810",
        eye_h=0.076,
        nose=0.18,
        mouth="closed",
        mouth_w=0.2,
        lip="#c8202c",
        lines=0.0,
        blush=0.5,
        crown_flowers=("#d8201f", "#ee7417", "#f0276e"),
        wear=dict(kind="sweater", main="#1f7a5a", collar="#f4cf1c"),
    ),
    mondrian=dict(
        skin="#e8b596",
        hair=("#2d241f", "#463a32", "#5e5047"),
        style="back",
        line=1.24,
        recede=0.06,
        top=1.37,
        volume=0.2,
        width=0.59,
        jaw=0.48,
        chin=0.26,
        brow="#3a2c24",
        brow_w=0.08,
        eye="#3a2c22",
        glasses="round",
        nose=0.2,
        tip=-0.33,
        mouth="closed",
        mouth_w=0.19,
        stache=("#3a2c24", "#57453a", "#2d241f"),
        stache_size=0.45,
        lines=0.7,
        wear=dict(kind="suit", main="#3a3c44", shirt="#f4f1ea", tie="#1d0f12"),
    ),
    hokusai=dict(
        skin="#e0aa7e",
        hair=("#c2beb8", "#e4e1dc", "#faf8f4"),
        style="fringe",
        line=1.32,
        recede=-0.05,
        top=1.34,
        volume=0.3,
        bun=True,
        width=0.62,
        jaw=0.5,
        chin=0.26,
        brow="#d8d4cc",
        brow_w=0.09,
        brow_tilt=-0.08,
        eye="#1c120c",
        eye_h=0.045,
        nose=0.19,
        tip=-0.29,
        mouth="smile",
        mouth_w=0.22,
        goatee="#e4e1dc",
        lines=1.0,
        wear=dict(kind="sweater", main="#26407a", collar="#e8e2d0"),
    ),
    neumann=dict(
        skin="#ebb08e",
        hair=("#17120f", "#2a201b", "#3d302a"),
        style="back",
        line=1.28,
        recede=0.14,
        top=1.4,
        volume=0.3,
        width=0.71,
        jaw=0.66,
        chin=0.4,
        brow="#1c1411",
        brow_w=0.08,
        brow_tilt=-0.05,
        eye="#2a1c14",
        eye_h=0.08,
        nose=0.18,
        tip=-0.28,
        lines=0.3,
        blush=0.4,
        wear=dict(
            kind="suit",
            main="#3a4258",
            shirt="#f4f1ea",
            tie="#8a2a3a",
            ribbon=("#26406a", "#e8c24a"),
        ),
    ),
)


class _Head:
    """Head coordinates (x, y) to canvas pixels, plus the two strokes used most.

    All features are laid out on one plain head; ``warp`` then gives it the
    proportions and the pose of the person.
    """

    def __init__(self, p, c, r, rot, s=None):
        self.p, self.c, self.r, self.rot = p, c, r, rot
        self.lw = max(2.4, r * 0.045)
        self.s = s
        if s:
            fore, mid, low = s["thirds"]
            nose = 0.1 - 0.40 * mid
            chin = nose - 0.75 * low
            top = 0.1 + 0.9 * fore
            self.knots = (-3, -1.05, -0.30, 0.10, 1.0, 4), (
                chin - 1.95,
                chin,
                nose,
                0.1,
                top,
                top + 3,
            )
            skull, brow, cheek, jaw, chin_w = s["build"]
            self.width = (-1.3, -1.0, -0.6, -0.05, 0.6, 1.2), (1.0, chin_w, jaw, cheek, brow, skull)
            self.fit = 2.5 / (top - chin + 0.42)  # tall and short faces fill the same space

    def warp(self, x, y):
        if not self.s:
            return x, y
        side = np.interp(y, (-1.25, -0.95, 0.9, 1.6), (0, 1, 1, 0.45)) * max(0, 1 - (x / 0.95) ** 2)
        u = x * np.interp(y, *self.width)
        u += self.s["turn"] * 0.21 * side
        return u * self.fit, (np.interp(y, *self.knots) + 0.05) * self.fit

    def __call__(self, x, y):
        x, y = self.warp(x, y)
        return self.c + self.r * (x + 1j * y) * np.exp(1j * self.rot)

    def path(self, *v, n=44):
        return curve([self(*q) for q in v], n)

    def stroke(self, points, width, colour, **k):
        k.setdefault("dry", 0.08)
        k.setdefault("jit", 0.03)
        self.p.stroke(self.path(*points), max(2.0, self.r * width), colour, **k)

    def fill(self, points, colour, dab=0.2, outline=1.0, ang=0.0):
        poly(self.p, self.path(*points), self.r * dab, colour, self.lw * outline, self.rot + ang)


# What makes the face: the lengths of its three parts (forehead, nose, below the nose),
# its widths from the skull down to the chin, how the head is turned and tilted, and
# the features that a caricature should exaggerate. LOOKS has the hair and the clothes.
CHARACTER = dict(
    nambu=dict(
        thirds=(1.05, 0.92, 0.92),
        build=(1.04, 1.06, 1.1, 1.02, 0.95),
        turn=0.35,
        tilt=0.03,
        eye_w=0.13,
        lid=0.2,
        slant=0.0,
        bulb=1.15,
        mouth_w=0.2,
        mouth="smile",
        ears=1.15,
    ),
    greene=dict(
        thirds=(1.0, 1.0, 1.12),
        build=(0.96, 0.96, 0.94, 1.02, 1.1),
        turn=-0.5,
        tilt=-0.05,
        eye_x=0.3,
        eye_w=0.14,
        bump=0.02,
        mouth="smirk",
        cleft=1.0,
        cheekbones=0.6,
        brow_y=-0.03,
    ),
    gross=dict(
        thirds=(0.95, 1.0, 1.0),
        build=(1.08, 1.1, 1.14, 1.2, 1.15),
        turn=0.5,
        tilt=0.04,
        bulb=1.4,
        jowl=0.7,
        bags=0.8,
        mouth="grin",
        mouth_w=0.33,
        ears=1.2,
        lid=0.3,
    ),
    polchinski=dict(
        thirds=(0.98, 0.95, 1.05),
        build=(1.0, 1.04, 1.1, 1.12, 1.05),
        turn=-0.35,
        tilt=0.05,
        mouth="grin",
        mouth_w=0.34,
        eye_h=0.05,
        bulb=1.2,
        lips=0.7,
        cheeks=1.0,
    ),
    green=dict(
        thirds=(1.12, 1.08, 1.0),
        build=(1.0, 0.98, 0.94, 0.9, 0.9),
        turn=0.6,
        tilt=-0.04,
        hook=0.04,
        eye_x=0.29,
        bags=0.6,
        mouth="smile",
        ears=1.25,
        brow_y=0.03,
    ),
    susskind=dict(
        thirds=(1.02, 1.1, 1.02),
        build=(0.92, 0.95, 0.98, 0.96, 0.95),
        turn=-0.4,
        tilt=0.02,
        lid=0.45,
        bags=0.9,
        bump=0.035,
        bulb=1.25,
        cheekbones=1.0,
        eye_h=0.05,
    ),
    strominger=dict(
        thirds=(1.0, 1.05, 1.1),
        build=(0.96, 0.98, 0.98, 1.04, 1.1),
        turn=0.55,
        tilt=0.05,
        mouth="smirk",
        bump=0.03,
        eye_w=0.135,
        brow_y=-0.03,
        cheekbones=0.8,
        mouth_w=0.3,
    ),
    vafa=dict(
        thirds=(1.06, 1.0, 0.95),
        build=(1.06, 1.08, 1.08, 1.0, 0.92),
        turn=-0.45,
        tilt=-0.03,
        eye_w=0.17,
        bulb=1.25,
        lips=1.4,
        mouth="smile",
        brow_y=0.02,
        bags=0.4,
    ),
    veneziano=dict(
        thirds=(1.08, 1.15, 0.95),
        build=(0.95, 0.95, 0.94, 0.95, 0.92),
        turn=0.6,
        tilt=0.05,
        hook=0.06,
        bump=0.03,
        nose=0.21,
        bags=0.7,
        mouth="smile",
        lips=0.7,
        ears=1.2,
    ),
    maldacena=dict(
        thirds=(0.95, 0.95, 1.0),
        build=(1.0, 1.02, 1.08, 1.08, 1.0),
        turn=-0.3,
        tilt=0.06,
        mouth_w=0.33,
        lips=1.5,
        bulb=1.3,
        eye_w=0.16,
        cheeks=1.0,
        brow_y=-0.02,
    ),
    seiberg=dict(
        thirds=(1.12, 1.0, 0.92),
        build=(1.1, 1.08, 1.02, 0.92, 0.84),
        turn=0.4,
        tilt=-0.05,
        eye_x=0.3,
        nose=0.2,
        hook=0.03,
        mouth="smile",
        mouth_w=0.2,
        ears=1.3,
    ),
    polyakov=dict(
        thirds=(1.1, 1.05, 1.0),
        build=(1.05, 1.0, 0.92, 0.88, 0.85),
        turn=-0.6,
        tilt=0.06,
        slant=-0.02,
        lid=0.4,
        bags=0.6,
        bump=0.03,
        mouth="smirk",
    ),
    schwarz=dict(
        thirds=(1.05, 0.92, 0.95),
        build=(1.1, 1.12, 1.12, 1.05, 0.95),
        turn=0.3,
        tilt=0.02,
        bulb=1.3,
        eye_w=0.13,
        mouth="smile",
        cheeks=1.0,
        jowl=0.4,
    ),
    newton=dict(
        thirds=(1.12, 1.25, 1.05),
        build=(0.92, 0.9, 0.86, 0.82, 0.8),
        turn=-0.75,
        tilt=-0.03,
        bump=0.05,
        hook=0.05,
        nose=0.15,
        eye_x=0.27,
        eye_w=0.17,
        lid=0.35,
        mouth="frown",
        lips=0.8,
        cheekbones=1.0,
    ),
    einstein=dict(
        thirds=(1.0, 1.0, 0.9),
        build=(1.08, 1.1, 1.1, 1.0, 0.85),
        turn=0.4,
        tilt=0.08,
        bulb=1.55,
        nose=0.22,
        bags=1.1,
        lid=0.35,
        slant=-0.045,
        mouth="smile",
        brow_y=0.05,
        arch=0.06,
    ),
    huygens=dict(
        thirds=(1.0, 1.05, 0.95),
        build=(0.95, 1.0, 1.12, 1.15, 1.05),
        turn=0.6,
        tilt=-0.04,
        lid=0.5,
        eye_w=0.17,
        lips=1.7,
        mouth_w=0.18,
        nose=0.17,
        bulb=1.1,
        cheeks=0.7,
        double=1.0,
    ),
    hooke=dict(
        thirds=(1.12, 1.05, 0.85),
        build=(1.08, 1.04, 0.92, 0.78, 0.68),
        turn=-0.55,
        tilt=0.12,
        eye_w=0.19,
        eye_h=0.1,
        eye_x=0.33,
        mouth_w=0.28,
        mouth="frown",
        lips=0.6,
        cheekbones=1.2,
        ears=1.25,
        bump=0.03,
    ),
    feyerabend=dict(
        thirds=(0.95, 1.05, 1.08),
        build=(0.95, 1.0, 1.05, 1.05, 1.0),
        turn=0.55,
        tilt=0.12,
        mouth="grin",
        mouth_w=0.38,
        bulb=1.4,
        nose=0.22,
        slant=0.03,
        brow_y=0.05,
        cheeks=1.0,
        bags=0.6,
    ),
    deleuze=dict(
        thirds=(1.0, 1.1, 1.0),
        build=(1.0, 0.98, 0.92, 0.86, 0.82),
        turn=-0.7,
        tilt=0.1,
        lid=0.45,
        hook=0.05,
        bags=1.0,
        mouth="smirk",
        mouth_w=0.3,
        eye_x=0.29,
        cheekbones=0.8,
    ),
    wittgenstein=dict(
        thirds=(1.0, 1.12, 1.0),
        build=(1.0, 0.96, 0.88, 0.82, 0.8),
        turn=0.75,
        tilt=0.0,
        eye_w=0.17,
        eye_h=0.09,
        eye_x=0.29,
        bump=0.045,
        mouth="line",
        mouth_w=0.18,
        cheekbones=1.4,
        brow_y=-0.04,
        slant=0.03,
    ),
    derrida=dict(
        thirds=(0.95, 1.05, 1.0),
        build=(1.0, 1.02, 1.02, 1.0, 1.02),
        turn=-0.6,
        tilt=-0.04,
        brow_y=-0.03,
        lid=0.3,
        bump=0.05,
        nose=0.21,
        mouth="line",
        mouth_w=0.25,
        cheekbones=1.0,
        cleft=1.0,
    ),
    kuhn=dict(
        thirds=(1.0, 1.05, 1.12),
        build=(0.98, 1.0, 1.02, 1.12, 1.15),
        turn=0.3,
        tilt=0.02,
        nose=0.23,
        bulb=1.2,
        mouth="smile",
        mouth_w=0.33,
        jowl=0.8,
        ears=1.3,
    ),
    baudrillard=dict(
        thirds=(0.95, 1.0, 0.95),
        build=(1.05, 1.1, 1.2, 1.28, 1.25),
        turn=-0.35,
        tilt=-0.03,
        bulb=1.4,
        nose=0.25,
        mouth="frown",
        mouth_w=0.26,
        lips=1.3,
        jowl=1.0,
        double=1.0,
        lid=0.3,
    ),
    popper=dict(
        thirds=(1.12, 1.08, 0.95),
        build=(1.1, 1.0, 0.9, 0.84, 0.8),
        turn=0.55,
        tilt=0.05,
        ears=1.65,
        hook=0.04,
        eye_x=0.29,
        lid=0.35,
        mouth="line",
        bags=0.7,
        brow_y=0.04,
    ),
    rorty=dict(
        thirds=(1.0, 0.95, 1.0),
        build=(1.02, 1.08, 1.12, 1.12, 1.05),
        turn=-0.3,
        tilt=0.05,
        lid=0.6,
        slant=-0.04,
        bags=1.1,
        bulb=1.2,
        mouth="frown",
        jowl=0.7,
    ),
    foucault=dict(
        thirds=(1.12, 1.0, 1.05),
        build=(1.12, 1.05, 0.96, 0.94, 0.94),
        turn=0.3,
        tilt=0.0,
        mouth="grin",
        mouth_w=0.4,
        ears=1.35,
        cheeks=1.0,
        bump=0.03,
        eye_x=0.31,
        slant=0.03,
        cheekbones=1.0,
    ),
    nietzsche=dict(
        thirds=(1.05, 0.95, 0.95),
        build=(1.05, 1.05, 1.0, 0.96, 0.96),
        turn=-0.85,
        tilt=-0.06,
        brow_y=-0.05,
        eye_x=0.29,
        bump=0.03,
        eye_w=0.17,
        lid=0.15,
    ),
    lakatos=dict(
        thirds=(1.0, 1.12, 1.0),
        build=(0.96, 0.96, 0.94, 0.92, 0.9),
        turn=0.65,
        tilt=0.03,
        hook=0.07,
        bump=0.05,
        nose=0.2,
        mouth="smirk",
        eye_x=0.28,
        cheekbones=0.8,
    ),
    galileo=dict(
        thirds=(1.05, 1.0, 1.0),
        build=(1.12, 1.08, 1.05, 1.0, 0.95),
        turn=-0.55,
        tilt=0.03,
        bulb=1.3,
        bags=0.9,
        eye_w=0.17,
        lid=0.2,
        arch=0.03,
    ),
    leon_foucault=dict(
        thirds=(1.05, 1.0, 0.88),
        build=(1.0, 1.02, 1.0, 0.9, 0.82),
        turn=0.5,
        tilt=-0.03,
        eye_w=0.13,
        eye_h=0.055,
        mouth="line",
        mouth_w=0.17,
        nose=0.16,
        slant=0.02,
    ),
    poincare=dict(
        thirds=(1.02, 1.05, 1.0),
        build=(1.0, 1.0, 1.02, 1.0, 0.95),
        turn=-0.65,
        tilt=0.06,
        lid=0.5,
        bags=0.7,
        eye_x=0.28,
        eye_w=0.13,
        bump=0.02,
        slant=-0.03,
    ),
    lyapunov=dict(
        thirds=(0.95, 1.05, 1.05),
        build=(1.0, 1.05, 1.05, 1.1, 1.05),
        turn=0.7,
        tilt=0.0,
        brow_y=-0.05,
        eye_w=0.14,
        nose=0.19,
        bump=0.02,
        cheekbones=0.6,
    ),
    lorenz=dict(
        thirds=(1.08, 1.12, 1.12),
        build=(0.92, 0.9, 0.88, 0.9, 0.92),
        turn=0.35,
        tilt=0.03,
        ears=1.35,
        mouth="smile",
        mouth_w=0.24,
        bags=0.9,
        lid=0.3,
        hook=0.03,
        eye_x=0.28,
    ),
    lagrange=dict(
        thirds=(1.12, 1.2, 0.92),
        build=(0.96, 0.92, 0.84, 0.78, 0.76),
        turn=-0.95,
        tilt=-0.05,
        hook=0.08,
        bump=0.06,
        nose=0.17,
        eye_x=0.26,
        lid=0.35,
        mouth="line",
        lips=0.6,
    ),
    euler=dict(
        thirds=(0.95, 0.92, 1.0),
        build=(1.02, 1.08, 1.22, 1.28, 1.2),
        turn=0.55,
        tilt=0.03,
        squint=1.0,
        bulb=1.25,
        lips=1.2,
        mouth="smile",
        jowl=0.8,
        double=1.0,
        cheeks=0.8,
    ),
    hamilton=dict(
        thirds=(0.95, 0.95, 1.0),
        build=(1.1, 1.12, 1.18, 1.18, 1.12),
        turn=-0.4,
        tilt=0.04,
        bulb=1.5,
        nose=0.22,
        jowl=0.7,
        mouth="smile",
        lips=1.1,
        cheeks=0.7,
    ),
    gamow=dict(
        thirds=(1.0, 1.02, 1.15),
        build=(0.92, 0.95, 1.0, 1.05, 1.0),
        turn=0.4,
        tilt=0.1,
        mouth="grin",
        mouth_w=0.36,
        eye_h=0.05,
        bulb=1.2,
        ears=1.25,
        cheeks=1.0,
    ),
    bogolyubov=dict(
        thirds=(1.0, 0.95, 1.0),
        build=(1.05, 1.1, 1.18, 1.22, 1.18),
        turn=-0.25,
        tilt=0.0,
        brow_y=-0.03,
        eye_w=0.13,
        bulb=1.4,
        mouth="line",
        jowl=0.9,
        mouth_w=0.24,
    ),
    ostrogradsky=dict(
        thirds=(0.9, 0.92, 1.05),
        build=(1.08, 1.16, 1.3, 1.38, 1.3),
        turn=0.5,
        tilt=0.02,
        squint=1.0,
        bulb=1.5,
        nose=0.25,
        double=1.0,
        jowl=1.0,
        mouth="frown",
        lips=1.3,
    ),
    noether=dict(
        thirds=(1.0, 1.0, 1.0),
        build=(1.0, 1.06, 1.14, 1.12, 1.0),
        turn=-0.35,
        tilt=0.04,
        bulb=1.35,
        nose=0.2,
        eye_w=0.135,
        mouth="smile",
        mouth_w=0.25,
        lips=1.1,
        cheeks=0.8,
    ),
    feynman=dict(
        thirds=(1.05, 1.0, 1.15),
        build=(0.94, 0.94, 0.95, 1.0, 0.98),
        turn=0.55,
        tilt=-0.1,
        mouth="grin",
        mouth_w=0.42,
        cheeks=1.2,
        nose=0.18,
        bump=0.03,
        slant=0.04,
        brow_y=0.05,
        arch=0.05,
    ),
    dirac=dict(
        thirds=(1.08, 1.2, 1.0),
        build=(0.92, 0.88, 0.82, 0.78, 0.74),
        turn=-0.6,
        tilt=0.0,
        ears=1.4,
        hook=0.05,
        nose=0.15,
        eye_x=0.27,
        mouth="line",
        mouth_w=0.17,
        cheekbones=1.2,
        eye_w=0.13,
    ),
    hawking=dict(
        thirds=(1.0, 0.95, 0.95),
        build=(1.0, 0.98, 0.92, 0.9, 0.88),
        turn=0.25,
        tilt=0.3,
        mouth="smirk",
        mouth_w=0.36,
        lips=1.3,
        ears=1.4,
        eye_w=0.17,
        cheeks=0.6,
        brow_y=0.05,
    ),
    beauvoir=dict(
        thirds=(1.05, 1.02, 0.95),
        build=(0.98, 1.0, 1.04, 0.96, 0.85),
        turn=-0.6,
        tilt=-0.03,
        lid=0.35,
        eye_w=0.17,
        cheekbones=1.0,
        mouth="line",
        mouth_w=0.22,
        slant=0.02,
        bump=0.02,
        arch=0.04,
    ),
    prymachenko=dict(
        thirds=(0.92, 0.95, 1.0),
        build=(0.98, 1.05, 1.18, 1.18, 1.05),
        turn=0.3,
        tilt=0.05,
        cheekbones=1.2,
        bulb=1.4,
        nose=0.2,
        eye_h=0.045,
        bags=0.8,
        mouth="smile",
        mouth_w=0.3,
        lips=0.7,
    ),
    boltzmann=dict(
        thirds=(1.0, 0.95, 1.0),
        build=(1.1, 1.15, 1.22, 1.2, 1.05),
        turn=-0.4,
        tilt=0.03,
        bulb=1.45,
        nose=0.24,
        eye_w=0.13,
        bags=0.5,
    ),
    schopenhauer=dict(
        thirds=(1.12, 1.0, 0.95),
        build=(1.15, 1.05, 0.98, 1.05, 1.05),
        turn=0.6,
        tilt=0.03,
        mouth="frown",
        mouth_w=0.36,
        lips=0.6,
        slant=0.05,
        brow_y=-0.03,
        eye_h=0.075,
        cheekbones=1.2,
        bump=0.03,
    ),
    malevich=dict(
        thirds=(0.92, 0.98, 1.02),
        build=(0.98, 1.08, 1.2, 1.28, 1.18),
        turn=-0.5,
        tilt=0.0,
        brow_y=-0.05,
        lid=0.4,
        bulb=1.3,
        nose=0.23,
        mouth="frown",
        lips=1.3,
        mouth_w=0.25,
        cheekbones=0.7,
    ),
    mondrian=dict(
        thirds=(1.15, 1.15, 0.98),
        build=(0.95, 0.88, 0.8, 0.74, 0.68),
        turn=0.8,
        tilt=0.0,
        cheekbones=1.5,
        nose=0.17,
        bump=0.03,
        mouth="line",
        mouth_w=0.17,
        ears=1.35,
        eye_x=0.27,
        eye_h=0.065,
    ),
    banach=dict(
        thirds=(0.95, 0.9, 1.0),
        build=(1.0, 1.1, 1.22, 1.3, 1.22),
        turn=0.35,
        tilt=-0.05,
        bulb=1.35,
        mouth="smirk",
        mouth_w=0.3,
        lips=1.2,
        eye_w=0.13,
        jowl=0.4,
        cleft=1.0,
    ),
    vangogh=dict(
        thirds=(1.0, 1.05, 0.98),
        build=(0.98, 1.0, 0.94, 0.82, 0.75),
        turn=-0.85,
        tilt=-0.04,
        cheekbones=1.6,
        brow_y=-0.05,
        slant=0.05,
        eye_w=0.15,
        bump=0.05,
        nose=0.17,
        mouth="line",
    ),
    kant=dict(
        thirds=(1.25, 0.95, 0.8),
        build=(1.25, 1.1, 0.9, 0.76, 0.68),
        turn=0.5,
        tilt=0.05,
        eye_w=0.17,
        nose=0.15,
        mouth_w=0.16,
        mouth="line",
        lips=0.8,
        bump=0.02,
        cheekbones=0.6,
    ),
    planck=dict(
        thirds=(1.12, 1.1, 1.0),
        build=(1.05, 0.96, 0.88, 0.84, 0.82),
        turn=-0.45,
        tilt=0.02,
        bags=1.2,
        lid=0.4,
        slant=-0.04,
        hook=0.03,
        cheekbones=1.0,
        ears=1.3,
    ),
    gauss=dict(
        thirds=(1.02, 1.05, 0.95),
        build=(1.05, 1.05, 1.02, 1.02, 1.0),
        turn=0.8,
        tilt=0.02,
        bump=0.05,
        hook=0.03,
        nose=0.19,
        mouth="line",
        mouth_w=0.24,
        cheekbones=0.8,
        eye_w=0.17,
    ),
    kierkegaard=dict(
        thirds=(1.05, 1.12, 0.92),
        build=(1.02, 0.96, 0.86, 0.76, 0.7),
        turn=-0.65,
        tilt=0.06,
        eye_w=0.19,
        eye_h=0.1,
        lips=1.4,
        mouth_w=0.19,
        bump=0.05,
        nose=0.17,
        lid=0.15,
    ),
    hume=dict(
        thirds=(0.88, 0.85, 1.0),
        build=(0.95, 1.1, 1.32, 1.42, 1.3),
        turn=0.3,
        tilt=0.0,
        eye_w=0.13,
        double=1.4,
        jowl=1.0,
        lips=1.4,
        mouth_w=0.2,
        nose=0.18,
        bulb=1.15,
        lid=0.25,
        mouth="line",
    ),
    dali=dict(
        thirds=(1.0, 1.12, 1.0),
        build=(0.96, 0.92, 0.84, 0.78, 0.74),
        turn=0.5,
        tilt=-0.12,
        eye_w=0.2,
        eye_h=0.135,
        brow_y=0.08,
        arch=0.09,
        nose=0.16,
        cheekbones=1.2,
        mouth="line",
    ),
    maxwell=dict(
        thirds=(0.98, 1.02, 1.0),
        build=(0.98, 1.0, 1.0, 0.98, 0.95),
        turn=-0.5,
        tilt=0.05,
        eye_w=0.14,
        lid=0.3,
        nose=0.18,
        bump=0.03,
        slant=-0.02,
    ),
    latour=dict(
        thirds=(1.0, 1.0, 1.08),
        build=(0.98, 1.02, 1.05, 1.1, 1.05),
        turn=0.6,
        tilt=0.08,
        nose=0.26,
        bulb=1.55,
        hook=0.04,
        mouth="grin",
        mouth_w=0.31,
        bags=0.6,
        cheeks=0.9,
    ),
    turing=dict(
        thirds=(0.98, 0.98, 1.02),
        build=(0.98, 1.02, 1.04, 1.08, 1.05),
        turn=-0.55,
        tilt=-0.05,
        eye_w=0.16,
        slant=0.02,
        mouth="smirk",
        mouth_w=0.23,
        nose=0.18,
        lips=1.1,
        brow_y=-0.02,
        cleft=0.6,
    ),
    kahlo=dict(
        thirds=(1.0, 1.0, 1.02),
        build=(0.96, 1.0, 1.0, 0.94, 0.88),
        turn=0.7,
        tilt=0.0,
        slant=0.03,
        eye_w=0.16,
        lips=1.5,
        mouth_w=0.21,
        cheekbones=1.0,
        nose=0.18,
        brow_y=-0.03,
        fuzz=1.0,
        mouth="line",
    ),
    klimt=dict(
        thirds=(0.95, 0.9, 1.0),
        build=(1.12, 1.14, 1.22, 1.25, 1.15),
        turn=-0.3,
        tilt=0.04,
        bulb=1.4,
        nose=0.23,
        eye_w=0.13,
        lid=0.25,
        cheeks=0.7,
    ),
    penrose=dict(
        thirds=(1.05, 1.0, 1.0),
        build=(1.0, 0.98, 1.0, 0.98, 0.95),
        turn=0.5,
        tilt=0.06,
        mouth="grin",
        mouth_w=0.27,
        bump=0.03,
        cheeks=1.0,
        eye_h=0.055,
        brow_y=0.03,
        bags=0.6,
    ),
    schrodinger=dict(
        thirds=(1.15, 1.0, 0.92),
        build=(1.08, 1.0, 0.9, 0.82, 0.78),
        turn=-0.5,
        tilt=0.08,
        mouth="smirk",
        mouth_w=0.26,
        nose=0.19,
        hook=0.02,
        ears=1.35,
        cheekbones=0.8,
        eye_w=0.14,
    ),
    bohr=dict(
        thirds=(1.02, 1.0, 1.18),
        build=(1.1, 1.08, 1.05, 1.12, 1.12),
        turn=0.4,
        tilt=0.02,
        lips=2.0,
        mouth_w=0.33,
        jowl=1.2,
        brow_y=-0.05,
        nose=0.25,
        bulb=1.3,
        lid=0.4,
        mouth="frown",
    ),
    arendt=dict(
        thirds=(0.95, 1.05, 1.05),
        build=(0.98, 1.0, 1.0, 1.02, 1.02),
        turn=-0.75,
        tilt=-0.08,
        hook=0.05,
        nose=0.21,
        bags=1.0,
        lid=0.4,
        mouth="smirk",
        mouth_w=0.27,
        cheekbones=0.8,
    ),
    chandrasekhar=dict(
        thirds=(1.05, 1.05, 0.98),
        build=(1.05, 1.02, 0.98, 0.95, 0.92),
        turn=0.4,
        tilt=0.02,
        eye_w=0.17,
        bags=0.7,
        nose=0.2,
        bulb=1.2,
        lips=1.2,
        cheekbones=0.6,
        mouth="smile",
    ),
    hokusai=dict(
        thirds=(1.18, 0.95, 0.9),
        build=(1.12, 1.04, 1.0, 0.86, 0.72),
        turn=-0.6,
        tilt=0.1,
        eye_h=0.055,
        slant=0.02,
        eye_w=0.17,
        cheekbones=1.4,
        bulb=1.2,
        mouth="grin",
        mouth_w=0.22,
        ears=1.55,
        bags=1.0,
    ),
    curie=dict(
        thirds=(1.1, 1.02, 0.95),
        build=(1.06, 1.02, 0.98, 0.92, 0.88),
        turn=0.5,
        tilt=0.03,
        eye_w=0.15,
        lid=0.4,
        bags=0.9,
        mouth="line",
        mouth_w=0.19,
        cheekbones=1.0,
        slant=-0.03,
        nose=0.18,
        lips=0.8,
    ),
    camus=dict(
        thirds=(1.08, 1.0, 1.02),
        build=(1.0, 0.96, 0.92, 0.9, 0.86),
        turn=-0.55,
        tilt=-0.1,
        mouth="smirk",
        mouth_w=0.28,
        slant=-0.03,
        bags=0.8,
        ears=1.45,
        cheeks=0.9,
        nose=0.2,
        hook=0.02,
    ),
    spinoza=dict(
        thirds=(1.0, 1.15, 0.98),
        build=(0.94, 0.94, 0.88, 0.84, 0.8),
        turn=0.6,
        tilt=0.03,
        eye_w=0.19,
        eye_h=0.09,
        lid=0.2,
        bump=0.04,
        nose=0.19,
        lips=1.4,
        mouth_w=0.18,
        arch=0.04,
    ),
    skovoroda=dict(
        thirds=(0.92, 1.0, 1.0),
        build=(0.96, 1.0, 1.04, 1.0, 0.92),
        turn=-0.4,
        tilt=0.08,
        eye_h=0.085,
        eye_w=0.17,
        cheekbones=0.9,
        arch=0.06,
        brow_y=0.03,
        mouth="smile",
        bulb=1.15,
    ),
    heisenberg=dict(
        thirds=(1.0, 0.92, 1.02),
        build=(1.0, 1.04, 1.1, 1.08, 1.0),
        turn=0.3,
        tilt=0.08,
        mouth="grin",
        mouth_w=0.36,
        cheeks=1.0,
        bulb=1.15,
        eye_h=0.06,
        ears=1.2,
    ),
    lovelace=dict(
        thirds=(1.05, 0.95, 0.88),
        build=(1.0, 1.04, 1.08, 0.92, 0.74),
        turn=-0.55,
        tilt=-0.07,
        eye_w=0.18,
        eye_h=0.095,
        nose=0.14,
        mouth_w=0.15,
        lips=1.6,
        slant=0.02,
        arch=0.03,
    ),
    kandinsky=dict(
        thirds=(1.08, 1.08, 0.95),
        build=(0.98, 0.94, 0.9, 0.84, 0.8),
        turn=0.65,
        tilt=-0.02,
        mouth="line",
        eye_x=0.28,
        lid=0.35,
        bags=0.6,
        slant=0.04,
        bump=0.02,
        nose=0.18,
        cheekbones=0.7,
    ),
    ramanujan=dict(
        thirds=(0.92, 0.92, 0.98),
        build=(1.02, 1.12, 1.24, 1.24, 1.12),
        turn=-0.3,
        tilt=0.02,
        eye_w=0.19,
        eye_h=0.1,
        bulb=1.45,
        nose=0.21,
        lips=1.2,
        mouth_w=0.23,
        cheeks=0.4,
        mouth="line",
    ),
    basquiat=dict(
        thirds=(0.98, 1.0, 1.0),
        build=(0.95, 0.98, 1.0, 0.94, 0.88),
        turn=0.55,
        tilt=0.08,
        lid=0.45,
        nose=0.2,
        bulb=1.15,
        lips=1.2,
        mouth_w=0.25,
        cheekbones=1.3,
        eye_w=0.16,
        mouth="line",
    ),
    kepler=dict(
        thirds=(1.1, 1.12, 0.95),
        build=(1.0, 0.94, 0.84, 0.76, 0.7),
        turn=-0.75,
        tilt=0.02,
        bump=0.05,
        nose=0.17,
        eye_w=0.18,
        lid=0.25,
        cheekbones=1.2,
        eye_x=0.28,
    ),
    neumann=dict(
        thirds=(1.12, 0.92, 0.94),
        build=(1.04, 1.1, 1.18, 1.14, 0.98),
        turn=-0.4,
        tilt=-0.05,
        mouth="grin",
        mouth_w=0.28,
        bulb=1.3,
        cheeks=1.0,
        double=1.1,
        eye_w=0.165,
        arch=0.05,
        brow_y=0.03,
    ),
)


def _tint(colour, k):
    return np.clip(np.asarray(colour) * k, 0, 1)


def _clothes(h, w, skin):
    kind, main = w["kind"], col(w["main"])
    h.fill(
        [
            (-0.50, -0.80),
            (-1.15, -1.12),
            (-1.55, -2.1),
            (0, -2.25),
            (1.55, -2.1),
            (1.15, -1.12),
            (0.50, -0.80),
            (0, -1.3),
            (-0.50, -0.80),
        ],
        main,
        0.3,
        1.4,
    )
    if kind == "vest":
        for y in (-1.35, -1.62, -1.89):
            for s in (-1, 1):
                h.stroke(
                    [(s * 0.42, y - 0.08), (s * 0.85, y), (s * 1.3, y - 0.12)],
                    0.10,
                    _tint(main, 1.9),
                )
    if kind == "shirt" and "check" in w:
        for x in np.linspace(-1.2, 1.2, 9):
            h.p.line(
                h(x, -1.25 - 0.12 * abs(x)),
                h(x * 1.05, -2.1),
                max(2, h.r * 0.025),
                col(w["check"]),
                n=5,
            )
        for y in (-1.5, -1.72, -1.94):
            h.p.line(h(-1.3, y), h(1.3, y), max(2, h.r * 0.025), col(w["check"]), n=8)
    neck = [h(-0.38, -0.68), h(0.38, -0.68), h(0.20, -1.12), h(0, -1.24), h(-0.20, -1.12)]
    if kind == "suit":
        shirt = col(w["shirt"])
        poly(
            h.p,
            [h(-0.46, -0.8), h(0.46, -0.8), h(0.30, -1.4), h(0, -2.1), h(-0.30, -1.4)],
            h.r * 0.2,
            shirt,
            h.lw,
            h.rot,
        )
        if "tie" in w:
            poly(
                h.p,
                [h(-0.09, -1.12), h(0.09, -1.12), h(0.15, -1.95), h(0, -2.12), h(-0.15, -1.95)],
                h.r * 0.12,
                col(w["tie"]),
                h.lw * 0.8,
                h.rot,
            )
        elif "bow" not in w:
            poly(h.p, neck, h.r * 0.2, _tint(skin, 0.86), 0, h.rot)
        for s in (-1, 1):
            poly(
                h.p,
                [
                    h(s * 0.50, -0.80),
                    h(s * 0.72, -1.12),
                    h(s * 0.50, -1.40),
                    h(s * 0.60, -1.48),
                    h(s * 0.06, -2.15),
                    h(s * 0.30, -1.35),
                ],
                h.r * 0.16,
                _tint(main, 1.25),
                h.lw,
                h.rot,
            )
            poly(
                h.p,
                [h(s * 0.44, -0.72), h(s * 0.46, -1.0), h(s * 0.20, -1.24), h(s * 0.04, -1.12)],
                h.r * 0.12,
                shirt,
                h.lw * 0.8,
                h.rot,
            )
        if "bow" in w:
            for s in (-1, 1):
                poly(
                    h.p,
                    [h(0, -1.20), h(s * 0.32, -1.05), h(s * 0.32, -1.38)],
                    h.r * 0.1,
                    col(w["bow"]) * 1.4,
                    h.lw * 0.8,
                    h.rot,
                )
        if "ribbon" in w:
            for s in (-1, 1):
                for k, c in enumerate(w["ribbon"]):
                    h.p.line(
                        h(s * (0.62 - 0.10 * k), -0.98),
                        h(s * (0.22 - 0.08 * k), -2.1),
                        h.r * 0.11,
                        col(c),
                        n=8,
                        dry=0.05,
                    )
        return
    collar = col(w.get("collar", w["main"]))
    poly(h.p, neck, h.r * 0.2, _tint(skin, 0.86), 0, h.rot)
    if kind == "sweater":
        h.stroke(
            [(-0.62, -0.88), (-0.34, -1.34), (0, -1.5), (0.34, -1.34), (0.62, -0.88)],
            0.10,
            _tint(main, 1.7),
        )
    for s in (-1, 1):
        poly(
            h.p,
            [h(s * 0.46, -0.70), h(s * 0.62, -0.98), h(s * 0.30, -1.42), h(s * 0.04, -1.18)],
            h.r * 0.14,
            collar,
            h.lw,
            h.rot,
        )
        if kind == "sweater" and "check" in w:
            for u in (0.2, 0.5, 0.8):
                h.p.line(
                    h(s * (0.50 - 0.4 * u), -0.78 - 0.36 * u),
                    h(s * (0.60 - 0.32 * u), -0.98 - 0.4 * u),
                    max(2, h.r * 0.03),
                    col(w["check"]),
                    n=3,
                )


def _hair_back(h, s, hair):
    if s["style"] == "shaven":
        return
    if s["style"] in ("bald", "fringe"):
        for sd in (-1, 1):  # only the sides and the back of the head
            v = 0.10 + 0.14 * s["volume"]
            h.fill(
                [
                    (sd * (s["width"] - 0.06), 0.12),
                    (sd * (s["width"] + v), 0.28),
                    (sd * (s["width"] + v), 0.72),
                    (sd * (s["width"] - 0.02), 1.02),
                    (sd * (s["width"] - 0.16), 0.9),
                    (sd * (s["width"] - 0.06), 0.12),
                ],
                hair[0],
                0.14,
            )
        return
    w, v, top = s["width"], 0.10 + 0.16 * s["volume"], s["top"]
    h.fill(
        [
            (-w, 0.08),
            (-w - v, 0.34),
            (-w - v, 0.74),
            (-w * 0.98, 1.12),
            (-0.36, top - 0.07),
            (0, top),
            (0.36, top - 0.07),
            (w * 0.98, 1.12),
            (w + v, 0.74),
            (w + v, 0.34),
            (w, 0.08),
            (0, 0.5),
            (-w, 0.08),
        ],
        hair[0],
        0.2,
    )


def _hair_front(h, s, hair, q):
    if s["style"] == "shaven":
        return
    w, line, top, style = s["width"], s["line"], s["top"], s["style"]
    sides = np.linspace(0.18, 0.95, 9)
    v = 0.05 + 0.15 * s["volume"]
    for sd in (-1, 1):
        for k, y in enumerate(sides):
            x = w * (1.0 - 0.22 * max(0, y - 0.62)) + q.uniform(0, v)
            h.stroke(
                [(sd * x, y + 0.10), (sd * (x + 0.035), y), (sd * (x + 0.01), y - 0.12)],
                0.075,
                hair[k % 3],
            )
    if style == "bald":
        return
    if style == "fringe":  # a few pale wisps combed over a bare forehead
        for k, x in enumerate(np.linspace(-0.42, 0.30, 7)):
            h.stroke(
                [
                    (x - 0.12, top - 0.17 - 0.25 * x * x),
                    (x + 0.08, top - 0.05 - 0.2 * x * x),
                    (x + 0.30, top - 0.13 - 0.3 * x * x),
                ],
                0.05,
                hair[1 + k % 2],
            )
        return
    xs = np.linspace(-w * 0.86, w * 0.86, 15)
    for row, (lift, wd) in enumerate(((0.0, 0.10), (0.5, 0.10), (1.0, 0.09))):
        for k, x in enumerate(xs):
            u = x / w
            edge = line + s["recede"] * np.sin(np.pi * min(1, abs(u) * 1.25)) - 0.34 * abs(u) ** 3
            crown = top - 0.04 - 0.36 * u * u
            y = edge + (crown - edge) * lift * 0.75
            c, n = hair[(k + 2 * row) % 3], q.uniform(-0.02, 0.02)
            if style == "side":
                pts = [
                    (x - 0.10, y - 0.02),
                    (x + 0.05, y + 0.10 + n),
                    (x + 0.24, y + 0.06 - 0.12 * max(0, u)),
                ]
            elif style == "wavy":
                pts = [
                    (x, y - 0.02),
                    (x * 1.04 - 0.05, y + 0.07),
                    (x * 1.08 + 0.05, y + 0.14 + n),
                    (x * 1.14, y + 0.21),
                ]
            elif style == "back":
                pts = [(x, y - 0.02), (x * 0.98 + 0.02, y + 0.13), (x * 0.92 + 0.05, y + 0.24 + n)]
            else:
                pts = [(x, y), (x * 1.02 + n, y + 0.06), (x * 1.04, y + 0.12)]
            pts = [(a, min(b, crown + 0.07)) for a, b in pts]
            h.stroke(pts, wd * (0.8 if style == "short" else 1), c)


def _mane(h, s, hair, t, front):
    """Hair beyond the head: "wild" flies outwards, "long" and "curls" fall to the
    shoulders, "collar" only to the collar."""
    q, w, kind = np.random.default_rng(11), s["width"], s["mane"]
    if kind == "wild":
        for k, a in enumerate(np.linspace(-0.12 * np.pi, 1.12 * np.pi, 46)):
            if front:
                break
            x, y = np.cos(a), 0.62 + 0.80 * np.sin(a)
            n = q.uniform(0.24, 0.50) * (1.15 - 0.45 * np.sin(a) ** 4)
            sway, curl = 0.04 * np.sin(2.4 * t + k), 0.10 * (-1) ** k
            h.stroke(
                [
                    (0.62 * x, y - 0.10),
                    (x * (0.70 + 0.5 * n), y + 0.06 + 0.45 * n * np.sin(a) + curl * 0.5),
                    (x * (0.72 + n) + sway, y + 0.10 + 0.8 * n * np.sin(a) + curl + sway),
                ],
                0.12,
                hair[k % 3],
                taper=0.5,
            )
        return
    if kind == "wings":  # white tufts over the ears
        for sd in (-1, 1):
            for k in range(9 if front else 0):
                y, n = 0.05 + 0.10 * k, 0.30 + 0.10 * np.sin(2 * k)
                sway = 0.02 * np.sin(2.2 * t + k)
                h.stroke(
                    [(sd * w, y), (sd * (w + 0.6 * n), y + 0.10), (sd * (w + n + sway), y + 0.30)],
                    0.11,
                    hair[k % 3],
                    taper=0.6,
                )
        return
    if kind == "dreads":  # they stand up and point every way
        for k, a in enumerate(np.linspace(0.02 * np.pi, 0.98 * np.pi, 15)):
            if front:
                break
            n, sway = 0.42 + 0.16 * np.sin(5 * k), 0.05 * np.sin(2.2 * t + 1.3 * k)
            x, y = np.cos(a), np.sin(a)
            h.stroke(
                [
                    (0.55 * x, 0.55 + 0.72 * y),
                    ((0.72 + 0.4 * n) * x + sway, 0.62 + (0.8 + 0.5 * n) * y),
                    ((0.70 + n) * x + 2.2 * sway, 0.62 + (0.82 + n) * y),
                ],
                0.16,
                hair[k % 3],
                dry=0.02,
            )
        return
    if kind == "ringlets":
        for sd in (-1, 1):
            for k in range(3 if front else 0):
                y = np.linspace(0.62, -0.50 + 0.08 * k, 22)
                x = w - 0.02 + 0.10 * k + 0.05 * np.sin(17 * y + k + 0.4 * np.sin(1.8 * t + k))
                h.stroke(list(zip(sd * x, y)), 0.10, hair[k % 3], dry=0.05)
        return
    columns = range(2) if front else range(6)
    for sd in (-1, 1):
        for k in columns:
            x0 = 0.30 + 0.09 * k if not front else w - 0.02 + 0.09 * k
            y0 = s["top"] - 0.10 - 0.05 * k if not front else 0.72 - 0.10 * k
            x1 = w + 0.02 + 0.07 * k
            end = (-0.92 if kind != "collar" else -0.12) - 0.07 * ((k * 2) % 5)
            ys = np.linspace(min(y0 - 0.25, 0.75), end, 9)
            wave = (0.075 if kind == "curls" else 0.035) * np.sin(
                (13 if kind == "curls" else 6) * ys + 1.7 * k + 0.4 * np.sin(1.8 * t + k)
            )
            spread = 0.10 * np.clip(-ys, 0, 1)
            top = (
                [(sd * x0, y0), (sd * (x0 + 0.72 * (x1 - x0)), y0 - 0.16)]
                if not front
                else [(sd * x0, y0)]
            )
            pts = top + [(sd * (x1 + a + b), y) for a, b, y in zip(wave, spread, ys)]
            h.stroke(pts, 0.19 if not front else 0.12, hair[(k + (sd > 0)) % 3], dry=0.1)
            if kind == "curls":  # ringlets
                for y, a in zip(ys[2::2], wave[2::2]):
                    h.stroke(
                        [
                            (sd * (x1 + a - 0.07), y + 0.05),
                            (sd * (x1 + a + 0.07), y + 0.07),
                            (sd * (x1 + a + 0.09), y - 0.05),
                        ],
                        0.05,
                        hair[2],
                    )


def _stache(h, s, t):
    """A bushy moustache in the person's own colours."""
    size = s["stache_size"]
    for sd in (-1, 1):
        for k in range(7 if size > 0.6 else 4):
            u = k / 6
            h.stroke(
                [
                    (sd * (0.02 + 0.03 * k), -0.385 - 0.01 * k),
                    (sd * (0.12 + 0.18 * u), -0.44 - 0.04 * size * u),
                    (
                        sd * (0.13 + 0.24 * u * max(1, 0.62 * size)),
                        -0.45 - min(size, 1.9) * (0.13 - 0.03 * u) + 0.01 * np.sin(3 * t + k),
                    ),
                ],
                0.085 * (0.5 + 0.5 * min(size, 1.8)),
                col(s["stache"][k % 3]),
                dry=0.1,
            )


def _jabot(h, c):
    """A lace cravat of the seventeenth century."""
    for y, x in ((-1.16, 0.20), (-1.36, 0.27), (-1.58, 0.33)):
        h.fill(
            [
                (-0.10, y + 0.1),
                (0.10, y + 0.1),
                (x, y - 0.22),
                (0, y - 0.28),
                (-x, y - 0.22),
                (-0.10, y + 0.1),
            ],
            c,
            0.12,
            0.8,
        )
        for u in (-0.5, 0, 0.5):
            h.stroke([(u * 0.2, y + 0.04), (u * x * 1.5, y - 0.18)], 0.025, c * 0.62)


def _beard(h, s, q, t):
    pale = ("#f2efe8", "#d5d0c8", "#b1aaa2", "#e6e2da")  # or the person's own colours
    pale = [col(c) for c in (pale if s["beard"] == "full" else s["beard"])]
    j, ch = s["jaw"], s["chin"]
    h.fill(
        [
            (-s["width"], -0.10),
            (-j - 0.02, -0.62),
            (-ch - 0.02, -1.04),
            (0, -1.24),
            (ch + 0.02, -1.04),
            (j + 0.02, -0.62),
            (s["width"], -0.10),
            (0.50, -0.42),
            (0.30, -0.40),
            (0, -0.385),
            (-0.30, -0.40),
            (-0.50, -0.42),
            (-s["width"], -0.10),
        ],
        pale[1],
        0.16,
        1.0,
        1.4,
    )
    for k, a in enumerate(np.linspace(np.pi * 1.02, np.pi * 1.98, 34)):
        x, y = np.cos(a), np.sin(a)
        sway = 0.02 * np.sin(2.2 * t + k)
        for i, rad in enumerate((0.62, 0.86)):
            h.stroke(
                [
                    (x * (j + 0.02) * rad * 1.1, -0.36 + y * 0.62 * rad),
                    (x * (j + 0.05) * (rad + 0.13) + sway, -0.40 + y * 0.60 * (rad + 0.1)),
                    (
                        x * (j + 0.03) * (rad + 0.22) + 1.6 * sway,
                        -0.42 + y * (0.56 + 0.16 * abs(y)) * (rad + 0.2),
                    ),
                ],
                0.05,
                pale[(k + i) % 4],
            )


def _moustache(h, beard):
    tones = ("#f2efe8", "#cfc9c0", "#e6e2da") if beard == "full" else beard
    for sd in (-1, 1):
        for k in range(5):
            h.stroke(
                [
                    (sd * 0.02, -0.40 - 0.008 * k),
                    (sd * (0.14 + 0.02 * k), -0.43 - 0.01 * k),
                    (sd * (0.27 + 0.02 * k), -0.54 - 0.03 * k),
                ],
                0.05,
                col(tones[k % 3]),
            )


def _mouth(h, s, gap):
    g, w, lip, y = np.clip(gap - 0.10, 0, 0.3), s["mouth_w"], col(s["lip"]), -0.56
    if s["mouth"] == "grin":
        d = 0.10 + 0.45 * g
        poly(
            h.p,
            h.path(
                (-w, y + 0.05),
                (-0.1, y + 0.005),
                (0.1, y + 0.005),
                (w, y + 0.05),
                (0.55 * w, y - d * 0.8),
                (0, y - d - 0.02),
                (-0.55 * w, y - d * 0.8),
                (-w, y + 0.05),
            ),
            h.r * 0.07,
            lip * 0.55,
            h.lw * 0.8,
            h.rot,
        )
        h.stroke([(-0.80 * w, y + 0.01), (0, y - 0.035), (0.80 * w, y + 0.01)], 0.075, WHT, dry=0)
        h.stroke(
            [(-0.6 * w, y - d * 0.8 - 0.03), (0, y - d - 0.05), (0.6 * w, y - d * 0.8 - 0.03)],
            0.05,
            lip,
        )
        for sd in (-1, 1):
            h.stroke([(sd * (w + 0.03), y + 0.10), (sd * (w + 0.05), y + 0.02)], 0.025, INK, dry=0)
        return
    full = s["lips"]
    bend = {"smile": 0.055, "frown": -0.05, "line": 0.0}.get(s["mouth"], 0.012)
    left, right = (0.0, 0.10) if s["mouth"] == "smirk" else (bend, bend)
    if g > 0.04:  # speaking: a small opening
        poly(
            h.p,
            h.path(
                (-w * 0.7, y), (0, y + 0.02), (w * 0.7, y), (0, y - 0.10 - 0.35 * g), (-w * 0.7, y)
            ),
            h.r * 0.06,
            lip * 0.45,
            0,
            h.rot,
        )
        h.stroke([(-0.45 * w, y - 0.005), (0, y), (0.45 * w, y - 0.005)], 0.04, WHT, dry=0)
    h.stroke(
        [
            (-w * 0.8, y + 0.02),
            (-0.07, y + 0.045),
            (0, y + 0.03),
            (0.07, y + 0.045),
            (w * 0.8, y + 0.02),
        ],
        0.05 * full,
        lip * 0.9,
    )
    h.stroke(
        [
            (-w * 0.6, y - 0.045 - 0.025 * full - 0.30 * g),
            (0, y - 0.06 - 0.035 * full - 0.38 * g),
            (w * 0.6, y - 0.045 - 0.025 * full - 0.30 * g),
        ],
        0.065 * full,
        lip,
    )
    h.stroke(
        [(-w, y + left), (-0.4 * w, y), (0, y - 0.005), (0.4 * w, y), (w, y + right)],
        0.028,
        INK,
        dry=0,
    )
    if s["mouth"] == "smirk":
        h.stroke(
            [(w + 0.02, y + 0.17), (w + 0.07, y + 0.10), (w + 0.03, y + 0.03)], 0.026, INK, dry=0
        )
    if s["mouth"] == "frown":
        for sd in (-1, 1):
            h.stroke([(sd * w, y - 0.05), (sd * (w + 0.03), y - 0.16)], 0.026, INK, dry=0)


def _nose(h, s, skin, shade):
    n, tip, bulb = s["nose"], s["tip"], s["bulb"]
    hook, bump, side = s["hook"], s["bump"], 1 if s["turn"] >= 0 else -1
    k = dict(dry=0)
    b, low = 0.72 * n * bulb, tip - hook - 0.05 * (bulb - 1)
    h.stroke(
        [(-side * 0.09, 0.10), (-side * 0.10, -0.08), (-side * n * 0.85, tip + 0.04)], 0.07, shade
    )
    ridge = [(side * 0.02, 0.18), (side * (0.02 + bump), 0.02), (side * 0.02, tip + 0.06)]
    h.stroke(ridge, 0.15, _tint(skin, 1.09), dry=0.05)
    h.p.blob(h(side * 0.015, low), h.r * b, _tint(skin, 1.05), w=h.r * 0.1, jit=0.03)
    if bulb > 1.25:
        h.p.blob(
            h(side * 0.02, low - 0.01),
            h.r * b * 0.6,
            np.clip(_tint(skin, 0.98) + 0.08 * RED, 0, 1),
            w=h.r * 0.08,
        )
    # the side the head is turned to shows the profile of the bridge, bump and all
    m = 1 + 0.7 * abs(s["turn"])
    h.stroke(
        [
            (side * 0.10, 0.15),
            (side * (0.085 + 1.1 * bump * m), 0.03 - 0.3 * bump),
            (side * (0.08 + 0.9 * bump * m), -0.08),
            (side * (n * 0.62 * bulb), tip + 0.10),
            (side * (n * bulb + 0.02), low + 0.01),
            (side * n * 0.80 * bulb, low - 0.08 * bulb),
            (side * 0.06, low - 0.10 * bulb),
        ],
        0.040,
        INK,
        **k,
    )
    h.stroke(
        [
            (-side * n * 0.65, tip + 0.09),
            (-side * (n + 0.02), tip + 0.005),
            (-side * n * 0.85, tip - 0.075),
            (-side * 0.08, tip - 0.065),
        ],
        0.036,
        INK,
        **k,
    )
    h.stroke(
        [(-0.08, tip - 0.07), (0, low - 0.09 * bulb - 0.02), (0.08, tip - 0.07 - 0.5 * hook)],
        0.036,
        INK,
        **k,
    )


def _eyes(h, s, look, shade):
    skin = col(s["skin"])
    for sd in (-1, 1):
        e = s["eye_h"] * (0.45 if s["squint"] and sd == 1 else 1)
        w, x0 = s["eye_w"], s["eye_x"]
        w *= 1 - 0.16 * sd * s["turn"]  # the far eye is narrower
        x = lambda u: sd * (x0 + u * w)  # u: -1 at the nose, 1 at the temple
        y = lambda u, v: 0.10 + e * v + s["slant"] * u
        h.stroke(
            [(x(1.4), 0.28), (x(0.1), 0.28), (x(-1.2), 0.17)], 0.11, _tint(shade, 1.02), dry=0.2
        )
        a = np.linspace(0, 2 * np.pi, 18)[:-1]
        lids = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.8
        poly(
            h.p,
            [h(x(np.cos(b)), y(np.cos(b), v)) for b, v in zip(a, lids)],
            max(4, h.r * 0.07),
            WHT,
            max(2, h.r * 0.022),
            h.rot,
        )
        g = h(x(0.0), y(0, -0.12 * s["lid"])) + h.r * complex(look.real * 0.06, look.imag * 0.02)
        iris = min(0.082, e + 0.012)
        h.p.blob(g, h.r * iris, col(s["eye"]), w=max(3, h.r * 0.055))
        h.p.blob(g, h.r * 0.45 * iris, INK, w=max(2.5, h.r * 0.03))
        h.p.line(
            g + h.r * (-0.03 + 0.025j),
            g + h.r * (-0.01 + 0.03j),
            max(2, h.r * 0.02),
            np.ones(3),
            n=3,
        )
        k = 1.15 - 1.1 * s["lid"]  # where the upper lid hangs
        if s["lid"] > 0.05:
            up = [h(x(u), y(u, 1.35 * (1 - u * u) + 0.15)) for u in np.linspace(-1.05, 1.05, 9)]
            low = [h(x(u), y(u, k * (1 - 0.8 * u * u))) for u in np.linspace(1.05, -1.05, 9)]
            poly(h.p, up + low, max(3, h.r * 0.05), _tint(skin, 0.86), 0, h.rot)
        h.stroke(
            [
                (x(-1.06), y(-1, 0.1)),
                (x(-0.4), y(-0.4, k * 0.85)),
                (x(0.15), y(0.1, k)),
                (x(1.14), y(1, 0.12)),
            ],
            0.045,
            INK,
            dry=0,
        )
        h.stroke(
            [(x(-0.9), y(-1, -1.4)), (x(0), y(0, -2.0)), (x(0.95), y(1, -1.3))],
            0.025,
            _tint(shade, 0.85),
        )
        if s["bags"]:
            for i in range(1 + int(1.5 * s["bags"])):
                d = 0.035 * i
                h.stroke(
                    [
                        (x(-0.85), 0.02 - e - d),
                        (x(0.1), -0.055 - e - d * 1.3),
                        (x(1.0), 0.015 - e - d),
                    ],
                    0.028 * (0.6 + 0.6 * s["bags"]),
                    shade * 0.82,
                )


def _glasses(h, kind):
    wire = max(2.4, h.r * 0.020) * (1.35 if kind == "horn" else 1)
    k = 5 if kind in ("square", "horn") else 2
    for sd in (-1, 1):
        a = np.linspace(0, 6.6, 30)
        x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / k)
        y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / k)
        z = np.array(
            [h((h.s["eye_x"] + 0.01) * sd + 0.235 * u, 0.075 + 0.155 * v) for u, v in zip(x, y)]
        )
        h.p.stroke(z, wire * 1.6, INK, dry=0)
        h.p.line(h(sd * 0.55, 0.13), h(sd * 0.76, 0.18), wire * 1.3, INK, n=4, dry=0)
        h.stroke(
            [(0.18 * sd + 0.05, 0.17), (0.18 * sd + 0.10, 0.19), (0.18 * sd + 0.15, 0.195)],
            0.025,
            np.ones(3),
            dry=0,
        )
    h.p.stroke(h.path((-0.10, 0.10), (0, 0.15), (0.10, 0.10)), wire * 1.5, INK, dry=0)


def _cowboy_hat(h):
    felt = col("#8a5a34")
    h.fill(
        [
            (-0.62, 0.74),
            (-0.60, 1.28),
            (-0.40, 1.62),
            (-0.12, 1.50),
            (0.12, 1.50),
            (0.40, 1.62),
            (0.60, 1.28),
            (0.62, 0.74),
            (0, 0.66),
            (-0.62, 0.74),
        ],
        felt,
        0.2,
        1.2,
    )
    h.stroke([(-0.62, 0.86), (0, 0.78), (0.62, 0.86)], 0.12, felt * 0.45)
    h.fill(
        [
            (-1.35, 1.0),
            (-1.0, 0.66),
            (-0.5, 0.56),
            (0, 0.53),
            (0.5, 0.56),
            (1.0, 0.66),
            (1.35, 1.0),
            (0.9, 0.84),
            (0.45, 0.74),
            (0, 0.71),
            (-0.45, 0.74),
            (-0.9, 0.84),
            (-1.35, 1.0),
        ],
        _tint(felt, 1.15),
        0.12,
        1.2,
    )


def _turban(h, t):
    """The silk scarf of Euler's best-known portrait."""
    silk = [col(c) for c in ("#d8d4cc", "#c2beb8", "#ece8e0", "#aeaaa6")]
    tail = 0.05 * np.sin(2.3 * t)
    h.fill(
        [
            (0.52, 1.0),
            (0.98, 0.95),
            (1.06 + tail, 0.25),
            (0.80 + tail, 0.18),
            (0.62, 0.7),
            (0.52, 1.0),
        ],
        silk[1],
        0.14,
    )
    h.fill(
        [
            (-0.76, 0.62),
            (-0.86, 1.05),
            (-0.55, 1.52),
            (0.05, 1.70),
            (0.70, 1.55),
            (0.96, 1.12),
            (0.76, 0.66),
            (0, 0.92),
            (-0.76, 0.62),
        ],
        silk[0],
        0.2,
    )
    for k in range(6):
        u = k / 5
        h.stroke(
            [
                (-0.74 + 0.1 * u, 0.74 + 0.5 * u),
                (0.05, 1.00 + 0.55 * u),
                (0.80 - 0.05 * u, 0.80 + 0.5 * u),
            ],
            0.085,
            silk[(k + 2) % 4],
            dry=0.1,
        )
    h.stroke([(0.35, 1.0), (0.62, 1.3), (0.60, 1.55)], 0.03, silk[3] * 0.7)


def _headwear(h, s, t):
    """A straw hat, a flowered headscarf, a scholar's velvet cap or a cloth band."""
    w, kind = s["width"], s["hat"]
    if kind == "straw":
        crown = [(-0.62, 1.02), (-0.56, 1.62), (0, 1.76), (0.56, 1.62), (0.62, 1.02), (-0.62, 1.02)]
        h.fill(crown, YEL * 0.92, 0.16)
        h.stroke([(-0.62, 1.12), (0, 1.02), (0.62, 1.12)], 0.17, BLU, dry=0.05)
        a = np.linspace(0, 2 * np.pi, 24)
        h.fill(
            list(zip(1.28 * np.cos(a), 0.98 + 0.17 * np.sin(a) - 0.07 * np.cos(a) ** 2)), YEL, 0.13
        )
        for k in range(18):
            b = 2 * np.pi * k / 18
            x, y = np.cos(b), np.sin(b)
            h.stroke([(0.7 * x, 0.98 + 0.08 * y), (1.36 * x, 0.96 + 0.2 * y)], 0.035, ORA * 0.8)
    elif kind == "scarf":
        half = [(w + 0.14, -0.34), (w + 0.24, 0.55), (0.56, 1.32), (0.25, 1.52), (0, 1.56)]
        hem = [(0, 1.0), (0.32, 0.96), (w * 0.86, 0.72), (w, 0.25), (w - 0.02, -0.30)]
        for sd in (-1, 1):
            poly(h.p, [h(sd * x, y) for x, y in half + hem], h.r * 0.16, RED, h.lw, h.rot)
        h.stroke([(0, 0.98), (0, 1.55)], 0.14, RED, dry=0)
        for sd in (-1, 1):  # the knot under the chin
            h.fill([(0, -1.02), (sd * 0.42, -0.98), (sd * 0.34, -1.42), (0, -1.02)], RED, 0.12)
            h.stroke(
                [(sd * (w + 0.05), -0.28), (sd * 0.40, -0.98), (0, -1.06)], 0.13, RED, dry=0.05
            )
        for k, (x, y) in enumerate(
            ((-0.6, 0.95), (-0.25, 1.28), (0.2, 1.30), (0.58, 0.98), (-0.8, 0.45), (0.8, 0.45))
        ):
            z = h(x, y)
            for a in np.arange(5) * 2 * np.pi / 5 + k:
                h.p.blob(
                    z + 0.075 * h.r * np.exp(1j * a),
                    0.055 * h.r,
                    [YEL, WHT, PNK][k % 3],
                    w=0.05 * h.r,
                )
            h.p.blob(z, 0.045 * h.r, GRN, w=0.04 * h.r)
    elif kind == "cap":
        h.fill(
            [
                (-w, 0.98),
                (-0.66, 1.42),
                (-0.3, 1.66),
                (0.35, 1.64),
                (0.70, 1.40),
                (w, 0.98),
                (0, 1.12),
                (-w, 0.98),
            ],
            INK * 1.8,
            0.16,
        )
        h.stroke([(-w, 1.0), (0, 1.14), (w, 1.0)], 0.10, BLU * 0.8, dry=0.05)
        sway = 0.05 * np.sin(2 * t)
        h.stroke([(0, 1.64), (0.42, 1.52), (0.74 + sway, 1.05)], 0.05, YEL, dry=0)
    else:
        h.stroke(
            [(-w - 0.10, 0.80), (-0.42, 1.22), (0, 1.30), (0.42, 1.22), (w + 0.10, 0.80)],
            0.24,
            BLU,
            dry=0.05,
        )
        h.stroke(
            [(-w - 0.08, 0.84), (-0.42, 1.27), (0, 1.36), (0.42, 1.27), (w + 0.08, 0.84)],
            0.05,
            WHT,
            dry=0.1,
        )


def party_hat(p, c, r, rot, t, base=1.30):
    """A striped birthday cone with a pompom, worn slightly askew."""
    h = _Head(p, c, r, rot)
    X = lambda x, y: h(0.10 + x * 0.96 + y * 0.22, base + y * 0.96 - x * 0.22)
    poly(p, [X(-0.36, 0), X(0, -0.05), X(0.36, 0), X(0, 0.82)], r * 0.12, YEL, h.lw, rot)
    for y, c_ in ((0.10, RED), (0.32, BLU), (0.54, GRN)):
        w = 0.34 * (1 - y / 0.82)
        p.line(X(-w, y), X(w, y + 0.05), r * 0.10, c_, n=5, dry=0.05)
    for k in range(9):
        a = 2 * np.pi * k / 9 + 2 * t
        p.line(
            X(0, 0.82),
            X(0.17 * np.cos(a), 0.82 + 0.17 * np.sin(a)),
            r * 0.06,
            [HOT, ORA, PNK][k % 3],
            n=3,
            dry=0,
        )


def _generic(p, c, r, rot, gap, look, t, name, body):
    s = {**DEFAULTS, **LOOKS[name], **CHARACTER[name]}
    h, q = _Head(p, c, r, rot + s["tilt"], s), np.random.default_rng(5)
    skin, hair = col(s["skin"]), [col(x) for x in s["hair"]]
    shade, warm = _tint(skin, 0.76), np.clip(skin * 0.6 + RED * 0.35, 0, 1)
    w, j, ch, line, rec = s["width"], s["jaw"], s["chin"], s["line"], s["recede"]
    drop = (
        0.30 if s["style"] in ("bald", "fringe", "shaven") else 0.10
    )  # a bare skull is rounder than a hairline
    if body:
        _clothes(h, s["wear"], skin)
        if "jabot" in s["wear"]:
            _jabot(h, col(s["wear"]["jabot"]))
        if s.get("ruff"):  # a pleated collar
            for a in np.linspace(np.pi * 0.96, np.pi * 2.04, 24):
                x, y = np.cos(a), np.sin(a)
                h.stroke(
                    [(0.42 * x, -0.86 + 0.18 * y), (0.98 * x, -0.92 + 0.42 * y)],
                    0.13,
                    WHT,
                    dry=0.05,
                )
                h.stroke([(0.5 * x, -0.86 + 0.2 * y), (1.0 * x, -0.92 + 0.42 * y)], 0.025, INK * 2)
    if s["mane"]:
        _mane(h, s, hair, t, front=False)
    if s.get("bun"):
        h.fill(
            [(-0.27, 1.40), (-0.24, 1.70), (0, 1.80), (0.24, 1.70), (0.27, 1.40), (-0.27, 1.40)],
            hair[1],
            0.14,
        )
        for k in (-1, 0, 1):
            h.stroke(
                [(-0.2, 1.5 + 0.09 * k), (0, 1.56 + 0.09 * k), (0.2, 1.5 + 0.09 * k)], 0.04, hair[2]
            )
    _hair_back(h, s, hair)
    for sd in (-1, 1):  # ears; the one we are turned away from hides
        big = s["ears"] * (1 + 0.35 * sd * -s["turn"])
        out = lambda x, y: (sd * (w + x * big), 0.02 + (y - 0.02) * (0.6 + 0.4 * big))
        h.fill(
            [
                out(-0.04, 0.26),
                out(0.13, 0.30),
                out(0.17, 0.05),
                out(0.05, -0.28),
                out(-0.06, -0.22),
                out(-0.04, 0.26),
            ],
            _tint(skin, 0.93),
            0.12,
            0.9,
        )
        h.stroke([out(0.06, 0.18), out(0.10, 0.02), out(0.03, -0.12)], 0.05, warm)
    h.fill(
        [
            (-w, 0.30),
            (-w * 0.97, 0.70),
            (-w * 0.74, line - drop),
            (-0.28, line + rec),
            (0, line),
            (0.28, line + rec),
            (w * 0.74, line - drop),
            (w * 0.97, 0.70),
            (w, 0.30),
            (w * 0.98, -0.25),
            (j, -0.66),
            (ch, -0.98),
            (0, -1.06),
            (-ch, -0.98),
            (-j, -0.66),
            (-w * 0.98, -0.25),
            (-w, 0.30),
        ],
        skin,
        0.22,
        1.1,
        0.25,
    )
    for x0, x1, y, b in ((-0.34, 0.30, min(0.98, line - 0.10), 1.10), (-0.40, 0.34, 0.76, 1.06)):
        p.line(h(x0, y), h(x1, y + 0.03), r * 0.12, _tint(skin, b), n=8, dry=0.35, jit=0.03)
    h.stroke([(w * 0.87, 0.8), (w * 0.9, 0.3), (w * 0.85, -0.2)], 0.12, shade, dry=0.3)
    for sd in (-1, 1):
        p.blob(
            h(sd * 0.42, -0.20),
            r * 0.14,
            np.clip(skin * (1 - s["blush"]) + PNK * s["blush"], 0, 1),
            w=r * 0.11,
            jit=0.03,
        )
    if s["cheekbones"]:
        for sd in (-1, 1):
            h.stroke(
                [(sd * w * 0.95, -0.16), (sd * 0.50, -0.34), (sd * 0.42, -0.58)],
                0.07 + 0.03 * s["cheekbones"],
                _tint(shade, 0.98 - 0.08 * s["cheekbones"]),
                dry=0.25,
            )
    if s["double"]:
        h.stroke(
            [(-0.40, -0.92), (0, -1.0 - 0.13 * s["double"]), (0.40, -0.92)], 0.045, shade * 0.75
        )
        h.stroke([(-0.24, -0.93), (0, -0.955), (0.24, -0.93)], 0.03, shade * 0.75)
    if s["jowl"]:
        for sd in (-1, 1):
            h.stroke(
                [(sd * 0.40, -0.48), (sd * 0.47, -0.68), (sd * 0.36, -0.84)],
                0.03 + 0.012 * s["jowl"],
                shade * 0.8,
            )
    if s["cleft"]:
        h.stroke([(0.01, -0.84), (0, -0.96)], 0.035, shade * 0.72, dry=0)
    if s["shadow"]:
        grey = skin * 0.45 + col("#5d5a5c") * 0.55
        for d in (0, 0.13, 0.25):
            h.stroke(
                [
                    (-j - 0.03 + d, -0.25),
                    (-j + 0.06 + d, -0.64 + 0.3 * d),
                    (-ch + 0.08 + 0.5 * d, -0.93 + 0.9 * d),
                    (0, -0.98 + 0.9 * d),
                    (ch - 0.08 - 0.5 * d, -0.93 + 0.9 * d),
                    (j - 0.06 - d, -0.64 + 0.3 * d),
                    (j + 0.03 - d, -0.25),
                ],
                0.16,
                grey,
                dry=0.25,
                a=s["shadow"],
            )
    if s["beard"]:
        _beard(h, s, q, t)
    _hair_front(h, s, hair, q)
    if s["mane"]:
        _mane(h, s, hair, t, front=True)
    k = s["lines"]
    if k > 0.25:
        for y, x in ((0.58, 0.24), (0.72, 0.30), (0.86, 0.26))[: 1 + int(2.4 * k)]:
            h.stroke([(-x, y), (-0.05, y + 0.035), (x, y - 0.01)], 0.022, shade, dry=0.2)
        for sd in (-1, 1):
            h.stroke(
                [(sd * 0.25, -0.24), (sd * 0.34, -0.37), (sd * (s["mouth_w"] + 0.10), -0.54)],
                0.034 * (0.6 + 0.5 * k),
                shade * 0.85,
            )
            for i in range(int(3 * k)):
                h.stroke(
                    [(sd * 0.52, 0.06 - 0.02 * i), (sd * 0.60, 0.10 - 0.08 * i)], 0.02, shade * 0.85
                )
    if s["cheeks"]:  # laughing folds from the nose around the mouth
        for sd in (-1, 1):
            m = s["mouth_w"]
            h.stroke(
                [
                    (sd * (s["nose"] + 0.04), -0.26),
                    (sd * (m + 0.12), -0.42),
                    (sd * (m + 0.11), -0.66),
                ],
                0.026 + 0.012 * s["cheeks"],
                shade * 0.78,
            )
    _eyes(h, s, look, shade)
    _nose(h, s, skin, shade)
    _mouth(h, s, gap)
    if s["beard"]:
        _moustache(h, s["beard"])
    if s["stache"]:
        _stache(h, s, t)
    if s.get("goatee"):
        for k in range(5):
            x = 0.05 * (k - 2)
            h.stroke([(x, -0.80), (0.9 * x, -0.95), (0.5 * x, -1.14)], 0.06, col(s["goatee"]))
    for sd in (-1, 1):
        tilt, x0, y0 = s["brow_tilt"], s["eye_x"] - 0.315, s["brow_y"]
        h.stroke(
            [
                (sd * (0.11 + x0), 0.27 - tilt + y0),
                (sd * (0.25 + x0), 0.325 - 0.3 * tilt + y0 + 0.6 * s["arch"]),
                (sd * (0.40 + x0), 0.345 + y0 + s["arch"]),
                (sd * (0.56 + x0), 0.275 + y0),
            ],
            s["brow_w"],
            col(s["brow"]),
            taper=0.35,
        )
    if s["fuzz"]:  # a faint down on the lip
        for x in np.linspace(-0.17, 0.17, 8):
            h.stroke([(x, -0.42), (1.2 * x, -0.47)], 0.018, _tint(skin, 0.5), dry=0)
    if s.get("unibrow"):
        h.stroke([(-0.16, 0.24), (0, 0.215), (0.16, 0.24)], 0.06, col(s["brow"]), dry=0.1)
    if s.get("waxed"):  # the points of the moustache quiver
        for sd in (-1, 1):
            q_ = 0.03 * np.sin(5 * t + sd)
            h.stroke(
                [(0, -0.42), (sd * 0.22, -0.47), (sd * 0.44, -0.34), (sd * (0.50 + q_), 0.02 + q_)],
                0.055,
                INK,
                dry=0,
                taper=0.7,
            )
    if s.get("cigarette"):
        h.stroke([(0.16, -0.57), (0.52, -0.68)], 0.06, WHT, dry=0)
        h.stroke([(0.50, -0.675), (0.56, -0.69)], 0.06, ORA, dry=0)
        u = np.linspace(0, 1, 12)
        h.stroke(
            list(zip(0.56 + 0.07 * np.sin(7 * u - 3 * t), -0.62 + 0.9 * u)),
            0.035,
            WHT * 0.9,
            dry=0.4,
        )
    if s["glasses"]:
        _glasses(h, s["glasses"])
    if s.get("crown_flowers"):
        colours = [col(x) for x in s["crown_flowers"]]
        for k, x in enumerate(np.linspace(-0.52, 0.52, 5)):
            z = h(x, s["top"] + 0.06 - 0.55 * x * x)
            for a in np.arange(6) * np.pi / 3 + 0.2 * np.sin(1.5 * t + k):
                p.blob(
                    z + 0.11 * r * np.exp(1j * a), 0.085 * r, colours[k % len(colours)], w=0.08 * r
                )
            p.blob(z, 0.07 * r, YEL, w=0.06 * r)
    if s.get("hat") == "cowboy":
        _cowboy_hat(h)
    if s.get("hat") == "turban":
        _turban(h, t)
    if s.get("hat") in ("straw", "scarf", "cap", "headband"):
        _headwear(h, s, t)


def _witten(p, c, r, rot, gap, look, t, body=True):
    """The professor from life: bare high forehead, grey curls at the temples, heavy brows, thin oval glasses, long nose, shaven shadow."""
    e = np.exp(1j * rot)
    X = lambda x, y: c + r * (x + 1j * y) * e
    C = lambda *v: curve([X(*q) for q in v], 48)
    lw = max(2.4, r * 0.045)
    q_ = np.random.default_rng(5)
    SK, SH, PK, OL, H1, H2, H3 = map(
        col, ("#dfa477", "#a97c5c", "#cf7a64", "#a08a72", "#3d312a", "#6f6156", "#9a8f84")
    )
    SW, PUR, TRIM = map(col, ("#7a5a22", "#3a1838", "#e0762a"))
    if body:
        poly(
            p,
            C(
                (-0.50, -0.80),
                (-1.15, -1.12),
                (-1.55, -2.1),
                (0, -2.25),
                (1.55, -2.1),
                (1.15, -1.12),
                (0.50, -0.80),
                (0, -1.3),
                (-0.50, -0.80),
            ),
            r * 0.3,
            SW,
            lw * 1.4,
            rot,
        )
        for i in range(9):  # knitted sweater: rows of coloured stitches
            for j in range(4):
                x, y = -1.2 + 0.3 * i + 0.15 * (j % 2), -1.45 - 0.19 * j
                if abs(x) < 1.36 - 0.1 * (3 - j):
                    p.line(
                        X(x - 0.05, y - 0.04),
                        X(x + 0.05, y + 0.04),
                        r * 0.06,
                        [RED * 0.8, GRN * 0.8, ORA][(i + j) % 3],
                        n=3,
                        dry=0.1,
                    )
        poly(
            p,
            C(
                (-0.46, -0.62),
                (-0.60, -0.86),
                (-0.3, -1.22),
                (0, -1.32),
                (0.3, -1.22),
                (0.60, -0.86),
                (0.46, -0.62),
                (0, -0.8),
                (-0.46, -0.62),
            ),
            r * 0.2,
            PUR,
            lw,
            rot,
        )
        p.stroke(
            C((-0.64, -0.84), (-0.36, -1.24), (0, -1.38), (0.36, -1.24), (0.64, -0.84)),
            r * 0.08,
            TRIM,
            dry=0.05,
        )
        poly(
            p,
            [X(-0.36, -0.7), X(0.36, -0.7), X(0.16, -1.08), X(-0.05, -1.16), X(-0.2, -1.05)],
            r * 0.2,
            SK * 0.82,
            0,
            rot,
        )

    def curls(pts, s):
        for k, (x, y) in enumerate(pts):
            a = q_.uniform(0, 6.28)
            p.stroke(
                X(x, y) + r * s * q_.uniform(0.8, 1.25) * np.exp(1j * (a + np.linspace(0, 2.9, 7))),
                r * 0.058,
                [H2, H1, H3, H1 * 1.25][k % 4],
                dry=0.08,
                jit=0.02,
            )

    mass = C(
        (-0.70, 0.10),
        (-0.86, 0.34),
        (-0.86, 0.72),
        (-0.70, 1.08),
        (-0.40, 1.34),
        (0, 1.44),
        (0.40, 1.34),
        (0.70, 1.08),
        (0.86, 0.72),
        (0.86, 0.34),
        (0.70, 0.10),
        (0, 0.5),
        (-0.70, 0.10),
    )
    poly(p, mass, r * 0.22, H1 * 0.9, lw, rot)
    for s_ in (-1, 1):
        poly(
            p,
            C(
                (0.62 * s_, 0.26),
                (0.80 * s_, 0.30),
                (0.82 * s_, 0.02),
                (0.70 * s_, -0.28),
                (0.60 * s_, -0.22),
                (0.62 * s_, 0.26),
            ),
            r * 0.12,
            SK * 0.92,
            lw * 0.9,
            rot,
        )
        p.stroke(
            C((0.72 * s_, 0.18), (0.75 * s_, 0.02), (0.68 * s_, -0.12)),
            r * 0.05,
            PK * 0.8,
            dry=0.05,
        )
    poly(
        p,
        C(
            (-0.66, 0.30),
            (-0.64, 0.72),
            (-0.46, 1.06),
            (-0.12, 1.20),
            (0.12, 1.20),
            (0.46, 1.06),
            (0.64, 0.72),
            (0.66, 0.30),
            (0.64, -0.25),
            (0.57, -0.66),
            (0.33, -0.98),
            (0, -1.06),
            (-0.33, -0.98),
            (-0.57, -0.66),
            (-0.64, -0.25),
            (-0.66, 0.30),
        ),
        r * 0.22,
        SK,
        lw * 1.1,
        rot + 0.25,
    )
    for x0, y0, x1, y1, w, k in (
        (-0.34, 0.98, 0.30, 1.02, 0.13, 1.13),
        (-0.42, 0.80, 0.36, 0.84, 0.12, 1.09),
    ):
        p.line(
            X(x0, y0), X(x1, y1), r * w, np.clip(SK * k, 0, 1), n=8, dry=0.35
        )  # light on the forehead
    p.stroke(C((0.56, 0.85), (0.58, 0.3), (0.55, -0.2)), r * 0.13, SH, dry=0.3)
    for d, a_ in ((0.0, 0.50), (0.13, 0.42), (0.25, 0.30)):
        p.stroke(
            C(
                (-0.60 + d, -0.22),
                (-0.50 + d, -0.62 + d * 0.3),
                (-0.24 + d * 0.5, -0.93 + d * 0.9),
                (0, -0.98 + d * 0.9),
                (0.24 - d * 0.5, -0.93 + d * 0.9),
                (0.50 - d, -0.62 + d * 0.3),
                (0.60 - d, -0.22),
            ),
            r * 0.16,
            OL,
            dry=0.25,
            jit=0.03,
            a=a_,
        )
    p.stroke(
        C((-0.24, -0.33), (0, -0.375), (0.24, -0.33)), r * 0.07, OL, dry=0.25, jit=0.03, a=0.6
    )  # five o'clock shadow
    p.stroke(
        C(
            (-0.65, 0.05),
            (-0.64, -0.25),
            (-0.57, -0.66),
            (-0.33, -0.98),
            (0, -1.06),
            (0.33, -0.98),
            (0.57, -0.66),
            (0.64, -0.25),
            (0.65, 0.05),
        ),
        lw * 1.1,
        INK,
        dry=0,
    )
    for k in range(34):
        a = q_.uniform(3.4, 6.0)
        q = X(0.50 * np.cos(a), -0.32 + 0.58 * np.sin(a))
        p.line(q, q + r * 0.035 * (1 - 1j), max(1.6, r * 0.014), H1, n=3, dry=0)
    curls(
        [
            (x * s_, y)
            for s_ in (-1, 1)
            for x, y in (
                (0.74, 0.22),
                (0.78, 0.28),
                (0.86, 0.42),
                (0.78, 0.48),
                (0.86, 0.62),
                (0.78, 0.64),
                (0.80, 0.80),
                (0.68, 0.84),
                (0.72, 0.98),
                (0.60, 1.0),
                (0.60, 1.18),
                (0.45, 1.17),
                (0.80, 0.36),
                (0.70, 0.40),
                (0.84, 0.52),
                (0.73, 0.56),
                (0.82, 0.70),
                (0.71, 0.74),
                (0.76, 0.88),
                (0.64, 0.92),
                (0.66, 1.06),
                (0.52, 1.10),
                (0.52, 1.24),
                (0.38, 1.22),
            )
        ],
        0.075,
    )
    curls(
        [(x, 1.32 + 0.06 * np.cos(3 * x) - 0.28 * x * x) for x in np.linspace(-0.34, 0.34, 9)], 0.07
    )
    curls([(-0.12, 1.18), (0.02, 1.16), (0.14, 1.19)], 0.05)  # the thin forelock
    for y, h in ((0.62, 0.24), (0.74, 0.30)):
        p.stroke(C((-h, y), (-0.05, y + 0.035), (h, y - 0.01)), max(2, r * 0.025), SH, dry=0.2)
    for s_ in (-1, 1):
        p.stroke(
            C((0.52 * s_, 0.30), (0.33 * s_, 0.30), (0.13 * s_, 0.18)),
            r * 0.13,
            SH * 0.95,
            dry=0.15,
        )  # deep sockets
    for s_ in (-1, 1):  # small pale eyes under heavy lids
        q = X(0.315 * s_, 0.10)
        poly(
            p,
            [
                X(0.315 * s_ + 0.15 * np.cos(a), 0.10 + 0.072 * np.sin(a))
                for a in np.linspace(0, 6, 12)
            ],
            max(4, r * 0.07),
            WHT,
            max(2, r * 0.022),
            rot,
        )
        g = q + r * complex(look.real * 0.06, look.imag * 0.02)
        p.blob(g, r * 0.066, col("#5f8fb8"), w=max(3, r * 0.06))
        p.blob(g, r * 0.030, INK, w=max(2.5, r * 0.03))
        p.stroke(
            C((0.155 * s_, 0.12), (0.31 * s_, 0.185), (0.48 * s_, 0.12)), r * 0.045, H1 * 0.7, dry=0
        )
        p.stroke(
            C((0.18 * s_, -0.02), (0.32 * s_, -0.055), (0.46 * s_, -0.01)),
            max(2, r * 0.025),
            SH * 0.8,
            dry=0.1,
        )
    p.stroke(C((-0.10, 0.10), (-0.11, -0.08), (-0.17, -0.24)), r * 0.07, SH, dry=0.1, jit=0.03)
    p.stroke(
        C((0, 0.18), (0.0, -0.05), (0.0, -0.26)),
        r * 0.15,
        np.clip(SK * 1.10, 0, 1),
        dry=0.05,
        jit=0.03,
    )
    p.blob(X(0, -0.28), r * 0.135, np.clip(SK * 1.04 + PK * 0.06, 0, 1), w=r * 0.1, jit=0.03)
    p.stroke(
        C(
            (0.10, 0.12),
            (0.10, -0.10),
            (0.13, -0.18),
            (0.205, -0.27),
            (0.17, -0.355),
            (0.08, -0.345),
        ),
        lw * 0.8,
        INK,
        dry=0,
    )
    p.stroke(
        C((-0.13, -0.18), (-0.205, -0.27), (-0.17, -0.355), (-0.08, -0.345)), lw * 0.8, INK, dry=0
    )
    p.stroke(
        C((-0.08, -0.35), (0, -0.405), (0.08, -0.35)), lw * 0.8, INK, dry=0
    )  # long nose, broad round tip
    for s_ in (-1, 1):
        p.stroke(
            C((0.25 * s_, -0.24), (0.33 * s_, -0.36), (0.34 * s_, -0.50)),
            lw * 0.8,
            SH * 0.65,
            dry=0.05,
        )
    g = 0.5 * np.clip(gap, 0.05, 0.3)
    m = -0.55
    poly(
        p,
        C(
            (-0.25, m + 0.015),
            (-0.08, m + 0.05),
            (0.0, m + 0.035),
            (0.08, m + 0.05),
            (0.25, m + 0.015),
            (0.13, m - 0.07 - g),
            (0, m - 0.09 - g),
            (-0.13, m - 0.07 - g),
            (-0.25, m + 0.015),
        ),
        r * 0.07,
        PK * 0.85,
        lw * 0.75,
        rot,
    )
    p.stroke(
        C((-0.19, m - 0.005), (0, m - 0.03 - 0.2 * g), (0.19, m - 0.005)),
        r * (0.045 + 0.35 * g),
        RED * 0.35,
        dry=0,
    )
    p.stroke(C((-0.16, m + 0.0), (0, m - 0.012), (0.16, m + 0.0)), r * 0.048, WHT, dry=0)
    p.stroke(C((-0.10, -0.79), (0, -0.76), (0.10, -0.79)), max(2, r * 0.03), OL * 0.6, dry=0.1)
    for s_ in (-1, 1):  # brows: thick, dark, sloping to the nose
        p.stroke(
            C((0.10 * s_, 0.235), (0.25 * s_, 0.315), (0.40 * s_, 0.345), (0.56 * s_, 0.27)),
            r * 0.10,
            H1 * 0.62,
            dry=0.04,
            taper=0.35,
        )
        [
            p.line(
                X(x * s_, 0.27 + 0.05 * (x > 0.2)),
                X((x + 0.05) * s_, 0.36 + 0.03 * (x > 0.2)),
                max(2, r * 0.022),
                H1 * 0.5,
                n=3,
                dry=0,
            )
            for x in (0.12, 0.2, 0.28, 0.36, 0.44)
        ]
    wire = max(2.4, r * 0.020)
    for s_ in (-1, 1):
        a = np.linspace(0, 6.6, 26)
        z = np.array(
            [
                X(
                    0.325 * s_ + 0.235 * np.cos(b) * (1 + 0.05 * np.cos(2 * b)),
                    0.075 + 0.165 * np.sin(b),
                )
                for b in a
            ]
        )
        p.stroke(z, wire * 1.5, INK, dry=0)
        p.stroke(z + r * 0.006 * (1j - 1), wire * 0.55, H3 * 1.2, dry=0.1)
        p.line(X(0.55 * s_, 0.13), X(0.76 * s_, 0.18), wire * 1.2, INK, n=4, dry=0)
        p.stroke(
            C((0.18 * s_ + 0.05, 0.18), (0.18 * s_ + 0.09, 0.205), (0.18 * s_ + 0.15, 0.215)),
            max(2, r * 0.025),
            np.ones(3),
            dry=0,
        )
    p.stroke(C((-0.10, 0.10), (0, 0.15), (0.10, 0.10)), wire * 1.4, INK, dry=0)


def portrait(p, c, r, rot, gap, look, t, name, body=True):
    """Paint ``name`` with the head centred at pixel ``c`` (complex) and radius ``r``.

    ``gap`` opens the mouth, ``look`` is a complex gaze direction and ``t`` the time.
    """
    if name == "witten":
        _witten(p, c, r, rot, gap, look, t, body)
    else:
        _generic(p, c, r, rot, gap, look, t, name, body)


PORTRAITS = ("witten", *LOOKS)
