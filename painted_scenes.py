"""Painted elastic scenes for birthdays and winter holidays.

Every scene is an ordinary network for ``pendulum_system.simulate_network``
(point masses, springs, double pendulums). ``render`` then paints the motion
with brush strokes instead of the usual diagram.
"""

from __future__ import annotations

import subprocess

from artists import ARTISTS, Sheet
from hyperreal import HYPERREAL
from own import MOTION, OWN
from painting import Canvas, Paint, W, ground
from pendulum_system import _find_ffmpeg
from scenes.base import Stage
from scenes.birthdays import (
    apples,
    balloon,
    branes,
    clocks,
    coils,
    knot,
    octopus,
    paint_apples,
    paint_balloon,
    paint_branes,
    paint_clocks,
    paint_coils,
    paint_knot,
    paint_octopus,
    paint_rose,
    paint_stars,
    paint_stave,
    paint_strings,
    paint_ufo,
    paint_wormhole,
    rose,
    stars,
    stave,
    strings,
    ufo,
    wormhole,
)
from cats import cats, cats_ground, paint_cats
from kittens import kittens, kittens_finish, kittens_ground, paint_kittens
from scenes.festivals import (
    april_fish,
    cosmos,
    kupala,
    mykolai,
    new_year,
    paint_april_fish,
    paint_cosmos,
    paint_kupala,
    paint_mykolai,
    paint_new_year,
    paint_pi_day,
    paint_pumpkin,
    paint_pysanka,
    paint_shamrock,
    paint_sunflower,
    paint_valentine,
    paint_vyshyvanka,
    pi_day,
    pumpkin,
    pysanka,
    shamrock,
    sunflower,
    valentine,
    vyshyvanka,
)
from scenes.formulas import FORMULAS  # noqa: F401
from scenes.grounds import GROUNDS
from scenes.signature import (
    butterfly,
    collage,
    duckrabbit,
    fountain,
    ladder,
    paint_butterfly,
    paint_collage,
    paint_duckrabbit,
    paint_fountain,
    paint_ladder,
    paint_panopticon,
    paint_pantheon,
    panopticon,
    pantheon,
)
from scenes.sundays import hammock, laundry, paint_hammock, paint_laundry, paint_varenyky, varenyky
from scenes.techniques import (
    armageddon,
    basquiat,
    bosch,
    dali,
    exclusion,
    fractal,
    hokusai,
    horndeski,
    kahlo,
    kandinsky,
    klimt,
    life,
    malevich,
    mondrian,
    prymachenko,
    rhizome,
    spheres,
    starry,
    string_figure,
    television,
    voronoi,
)
from scenes.winter import (
    dance,
    garland,
    paint_dance,
    paint_garland,
    paint_puppet,
    paint_sleigh,
    paint_tree,
    puppet,
    sleigh,
    tree,
)
from styles import STYLES
from thinkers import THINKERS

CATS = {
    "cats": (cats_ground, paint_cats, None),
    "kittens": (kittens_ground, paint_kittens, kittens_finish),
}
TECHNIQUES = {**ARTISTS, **THINKERS, **HYPERREAL, **OWN, **CATS}  # not painted with the house brush


BOIL = 5  # frames between two repaintings of the same brushwork


BIRTHDAY_SCENES = {
    "strings": strings,
    "knot": knot,
    "stars": stars,
    "ufo": ufo,
    "octopus": octopus,
    "wormhole": wormhole,
    "branes": branes,
    "rose": rose,
    "balloon": balloon,
    "stave": stave,
    "clocks": clocks,
    "coils": coils,
    "apples": apples,
}


HOLIDAY_SCENES = {
    "tree": tree,
    "garland": garland,
    "sleigh": sleigh,
    "dance": dance,
    "puppet": puppet,
}


SIGNATURE_SCENES = {  # drawn for one person only, see occasions.SIGNATURE
    "pantheon": pantheon,
    "butterfly": butterfly,
    "television": television,
    "panopticon": panopticon,
    "collage": collage,
    "duckrabbit": duckrabbit,
    "ladder": ladder,
    "fountain": fountain,
    "basquiat": basquiat,
    "kandinsky": kandinsky,
    "malevich": malevich,
    "mondrian": mondrian,
    "starry": starry,
    "dali": dali,
    "klimt": klimt,
    "prymachenko": prymachenko,
    "kahlo": kahlo,
    "hokusai": hokusai,
    "life": life,
    "voronoi": voronoi,
    "fractal": fractal,
    "string_figure": string_figure,
    "spheres": spheres,
    "exclusion": exclusion,
    "armageddon": armageddon,
    "rhizome": rhizome,
    **MOTION,
}


FESTIVAL_SCENES = {  # one scene per festival in occasions.FESTIVALS
    "valentine": valentine,
    "pi_day": pi_day,
    "shamrock": shamrock,
    "cosmos": cosmos,
    "pysanka": pysanka,
    "kupala": kupala,
    "sunflower": sunflower,
    "pumpkin": pumpkin,
    "new_year": new_year,
    "april_fish": april_fish,
    "vyshyvanka": vyshyvanka,
    "mykolai": mykolai,
}


CAT_SCENES = {"cats": cats, "kittens": kittens}  # International Cat Day


SUNDAY_SCENES = {
    "hammock": hammock,
    "varenyky": varenyky,
    "laundry": laundry,
    "bosch": bosch,
    "horndeski": horndeski,
}


PAINTED_SCENES = {
    **BIRTHDAY_SCENES,
    **SIGNATURE_SCENES,
    **HOLIDAY_SCENES,
    **FESTIVAL_SCENES,
    **SUNDAY_SCENES,
    **CAT_SCENES,
}


PAINTERS = {
    "fountain": paint_fountain,
    "hammock": paint_hammock,
    "varenyky": paint_varenyky,
    "laundry": paint_laundry,
    "pantheon": paint_pantheon,
    "butterfly": paint_butterfly,
    "panopticon": paint_panopticon,
    "collage": paint_collage,
    "duckrabbit": paint_duckrabbit,
    "ladder": paint_ladder,
    "new_year": paint_new_year,
    "april_fish": paint_april_fish,
    "vyshyvanka": paint_vyshyvanka,
    "mykolai": paint_mykolai,
    "clocks": paint_clocks,
    "coils": paint_coils,
    "apples": paint_apples,
    "valentine": paint_valentine,
    "pi_day": paint_pi_day,
    "shamrock": paint_shamrock,
    "cosmos": paint_cosmos,
    "pysanka": paint_pysanka,
    "kupala": paint_kupala,
    "sunflower": paint_sunflower,
    "pumpkin": paint_pumpkin,
    "wormhole": paint_wormhole,
    "branes": paint_branes,
    "rose": paint_rose,
    "balloon": paint_balloon,
    "stave": paint_stave,
    "strings": paint_strings,
    "knot": paint_knot,
    "stars": paint_stars,
    "ufo": paint_ufo,
    "octopus": paint_octopus,
    "tree": paint_tree,
    "garland": paint_garland,
    "sleigh": paint_sleigh,
    "dance": paint_dance,
    "puppet": paint_puppet,
}


class Renderer:
    """Paints single frames of one simulated scene."""

    def __init__(self, name, scene, result, person=None, hat=False, fps=24):
        self.name, self.fps = name, fps
        self.stage = Stage(scene, result, person, hat)
        self.artist = TECHNIQUES.get(name)
        if self.artist:  # painted in a technique of its own
            ground_of, _, finish = self.artist
            self.back = ground_of(self.stage)
            self.finish = finish() if finish else None
            return
        self.canvas = Canvas()
        self.grounds = [self.canvas.show(ground(k, *GROUNDS[name])) for k in range(3)]

    def frame(self, f):
        if self.artist:
            sheet = Sheet(self.back)
            self.artist[1](sheet, self.stage, f, f / self.fps)
            return self.finish(sheet.image) if self.finish else sheet.image
        b = f // BOIL
        p = Paint(1000 + b % 7)
        PAINTERS[self.name](self.stage, p, f, f / self.fps)
        image = self.canvas.varnish(self.canvas.show(p, self.grounds[(b // 2) % 3]))
        style = STYLES.get(self.name)
        return style(image, f, self.fps, self.stage) if style else image


def render(name, scene, result, path, person=None, hat=False, fps=24, frames=None):
    """Paint every frame and encode an H.264 video at ``path``."""
    r = Renderer(name, scene, result, person, hat, fps)
    return encode((r.frame(f) for f in (range(r.stage.T) if frames is None else frames)), path, fps)


# Telegram does not read the size, length and preview of a video above 10 MB and shows
# it as a tiny one. At this rate the usual 15 seconds stay below that.
MAX_KBPS = 4800


def encode(pictures, path, fps=24, crf=25):
    """Write W x W RGB pictures as an H.264 video small enough for Telegram."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("Painted scenes need ffmpeg")
    command = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{W}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-maxrate",
        f"{MAX_KBPS}k",
        "-bufsize",
        f"{MAX_KBPS}k",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for picture in pictures:
            pipe.stdin.write(picture.tobytes())
    finally:
        pipe.stdin.close()
        code = pipe.wait()
    if code:
        raise RuntimeError(f"ffmpeg exited with code {code}")
    return path
