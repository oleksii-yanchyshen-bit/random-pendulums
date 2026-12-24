"""Days on which the bot posts a painted scene instead of a random network.

Birthdays of string theorists get a portrait, eight festivals have a scene of
their own, and 24 December - 7 January gets a holiday scene. All other days are
ordinary. To add a person: an entry here, a
look in ``portraits.LOOKS`` and formulas in ``painted_scenes.FORMULAS``.
If someone listed here passes away, fill in ``died``: the greeting and the
party hat then turn into a quiet "born on this day", without cake or pentagrams.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Person:
    name: str
    born: date
    note: str
    died: date | None = None


# Birth dates as given by Wikipedia, checked against Wikidata in December 2026.
# Wikidata has 20 May for Susskind; Wikipedia cites 16 June.
PEOPLE = {
    "nambu": Person("Yoichiro Nambu", date(1921, 1, 18),
                    "The string action, and spontaneous symmetry breaking.", date(2015, 7, 5)),
    "greene": Person("Brian Greene", date(1963, 2, 9), "Mirror symmetry and The Elegant Universe."),
    "gross": Person("David Gross", date(1941, 2, 19), "Asymptotic freedom and the heterotic string."),
    "polchinski": Person("Joseph Polchinski", date(1954, 5, 16), "D-branes.", date(2018, 2, 2)),
    "green": Person("Michael Green", date(1946, 5, 22), "Superstrings and anomaly cancellation."),
    "susskind": Person("Leonard Susskind", date(1940, 6, 16), "Strings, holography and ER = EPR."),
    "strominger": Person("Andrew Strominger", date(1955, 7, 30), "Calabi-Yau spaces and black hole entropy."),
    "vafa": Person("Cumrun Vafa", date(1960, 8, 1), "F-theory, black hole entropy and the swampland."),
    "witten": Person("Edward Witten", date(1951, 8, 26), "M-theory, and knots from quantum field theory."),
    "veneziano": Person("Gabriele Veneziano", date(1942, 9, 7), "The amplitude that started string theory."),
    "maldacena": Person("Juan Maldacena", date(1968, 9, 10), "The AdS/CFT correspondence."),
    "seiberg": Person("Nathan Seiberg", date(1956, 9, 22), "Dualities of supersymmetric gauge theories."),
    "polyakov": Person("Alexander Polyakov", date(1945, 9, 27), "The string path integral and conformal field theory."),
    "schwarz": Person("John Schwarz", date(1941, 11, 22), "Superstrings and anomaly cancellation."),
}


# Birthday scenes that fit a person's own work; the bot draws one of these half
# of the time and any birthday scene otherwise.
THEMES = {
    "nambu": ("strings", "stave"),
    "greene": ("rose",),
    "polchinski": ("branes",),
    "green": ("stave", "strings"),
    "susskind": ("wormhole",),
    "strominger": ("rose",),
    "vafa": ("rose",),
    "witten": ("knot",),
    "veneziano": ("stave", "strings"),
    "maldacena": ("wormhole", "branes"),
    "schwarz": ("stave", "strings"),
}


def orthodox_easter(year: int) -> date:
    """Easter Sunday by the Julian reckoning, as a Gregorian date (1900-2099)."""
    d = (19 * (year % 19) + 15) % 30
    e = (2 * (year % 4) + 4 * (year % 7) - d + 34) % 7
    return date(year, 3, 22) + timedelta(d + e + 13)


# Scene name -> (month, day) and greeting. Easter moves, so it has no fixed day.
# When two occasions meet, a birthday wins, then Easter, then the fixed days.
FESTIVALS = {
    "pysanka": (None, "🥚 Happy Easter!"),
    "valentine": ((2, 14), "💘 Happy Valentine's Day!"),
    "pi_day": ((3, 14), "🥧 Happy Pi Day!"),
    "shamrock": ((3, 17), "☘️ Happy St Patrick's Day!"),
    "cosmos": ((4, 12), "🚀 Happy International Day of Human Space Flight!"),
    "kupala": ((6, 23), "🔥 Happy Kupala Night!"),
    "sunflower": ((8, 24), "🌻 Happy Independence Day, Ukraine!"),
    "pumpkin": ((10, 31), "🎃 Happy Halloween!"),
}


@dataclass(frozen=True)
class Occasion:
    kind: str                    # "birthday", "festival" or "holiday"
    person: str | None = None
    festival: str | None = None


def occasion_for(day: date) -> Occasion | None:
    for key, person in PEOPLE.items():
        if (person.born.month, person.born.day) == (day.month, day.day):
            return Occasion("birthday", key)
    for name, (fixed, _) in FESTIVALS.items():
        if day == (date(day.year, *fixed) if fixed else orthodox_easter(day.year)):
            return Occasion("festival", festival=name)
    if (day.month, day.day) >= (12, 24) or (day.month, day.day) <= (1, 7):
        return Occasion("holiday")
    return None


def greeting(occasion: Occasion | None, person: str | None) -> str:
    """First lines of the caption, or an empty string."""
    if occasion and occasion.kind == "holiday":
        return "🎄 Happy holidays!\n"
    if occasion and occasion.kind == "festival":
        return FESTIVALS[occasion.festival][1] + "\n"
    if person is None:
        return ""
    p = PEOPLE[person]
    born = f"{p.born.day} {p.born:%B %Y}"
    if not (occasion and occasion.kind == "birthday"):
        return f"{p.name}\n{p.note}\n"
    if p.died:
        return f"Born on this day: {p.name} ({p.born.year}–{p.died.year})\n{p.note}\n"
    return f"🎂 Happy birthday, {p.name}!\nBorn {born}. {p.note}\n"
