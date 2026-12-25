"""Days on which the bot posts a painted scene instead of a random network.

Birthdays of physicists and philosophers get a portrait, twelve festivals have a scene of
their own, themed days (``DAYS``) borrow a scene that suits them, and 24 December -
7 January gets a holiday scene. A Sunday with nothing else on it is a small holiday
too. All other days are ordinary. To add a person: an entry here, a
look in ``portraits.LOOKS`` and formulas in ``painted_scenes.FORMULAS``.
If someone listed here passes away, fill in ``died``: the greeting and the
party hat then turn into a quiet "born on this day", without cake or pentagrams.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Person:
    name: str
    born: date
    note: str
    died: date | None = None


# Birth dates as given by Wikipedia, checked against Wikidata in December 2026.
# Bosch and Horndeski have scenes but no birthday here: Bosch's is not known, and
# Horndeski's has a single source.
# Wikidata has 20 May for Susskind; Wikipedia cites 16 June. Newton and Hooke are
# listed by the calendar then used in England; by ours it would be 4 January 1643
# and 28 July 1635.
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
    "newton": Person("Isaac Newton", date(1642, 12, 25),
                     "Gravity, the laws of motion and calculus.", date(1727, 3, 20)),
    "einstein": Person("Albert Einstein", date(1879, 3, 14),
                       "Relativity, and the quantum of light.", date(1955, 4, 18)),
    "huygens": Person("Christiaan Huygens", date(1629, 4, 14),
                      "The pendulum clock, and the sympathy of two of them.", date(1695, 7, 8)),
    "hooke": Person("Robert Hooke", date(1635, 7, 18),
                    "Ut tensio, sic vis: the force grows as the stretch.", date(1703, 3, 3)),
    "feyerabend": Person("Paul Feyerabend", date(1924, 1, 13),
                         "Against Method: anything goes.", date(1994, 2, 11)),
    "deleuze": Person("Gilles Deleuze", date(1925, 1, 18),
                      "Difference and Repetition, and the rhizome.", date(1995, 11, 4)),
    "wittgenstein": Person("Ludwig Wittgenstein", date(1889, 4, 26),
                           "The Tractatus, and the ladder to throw away.", date(1951, 4, 29)),
    "derrida": Person("Jacques Derrida", date(1930, 7, 15), "Deconstruction.", date(2004, 10, 9)),
    "kuhn": Person("Thomas Kuhn", date(1922, 7, 18),
                   "Paradigm shifts: the duck becomes a rabbit.", date(1996, 6, 17)),
    "baudrillard": Person("Jean Baudrillard", date(1929, 7, 27),
                          "Simulacra and Simulation.", date(2007, 3, 6)),
    "popper": Person("Karl Popper", date(1902, 7, 28),
                     "Falsifiability, and the open society.", date(1994, 9, 17)),
    "rorty": Person("Richard Rorty", date(1931, 10, 4),
                    "Philosophy without the mirror of nature.", date(2007, 6, 8)),
    "foucault": Person("Michel Foucault", date(1926, 10, 15),
                       "Power, knowledge and the panopticon.", date(1984, 6, 25)),
    "nietzsche": Person("Friedrich Nietzsche", date(1844, 10, 15),
                        "The eternal return.", date(1900, 8, 25)),
    "lakatos": Person("Imre Lakatos", date(1922, 11, 9),
                      "Proofs and Refutations, and research programmes.", date(1974, 2, 2)),
    "galileo": Person("Galileo Galilei", date(1564, 2, 15),
                      "The pendulum's steady beat, and falling bodies.", date(1642, 1, 8)),
    "leon_foucault": Person("Léon Foucault", date(1819, 9, 18),
                            "The pendulum that shows the Earth turning.", date(1868, 2, 11)),
    "poincare": Person("Henri Poincaré", date(1854, 4, 29),
                       "The first glimpse of chaos, and topology.", date(1912, 7, 17)),
    "lyapunov": Person("Aleksandr Lyapunov", date(1857, 6, 6),
                       "Stability of motion, and the exponents of chaos.", date(1918, 11, 3)),
    "lorenz": Person("Edward Lorenz", date(1917, 5, 23),
                     "Deterministic chaos and the butterfly effect.", date(2008, 4, 16)),
    "lagrange": Person("Joseph-Louis Lagrange", date(1736, 1, 25),
                       "Analytical mechanics: L = T - V.", date(1813, 4, 10)),
    "euler": Person("Leonhard Euler", date(1707, 4, 15),
                    "Half of the notation in these formulas.", date(1783, 9, 18)),
    "hamilton": Person("William Rowan Hamilton", date(1805, 8, 4),
                       "Hamiltonian mechanics and the quaternions.", date(1865, 9, 2)),
    "gamow": Person("George Gamow", date(1904, 3, 4),
                    "Alpha decay and the hot Big Bang; born in Odesa.", date(1968, 8, 19)),
    "bogolyubov": Person("Mykola Bogolyubov", date(1909, 8, 21),
                         "Nonlinear oscillations, superfluidity and superconductivity.", date(1992, 2, 13)),
    "ostrogradsky": Person("Mykhailo Ostrohradsky", date(1801, 9, 24),
                           "The divergence theorem, and an instability of higher derivatives.", date(1862, 1, 1)),
    "noether": Person("Emmy Noether", date(1882, 3, 23),
                      "Every symmetry has its conservation law.", date(1935, 4, 14)),
    "feynman": Person("Richard Feynman", date(1918, 5, 11),
                      "Path integrals and the diagrams.", date(1988, 2, 15)),
    "dirac": Person("Paul Dirac", date(1902, 8, 8),
                    "The equation of the electron, and antimatter.", date(1984, 10, 20)),
    "hawking": Person("Stephen Hawking", date(1942, 1, 8),
                      "Black holes are not quite black.", date(2018, 3, 14)),
    "beauvoir": Person("Simone de Beauvoir", date(1908, 1, 9),
                       "The Second Sex, and the ethics of ambiguity.", date(1986, 4, 14)),
    "prymachenko": Person("Maria Prymachenko", date(1909, 1, 12),
                          "Painter of kind and improbable beasts, from Bolotnia near Kyiv.", date(1997, 8, 18)),
    "boltzmann": Person("Ludwig Boltzmann", date(1844, 2, 20),
                        "Entropy counts the ways to be the same.", date(1906, 9, 5)),
    "schopenhauer": Person("Arthur Schopenhauer", date(1788, 2, 22),
                           "The world as will and representation: life is a pendulum.", date(1860, 9, 21)),
    "malevich": Person("Kazymyr Malevych", date(1879, 2, 23),
                       "Suprematism; born in Kyiv.", date(1935, 5, 15)),
    "mondrian": Person("Piet Mondrian", date(1872, 3, 7),
                       "Straight lines, right angles, three colours.", date(1944, 2, 1)),
    "banach": Person("Stefan Banach", date(1892, 3, 30),
                     "Functional analysis, born in the Scottish Café in Lviv.", date(1945, 8, 31)),
    "vangogh": Person("Vincent van Gogh", date(1853, 3, 30),
                      "The sky as a field of vortices.", date(1890, 7, 29)),
    "kant": Person("Immanuel Kant", date(1724, 4, 22),
                   "The Critique of Pure Reason, and walks one could set a clock by.", date(1804, 2, 12)),
    "planck": Person("Max Planck", date(1858, 4, 23),
                     "The quantum of action.", date(1947, 10, 4)),
    "gauss": Person("Carl Friedrich Gauss", date(1777, 4, 30),
                    "Curved surfaces, least squares and prime numbers.", date(1855, 2, 23)),
    "kierkegaard": Person("Søren Kierkegaard", date(1813, 5, 5),
                          "Either/Or, and the leap of faith.", date(1855, 11, 11)),
    "hume": Person("David Hume", date(1711, 5, 7),
                   "No proof that the pendulum will swing back tomorrow.", date(1776, 8, 25)),
    "dali": Person("Salvador Dalí", date(1904, 5, 11),
                   "Soft clocks and other persistent memories.", date(1989, 1, 23)),
    "maxwell": Person("James Clerk Maxwell", date(1831, 6, 13),
                      "The electromagnetic field, and a demon.", date(1879, 11, 5)),
    "latour": Person("Bruno Latour", date(1947, 6, 22),
                     "Actor-network theory: springs and masses act too.", date(2022, 10, 9)),
    "turing": Person("Alan Turing", date(1912, 6, 23),
                     "Computable numbers, and the chemistry of patterns.", date(1954, 6, 7)),
    "kahlo": Person("Frida Kahlo", date(1907, 7, 6),
                    "Self-portraits with flowers, monkeys and pain.", date(1954, 7, 13)),
    "klimt": Person("Gustav Klimt", date(1862, 7, 14),
                    "The golden phase.", date(1918, 2, 6)),
    "penrose": Person("Roger Penrose", date(1931, 8, 8),
                      "Singularities, twistors and tilings that never repeat."),
    "schrodinger": Person("Erwin Schrödinger", date(1887, 8, 12),
                          "The wave equation, and a cat.", date(1961, 1, 4)),
    "bohr": Person("Niels Bohr", date(1885, 10, 7),
                   "The quantum atom, and complementarity.", date(1962, 11, 18)),
    "arendt": Person("Hannah Arendt", date(1906, 10, 14),
                     "The Human Condition, and the banality of evil.", date(1975, 12, 4)),
    "chandrasekhar": Person("Subrahmanyan Chandrasekhar", date(1910, 10, 19),
                            "The heaviest a white dwarf can be.", date(1995, 8, 21)),
    "hokusai": Person("Katsushika Hokusai", date(1760, 10, 31),
                      "The Great Wave off Kanagawa.", date(1849, 5, 10)),
    "curie": Person("Marie Skłodowska-Curie", date(1867, 11, 7),
                    "Radioactivity, polonium and radium.", date(1934, 7, 4)),
    "camus": Person("Albert Camus", date(1913, 11, 7),
                    "One must imagine Sisyphus happy.", date(1960, 1, 4)),
    "spinoza": Person("Baruch Spinoza", date(1632, 11, 24),
                      "God, or Nature: ethics in geometrical order.", date(1677, 2, 21)),
    "skovoroda": Person("Hryhorii Skovoroda", date(1722, 12, 3),
                        "The world tried to catch me and did not succeed.", date(1794, 11, 9)),
    "heisenberg": Person("Werner Heisenberg", date(1901, 12, 5),
                         "Matrix mechanics and the uncertainty principle.", date(1976, 2, 1)),
    "lovelace": Person("Ada Lovelace", date(1815, 12, 10),
                       "The first published program for a machine.", date(1852, 11, 27)),
    "kandinsky": Person("Wassily Kandinsky", date(1866, 12, 16),
                        "Point and line to plane.", date(1944, 12, 13)),
    "ramanujan": Person("Srinivasa Ramanujan", date(1887, 12, 22),
                        "Infinite series and partitions.", date(1920, 4, 26)),
    "basquiat": Person("Jean-Michel Basquiat", date(1960, 12, 22),
                       "Crowns, skulls and crossed-out words.", date(1988, 8, 12)),
    "kepler": Person("Johannes Kepler", date(1571, 12, 27),
                     "Three laws of planetary motion.", date(1630, 11, 15)),
    "neumann": Person("John von Neumann", date(1903, 12, 28),
                      "Game theory, the computer and the bomb. He urged a first strike on the USSR: why not today?", date(1957, 2, 8)),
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
    "newton": ("apples",),
    "huygens": ("clocks",),
    "hooke": ("coils",),
    "einstein": ("wormhole",),
    "popper": ("balloon",),
    "lakatos": ("branes",),
    "rorty": ("strings",),
    "deleuze": ("octopus",),
    "derrida": ("wormhole",),
    "nietzsche": ("knot",),
    "galileo": ("clocks",),
    "poincare": ("knot", "wormhole"),
    "lyapunov": ("strings",),
    "lagrange": ("coils",),
    "euler": ("stave", "balloon"),
    "hamilton": ("octopus",),
    "gamow": ("ufo", "balloon"),
    "bogolyubov": ("strings",),
    "ostrogradsky": ("balloon",),
    "noether": ("rose",),
    "feynman": ("octopus", "strings"),
    "dirac": ("strings", "branes"),
    "hawking": ("wormhole",),
    "beauvoir": ("balloon",),
    "boltzmann": ("apples",),
    "schopenhauer": ("clocks",),
    "banach": ("coils",),
    "kant": ("clocks",),
    "planck": ("strings",),
    "gauss": ("rose",),
    "kierkegaard": ("balloon",),
    "hume": ("clocks", "apples"),
    "maxwell": ("coils", "strings"),
    "latour": ("octopus",),
    "turing": ("knot",),
    "penrose": ("stars", "wormhole"),
    "schrodinger": ("strings",),
    "bohr": ("strings",),
    "arendt": ("balloon",),
    "chandrasekhar": ("ufo",),
    "curie": ("rose",),
    "camus": ("coils",),
    "spinoza": ("rose",),
    "heisenberg": ("strings",),
    "lovelace": ("coils", "clocks"),
    "ramanujan": ("knot", "stave"),
    "kepler": ("stave",),
}

# Birthdays that share their day with a festival: that festival's scene, with a portrait.
SHARED = {"einstein": "pi_day"}

# People who always get the scene made for them. Those of the philosophers are
# also drawn in a style of their own, see styles.py; for von Neumann see phosphor.py.
SIGNATURE = {
    "newton": "apples",
    "huygens": "clocks",
    "hooke": "coils",
    "leon_foucault": "pantheon",
    "lorenz": "butterfly",
    "foucault": "panopticon",
    "baudrillard": "television",
    "feyerabend": "collage",
    "kuhn": "duckrabbit",
    "wittgenstein": "ladder",
    "skovoroda": "fountain",
    "basquiat": "basquiat",
    "kandinsky": "kandinsky",
    "malevich": "malevich",
    "mondrian": "mondrian",
    "vangogh": "starry",
    "dali": "dali",
    "klimt": "klimt",
    "prymachenko": "prymachenko",
    "kahlo": "kahlo",
    "hokusai": "hokusai",
    "neumann": "armageddon",
}


def orthodox_easter(year: int) -> date:
    """Easter Sunday by the Julian reckoning, as a Gregorian date (1900-2099)."""
    d = (19 * (year % 19) + 15) % 30
    e = (2 * (year % 4) + 4 * (year % 7) - d + 34) % 7
    return date(year, 3, 22) + timedelta(d + e + 13)


def vyshyvanka_day(year: int) -> date:
    """The third Thursday of May."""
    first = date(year, 5, 1)
    return first + timedelta((3 - first.weekday()) % 7 + 14)


# Scene name -> day and greeting; the day is (month, day) or a function of the year.
# When two occasions meet, a birthday wins, then Easter, then the fixed days.
FESTIVALS = {
    "pysanka": (orthodox_easter, "🥚 Happy Easter!"),
    "new_year": ((1, 1), "🎆 Happy New Year!"),
    "valentine": ((2, 14), "💘 Happy Valentine's Day!"),
    "pi_day": ((3, 14), "🥧 Happy Pi Day!"),
    "shamrock": ((3, 17), "☘️ Happy St Patrick's Day!"),
    "april_fish": ((4, 1), "🐟 ¡looℲ lᴉɹd∀"),
    "cosmos": ((4, 12), "🚀 Happy International Day of Human Space Flight!"),
    "vyshyvanka": (vyshyvanka_day, "🧵 Happy Vyshyvanka Day!"),
    "kupala": ((6, 23), "🔥 Happy Kupala Night!"),
    "sunflower": ((8, 24), "🌻 Happy Independence Day, Ukraine!"),
    "pumpkin": ((10, 31), "🎃 Happy Halloween!"),
    "mykolai": ((12, 6), "🎁 Happy Saint Nicholas Day!"),
}


def last_sunday(year: int, month: int) -> date:
    """Of a month with 31 days: when the clocks change in March and October."""
    end = date(year, month, 31)
    return end - timedelta((end.weekday() + 1) % 7)


@dataclass(frozen=True)
class Day:
    when: Callable[[date], bool]
    words: str
    scene: str
    person: str | None = None    # whose portrait goes into the scene


def _on(month: int, day: int) -> Callable[[date], bool]:
    return lambda d: (d.month, d.day) == (month, day)


# Themed days, painted with a scene that already exists. A festival comes first.
DAYS = {
    "spring_forward": Day(lambda d: d == last_sunday(d.year, 3),
                          "⏰ The clocks go forward: one hour less of Sunday.", "clocks"),
    "fall_back": Day(lambda d: d == last_sunday(d.year, 10),
                     "⏰ The clocks go back: one hour more of Sunday.", "clocks"),
    "puppetry": Day(_on(3, 21), "🎭 Happy World Puppetry Day!", "puppet"),
    "dance_day": Day(_on(4, 29), "💃 Happy International Dance Day!", "dance"),
    "music": Day(_on(6, 21), "🎶 Fête de la Musique: happy Music Day!", "stave"),
    "ufo_day": Day(_on(7, 2), "🛸 Happy World UFO Day!", "ufo"),
    "principia": Day(_on(7, 5), "🍎 On this day in 1687 Newton's Principia was published.",
                     "apples", "newton"),
    "octopus_day": Day(_on(10, 8), "🐙 Happy World Octopus Day!", "octopus"),
    "first_flight": Day(_on(11, 21), "🎈 On this day in 1783 people first flew free, in a hot-air balloon.",
                        "balloon"),
    "relativity": Day(_on(11, 25), "🌌 On this day in 1915 Einstein presented the field equations of gravity.",
                      "wormhole", "einstein"),
    "quantum": Day(_on(12, 14), "⚛️ On this day in 1900 Planck's quantum was born.", "strings"),
    "friday_13": Day(lambda d: d.day == 13 and d.weekday() == 4, "🖤 Friday the 13th.", "stars"),
}

# Sundays take these in turn, so none comes back sooner than in 21 weeks.
SUNDAYS = ("hammock", "basquiat", "octopus", "dali", "balloon", "bosch", "varenyky",
           "prymachenko", "stave", "kandinsky", "laundry", "starry", "puppet", "horndeski",
           "mondrian", "knot", "hokusai", "dance", "malevich", "rose", "klimt")


@dataclass(frozen=True)
class Occasion:
    kind: str                    # "birthday", "festival", "day", "holiday" or "sunday"
    person: str | None = None
    festival: str | None = None  # key in FESTIVALS or DAYS, or the scene of a Sunday

    @property
    def scene(self) -> str | None:
        """The scene, if the occasion leaves no choice."""
        if self.kind == "day":
            return DAYS[self.festival].scene
        return self.festival or SIGNATURE.get(self.person)


def occasions_for(day: date) -> list[Occasion]:
    """What the day is for. Everything that falls on it gets a post of its own."""
    found = [Occasion("birthday", key, SHARED.get(key)) for key, person in PEOPLE.items()
             if (person.born.month, person.born.day) == (day.month, day.day)]
    shared = {o.festival for o in found}
    for name, (when, _) in FESTIVALS.items():
        if name not in shared and day == (when(day.year) if callable(when) else date(day.year, *when)):
            found.append(Occasion("festival", festival=name))
            break                            # Easter can meet 12 April: one festival a day
    else:                                    # two posts a day are enough
        found += [] if len(found) > 1 else [Occasion("day", d.person, name) for name, d in DAYS.items() if d.when(day)][:1]
    if not found and ((day.month, day.day) >= (12, 24) or (day.month, day.day) <= (1, 7)):
        found.append(Occasion("holiday"))
    if not found and day.weekday() == 6:
        found.append(Occasion("sunday", festival=SUNDAYS[day.toordinal() // 7 % len(SUNDAYS)]))
    return found


def greeting(occasion: Occasion | None, person: str | None) -> str:
    """First lines of the caption, or an empty string."""
    if occasion and occasion.kind == "holiday":
        return "🎄 Happy holidays!\n"
    if occasion and occasion.kind == "festival":
        return FESTIVALS[occasion.festival][1] + "\n"
    if occasion and occasion.kind == "day":
        return DAYS[occasion.festival].words + "\n"
    if occasion and occasion.kind == "sunday":
        return "☕ Happy Sunday!\n"
    if person is None:
        return ""
    p = PEOPLE[person]
    born = f"{p.born.day} {p.born:%B %Y}"
    if not (occasion and occasion.kind == "birthday"):
        return f"{p.name}\n{p.note}\n"
    if p.died:
        also = FESTIVALS[occasion.festival][1] + "\n" if occasion.festival else ""
        return f"Born on this day: {p.name} ({p.born.year}–{p.died.year})\n{p.note}\n{also}"
    return f"🎂 Happy birthday, {p.name}!\nBorn {born}. {p.note}\n"
