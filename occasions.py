"""Days on which the bot posts a painted scene before the ordinary random network.

Birthdays of physicists, mathematicians, philosophers and artists get a portrait, twelve festivals have a scene of
their own, themed days (``DAYS``) borrow a scene that suits them, and 24 December -
7 January gets a holiday scene. A Sunday with nothing else on it is a small holiday
too. The ordinary post comes out every day. To add a person: an entry here, a
look and a character in ``portraits/`` and formulas in ``scenes/formulas.py``.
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
    born: date | None            # None if the day is not public
    note: str
    died: date | None = None
    years: str = ""              # of the ancients, whose dates are lost

    @property
    def alive(self) -> bool:
        return not (self.died or self.years)


# Birth dates as given by Wikipedia, checked against Wikidata in December 2026.
# Bosch and Horndeski have scenes but no birthday here: Bosch's is not known, and
# Horndeski's has a single source.
# Wikidata has 20 May for Susskind; Wikipedia cites 16 June. Newton and Hooke are
# listed by the calendar then used in England; by ours it would be 4 January 1643
# and 28 July 1635. Leibniz and Voronyi are by ours, as Wikipedia has them.
# Guattari: sources differ between 30 March and 30 April; April was chosen.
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
    "pauli": Person("Wolfgang Pauli", date(1900, 4, 25),
                    "The exclusion principle, and the neutrino.", date(1958, 12, 15)),
    "fermi": Person("Enrico Fermi", date(1901, 9, 29),
                    "Beta decay, fermions and the first nuclear reactor.", date(1954, 11, 28)),
    "weinberg": Person("Steven Weinberg", date(1933, 5, 3),
                       "The electroweak theory, and The First Three Minutes.", date(2021, 7, 23)),
    "gellmann": Person("Murray Gell-Mann", date(1929, 9, 15),
                       "Quarks, and the eightfold way.", date(2019, 5, 24)),
    "higgs": Person("Peter Higgs", date(1929, 5, 29),
                    "The field that gives particles their mass, and its boson.", date(2024, 4, 8)),
    "ising": Person("Ernst Ising", date(1900, 5, 10),
                    "Spins in a line that never agree, and the model named after him.", date(1998, 5, 11)),
    "onsager": Person("Lars Onsager", date(1903, 11, 27),
                      "Reciprocal relations, and the exact solution of the square Ising model.", date(1976, 10, 5)),
    "kapitza": Person("Pyotr Kapitza", date(1894, 7, 9),
                      "Superfluid helium, strong magnets, and a pendulum that stands on its head.", date(1984, 4, 8)),
    "puluj": Person("Ivan Puluj", date(1845, 2, 2),
                    "Cold light, X-rays from a lamp of his own, and a share in the first whole Bible in Ukrainian.", date(1918, 1, 31)),
    "magritte": Person("René Magritte", date(1898, 11, 21),
                       "This is not a pendulum.", date(1967, 8, 15)),
    "landau": Person("Lev Landau", date(1908, 1, 22),
                     "Superfluidity, phase transitions, damping without friction; his school began in Kharkiv.", date(1968, 4, 1)),
    "wilson": Person("Kenneth Wilson", date(1936, 6, 8),
                     "The renormalization group: step back, and the picture stays the same.", date(2013, 6, 15)),
    "parisi": Person("Giorgio Parisi", date(1948, 8, 4),
                     "Order hidden in disorder, from spin glasses to flocks of starlings."),
    "anderson": Person("Philip Anderson", date(1923, 12, 13),
                       "More is different; and in a disordered world waves stand still.", date(2020, 3, 29)),
    "feigenbaum": Person("Mitchell Feigenbaum", date(1944, 12, 19),
                         "All roads into chaos split in two at the same rate.", date(2019, 6, 30)),
    "wu": Person("Chien-Shiung Wu", date(1912, 5, 31),
                 "Her experiment showed that nature tells left from right.", date(1997, 2, 16)),
    "shannon": Person("Claude Shannon", date(1916, 4, 30),
                      "A mathematical theory of communication, on a unicycle.", date(2001, 2, 24)),
    "bell_burnell": Person("Jocelyn Bell Burnell", date(1943, 7, 15),
                           "She noticed a bit of scruff on the chart, and it was a pulsar."),
    "smoluchowski": Person("Marian Smoluchowski", date(1872, 5, 28),
                           "Why a grain in water never rests; he taught in Lviv.", date(1917, 9, 5)),
    "tinguely": Person("Jean Tinguely", date(1925, 5, 22),
                       "Useless machines with great devotion, some of which destroyed themselves.", date(1991, 8, 30)),
    "freud": Person("Sigmund Freud", date(1856, 5, 6),
                    "Something is always knocking from below.", date(1939, 9, 23)),
    "lifshitz": Person("Yevhen Lifshitz", date(1915, 2, 21),
                       "The Course with Landau, forces between bodies, and a chaotic beginning of the world. Born in Kharkiv.", date(1985, 10, 29)),
    "thooft": Person("Gerard 't Hooft", date(1946, 7, 5),
                     "Renormalization of gauge theories, and the holographic principle."),
    "wheeler": Person("John Archibald Wheeler", date(1911, 7, 9),
                      "He made the words black hole and wormhole famous.", date(2008, 4, 13)),
    "bell": Person("John Stewart Bell", date(1928, 7, 28),
                   "The inequality that quantum mechanics breaks.", date(1990, 10, 1)),
    "everett": Person("Hugh Everett III", date(1930, 11, 11),
                      "The many worlds of quantum mechanics.", date(1982, 7, 19)),
    "salam": Person("Abdus Salam", date(1926, 1, 29),
                    "The electroweak theory, and a centre for physicists of all countries in Trieste.", date(1996, 11, 21)),
    "yukawa": Person("Hideki Yukawa", date(1907, 1, 23),
                     "The meson that holds the nucleus together.", date(1981, 9, 8)),
    "goeppert": Person("Maria Goeppert Mayer", date(1906, 6, 28),
                       "The shells of the atomic nucleus: waltzing couples in a ballroom.", date(1972, 2, 20)),
    "dyson": Person("Freeman Dyson", date(1923, 12, 15),
                    "He made Feynman's and Schwinger's electrodynamics one; spheres around stars.", date(2020, 2, 28)),
    "thorne": Person("Kip Thorne", date(1940, 6, 1),
                     "Gravitational waves, and wormholes one could travel through."),
    "riemann": Person("Bernhard Riemann", date(1826, 9, 17),
                      "Curved spaces of any dimension, and a hypothesis about primes.", date(1866, 7, 20)),
    "hilbert": Person("David Hilbert", date(1862, 1, 23),
                      "Twenty-three problems: we must know, we will know.", date(1943, 2, 14)),
    "cantor": Person("Georg Cantor", date(1845, 3, 3),
                     "Some infinities are larger than others.", date(1918, 1, 6)),
    "godel": Person("Kurt Gödel", date(1906, 4, 28),
                    "True statements that cannot be proved.", date(1978, 1, 14)),
    "galois": Person("Évariste Galois", date(1811, 10, 25),
                     "Groups and equations, written down by the age of twenty.", date(1832, 5, 31)),
    "neumann": Person("John von Neumann", date(1903, 12, 28),
                      "Game theory, the computer and the bomb. He urged a first strike on the USSR: why not today?", date(1957, 2, 8)),
    "voronoi": Person("Heorhii Voronyi", date(1868, 4, 28),
                      "The cells that divide a plane between points; born in Zhuravka, Ukraine.", date(1908, 11, 20)),
    "viazovska": Person("Maryna Viazovska", date(1984, 12, 2),
                        "The densest packing of spheres in dimensions 8 and 24; born in Kyiv."),
    "mirzakhani": Person("Maryam Mirzakhani", date(1977, 5, 12),
                         "Geodesics and moduli spaces of curved surfaces.", date(2017, 7, 14)),
    "erdos": Person("Paul Erdős", date(1913, 3, 26),
                    "About 1500 papers, with more than 500 co-authors.", date(1996, 9, 20)),
    "mandelbrot": Person("Benoit Mandelbrot", date(1924, 11, 20),
                         "Fractals: how long is the coast of Britain?", date(2010, 10, 14)),
    "conway": Person("John Horton Conway", date(1937, 12, 26),
                     "The Game of Life, surreal numbers, knots and monsters.", date(2020, 4, 11)),
    "leibniz": Person("Gottfried Wilhelm Leibniz", date(1646, 7, 1),
                      "Calculus, binary numbers and the best of all possible worlds.", date(1716, 11, 14)),
    "fourier": Person("Joseph Fourier", date(1768, 3, 21),
                      "Heat, and any curve as a sum of waves.", date(1830, 5, 16)),
    "descartes": Person("René Descartes", date(1596, 3, 31),
                        "I think, therefore I am; and the plane gets its coordinates.", date(1650, 2, 11)),
    "hegel": Person("Georg Wilhelm Friedrich Hegel", date(1770, 8, 27),
                    "The Phenomenology of Spirit, and the movement of contradiction.", date(1831, 11, 14)),
    "sartre": Person("Jean-Paul Sartre", date(1905, 6, 21),
                     "Being and Nothingness: existence precedes essence.", date(1980, 4, 15)),
    "russell": Person("Bertrand Russell", date(1872, 5, 18),
                      "The set of all sets that do not contain themselves.", date(1970, 2, 2)),
    "frege": Person("Gottlob Frege", date(1848, 11, 8),
                    "Modern logic, and the evening star that is the morning star.", date(1925, 7, 26)),
    "husserl": Person("Edmund Husserl", date(1859, 4, 8),
                      "Phenomenology: back to the things themselves.", date(1938, 4, 27)),
    "haraway": Person("Donna Haraway", date(1944, 9, 6),
                      "A Cyborg Manifesto, and string figures for staying with the trouble."),
    "zizek": Person("Slavoj Žižek", date(1949, 3, 21),
                    "The Sublime Object of Ideology, and jokes about it."),
    "bergson": Person("Henri Bergson", date(1859, 10, 18),
                      "Time as we live it is not the time of the clock.", date(1941, 1, 4)),
    "weil": Person("Simone Weil", date(1909, 2, 3),
                   "Gravity and Grace: attention as the rarest generosity.", date(1943, 8, 24)),
    "laplace": Person("Pierre-Simon Laplace", date(1749, 3, 23),
                      "Celestial mechanics, probability and a demon that knows the future.", date(1827, 3, 5)),
    "pascal": Person("Blaise Pascal", date(1623, 6, 19),
                     "The triangle, the weight of air, and a wager on God.", date(1662, 8, 19)),
    "cauchy": Person("Augustin-Louis Cauchy", date(1789, 8, 21),
                     "He made calculus rigorous, and integrals run around poles.", date(1857, 5, 23)),
    "abel": Person("Niels Henrik Abel", date(1802, 8, 5),
                   "No formula solves the quintic; he died at twenty-six.", date(1829, 4, 6)),
    "jacobi": Person("Carl Gustav Jacob Jacobi", date(1804, 12, 10),
                     "Elliptic functions, which also describe the pendulum; invert, always invert.", date(1851, 2, 18)),
    "klein": Person("Felix Klein", date(1849, 4, 25),
                    "Geometry is the study of symmetries; and a bottle without an inside.", date(1925, 6, 22)),
    "lie": Person("Sophus Lie", date(1842, 12, 17),
                  "Continuous symmetries, and the algebras behind them.", date(1899, 2, 18)),
    "cartan": Person("Élie Cartan", date(1869, 4, 9),
                     "Moving frames, spinors and the classification of Lie algebras.", date(1951, 5, 6)),
    "weyl": Person("Hermann Weyl", date(1885, 11, 9),
                   "Gauge symmetry, and a love of beauty in mathematics.", date(1955, 12, 8)),
    "minkowski": Person("Hermann Minkowski", date(1864, 6, 22),
                        "Space by itself and time by itself become shadows of spacetime.", date(1909, 1, 12)),
    "grothendieck": Person("Alexander Grothendieck", date(1928, 3, 28),
                           "Schemes, topoi and motives: he rebuilt algebraic geometry, then walked away.", date(2014, 11, 13)),
    "nash": Person("John Forbes Nash Jr.", date(1928, 6, 13),
                   "Equilibrium in games, and embeddings of curved spaces.", date(2015, 5, 23)),
    "atiyah": Person("Michael Atiyah", date(1929, 4, 22),
                     "The index theorem, a bridge between geometry and physics.", date(2019, 1, 11)),
    "ulam": Person("Stanisław Ulam", date(1909, 4, 13),
                   "The Monte Carlo method and spirals of primes; born in Lviv.", date(1984, 5, 13)),
    "thurston": Person("William Thurston", date(1946, 10, 30),
                       "Eight geometries from which every three-dimensional space is made.", date(2012, 8, 21)),
    "stiegler": Person("Bernard Stiegler", date(1952, 4, 1),
                       "Technics and Time: a tool is memory, a poison and a remedy.", date(2020, 8, 5)),
    "heidegger": Person("Martin Heidegger", date(1889, 9, 26),
                        "Being and Time.", date(1976, 5, 26)),
    "merleau": Person("Maurice Merleau-Ponty", date(1908, 3, 14),
                      "Phenomenology of Perception: the hand that touches is touched.", date(1961, 5, 3)),
    "adorno": Person("Theodor W. Adorno", date(1903, 9, 11),
                     "Negative Dialectics, twelve tones and a grudge against jazz.", date(1969, 8, 6)),
    "simondon": Person("Gilbert Simondon", date(1924, 10, 2),
                       "Individuation, and how technical objects come to exist.", date(1989, 2, 7)),
    "lacan": Person("Jacques Lacan", date(1901, 4, 13),
                    "The unconscious is structured like a language; and Borromean knots.", date(1981, 9, 9)),
    "barthes": Person("Roland Barthes", date(1915, 11, 12),
                      "Mythologies, and the death of the author.", date(1980, 3, 26)),
    "habermas": Person("Jürgen Habermas", date(1929, 6, 18),
                       "Communicative reason and the public sphere.", date(2026, 3, 14)),
    "levinas": Person("Emmanuel Levinas", date(1906, 1, 12),
                      "Totality and Infinity: ethics begins with the face of the other.", date(1995, 12, 25)),
    "mcluhan": Person("Marshall McLuhan", date(1911, 7, 21),
                      "The medium is the message.", date(1980, 12, 31)),
    "guattari": Person("Félix Guattari", date(1930, 4, 30),
                       "Anti-Oedipus with Deleuze, desiring machines and three ecologies.", date(1992, 8, 29)),
    # Only the year of birth is public, so there is no birthday; see DAYS.
    "han": Person("Byung-Chul Han", None, "The Burnout Society, and the scent of time."),
    # Of the ancients only Marcus Aurelius has a birthday we know; the others get a day in DAYS.
    "socrates": Person("Socrates", None, "I know that I know nothing; he asked, and others wrote it down.",
                       years="c. 470–399 BC"),
    "plato": Person("Plato", None, "Forms, shadows on the wall of a cave, and the Academy.",
                    years="c. 427–348 BC"),
    "aristotle": Person("Aristotle", None, "Logic, four causes, and a careful look at every animal he could find.",
                        years="384–322 BC"),
    "heraclitus": Person("Heraclitus", None, "Everything flows; harmony is a tension, as in a bow and a lyre.",
                         years="c. 500 BC"),
    "thales": Person("Thales of Miletus", None, "All is water; and there is a reason behind an eclipse.",
                     years="c. 625–545 BC"),
    "pythagoras": Person("Pythagoras", None, "Number, harmony, and no beans.",
                         years="c. 570–495 BC"),
    "archimedes": Person("Archimedes", None, "The lever, floating bodies and 223/71 < π < 22/7.",
                         years="c. 287–212 BC"),
    "zeno": Person("Zeno of Elea", None, "Achilles never catches the tortoise.",
                   years="c. 490–430 BC"),
    "diogenes": Person("Diogenes of Sinope", None, "Lived in a jar and looked for a human being with a lamp by day.",
                       years="c. 404–323 BC"),
    "epicurus": Person("Epicurus", None, "Pleasure is a quiet garden with friends; and atoms swerve.",
                       years="341–270 BC"),
    "democritus": Person("Democritus", None, "Atoms and the void; the laughing philosopher.",
                         years="c. 460–370 BC"),
    "hypatia": Person("Hypatia of Alexandria", None, "Taught mathematics, astronomy and Plato to all who came.",
                      years="c. 360–415"),
    "seneca": Person("Seneca", None, "Life is long enough if you know how to use it.",
                     years="c. 4 BC – AD 65"),
    "aurelius": Person("Marcus Aurelius", date(121, 4, 26), "Meditations: notes to himself, from a tent.", date(180, 3, 17)),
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
    "aurelius": ("clocks",),
    "socrates": ("knot",),
    "plato": ("branes",),
    "aristotle": ("balloon",),
    "heraclitus": ("strings",),
    "thales": ("wormhole",),
    "pythagoras": ("stave",),
    "archimedes": ("balloon",),
    "zeno": ("coils",),
    "diogenes": ("ufo",),
    "epicurus": ("apples",),
    "democritus": ("apples",),
    "hypatia": ("rose",),
    "seneca": ("clocks",),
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
    "fermi": ("balloon",),
    "weinberg": ("branes",),
    "gellmann": ("stave",),
    "higgs": ("balloon",),
    "ising": ("strings",),
    "onsager": ("coils",),
    "kapitza": ("strings",),
    "puluj": ("strings",),
    "magritte": ("balloon",),
    "landau": ("strings",),
    "wilson": ("coils",),
    "parisi": ("coils",),
    "anderson": ("strings",),
    "feigenbaum": ("coils",),
    "wu": ("coils",),
    "shannon": ("knot",),
    "bell_burnell": ("strings",),
    "smoluchowski": ("coils",),
    "tinguely": ("coils",),
    "freud": ("knot",),
    "lifshitz": ("strings",),
    "thooft": ("wormhole",),
    "wheeler": ("wormhole",),
    "bell": ("coils", "strings"),
    "everett": ("branes",),
    "salam": ("strings",),
    "yukawa": ("coils",),
    "goeppert": ("rose",),
    "dyson": ("ufo", "balloon"),
    "thorne": ("wormhole",),
    "riemann": ("rose", "wormhole"),
    "hilbert": ("octopus",),
    "cantor": ("stave",),
    "godel": ("knot",),
    "galois": ("rose",),
    "mirzakhani": ("knot", "wormhole"),
    "erdos": ("octopus",),
    "leibniz": ("clocks",),
    "fourier": ("stave", "strings"),
    "descartes": ("octopus",),
    "hegel": ("knot",),
    "sartre": ("balloon",),
    "russell": ("knot",),
    "frege": ("strings",),
    "husserl": ("wormhole",),
    "zizek": ("balloon",),
    "bergson": ("clocks",),
    "weil": ("apples",),
    "laplace": ("clocks",),
    "pascal": ("balloon",),
    "cauchy": ("rose", "wormhole"),
    "abel": ("rose",),
    "jacobi": ("clocks",),
    "klein": ("knot",),
    "lie": ("rose",),
    "cartan": ("wormhole",),
    "weyl": ("strings",),
    "minkowski": ("wormhole",),
    "grothendieck": ("octopus",),
    "nash": ("octopus",),
    "atiyah": ("branes", "knot"),
    "ulam": ("ufo", "rose"),
    "thurston": ("knot", "wormhole"),
    "stiegler": ("clocks",),
    "heidegger": ("clocks",),
    "merleau": ("rose",),
    "adorno": ("stave",),
    "simondon": ("coils",),
    "lacan": ("knot",),
    "barthes": ("strings",),
    "habermas": ("octopus",),
    "levinas": ("balloon",),
    "mcluhan": ("strings", "ufo"),
}

# People with a file of their own in ``own/``; the scene is called like the person.
OWN_SCENES = (
    "hawking", "beauvoir", "levinas", "nambu", "deleuze", "yukawa", "hilbert", "lagrange", "salam",
    "weil", "greene", "galileo", "gross", "boltzmann", "schopenhauer",
    "cantor", "gamow", "merleau", "fourier", "zizek", "noether", "laplace", "erdos", "grothendieck", "banach", "descartes",
    "einstein", "stiegler", "husserl", "cartan", "lacan", "ulam", "euler", "atiyah", "kant", "planck",
    "klein", "godel", "poincare", "gauss",
    "weinberg", "kierkegaard", "hume", "feynman", "mirzakhani", "polchinski", "russell", "green", "higgs",
    "heisenberg", "lovelace", "jacobi", "dyson", "lie", "seneca", "ramanujan", "kepler",
    "pythagoras", "simondon", "aristotle", "bohr", "arendt", "nietzsche", "bergson", "chandrasekhar", "galois", "thurston",
    "veneziano", "maldacena", "adorno", "gellmann", "riemann", "seiberg", "ostrogradsky", "heidegger", "polyakov", "fermi",
    "thorne", "lyapunov", "maxwell", "nash", "susskind", "habermas", "pascal",
    "sartre", "latour", "minkowski", "turing", "goeppert",
    "curie", "camus", "frege", "weyl", "lakatos", "everett", "barthes", "schwarz", "spinoza",
    "leibniz", "thooft", "wheeler", "derrida", "mcluhan", "popper", "bell", "strominger",
    "vafa", "hamilton", "abel", "dirac", "penrose", "bogolyubov", "cauchy", "witten", "hegel",
    "rorty", "ising", "onsager",
    "kapitza", "puluj", "magritte", "landau", "wilson", "parisi", "anderson",
    "feigenbaum", "wu", "shannon", "bell_burnell", "smoluchowski", "tinguely", "freud", "lifshitz",
)

# People who always get the scene made for them. Those of the philosophers are
# also drawn in a style of their own, see styles.py, thinkers.py and hyperreal.py.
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
    "conway": "life",
    "voronoi": "voronoi",
    "mandelbrot": "fractal",
    "haraway": "string_figure",
    "viazovska": "spheres",
    "pauli": "exclusion",
    "neumann": "armageddon",
    "guattari": "rhizome",
    **{name: name for name in OWN_SCENES},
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
    always: bool = False         # comes next to a festival or two birthdays too


def _on(month: int, day: int) -> Callable[[date], bool]:
    return lambda d: (d.month, d.day) == (month, day)


# Themed days, painted with a scene that already exists. A festival comes first.
DAYS = {
    "sleep_day": Day(lambda d: d.month == 3 and 13 <= d.day <= 19 and d.weekday() == 4,
                     "😴 Happy World Sleep Day! Byung-Chul Han, who wrote The Burnout Society, approves.",
                     "hammock", "han"),
    "spring_forward": Day(lambda d: d == last_sunday(d.year, 3),
                          "⏰ The clocks go forward: one hour less of Sunday.", "clocks"),
    "fall_back": Day(lambda d: d == last_sunday(d.year, 10),
                     "⏰ The clocks go back: one hour more of Sunday. Byung-Chul Han wrote a book on lingering.",
                     "clocks", "han"),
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
    "cats": Day(_on(8, 8), "🐈 Happy International Cat Day!", "cats", always=True),
    "kittens": Day(_on(2, 17), "🐈 Happy Cat Day! Much of Europe keeps it today.", "kittens", always=True),
    # Philosophers of antiquity. These come out next to a festival too.
    "heraclitus_day": Day(_on(3, 22),
                         "💧 Happy World Water Day! Heraclitus (c. 500 BC): you cannot step twice into the same river.",
                         "strings", "heraclitus"),
    "epicurus_day": Day(_on(3, 20),
                       "🌿 Happy Day of Happiness! It falls on the 20th, the day the friends of Epicurus (341–270 BC) feasted every month.",
                       "hammock", "epicurus"),
    "hypatia_day": Day(_on(2, 11),
                      "📐 Today is the Day of Women and Girls in Science. Hypatia of Alexandria (c. 360–415) taught mathematics and astronomy.",
                      "rose", "hypatia"),
    "diogenes_day": Day(_on(4, 4),
                       "🐕 World Stray Animals Day. Diogenes (c. 404–323 BC) lived in a jar and was proud to be called a dog.",
                       "hammock", "diogenes"),
    "democritus_day": Day(lambda d: d.month == 5 and d.day <= 7 and d.weekday() == 6,
                         "😂 Happy World Laughter Day! Democritus (c. 460–370 BC): atoms, the void, and a good laugh.",
                         "apples", "democritus"),
    "socrates_day": Day(_on(5, 20),
                       "❓ The ancients kept the birthday of Socrates (c. 470–399 BC) in these days, on the 6th of Thargelion. Or did they?",
                       "knot", "socrates"),
    "plato_day": Day(_on(5, 21),
                    "🕯️ The ancients kept the birthday of Plato (c. 427–348 BC) a day after that of Socrates, on the 7th of Thargelion.",
                    "branes", "plato"),
    "zeno_day": Day(_on(5, 23),
                   "🐢 Happy World Turtle Day! Zeno of Elea (c. 490–430 BC): Achilles is still running.",
                   "coils", "zeno"),
    "thales_day": Day(_on(5, 28),
                     "🌘 On this day in 585 BC the Sun went dark over a battle. They say Thales had foretold it.",
                     "wormhole", "thales"),
    "archimedes_day": Day(_on(7, 22),
                         "🛁 Happy Pi Approximation Day! 22/7 comes from Archimedes (c. 287–212 BC).",
                         "balloon", "archimedes"),
    "pythagoras_day": Day(_on(10, 1),
                         "🥕 Happy World Vegetarian Day! For ages it was called the Pythagorean diet. Pythagoras (c. 570–495 BC) skipped beans too.",
                         "pythagoras", "pythagoras"),
    "aristotle_day": Day(_on(10, 4),
                        "🐾 Happy World Animal Day! Aristotle (384–322 BC) described hundreds of them.",
                        "aristotle", "aristotle"),
    "seneca_day": Day(_on(12, 17),
                     "🕰️ Io Saturnalia! Seneca (c. 4 BC – AD 65) wrote of these days, and of the shortness of life.",
                     "seneca", "seneca"),
}
ANCIENTS = {day.person for day in DAYS.values() if day.person and PEOPLE[day.person].years}

# From 24 December to 7 January these take turns, so none comes back sooner than in five days.
HOLIDAYS = ("fir", "lights", "jumper", "globe", "koliada")

# Sundays take these in turn, so none comes back sooner than in 21 weeks.
SUNDAYS = ("hammock", "basquiat", "octopus", "dali", "balloon", "bosch", "varenyky",
           "prymachenko", "stave", "kandinsky", "laundry", "starry", "puppet", "horndeski",
           "mondrian", "knot", "hokusai", "dance", "malevich", "rose", "klimt")


@dataclass(frozen=True)
class Occasion:
    kind: str                    # "birthday", "festival", "day", "holiday" or "sunday"
    person: str | None = None
    festival: str | None = None  # key in FESTIVALS or DAYS, or the scene of a Sunday or a holiday

    @property
    def scene(self) -> str | None:
        """The scene, if the occasion leaves no choice."""
        if self.kind == "day":
            return DAYS[self.festival].scene
        return self.festival or SIGNATURE.get(self.person)


def occasions_for(day: date) -> list[Occasion]:
    """What the day is for. Everything that falls on it gets a post of its own."""
    found = [Occasion("birthday", key) for key, person in PEOPLE.items()
             if person.born and (person.born.month, person.born.day) == (day.month, day.day)]
    for name, (when, _) in FESTIVALS.items():
        if day == (when(day.year) if callable(when) else date(day.year, *when)):
            found.append(Occasion("festival", festival=name))
            break                            # Easter can meet 12 April: one festival a day
    busy = len(found) > 1 or any(o.kind == "festival" for o in found)
    found += [Occasion("day", d.person, name) for name, d in DAYS.items()
              if d.when(day) and (not busy or d.always or d.person in ANCIENTS)][:1]
    if not found and ((day.month, day.day) >= (12, 24) or (day.month, day.day) <= (1, 7)):
        found.append(Occasion("holiday", festival=HOLIDAYS[day.toordinal() % len(HOLIDAYS)]))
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
    if not (occasion and occasion.kind == "birthday"):
        return f"{p.name}\n{p.note}\n"
    born = f"{p.born.day} {p.born:%B %Y}"
    if not p.alive:
        return f"Born on this day: {p.name} ({p.born.year}–{p.died.year})\n{p.note}\n"
    return f"🎂 Happy birthday, {p.name}!\nBorn {born}. {p.note}\n"
