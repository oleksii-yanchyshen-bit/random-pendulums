"""Scenes about one person each: a thought, an episode or a joke of theirs, told in a
technique that suits it. A file is called after the key of the person in ``PEOPLE`` and has

    motion(rng)          the network, see ``scenes.base.Scene``
    ground(stage)        what never moves
    paint(sheet, stage, f, t)
    finish()             optional: a treatment of the whole picture

To add a person, write the file and put the key into ``NAMES``.
"""

from importlib import import_module

NAMES = (
    "hawking beauvoir levinas nambu deleuze yukawa hilbert lagrange salam "
    "weil greene galileo gross boltzmann schopenhauer "
    "cantor gamow merleau fourier zizek noether laplace erdos grothendieck banach descartes einstein "
    "stiegler husserl cartan lacan ulam euler atiyah kant planck klein godel poincare gauss "
    "weinberg kierkegaard hume feynman mirzakhani polchinski russell green higgs"
    " heisenberg lovelace jacobi dyson lie seneca ramanujan kepler "
    "pythagoras simondon aristotle bohr arendt nietzsche bergson chandrasekhar galois thurston"
    " veneziano maldacena adorno gellmann riemann seiberg ostrogradsky heidegger polyakov fermi "
    "thorne lyapunov maxwell nash susskind habermas pascal sartre latour minkowski turing goeppert"
    " curie camus frege weyl lakatos everett barthes schwarz spinoza"
    " leibniz thooft wheeler derrida mcluhan popper bell strominger"
    " vafa hamilton abel dirac penrose bogolyubov cauchy witten hegel "
    "rorty ising onsager "
    "kapitza puluj magritte landau wilson parisi anderson "
    "feigenbaum wu shannon bell_burnell smoluchowski tinguely freud lifshitz "
    "eco lissajous kusama winfree ligeti archipenko escher kafka tesla benjamin "
    "calder duchamp charpak kac faraday reich tsingou debord "
    "wilde joyce beckett swift stoker bacon fitzgerald"
).split()

_FILES = {name: import_module("." + name, __name__) for name in NAMES}
MOTION = {name: m.motion for name, m in _FILES.items()}
OWN = {name: (m.ground, m.paint, getattr(m, "finish", None)) for name, m in _FILES.items()}
