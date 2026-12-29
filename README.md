# Random pendulums

A bot that posts a random pendulum or elastic-network animation to
[@Rndom_pendulums](https://t.me/Rndom_pendulums) every day.
Inspired by [robolamp/3_body_problem_bot](https://github.com/robolamp/3_body_problem_bot).

Each post randomly selects one scene family:

- 15% classic chain pendulums, including hubs, bridges and moving pivots.
- 15% random elastic nets: scattered masses, half of the time around a hole, on
  two moving supports and a fixed one, in a horizontal plane.
- 23.3% elastic rings moving in a horizontal plane, in one of six shapes: circle, star,
  wheel, double ring, figure eight, three linked rings.
- 23.3% suspended spring meshes: ~100 random nodes with a regular grid inside
  (drawn in its own colour), hung from 4 supports on top, some of them moving.
- 23.3% trampolines on pendulums: 10–14 chains around a circle hold a
  prestressed spring membrane with random masses inside; 2–3 supports move.
  The older ring of spring-coupled pendulums is still available with
  `--scene pendulum_ring`.

Sizes, masses, stiffness, initial motion and drives are sampled fresh.
The family is chosen once per run, including retries. Draws are independent,
so consecutive posts can use the same family; these are long-run weights,
not a fixed weekly schedule.

They are drawn in ink on white paper (`paper_look.py`): springs are zigzags, red when
stretched and blue when compressed, and every mass leaves a pencil line that never
fades. Fixed supports are hatched, moving ones are crossed circles. The title with the
sampled sizes stands above the drawing. `--look classic` brings back the plot with axes
and a legend; it also takes over by itself if the paper drawing fails.

## Birthdays and holidays

On some days a hand-painted scene is posted as well, before the random one (`occasions.py`):

- Birthdays of 185 people: scientists and mathematicians, philosophers and artists. A
  painted portrait inside one of 13 elastic scenes (`strings`, `knot`, `stars`, `ufo`,
  `octopus`, `wormhole`, `branes`, `rose`, `balloon`, `stave`, `clocks`, `coils`,
  `apples`), or in a scene made for that person alone.
- Twelve festivals, each with a scene of its own (second table).
- Thirteen themed days that borrow a scene (third table). Two of them belong to
  Byung-Chul Han, whose day of birth is not public.
- Every Sunday with nothing else on it, without a portrait. 21 scenes take turns; six
  exist only for Sundays: `hammock`, `varenyky`, `laundry`, `puppet`, `bosch` and `horndeski`.
- 24 December to 7 January: `fir`, `lights`, `koliada`, `globe` and `jumper` take turns.

| Date | Person | Date | Person |
| --- | --- | --- | --- |
| 5 Jan | Umberto Eco | 1 Jul | Gottfried Wilhelm Leibniz |
| 8 Jan | Stephen Hawking | 3 Jul | Franz Kafka |
| 9 Jan | Simone de Beauvoir | 5 Jul | Gerard 't Hooft |
| 12 Jan | Maria Prymachenko | 6 Jul | Frida Kahlo |
| 12 Jan | Emmanuel Levinas | 9 Jul | John Archibald Wheeler |
| 13 Jan | Paul Feyerabend | 9 Jul | Pyotr Kapitza |
| 18 Jan | Yoichiro Nambu | 10 Jul | Nikola Tesla |
| 18 Jan | Gilles Deleuze | 14 Jul | Gustav Klimt |
| 22 Jan | Lev Landau | 15 Jul | Jacques Derrida |
| 23 Jan | Hideki Yukawa | 15 Jul | Jocelyn Bell Burnell |
| 23 Jan | David Hilbert | 15 Jul | Walter Benjamin |
| 25 Jan | Joseph-Louis Lagrange | 18 Jul | Robert Hooke |
| 29 Jan | Abdus Salam | 18 Jul | Thomas Kuhn |
| 2 Feb | Ivan Puluj | 21 Jul | Marshall McLuhan |
| 2 Feb | James Joyce | 22 Jul | Alexander Calder |
| 3 Feb | Simone Weil | 27 Jul | Jean Baudrillard |
| 9 Feb | Brian Greene | 28 Jul | Karl Popper |
| 15 Feb | Galileo Galilei | 28 Jul | John Stewart Bell |
| 19 Feb | David Gross | 28 Jul | Marcel Duchamp |
| 20 Feb | Ludwig Boltzmann | 30 Jul | Andrew Strominger |
| 21 Feb | Yevhen Lifshitz | 1 Aug | Cumrun Vafa |
| 22 Feb | Arthur Schopenhauer | 1 Aug | Georges Charpak |
| 23 Feb | Kazymyr Malevych | 3 Aug | Mark Kac |
| 3 Mar | Georg Cantor | 3 Aug | George Francis FitzGerald |
| 4 Mar | George Gamow | 4 Aug | William Rowan Hamilton |
| 4 Mar | Jules Antoine Lissajous | 4 Aug | Giorgio Parisi |
| 7 Mar | Piet Mondrian | 5 Aug | Niels Henrik Abel |
| 14 Mar | Albert Einstein | 8 Aug | Paul Dirac |
| 14 Mar | Maurice Merleau-Ponty | 8 Aug | Roger Penrose |
| 21 Mar | Joseph Fourier | 21 Aug | Mykola Bogolyubov |
| 21 Mar | Slavoj Žižek | 21 Aug | Augustin-Louis Cauchy |
| 22 Mar | Yayoi Kusama | 26 Aug | Edward Witten |
| 23 Mar | Emmy Noether | 27 Aug | Georg Wilhelm Friedrich Hegel |
| 23 Mar | Pierre-Simon Laplace | 6 Sep | Donna Haraway |
| 26 Mar | Paul Erdős | 7 Sep | Gabriele Veneziano |
| 28 Mar | Alexander Grothendieck | 10 Sep | Juan Maldacena |
| 30 Mar | Stefan Banach | 11 Sep | Theodor W. Adorno |
| 30 Mar | Vincent van Gogh | 15 Sep | Murray Gell-Mann |
| 31 Mar | René Descartes | 17 Sep | Bernhard Riemann |
| 1 Apr | Bernard Stiegler | 18 Sep | Léon Foucault |
| 8 Apr | Edmund Husserl | 22 Sep | Nathan Seiberg |
| 9 Apr | Élie Cartan | 22 Sep | Michael Faraday |
| 13 Apr | Stanisław Ulam | 24 Sep | Mykhailo Ostrohradsky |
| 13 Apr | Jacques Lacan | 26 Sep | Martin Heidegger |
| 13 Apr | Samuel Beckett | 27 Sep | Alexander Polyakov |
| 14 Apr | Christiaan Huygens | 29 Sep | Enrico Fermi |
| 15 Apr | Leonhard Euler | 2 Oct | Gilbert Simondon |
| 22 Apr | Immanuel Kant | 3 Oct | Steve Reich |
| 22 Apr | Michael Atiyah | 4 Oct | Richard Rorty |
| 23 Apr | Max Planck | 7 Oct | Niels Bohr |
| 25 Apr | Wolfgang Pauli | 14 Oct | Hannah Arendt |
| 25 Apr | Felix Klein | 14 Oct | Mary Tsingou |
| 26 Apr | Ludwig Wittgenstein | 15 Oct | Michel Foucault |
| 28 Apr | Kurt Gödel | 15 Oct | Friedrich Nietzsche |
| 28 Apr | Heorhii Voronyi | 16 Oct | Oscar Wilde |
| 29 Apr | Henri Poincaré | 18 Oct | Henri Bergson |
| 30 Apr | Carl Friedrich Gauss | 19 Oct | Subrahmanyan Chandrasekhar |
| 30 Apr | Félix Guattari | 25 Oct | Évariste Galois |
| 30 Apr | Claude Shannon | 28 Oct | Francis Bacon |
| 3 May | Steven Weinberg | 30 Oct | William Thurston |
| 5 May | Søren Kierkegaard | 31 Oct | Katsushika Hokusai |
| 6 May | Sigmund Freud | 7 Nov | Marie Skłodowska-Curie |
| 7 May | David Hume | 7 Nov | Albert Camus |
| 10 May | Ernst Ising | 8 Nov | Gottlob Frege |
| 11 May | Richard Feynman | 8 Nov | Bram Stoker |
| 11 May | Salvador Dalí | 9 Nov | Imre Lakatos |
| 12 May | Maryam Mirzakhani | 9 Nov | Hermann Weyl |
| 15 May | Arthur Winfree | 11 Nov | Hugh Everett III |
| 16 May | Joseph Polchinski | 12 Nov | Roland Barthes |
| 18 May | Bertrand Russell | 20 Nov | Benoit Mandelbrot |
| 22 May | Michael Green | 21 Nov | René Magritte |
| 22 May | Jean Tinguely | 22 Nov | John Schwarz |
| 23 May | Edward Lorenz | 24 Nov | Baruch Spinoza |
| 28 May | Marian Smoluchowski | 27 Nov | Lars Onsager |
| 28 May | György Ligeti | 30 Nov | Jonathan Swift |
| 29 May | Peter Higgs | 2 Dec | Maryna Viazovska |
| 30 May | Oleksandr Archipenko | 3 Dec | Hryhorii Skovoroda |
| 31 May | Chien-Shiung Wu | 5 Dec | Werner Heisenberg |
| 1 Jun | Kip Thorne | 10 Dec | Ada Lovelace |
| 6 Jun | Aleksandr Lyapunov | 10 Dec | Carl Gustav Jacob Jacobi |
| 8 Jun | Kenneth Wilson | 13 Dec | Philip Anderson |
| 13 Jun | James Clerk Maxwell | 15 Dec | Freeman Dyson |
| 13 Jun | John Forbes Nash Jr. | 16 Dec | Wassily Kandinsky |
| 16 Jun | Leonard Susskind | 17 Dec | Sophus Lie |
| 17 Jun | Maurits Cornelis Escher | 19 Dec | Mitchell Feigenbaum |
| 18 Jun | Jürgen Habermas | 22 Dec | Srinivasa Ramanujan |
| 19 Jun | Blaise Pascal | 22 Dec | Jean-Michel Basquiat |
| 21 Jun | Jean-Paul Sartre | 25 Dec | Isaac Newton |
| 22 Jun | Hermann Minkowski | 26 Dec | John Horton Conway |
| 22 Jun | Bruno Latour | 27 Dec | Johannes Kepler |
| 23 Jun | Alan Turing | 28 Dec | John von Neumann |
| 28 Jun | Maria Goeppert Mayer | 28 Dec | Guy Debord |

People born on the same day get a post each, and so does a festival that falls on a
birthday. Newton and Hooke are listed by the calendar then used in England, Leibniz
by ours. No portrait of Hooke survives, so his follows written descriptions.

| Date | Festival | Scene |
| --- | --- | --- |
| 1 Jan | New Year | `new_year` |
| 14 Feb | Valentine's Day | `valentine` |
| 14 Mar | Pi Day | `pi_day` |
| 17 Mar | St Patrick's Day | `shamrock` |
| 1 Apr | April Fools' Day, upside down | `april_fish` |
| 12 Apr | Day of Human Space Flight | `cosmos` |
| Orthodox Easter (moves) | Easter | `pysanka` |
| Third Thursday of May | Vyshyvanka Day, in cross-stitch | `vyshyvanka` |
| 23 Jun | Kupala Night | `kupala` |
| 24 Aug | Independence Day of Ukraine | `sunflower` |
| 31 Oct | Halloween | `pumpkin` |
| 6 Dec | Saint Nicholas Day | `mykolai` |

When Easter meets another festival, Easter wins.

| Date | Themed day | Scene |
| --- | --- | --- |
| Friday, 13 to 19 March | World Sleep Day | `hammock` with Byung-Chul Han |
| Last Sunday of March | The clocks go forward | `clocks` |
| Last Sunday of October | The clocks go back | `clocks` with Byung-Chul Han |
| 29 Apr | International Dance Day | `dance` |
| 21 Jun | Fête de la Musique | `stave` |
| 2 Jul | World UFO Day | `ufo` |
| 5 Jul | Newton's Principia, 1687 | `apples` with Newton |
| 17 Feb | Cat Day in much of Europe | `kittens`, drawn |
| 8 Aug | International Cat Day, next to two birthdays | `cats`, from photographs |
| 8 Oct | World Octopus Day | `octopus` |
| 21 Nov | First free balloon flight with people, 1783 | `balloon` |
| 25 Nov | Einstein's field equations, 1915 | `wormhole` with Einstein |
| 14 Dec | Planck's quantum, 1900 | `strings` |
| Any Friday the 13th | | `stars` |

A festival takes the place of a themed day; a birthday on one gets a post of its own.

Of the philosophers of antiquity only Marcus Aurelius has a known birthday, 26 April. The
others get a day that suits them, each year, even next to a festival:

| Date | Philosopher | Why then |
| --- | --- | --- |
| 11 Feb | Hypatia | Day of Women and Girls in Science |
| 20 Mar | Epicurus | Day of Happiness; his friends feasted on every 20th |
| 22 Mar | Heraclitus | World Water Day: the same river twice |
| 4 Apr | Diogenes | World Stray Animals Day: the philosopher called a dog |
| First Sunday of May | Democritus | World Laughter Day |
| 20 May | Socrates | About the 6th of Thargelion, his birthday by tradition |
| 21 May | Plato | The day after, the 7th of Thargelion |
| 23 May | Zeno of Elea | World Turtle Day |
| 28 May | Thales | The eclipse of 585 BC |
| 22 Jul | Archimedes | Pi Approximation Day, 22/7 |
| 1 Oct | Pythagoras | World Vegetarian Day |
| 4 Oct | Aristotle | World Animal Day |
| 17 Dec | Seneca | Saturnalia |

Birthday scenes are drawn at random from the day's family. Half of the
time a birthday scene is taken from the person's own subject instead (`THEMES` in
`occasions.py`): a wormhole for Susskind, D-branes for Polchinski, a knot for
Witten. Some people always get the scene made for them (`SIGNATURE`): Newton
`apples`, Huygens `clocks`, Hooke `coils`, Léon Foucault `pantheon` with his
pendulum, Lorenz `butterfly` with two tracks on his attractor that start 0.001
apart, and four philosophers in a style of their own (`styles.py`): Foucault
`panopticon` under a searchlight, Feyerabend `collage`,
Kuhn `duckrabbit` with a change of paradigm halfway, Wittgenstein `ladder` as a
blueprint. Skovoroda has a `fountain` that fills vessels of every size.

The winter holidays have scenes of their own (`festive/`), all built on crowds of pendulums:

| Scene | What happens |
| --- | --- |
| `fir` | Seven cats jump on the fir tree one after another, until it throws them off; a printed kitchen towel |
| `lights` | A cat and a dog pull at a tangled string of lights and blow the fuse; lamps in a peg board |
| `koliada` | Carol singers with the goat, Death and the Devil dance round the star; Carpathian painting on glass |
| `globe` | A child shakes a snow globe, and a whole town flies about; linocut |
| `jumper` | The reindeer on a knitted jumper break out of their rows and go back before anybody sees |
| `new_year` | The hands of the clock are a double pendulum, so midnight comes again and again; a poster of 1910 |

Artists are not painted with the common brush. `artists.py` gives each a technique,
springs, pendulums and faces of their own:

| Scene | Manner |
| --- | --- |
| `bosch` | Dark glazes, cracked varnish, a tree-man and creatures made of the wrong parts |
| `hokusai` | Woodblock print: flat Prussian blue, keylines, claws of foam |
| `starry` | Van Gogh: short thick strokes that follow the vortices |
| `klimt` | Gold leaf, mosaics and one softly modelled face |
| `kandinsky` | Ruled lines, exact circles with haloes, transparent planes |
| `mondrian` | Black bars that act as springs, three colours, a rectangular portrait |
| `malevich` | Matte planes adrift in white, a faceless peasant |
| `dali` | Smooth oil, a long horizon, soft clocks |
| `kahlo` | A wall of leaves and a heart on arteries |
| `prymachenko` | Gouache beasts covered with ornament |
| `basquiat` | Oil stick over torn blocks of acrylic, crossed-out formulas |
| `horndeski` | Swirling landscape, poured enamel, a frame with a score and a Lagrangian |

Nine thinkers have scenes in techniques of their own too (`thinkers.py`, `phosphor.py`, `hyperreal.py`):

| Scene | Person | Manner |
| --- | --- | --- |
| `life` | Conway | Pixel art: his Game of Life runs on an elastic cloth |
| `voronoi` | Voronyi | Stained glass, its panes are the cells of the moving masses |
| `fractal` | Mandelbrot | Psychedelic poster: a double pendulum picks the Julia set |
| `string_figure` | Haraway | Linocut: threads between the fingers of two hands |
| `spheres` | Viazovska | Pointillism: tightly packed balls on springs |
| `exclusion` | Pauli | Comic strip: two of him cannot share one chair |
| `armageddon` | Von Neumann | Phosphor screen of a cold war computer: his dream of a first strike on Moscow |
| `rhizome` | Guattari | Four-colour ballpoint in an exercise book: a net of desiring machines, no formulas |
| `television` | Baudrillard | Hyperrealism: his portrait moves behind the sets on the same springs, every set copies the one before |

Many more people have a file each in `own/`, named like the person: a thought, an
episode or a joke of theirs in a technique that suits it. `own/__init__.py` says how to add one.

| Scene | Idea |
| --- | --- |
| `hawking` | A party for time travellers |
| `beauvoir` | A café table |
| `levinas` | The face of the other |
| `nambu` | Broken symmetry |
| `deleuze` | The Baroque house and its folds |
| `yukawa` | Two dolls that toss a ball |
| `hilbert` | A hotel with no end of rooms |
| `lagrange` | A book of mechanics without a single figure |
| `salam` | Tiles as a net of springs: every spring belongs to a star and to a cross |
| `weil` | Gravity and grace on one balance, scratched out of black |
| `greene` | Mirror symmetry: two Calabi-Yau shapes and two strings with the same note, Art Deco |
| `galileo` | Lamps of a cathedral timed by a pulse, a page of a notebook |
| `gross` | Quarks in an elastic bag, chalk on asphalt |
| `boltzmann` | Entropy as a pinball machine with a true counter |
| `schopenhauer` | Porcupines in the cold |
| `cantor` | Middle thirds cut out of painted paper: the length shrinks, the points stay ∞ |
| `gamow` | Cover of a thriller: a kayak tunnels through a wave |
| `merleau` | Two hands that touch, printed with the skin of a finger |
| `fourier` | His face drawn by turning circles with a red-hot point; springs add up to a square wave |
| `zizek` | A shopping channel on tape: coffee without milk, coffee without cream |
| `noether` | A kaleidoscope, and a ring of kinetic and elastic energy that never opens |
| `laplace` | An astronomical clock; the demon sees the pendulum's true future and yawns |
| `erdos` | A suitcase lid with stickers: my brain is open |
| `grothendieck` | The rising sea opens a nut, watercolour |
| `banach` | One goose taken apart into five sets and put together as two, pencil on marble |
| `descartes` | A fly on Delft tiles and its two coordinates |
| `einstein` | The happiest thought: a lift without windows falls and lands on a spring, a cutaway lithograph |
| `stiegler` | A prison cell where a book bends the bars and its letters leave as birds, stencils on concrete |
| `husserl` | The world in brackets: blurred outside, only what appears inside |
| `cartan` | A cart that is a moving frame reads the curvature of its road, intarsia |
| `lacan` | A photomontage in pieces on springs and whole in the mirror; Borromean rings |
| `ulam` | A boring talk and the spiral of primes, felt pens on elastic graph paper |
| `euler` | Seven bridges of Königsberg, a walker stuck after six; an engraved map |
| `atiyah` | The index theorem as a living cantilever, a blueprint |
| `kant` | A porcelain clock: every house he passes gets the right time |
| `planck` | The ultraviolet catastrophe as a comic strip: he cuts the light to pieces, the stove purrs and the cat sleeps; after Lichtenstein |
| `klein` | A blown glass bottle whose walker comes back on the other side |
| `godel` | A sentence without a proof bites its own tail, and his glasses show him with glasses; after Basquiat |
| `poincare` | The hyperbolic plane in one disc: he and the omnibus take turns in tiles with springs for sides, after Escher |
| `gauss` | A banknote of seventeen: coins fall through a net of springs and pile up into his bell curve; steel engraving |
| `weinberg` | Bosons all alike, quick and hot, until it cools and the thick stuff makes W and Z fat, while the photon flies on; his red Camaro, painted as the hot rods of Ed Roth |
| `kierkegaard` | His dozen pseudonyms as jumping jacks with one face, every limb a double pendulum; his own string is cut, and he does not fall; Danish cut paper |
| `hume` | The self as a bundle of perceptions: a curtain of sixty bead chains makes his face, billiard balls tear it apart, and behind it there is only a dog in an armchair |
| `feynman` | One samba dancer leaves the gate, thirty take every path, one arrives; he beats the frying pan as he did in Rio; a cordel woodcut |
| `mirzakhani` | Surfaces cut into pairs of pants, which hang on the line, jump down and sew themselves together; her daughter's wax crayon |
| `polchinski` | Open strings stand with their ends on a horizon and burn the astronaut who falls in; a yarn picture of the Huichol |
| `russell` | A mobile of mobiles is hung on itself and comes down on his head; wire and painted tin after Calder |
| `green` | 496 pendulums of coloured glass in a thunderstorm, until left and right become mirror images and the discord cancels |
| `higgs` | A crowd clings to him until he can hardly move, and a boy on a bicycle rides through at full speed; Edinburgh after L. S. Lowry |
| `heisenberg` | Outside Munich, in a black hat, after Breaking Bad: the Haigerloch reactor of 1945, uranium cubes on chains, swings on a huge double pendulum and keeps taking his hat; the last one underneath is Bavarian. A playing card |
| `lovelace` | A loom made of double pendulums weaves her portrait, with a moustache by mistake; the moustache comes loose, the bug is unpicked. Figured silk |
| `jacobi` | He told everyone to invert, always invert: the Jack of hearts with four double pendulums on his corners turns over when nobody expects it, and the table with him. A playing card |
| `dyson` | The night bus of 1948: the pictures of Feynman and the formulas of Schwinger swing from the straps, every bump shakes them, and at the last one they turn out to be the same; along the road the wires are photons. After the Tōkaidō prints of Hiroshige |
| `lie` | A centipede puts on socks and shoes, half of them in the wrong order, which is not the same, and off he goes on twenty double pendulums. Norwegian rosemaling |
| `seneca` | Nero plays the lyre and every note, louder than the last, sends rings over the mosaic and sets the grapes, the mask and the lamps swinging; Seneca waits, and in the end it is Nero who falls to pieces. A Roman floor |
| `ramanujan` | Weights 1, 2, 3 and so on are hung on a spring balance: the needle stops at −1/12, and twenty-one double pendulums fall upwards. Indian lorry painting |
| `kepler` | His mother, tried as a witch, flies by his laws and sweeps equal areas with her broom; the cat and the cauldron swing below, and the wig of the judge nearly flies along. A Halloween postcard of 1910 |
| `pythagoras` | Beans out of their pods chase him along the wall while the strings of 12, 9, 8 and 6 go wild; an Etruscan fresco |
| `simondon` | An engine and his own head in parts on springs, which draw together until both run; a page of a workshop manual |
| `aristotle` | Heavy falls no faster: an elephant and a mouse hit the drums on the same beat; a photocopied post-punk poster |
| `bohr` | A cubist canvas on springs: every leap of an electron shakes its planes, and either he or the horse has the pipe |
| `arendt` | Clerks nod and stamp until the smoke of her cigarette reaches them as a question; one line and rubber stamps, after Steinberg |
| `nietzsche` | He and the abyss scream at each other, both with a moustache; after Munch's Scream |
| `bergson` | Watches race and fingers drum, but one must wait until the sugar melts; Futurism, after Balla |
| `chandrasekhar` | A white dwarf shrinks with every meal and becomes a black hole over Eddington's hat; a cosmic comic after Kirby |
| `galois` | Five roots change places while the candle burns and the equation stays; a print from Épinal |
| `thurston` | The eight geometries on a catwalk and an orange that peels into a dress; fashion sketches on pattern paper |
| `veneziano` | He rows under lamps of Murano glass, all double pendulums, and the old formula's author, Euler, looks up from the water; gold glass mosaic |
| `maldacena` | What falls about in the tin on double rods is written on its label: the deeper, the wider its stain outside; silkscreen after Warhol |
| `adorno` | Twelve tones take turns under equal hats until a red cat with a saxophone blows them off the stave and the metronomes go mad; a printed score |
| `gellmann` | Fishing for one quark, always getting two ducks more; an 8-bit game |
| `riemann` | Space is what the balls behind it make of it: double pendulums stretch a sheet of coloured cells with his face in it, and ants walk straight ahead; after Vasarely |
| `seiberg` | One portrait of two threads, electric rays or magnetic rings: when a kitten tangles one, the other is calm; thread on nails |
| `ostrogradsky` | Modern Kharkiv hangs him over the park in neon, in a track suit, by a wheel of double pendulums and a fountain that gives as much as runs over; the current goes off and comes back |
| `heidegger` | Everybody is thrown into the world, arms and legs flying, and bounces off his head; expressionist woodcut |
| `polyakov` | A sum over surfaces between two loops of string, with no hole, one, two; marbled paper |
| `fermi` | Goldfish cool the neutrons, a pile of 48 double pendulums goes critical, he counts scraps of paper, and overhead runs the chain of Fermi, Pasta, Ulam and Tsingou; after Depero |
| `thorne` | Shakes a kilim whose woven knots are masses on springs: two black holes spiral in, merge and send gravitational waves out to the tassels |
| `lyapunov` | Forty matchsticks, all double pendulums, dance alike; he who strays from his shadow catches fire and burns down; a matchbox label |
| `maxwell` | His demon sorts seventy-six balls while half of his beard freezes and half burns; three-colour projection |
| `nash` | Eighty prisoners betray each other without end until they band together in threes; Nash is the third for the last two; cut paper |
| `susskind` | Twelve things, each one closed string, unravel into a black hole, are wound round the horizon, stirred as coarse grains and given back |
| `habermas` | A crowd round one table, each beating his own time, listens until it falls into step; after Keith Haring |
| `pascal` | A court card, Heaven above and the other place below, with coins that fall for ever towards the bar between |
| `sartre` | Nausea: waiters, lamps, cups and the chestnut root begin to sway and exist; a flat Paris poster |
| `latour` | A black box: a door slams and he flies apart into springs, screws, a sheep and a train; it takes two attempts to assemble him, and one screw is left over |
| `minkowski` | Two twins, one crooked way and one beard: op art |
| `turing` | A factory of belts and arms runs a real Turing machine, the four-state busy beaver, while bugs attack; his face is lamps |
| `goeppert` | A ballroom from above: waltzing couples fill the shells up to 2, 8, 20, 28, 50, 82; Art Deco |
| `curie` | A dancer asks for a dress of radium: too dear, so she dances all the same, and whatever Marie touches glows; luminous paint |
| `camus` | Sisyphus scores; then come five of him, dozens of balls, oranges, a dog and gulls, and Camus keeps goal; an airbrushed poster of Algiers |
| `frege` | Venus swings behind the Sun and comes out under her other name, and the owl and the cock love the same lady; after Alphonse Mucha |
| `weyl` | An endless spiral where every ruler is one metre and mouse and elephant are equals, until in 1929 the scale turns into a colour; a cocoa tin |
| `lakatos` | A rabbit and a snail besiege a castle, and only the belt of shields is ever mended; an illuminated manuscript |
| `everett` | A crowd of worlds on springs swings as one picture of him, then they lose touch, and in one of them Bohr agrees; tinted home movie |
| `barthes` | The masked Author wrestles the Reader, who is busy reading; the Author is dead and turns out to be Barthes; a letterpress fight bill |
| `schwarz` | Ten years on strings to an empty house with one uninvited graviton, until 496 − 496 = 0; scratchboard |
| `spinoza` | Two spiders in ruffs fence for a fly on the one web that carries them all, and he laughs; a Dutch flower piece |
| `leibniz` | Who was first, he or Newton: two heads of one butter biscuit |
| `thooft` | The black hole that ate a cow and then the professor, and gave everything back mixed up |
| `wheeler` | One electron everywhere, and a Wheeler in every wormhole |
| `derrida` | The cat looks at him in the bath, corrects his spelling, and the letters get loose |
| `mcluhan` | One man behind nine screens, and no two media agree about him |
| `popper` | Theories are balloons, and he has got Wittgenstein's poker |
| `bell` | A pinball machine in two halves: the maximum is 2, until it tilts at 2.83 |
| `strominger` | Soft hair for a bald black hole, far too much of it |
| `vafa` | He sows theories from a flying carpet: the swampland dragons swallow most, three take root; he is drawn by the same brush as the dragons, after a Persian miniature |
| `hamilton` | Every sign he cuts into Broom Bridge hatches vermin of the scribes, and i, j, k bite each other by the tail; his wife waits; an evangelist of the Book of Kells |
| `abel` | The roots of 2nd, 3rd and 4th degree get caught under radicals, the five of the quintic break out and wreck the stamp album; the letter from Berlin comes too late |
| `dirac` | The world is one line; he fishes an electron out of the full sea, it kicks out a crowd of others, and all fall back into their holes in flashes |
| `penrose` | Kittens unroll toilet paper with his tiling from an impossible triangle until he is wrapped up too; he is cut out like the kitten; op art |
| `bogolyubov` | After Mykola Storozhenko's mosaic at the institute in Kyiv: each of the thousands of stones is an oscillator on springs that are never drawn; the wall, held at its edges like a drum, is let go once and swings freely, and things differ by how the stones are laid, so waves run through the regular rows and scatter in the irregular ones |
| `cauchy` | He buries the Academy in papers, Abel's memoir included, until the limit of four pages; he unrolls page 1 of 4; a crayon lithograph after Daumier |
| `witten` | Five string theories and the eleventh dimension each swear to be the real one, and turn out to be one print; after Warhol |
| `hegel` | Kant, Schopenhauer and Kierkegaard beat each other as his puppets, and Marx turns the whole booth upside down; then the owl flies; a penny print |
| `rorty` | The mirror of nature breaks at one tap and every piece has its own word for the same tree; Memphis design |
| `ising` | He really was a shepherd for a time: his sheep stand or hang on one thread, each a pendulum that follows its two neighbours. He puts them all right, then a single one turns over and the wave reaches him; after the Bayeux Tapestry |
| `onsager` | In two dimensions they do agree: 2640 people in a stadium turn two-sided cards, every card a pendulum with four neighbours, and as the crowd cools his face comes out of the noise, blue or in red negative; a print in two inks |
| `kapitza` | Thirty-three Cambridge dons hang asleep under their benches, he turns the crank, and the shaking alone keeps them upright, as his pendulum; with the Crocodile, carved in brick |
| `puluj` | His lamp swings on a double pendulum over a dance, and whoever comes into its beam is a skeleton, with the spoon that nobody has owned up to swallowing |
| `magritte` | It rains gentlemen in bowler hats on threads, while the apple before the face of the nearest swings aside and shows each time something else |
| `landau` | Superfluid cats: he turns on the cold, and sixty of them creep up the walls of the glass, over the rim and out; a night after Heorhii Narbut |
| `wilson` | A quilt of folk dancers in which every four become one while the camera draws back, six times over, and the picture stays the same; he did dance |
| `parisi` | His hair is nine hundred starlings, each minding its seven nearest neighbours; they fly up over Rome, dodge a falcon and come back to the wrong places; an Italian travel poster |
| `anderson` | He plays go with a cat on a board of 315 springs: a wave runs to the edges until stones lie at random, and then stays where it was made; after the scroll of frolicking animals |
| `feigenbaum` | A leaking ceiling follows the logistic map: one victim, two, four, then everybody, and the wet spots on the wallpaper grow into the diagram; a cartoon of the fifties |
| `wu` | Before a mirror that is unfair by a few parts in a hundred: the lanterns, double pendulums, slowly stop agreeing with their reflections, and so does she; a Shanghai calendar poster |
| `shannon` | He juggles on a unicycle, all typed on lined paper; noise swallows him and the check brings him back, twice |
| `bell_burnell` | Little green men live on the lines of her chart recorder, strings of springs, and every 1.337 seconds they are thrown off |
| `smoluchowski` | He rides a grain of pollen which three hundred molecules hit from all sides, with passengers on double pendulums; a poster of the Secession |
| `tinguely` | His machine of sixteen wheels shakes harder and harder, flies apart and is put together again; ink, blots and crayon |
| `freud` | Under the floor of his room a hundred things that want to come up knock at the hatch, and at last sit down politely; hatched like Edward Gorey |
| `lifshitz` | The universe near its beginning, long one way and flat the other in turns, as a chaotic billiard; it is a box of flowers and birds painted as at Petrykivka, and he goes on writing |
| `eco` | He joins the cards on his board with red thread, every thread a spring, until all that is known hangs in one tight knot, and he lets go; an Italian black comic |
| `lissajous` | Fifty skaters follow the curve that his two tuning forks draw on the ice with light; it is all very elegant until the ratio changes; a fashion plate of the Second Empire |
| `kusama` | Dots jump from the pumpkins to the walls, the tentacles and her own face, until nothing else is left |
| `winfree` | Hundreds of frogs, each a clock that hurries its neighbours, croak in spiral waves round his canoe; a poster of a national park |
| `ligeti` | His hundred metronomes run down one after another, and the last is waited for by everybody; op art after Vasarely |
| `archipenko` | His Archipentura: fifty-four strips turn over in a wave, and the dancer becomes a portrait of himself |
| `escher` | Three gravities in one house: lamps, bottles and cats hang each to a floor of its own, and now and then down is somewhere else; a wood engraving |
| `kafka` | Clerks throw his file from desk to desk, and he, small, climbs after it from floor to floor; in the manner of his own ink drawings |
| `tesla` | His pocket oscillator finds the note of Manhattan: the skyscrapers sway like reeds, and a hundred and fifty pigeons take off; after Winsor McCay |
| `benjamin` | He is the angel of history: the storm bends his feathers, double pendulums, and the heap of wreckage before him grows; an oil transfer after Klee |
| `calder` | His wire circus lives on a mobile of rigid rods, and every acrobat he sends up upsets the whole tree |
| `duchamp` | Figures of wooden slats come down the staircase on limbs that are double pendulums, and leave their moments in the air, while he plays chess below |
| `charpak` | The wire chamber is a lyre: Zeus throws the particles, every wire that is crossed rings with its overtones, and he plays with his eyes shut; a black-figure vase |
| `kac` | Two different drums with the very same notes, their skins computed, and Hutsuls who jump on them; he listens and cannot tell which is which; Kosiv tiles |
| `faraday` | He throws a coal-scuttle, a poker and everything else at the magnet that swings over the children, five hundred compass needles follow, and then he switches off the current; cut paper |
| `reich` | Pendulum Music for twenty-one microphones: each howls as it passes its loudspeaker, and the rings run along the lines of which his portrait is made |
| `tsingou` | Her chain of anharmonic springs is a horo, four rows of sixteen dancers: they lose the first wave completely, and near the end they are all in it again; a fabric of the fifties |
| `debord` | His face is printed on a map of Paris and cut up; the pieces drift on springs along red arrows, and drifters jump from one to the next |
| `wilde` | He comes to a ball as Lord Goring in the third act of An Ideal Husband, in a silk hat, white gloves and an Inverness cape of springs, and ladies on two floors throw their fans at him, a hundred and twenty, each of nine ribs on springs; he catches one without looking; after Beardsley and the Yellow Book |
| `joyce` | The spider dance he danced when he had drunk enough, on limbs that are double pendulums; one door of Georgian Dublin after another opens, and everybody in it is dancing too |
| `beckett` | Three benches of men in bowler hats swing their legs, which fall into step out of boredom; somebody comes, everything stops, and it is a leaf; pencil after Giacometti |
| `swift` | Eighty Lilliputians hold him down, each by a rope that pulls only when taut, and he is about to sneeze; an engraved map coloured by hand |
| `stoker` | He writes, and his shadow does something else: it grows claws, drinks from his glass and calls the bats, seventy-two pendulums under the ceiling; a tinted silent film |
| `bacon` | Three self-portraits whose wet paint is dragged about by sixty double pendulums, under bare bulbs that swing as well; a triptych in orange |
| `fitzgerald` | Students pull him by a rope of springs in Lilienthal's wings, he does not leave the ground, and the faster they run the thinner Trinity College, its trees and the crowd become; a magic lantern slide |

Bosch's birthday is unknown, and Horndeski's is not confirmed well enough, so these
two only appear on Sundays.

The day is taken in UTC. Preview any day, or any portrait, without
posting:

```bash
python generate_pendulum_simulation.py --date 2027-06-16 --no-post -V -o susskind.mp4
python generate_pendulum_simulation.py --person vafa --scene ufo --no-post -V -o vafa.mp4
```

The first command writes the day's painted scene to `susskind.mp4` and the ordinary post
to `susskind.2.mp4`. `--no-occasions` ignores the calendar and leaves only the ordinary
post. Repeat old posts with the `scene=` and `seed=` from their caption.
Painted videos are 1080 x 1080 and need ffmpeg.

If someone in the list passes away, fill in `died` in `occasions.py`: the
greeting becomes "Born on this day", without the party hat, cake and pentagrams.

## Run locally

```bash
pip install -r requirements.txt
brew install ffmpeg          # or: sudo apt-get install ffmpeg

python generate_pendulum_simulation.py --no-post -V -o test.mp4
```

That writes `test.mp4` and prints the matching post caption. Remove
`--no-post` and add `-T <token> -N @your_channel` to post it to Telegram.
`--no-post` always prevents posting, including when credentials are set
in the environment.

Use `--scene pendulum`, `ring`, `mesh`, `trampoline`, `pendulum_ring` or `net` to choose a
family explicitly; `--scene random` is the default. For example:

```bash
python generate_pendulum_simulation.py --scene mesh --seed 42 --no-post -o mesh.mp4
```

The same scene and seed reproduce the same configuration, whether the
family was selected randomly or explicitly. Historical classic seeds
remain reproducible with `--scene pendulum`. `--no-trails` leaves the pencil
lines out. `--dpi`, `--figsize`, `--no-legend` and `--energy-color` (chain links
shaded by kinetic energy) apply to `--look classic` only.

## Deploy

The repo has a GitHub Action scheduled daily at 13:50 UTC (GitHub may delay
scheduled runs). To use it:

1. Push to GitHub.
2. Create a Telegram bot with [@BotFather](https://t.me/BotFather)
   and add it as **admin** of your channel (so it can post).
3. In the repo → Settings → Secrets and variables → Actions, add:
    - `TG_TOKEN` — the bot token
    - `TG_CHANNEL` — e.g. `@your_channel`
4. Trigger a first run manually: Actions → "Daily pendulum" →
   Run workflow.

That's it. Posts arrive once a day.

## Reliability and quality

The default solver is DOP853 with adaptive error control. The video still
uses 360 frames at 24 FPS, at 1080 x 1080 pixels (2000 x 2000 in the classic look). Classic scenes retain
their sampler, trails, colours and masses. Numerical tolerances remain `rtol=1e-7`,
`atol=1e-9` in the CLI. The daily job simulates 16 seconds of physical time
and plays them in a 15-second video. `--method LSODA` (or `Radau`/`BDF`)
is available for comparisons or custom stiff configurations.

`--max-attempts` counts actual simulations; configurations rejected by
`--max-links` do not spend that budget. Sampling is bounded separately so
an impossible size limit cannot loop forever. Each integration has a
240-second default timeout on Unix. The log records the seed, accepted
sample number and solver statistics for reproducing failures.

Telegram credentials can also be supplied as `TG_TOKEN` and `TG_CHANNEL`
environment variables. Incomplete writes, connection failures and short
rate limits retry up to three times using the same completed video.
Read timeouts are not retried automatically because the post may already
have arrived. A failed upload leaves the video on disk; GitHub Actions
also retains it as an artifact for seven days.

Run the numerical and failure-recovery regression tests with:

```bash
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

or on all processors at once, as GitHub does:

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python tests/parallel.py
```

## What's in here

- `generate_pendulum_simulation.py` — main script
- `pendulum_system.py` — the simulator
- `elastic_scenes.py` — shared elastic ring, mesh, net and trampoline builders
- `occasions.py` — the calendar of birthdays and holidays
- `festive/` — the scenes for the winter holidays, each in a technique of its own
- `scenes/` — the painted scenes, motion and drawing side by side: `birthdays.py`, `winter.py`,
  `festivals.py`, `signature.py`, `sundays.py`; `techniques.py` has the motion of those drawn elsewhere,
  `formulas.py` the formulas of every person
- `painted_scenes.py` — the list of all painted scenes, their renderer and the video encoder
- `styles.py` — blueprint, collage and other whole-picture styles
- `paper_look.py` — the ordinary scenes drawn on white paper
- `artists.py` — scenes in the techniques of particular artists
- `thinkers.py` — seven thinkers in techniques made for them
- `bouncing.py` — crowds of jumping things and bent or turned drawing for the scenes in `own/`
- `oscillators.py` — swarms of double pendulums, nets of springs and elastic sheets for the scenes in `own/`
- `phosphor.py` — von Neumann's dream drawn by a beam on a phosphor screen
- `hyperreal.py` — Baudrillard and his television sets as a hyperrealist painting
- `still_life.py` — the modelled things in it: sets, microphone, cup, ashtray, ball, springs
- `assets/` — his portrait, drawn by a program stroke by stroke; a photograph was only looked at
- `portraits/` — painted portraits: people in `physicists.py`, `mathematicians.py`, `philosophers.py`
  and `painters.py`, the drawing in `head.py`, `face.py`, `hair.py`, `wear.py` and `witten.py`
- `painting.py` — brush strokes and small objects
- `elastic_previews.py` — local previews of the original three elastic examples
- `pendulum_mesh_previews.py` — local previews of a mesh hung from two pendulums
  (experimental, not posted)
- `pendulum.py` — single-chain simulator, kept as the independent reference
  for the regression tests
- `coupled_pendulums.py` — original two-chain, one-spring demo (not used by the bot)
- `tests/` — numerical, sampling, rendering and Telegram regression tests
- `.github/workflows/daily.yml` — the daily cron job
- `.github/workflows/tests.yml` — tests and a full-quality render on every push
