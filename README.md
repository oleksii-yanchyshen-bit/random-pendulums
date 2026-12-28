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

- Birthdays of 144 people: scientists and mathematicians, philosophers and artists. A
  painted portrait inside one of 13 elastic scenes (`strings`, `knot`, `stars`, `ufo`,
  `octopus`, `wormhole`, `branes`, `rose`, `balloon`, `stave`, `clocks`, `coils`,
  `apples`), or in a scene made for that person alone.
- Twelve festivals, each with a scene of its own (second table).
- Thirteen themed days that borrow a scene (third table). Two of them belong to
  Byung-Chul Han, whose day of birth is not public.
- Every Sunday with nothing else on it, without a portrait. 21 scenes take turns; five
  exist only for Sundays: `hammock`, `varenyky`, `laundry`, `bosch` and `horndeski`.
- 24 December to 7 January: one of `tree`, `garland`, `sleigh`, `dance`, `puppet`.

| Date | Person | Date | Person |
| --- | --- | --- | --- |
| 8 Jan | Stephen Hawking | 28 Jun | Maria Goeppert Mayer |
| 9 Jan | Simone de Beauvoir | 1 Jul | Gottfried Wilhelm Leibniz |
| 12 Jan | Maria Prymachenko | 5 Jul | Gerard 't Hooft |
| 12 Jan | Emmanuel Levinas | 6 Jul | Frida Kahlo |
| 13 Jan | Paul Feyerabend | 9 Jul | John Archibald Wheeler |
| 18 Jan | Yoichiro Nambu | 14 Jul | Gustav Klimt |
| 18 Jan | Gilles Deleuze | 15 Jul | Jacques Derrida |
| 23 Jan | Hideki Yukawa | 15 Jul | Walter Benjamin |
| 23 Jan | David Hilbert | 18 Jul | Robert Hooke |
| 25 Jan | Joseph-Louis Lagrange | 18 Jul | Thomas Kuhn |
| 29 Jan | Abdus Salam | 21 Jul | Marshall McLuhan |
| 3 Feb | Simone Weil | 27 Jul | Jean Baudrillard |
| 9 Feb | Brian Greene | 28 Jul | Karl Popper |
| 15 Feb | Galileo Galilei | 28 Jul | John Stewart Bell |
| 19 Feb | David Gross | 30 Jul | Andrew Strominger |
| 20 Feb | Ludwig Boltzmann | 1 Aug | Cumrun Vafa |
| 22 Feb | Arthur Schopenhauer | 4 Aug | William Rowan Hamilton |
| 23 Feb | Kazymyr Malevych | 5 Aug | Niels Henrik Abel |
| 3 Mar | Georg Cantor | 8 Aug | Paul Dirac |
| 4 Mar | George Gamow | 8 Aug | Roger Penrose |
| 7 Mar | Piet Mondrian | 12 Aug | Erwin Schrödinger |
| 14 Mar | Albert Einstein | 21 Aug | Mykola Bogolyubov |
| 14 Mar | Maurice Merleau-Ponty | 21 Aug | Augustin-Louis Cauchy |
| 21 Mar | Joseph Fourier | 26 Aug | Edward Witten |
| 21 Mar | Slavoj Žižek | 27 Aug | Georg Wilhelm Friedrich Hegel |
| 23 Mar | Emmy Noether | 6 Sep | Donna Haraway |
| 23 Mar | Pierre-Simon Laplace | 7 Sep | Gabriele Veneziano |
| 26 Mar | Paul Erdős | 10 Sep | Juan Maldacena |
| 28 Mar | Alexander Grothendieck | 11 Sep | Theodor W. Adorno |
| 30 Mar | Stefan Banach | 15 Sep | Murray Gell-Mann |
| 30 Mar | Vincent van Gogh | 17 Sep | Bernhard Riemann |
| 31 Mar | René Descartes | 18 Sep | Léon Foucault |
| 1 Apr | Bernard Stiegler | 22 Sep | Nathan Seiberg |
| 8 Apr | Edmund Husserl | 24 Sep | Mykhailo Ostrohradsky |
| 9 Apr | Élie Cartan | 26 Sep | Martin Heidegger |
| 13 Apr | Stanisław Ulam | 27 Sep | Alexander Polyakov |
| 13 Apr | Jacques Lacan | 29 Sep | Enrico Fermi |
| 14 Apr | Christiaan Huygens | 2 Oct | Gilbert Simondon |
| 15 Apr | Leonhard Euler | 4 Oct | Richard Rorty |
| 22 Apr | Immanuel Kant | 7 Oct | Niels Bohr |
| 22 Apr | Michael Atiyah | 14 Oct | Hannah Arendt |
| 23 Apr | Max Planck | 15 Oct | Michel Foucault |
| 25 Apr | Wolfgang Pauli | 15 Oct | Friedrich Nietzsche |
| 25 Apr | Felix Klein | 18 Oct | Henri Bergson |
| 26 Apr | Ludwig Wittgenstein | 19 Oct | Subrahmanyan Chandrasekhar |
| 28 Apr | Kurt Gödel | 25 Oct | Évariste Galois |
| 28 Apr | Heorhii Voronyi | 30 Oct | William Thurston |
| 29 Apr | Henri Poincaré | 31 Oct | Katsushika Hokusai |
| 30 Apr | Carl Friedrich Gauss | 7 Nov | Marie Skłodowska-Curie |
| 30 Apr | Félix Guattari | 7 Nov | Albert Camus |
| 3 May | Steven Weinberg | 8 Nov | Gottlob Frege |
| 5 May | Søren Kierkegaard | 9 Nov | Imre Lakatos |
| 7 May | David Hume | 9 Nov | Hermann Weyl |
| 11 May | Richard Feynman | 11 Nov | Hugh Everett III |
| 11 May | Salvador Dalí | 12 Nov | Roland Barthes |
| 12 May | Maryam Mirzakhani | 20 Nov | Benoit Mandelbrot |
| 16 May | Joseph Polchinski | 22 Nov | John Schwarz |
| 18 May | Bertrand Russell | 24 Nov | Baruch Spinoza |
| 22 May | Michael Green | 2 Dec | Maryna Viazovska |
| 23 May | Edward Lorenz | 3 Dec | Hryhorii Skovoroda |
| 29 May | Peter Higgs | 5 Dec | Werner Heisenberg |
| 1 Jun | Kip Thorne | 10 Dec | Ada Lovelace |
| 6 Jun | Aleksandr Lyapunov | 10 Dec | Carl Gustav Jacob Jacobi |
| 13 Jun | James Clerk Maxwell | 15 Dec | Freeman Dyson |
| 13 Jun | John Forbes Nash Jr. | 16 Dec | Wassily Kandinsky |
| 16 Jun | Leonard Susskind | 17 Dec | Sophus Lie |
| 18 Jun | Jürgen Habermas | 22 Dec | Srinivasa Ramanujan |
| 19 Jun | Blaise Pascal | 22 Dec | Jean-Michel Basquiat |
| 21 Jun | Jean-Paul Sartre | 25 Dec | Isaac Newton |
| 22 Jun | Bruno Latour | 26 Dec | John Horton Conway |
| 22 Jun | Hermann Minkowski | 27 Dec | Johannes Kepler |
| 23 Jun | Alan Turing | 28 Dec | John von Neumann |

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
| 8 Oct | World Octopus Day | `octopus` |
| 21 Nov | First free balloon flight with people, 1783 | `balloon` |
| 25 Nov | Einstein's field equations, 1915 | `wormhole` with Einstein |
| 14 Dec | Planck's quantum, 1900 | `strings` |
| Any Friday the 13th | | `stars` |

A festival takes the place of a themed day; a birthday on one gets a post of its own.

Birthday and winter scenes are drawn at random from the day's family. Half of the
time a birthday scene is taken from the person's own subject instead (`THEMES` in
`occasions.py`): a wormhole for Susskind, D-branes for Polchinski, a knot for
Witten. Some people always get the scene made for them (`SIGNATURE`): Newton
`apples`, Huygens `clocks`, Hooke `coils`, Léon Foucault `pantheon` with his
pendulum, Lorenz `butterfly` with two tracks on his attractor that start 0.001
apart, and four philosophers in a style of their own (`styles.py`): Foucault
`panopticon` under a searchlight, Feyerabend `collage`,
Kuhn `duckrabbit` with a change of paradigm halfway, Wittgenstein `ladder` as a
blueprint. Skovoroda has a `fountain` that fills vessels of every size.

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
- `scenes/` — the painted scenes, motion and drawing side by side: `birthdays.py`, `winter.py`,
  `festivals.py`, `signature.py`, `sundays.py`; `techniques.py` has the motion of those drawn elsewhere,
  `formulas.py` the formulas of every person
- `painted_scenes.py` — the list of all painted scenes, their renderer and the video encoder
- `styles.py` — blueprint, collage and other whole-picture styles
- `paper_look.py` — the ordinary scenes drawn on white paper
- `artists.py` — scenes in the techniques of particular artists
- `thinkers.py` — seven thinkers in techniques made for them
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
