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

On some days a hand-painted scene replaces the random one (`occasions.py`):

- Birthdays of 80 people: scientists and mathematicians, philosophers and artists. A
  painted portrait inside one of 13 elastic scenes (`strings`, `knot`, `stars`, `ufo`,
  `octopus`, `wormhole`, `branes`, `rose`, `balloon`, `stave`, `clocks`, `coils`,
  `apples`), or in a scene made for that person alone.
- Twelve festivals, each with a scene of its own (second table).
- Twelve themed days that borrow a scene (third table).
- Every Sunday with nothing else on it, without a portrait. 21 scenes take turns; five
  exist only for Sundays: `hammock`, `varenyky`, `laundry`, `bosch` and `horndeski`.
- 24 December to 7 January: one of `tree`, `garland`, `sleigh`, `dance`, `puppet`.

| Date | Person | Date | Person |
| --- | --- | --- | --- |
| 8 Jan | Stephen Hawking | 15 Jul | Jacques Derrida |
| 9 Jan | Simone de Beauvoir | 18 Jul | Robert Hooke |
| 12 Jan | Maria Prymachenko | 18 Jul | Thomas Kuhn |
| 13 Jan | Paul Feyerabend | 27 Jul | Jean Baudrillard |
| 18 Jan | Yoichiro Nambu | 28 Jul | Karl Popper |
| 18 Jan | Gilles Deleuze | 30 Jul | Andrew Strominger |
| 25 Jan | Joseph-Louis Lagrange | 1 Aug | Cumrun Vafa |
| 9 Feb | Brian Greene | 4 Aug | William Rowan Hamilton |
| 15 Feb | Galileo Galilei | 8 Aug | Paul Dirac |
| 19 Feb | David Gross | 8 Aug | Roger Penrose |
| 20 Feb | Ludwig Boltzmann | 12 Aug | Erwin Schrödinger |
| 22 Feb | Arthur Schopenhauer | 21 Aug | Mykola Bogolyubov |
| 23 Feb | Kazymyr Malevych | 26 Aug | Edward Witten |
| 4 Mar | George Gamow | 7 Sep | Gabriele Veneziano |
| 7 Mar | Piet Mondrian | 10 Sep | Juan Maldacena |
| 14 Mar | Albert Einstein | 18 Sep | Léon Foucault |
| 23 Mar | Emmy Noether | 22 Sep | Nathan Seiberg |
| 30 Mar | Stefan Banach | 24 Sep | Mykhailo Ostrohradsky |
| 30 Mar | Vincent van Gogh | 27 Sep | Alexander Polyakov |
| 14 Apr | Christiaan Huygens | 4 Oct | Richard Rorty |
| 15 Apr | Leonhard Euler | 7 Oct | Niels Bohr |
| 22 Apr | Immanuel Kant | 14 Oct | Hannah Arendt |
| 23 Apr | Max Planck | 15 Oct | Michel Foucault |
| 26 Apr | Ludwig Wittgenstein | 15 Oct | Friedrich Nietzsche |
| 29 Apr | Henri Poincaré | 19 Oct | Subrahmanyan Chandrasekhar |
| 30 Apr | Carl Friedrich Gauss | 31 Oct | Katsushika Hokusai |
| 5 May | Søren Kierkegaard | 7 Nov | Marie Skłodowska-Curie |
| 7 May | David Hume | 7 Nov | Albert Camus |
| 11 May | Richard Feynman | 9 Nov | Imre Lakatos |
| 11 May | Salvador Dalí | 22 Nov | John Schwarz |
| 16 May | Joseph Polchinski | 24 Nov | Baruch Spinoza |
| 22 May | Michael Green | 3 Dec | Hryhorii Skovoroda |
| 23 May | Edward Lorenz | 5 Dec | Werner Heisenberg |
| 6 Jun | Aleksandr Lyapunov | 10 Dec | Ada Lovelace |
| 13 Jun | James Clerk Maxwell | 16 Dec | Wassily Kandinsky |
| 16 Jun | Leonard Susskind | 22 Dec | Srinivasa Ramanujan |
| 22 Jun | Bruno Latour | 22 Dec | Jean-Michel Basquiat |
| 23 Jun | Alan Turing | 25 Dec | Isaac Newton |
| 6 Jul | Frida Kahlo | 27 Dec | Johannes Kepler |
| 14 Jul | Gustav Klimt | 28 Dec | John von Neumann |

People born on the same day get a post each, and so does a festival that falls on a
birthday. Newton and Hooke are listed by the calendar then used in England. No
portrait of Hooke survives, so his follows written descriptions.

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
| 21 Mar | World Puppetry Day | `puppet` |
| Last Sundays of March and October | The clocks change | `clocks` |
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
apart, and five philosophers in a style of their own (`styles.py`): Foucault
`panopticon` under a searchlight, Baudrillard `television`, Feyerabend `collage`,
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

Von Neumann has `armageddon` (`phosphor.py`): a beam on the phosphor screen of a cold
war computer draws his dream of a first strike on Moscow, and his minimax theorem for
299 bombs against 5. The payoffs are invented; the numbers of bombs are the estimates
for 1950.

Bosch's birthday is unknown, and Horndeski's is not confirmed well enough, so these
two only appear on Sundays.

The day is taken in UTC. Preview any day, or any portrait, without
posting:

```bash
python generate_pendulum_simulation.py --date 2027-06-16 --no-post -V -o susskind.mp4
python generate_pendulum_simulation.py --person vafa --scene ufo --no-post -V -o vafa.mp4
```

`--no-occasions` ignores the calendar. On a listed day `--seed` alone selects a
painted scene, so repeat old posts with the `scene=` from their caption.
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

## What's in here

- `generate_pendulum_simulation.py` — main script
- `pendulum_system.py` — the simulator
- `elastic_scenes.py` — shared elastic ring, mesh, net and trampoline builders
- `occasions.py` — the calendar of birthdays and holidays
- `painted_scenes.py` — motion and drawing of the painted scenes
- `styles.py` — television, blueprint, collage and other whole-picture styles
- `paper_look.py` — the ordinary scenes drawn on white paper
- `artists.py` — scenes in the techniques of particular artists
- `phosphor.py` — von Neumann's dream drawn by a beam on a phosphor screen
- `portraits.py` — painted portraits, `painting.py` — brush strokes and small objects
- `elastic_previews.py` — local previews of the original three elastic examples
- `pendulum_mesh_previews.py` — local previews of a mesh hung from two pendulums
  (experimental, not posted)
- `pendulum.py` — single-chain simulator, kept as the independent reference
  for the regression tests
- `coupled_pendulums.py` — original two-chain, one-spring demo (not used by the bot)
- `tests/` — numerical, sampling, rendering and Telegram regression tests
- `.github/workflows/daily.yml` — the daily cron job
- `.github/workflows/tests.yml` — tests and a full-quality render on every push
