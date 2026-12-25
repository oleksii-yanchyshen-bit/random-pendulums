# Random pendulums

A bot that posts a random pendulum or elastic-network animation to
[@Rndom_pendulums](https://t.me/Rndom_pendulums) every day.
Inspired by [robolamp/3_body_problem_bot](https://github.com/robolamp/3_body_problem_bot).

Each post randomly selects one scene family:

- 15% classic chain pendulums, including hubs, bridges and moving pivots.
- 15% random elastic nets: scattered masses, half of the time around a hole, on
  two moving supports and a fixed one, in a horizontal plane.
- 23.3% elastic rings moving in a horizontal plane.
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

## Birthdays and holidays

On some days a hand-painted scene replaces the random one (`occasions.py`):

- Birthdays of 32 physicists and mathematicians and 11 philosophers: a painted portrait inside one of 13
  elastic scenes: `strings`, `knot`, `stars`, `ufo`, `octopus`, `wormhole`, `branes`,
  `rose`, `balloon`, `stave`, `clocks`, `coils`, `apples`.
- Twelve festivals, each with a scene of its own (second table).
- 24 December to 7 January: one of `tree`, `garland`, `sleigh`, `dance`, `puppet`.

| Date | Person | Date | Person |
| --- | --- | --- | --- |
| 13 Jan | Paul Feyerabend | 18 Jul | Thomas Kuhn |
| 18 Jan | Yoichiro Nambu | 27 Jul | Jean Baudrillard |
| 18 Jan | Gilles Deleuze | 28 Jul | Karl Popper |
| 25 Jan | Joseph-Louis Lagrange | 30 Jul | Andrew Strominger |
| 9 Feb | Brian Greene | 1 Aug | Cumrun Vafa |
| 15 Feb | Galileo Galilei | 4 Aug | William Rowan Hamilton |
| 19 Feb | David Gross | 8 Aug | Paul Dirac |
| 4 Mar | George Gamow | 21 Aug | Mykola Bogolyubov |
| 14 Mar | Albert Einstein, in the Pi Day scene | 26 Aug | Edward Witten |
| 23 Mar | Emmy Noether | 7 Sep | Gabriele Veneziano |
| 14 Apr | Christiaan Huygens | 10 Sep | Juan Maldacena |
| 15 Apr | Leonhard Euler | 18 Sep | Léon Foucault |
| 26 Apr | Ludwig Wittgenstein | 22 Sep | Nathan Seiberg |
| 29 Apr | Henri Poincaré | 24 Sep | Mykhailo Ostrohradsky |
| 11 May | Richard Feynman | 27 Sep | Alexander Polyakov |
| 16 May | Joseph Polchinski | 4 Oct | Richard Rorty |
| 22 May | Michael Green | 15 Oct | Michel Foucault |
| 23 May | Edward Lorenz | 15 Oct | Friedrich Nietzsche |
| 6 Jun | Aleksandr Lyapunov | 9 Nov | Imre Lakatos |
| 16 Jun | Leonard Susskind | 22 Nov | John Schwarz |
| 15 Jul | Jacques Derrida | 25 Dec | Isaac Newton |
| 18 Jul | Robert Hooke | | |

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

Birthday and winter scenes are drawn at random from the day's family. Half of the
time a birthday scene is taken from the person's own subject instead (`THEMES` in
`occasions.py`): a wormhole for Susskind, D-branes for Polchinski, a knot for
Witten. Ten people always get the scene made for them (`SIGNATURE`): Newton
`apples`, Huygens `clocks`, Hooke `coils`, Léon Foucault `pantheon` with his
pendulum, Lorenz `butterfly` with two tracks on his attractor that start 0.001
apart, and five philosophers in a style of their own (`styles.py`): Foucault
`panopticon` under a searchlight, Baudrillard `television`, Feyerabend `collage`,
Kuhn `duckrabbit` with a change of paradigm halfway, Wittgenstein `ladder` as a
blueprint. The day is taken in UTC. Preview any day, or any portrait, without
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
remain reproducible with `--scene pendulum`. Elastic springs appear blue
when compressed and orange when stretched. Mass-only scenes omit trails
to keep the spring geometry legible. `--energy-color` shades chain links
by kinetic energy (off by default).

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
uses 360 frames at 24 FPS and 2000 x 2000 pixels. Classic scenes retain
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
