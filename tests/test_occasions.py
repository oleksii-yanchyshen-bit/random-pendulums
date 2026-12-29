import ast
import contextlib
import io
import os
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
import own
from artists import ARTISTS, LETTERS
from hyperreal import HYPERREAL
from own import MOTION, OWN
from thinkers import THINKERS, life_steps
from portraits import CHARACTER, LOOKS
from occasions import (ANCIENTS, DAYS, FESTIVALS, PEOPLE, SIGNATURE, SUNDAYS, THEMES, Occasion, greeting, occasions_for,
                       orthodox_easter, vyshyvanka_day)
from painted_scenes import (BIRTHDAY_SCENES, FESTIVAL_SCENES, FORMULAS, GROUNDS, HOLIDAY_SCENES, PAINTED_SCENES,
                            PAINTERS, SIGNATURE_SCENES, SUNDAY_SCENES, TECHNIQUES, Renderer, Stage)
from painting import W, Paint, formula
from pendulum_system import simulate_network
from portraits import PORTRAITS, portrait


def simulate(name, seed=0, **options):
    params = PAINTED_SCENES[name](np.random.default_rng(seed)).params()
    scene = params.pop("painted")
    return scene, simulate_network(**params, **options)


def occasion_for(day):
    """The first occasion of the day, or None."""
    return next(iter(occasions_for(day)), None)


class CalendarTests(unittest.TestCase):
    def test_birthdays(self):
        for key, person in PEOPLE.items():
            if person.born is None:          # not public: a themed day instead
                self.assertIn(key, {d.person for d in DAYS.values()})
                continue
            with self.subTest(person=key):
                for year in (2027, 2028):
                    self.assertIn(Occasion("birthday", key),
                                  occasions_for(person.born.replace(year=year)))
        self.assertEqual(occasion_for(date(2027, 6, 16)).person, "susskind")
        self.assertEqual(occasion_for(date(2027, 8, 26)).person, "witten")

    def test_people_who_share_a_day_both_get_it(self):
        for (month, day), pair in {
                (1, 12): ("prymachenko", "levinas"), (1, 18): ("nambu", "deleuze"),
                (1, 23): ("yukawa", "hilbert"), (3, 4): ("gamow", "lissajous"), (3, 21): ("fourier", "zizek"),
                (3, 23): ("noether", "laplace"), (3, 30): ("banach", "vangogh"),
                (2, 2): ("puluj", "joyce"), (4, 13): ("beckett", "ulam", "lacan"), (4, 22): ("kant", "atiyah"),
                (4, 25): ("pauli", "klein"), (4, 26): ("wittgenstein", "aurelius"), (4, 28): ("godel", "voronoi"), (4, 30): ("gauss", "shannon", "guattari"),
                (5, 11): ("feynman", "dali"), (5, 22): ("green", "tinguely"), (5, 28): ("smoluchowski", "ligeti", "thales"), (6, 13): ("maxwell", "nash"),
                (6, 22): ("latour", "minkowski"),
                (7, 9): ("kapitza", "wheeler"), (7, 15): ("derrida", "bell_burnell", "benjamin"), (8, 3): ("kac", "fitzgerald"), (8, 4): ("hamilton", "parisi"),
                (7, 18): ("hooke", "kuhn"), (7, 28): ("popper", "duchamp", "bell"), (8, 1): ("vafa", "charpak"),
                (8, 8): ("dirac", "penrose"), (8, 21): ("bogolyubov", "cauchy"),
                (9, 22): ("seiberg", "faraday"), (10, 14): ("arendt", "tsingou"), (10, 15): ("foucault", "nietzsche"), (11, 7): ("curie", "camus"),
                (11, 8): ("stoker", "frege"), (11, 9): ("lakatos", "weyl"), (12, 10): ("lovelace", "jacobi"),
                (12, 22): ("ramanujan", "basquiat"), (12, 28): ("debord", "neumann"),
        }.items():
            for year in (2027, 2028):
                self.assertEqual([o.person for o in occasions_for(date(year, month, day)) if o.person], list(pair))

    def test_a_festival_on_a_birthday_gets_its_own_post(self):
        for day, person, festival in ((date(2030, 5, 16), "polchinski", "vyshyvanka"),
                                      (date(2035, 4, 29), "poincare", "pysanka")):
            self.assertEqual(occasions_for(day), [Occasion("birthday", person), Occasion("festival", festival=festival)])
        for year in range(2026, 2060):
            for n in range(365):
                day = date(year, 1, 1) + timedelta(n)
                found = occasions_for(day)
                # Some days have three people, and now and then Easter falls on a day that two already share.
                easter = Occasion("festival", festival="pysanka") in found
                three = (day.month, day.day) in ((3, 14), (4, 13), (4, 30), (7, 15), (7, 28))
                full = easter or three or any(o.person in ANCIENTS or o.kind == "day" and DAYS[o.festival].always for o in found)
                self.assertLessEqual(len(found), 4 if easter and three else 3 if full else 2)
                self.assertEqual(len(set(found)), len(found))
        self.assertEqual(occasions_for(date(2027, 3, 14)),                         [Occasion("birthday", "einstein"), Occasion("birthday", "merleau"),
                          Occasion("festival", festival="pi_day")])

    def test_a_year_has_all_birthdays_and_two_holiday_weeks(self):
        days = [occasion_for(date(2027, 1, 1) + timedelta(n)) for n in range(365)]
        self.assertEqual(sum(o is not None and o.kind == "birthday" for o in days),
                         len({(p.born.month, p.born.day) for p in PEOPLE.values() if p.born}))
        self.assertEqual(sum(o is not None and o.kind == "holiday" for o in days), 9)   # minus New Year and five birthdays
        self.assertEqual([o.festival for o in days if o and o.kind == "festival"],
                         ["new_year", "valentine", "shamrock", "cosmos", "pysanka", "vyshyvanka",
                          "sunflower", "mykolai"])   # Einstein, Stiegler, Turing and Hokusai come first on theirs
        self.assertEqual(sum(o is not None for o in days), 198)

    def test_themed_days(self):
        for day, name in ((date(2026, 3, 29), "spring_forward"), (date(2028, 10, 29), "fall_back"),
                          (date(2027, 8, 13), "friday_13"), (date(2027, 3, 19), "sleep_day"),
                          (date(2027, 11, 25), "relativity"), (date(2027, 12, 14), "quantum")):
            occasion = Occasion("day", DAYS[name].person, name)
            self.assertEqual(occasions_for(day), [occasion])
            self.assertEqual(gen.select_for_occasion(np.random.default_rng(0), occasion), DAYS[name].scene)
            self.assertEqual(greeting(occasion, occasion.person), DAYS[name].words + "\n")
        self.assertEqual(occasions_for(date(2027, 10, 31)),
                         [Occasion("birthday", "hokusai"), Occasion("festival", festival="pumpkin")])
        self.assertEqual([o.kind for o in occasions_for(date(2027, 4, 29))], ["birthday", "day"])
        self.assertLessEqual({d.scene for d in DAYS.values()}, set(PAINTED_SCENES))
        self.assertLessEqual({d.person for d in DAYS.values()}, {None, *PEOPLE})

    def test_cats_come_every_year(self):
        for year in range(2027, 2040):
            found = occasions_for(date(year, 8, 8))
            self.assertEqual([o.person for o in found][:2], ["dirac", "penrose"])
            self.assertEqual(found[2:], [Occasion("day", festival="cats")])
            self.assertIn(Occasion("day", festival="kittens"), occasions_for(date(year, 2, 17)))

    def test_the_ancients_come_every_year(self):
        self.assertEqual(ANCIENTS, {k for k, p in PEOPLE.items() if p.years})
        self.assertFalse(any(PEOPLE[k].born or PEOPLE[k].alive for k in ANCIENTS))
        for year in range(2027, 2060):
            days = [occasions_for(date(year, 1, 1) + timedelta(n)) for n in range(366 if year % 4 == 0 else 365)]
            self.assertEqual(sorted(o.person for day in days for o in day if o.person in ANCIENTS), sorted(ANCIENTS))
        self.assertEqual(occasions_for(date(2027, 5, 20)),           # Socrates next to Vyshyvanka Day
                         [Occasion("festival", festival="vyshyvanka"), Occasion("day", "socrates", "socrates_day")])
        self.assertIn("Born on this day: Marcus Aurelius (121–180)", greeting(Occasion("birthday", "aurelius"), "aurelius"))

    def test_sundays(self):
        self.assertLessEqual(set(SUNDAY_SCENES), set(SUNDAYS))
        self.assertLessEqual(set(SUNDAYS), set(PAINTED_SCENES))
        self.assertEqual(len(set(SUNDAYS)), len(SUNDAYS))
        first = date(2027, 1, 3)
        found = [occasions_for(first + timedelta(7 * n)) for n in range(156)]
        self.assertTrue(all(found))                      # no Sunday goes without a painting
        for n in range(len(found) - len(SUNDAYS) + 1):
            scenes = [o.scene for day in found[n:n + len(SUNDAYS)] for o in day if o.kind == "sunday"]
            self.assertEqual(len(set(scenes)), len(scenes))
        for n in range(365):
            day = first + timedelta(n)
            if any(o.kind == "sunday" for o in occasions_for(day)):
                self.assertEqual(day.weekday(), 6)
                self.assertEqual(len(occasions_for(day)), 1)

    def test_orthodox_easter(self):
        for day in (date(2024, 5, 5), date(2025, 4, 20), date(2026, 4, 12), date(2027, 5, 2), date(2028, 4, 16)):
            self.assertEqual(orthodox_easter(day.year), day)
            self.assertIn("pysanka", [o.festival for o in occasions_for(day)])   # in 2026 it meets 12 April
        for year in range(2027, 2100):
            self.assertEqual(orthodox_easter(year).weekday(), 6)

    def test_vyshyvanka_day(self):
        for day in (date(2024, 5, 16), date(2025, 5, 15), date(2026, 5, 21), date(2027, 5, 20)):
            self.assertEqual(vyshyvanka_day(day.year), day)

    def test_every_festival_has_a_scene_and_a_greeting(self):
        self.assertEqual(set(FESTIVALS), set(FESTIVAL_SCENES))
        for name, (_, words) in FESTIVALS.items():
            occasion = Occasion("festival", festival=name)
            self.assertEqual(gen.select_for_occasion(np.random.default_rng(0), occasion), name)
            self.assertEqual(greeting(occasion, None), words + "\n")

    def test_holiday_edges(self):
        for day, kind in (((12, 21), None), ((12, 24), "holiday"), ((1, 7), "holiday"), ((1, 11), None)):
            found = occasion_for(date(2027, *day))
            self.assertEqual(found and found.kind, kind)

    def test_greetings(self):
        text = {k: greeting(Occasion("birthday", k), k) for k, p in PEOPLE.items() if p.born}
        self.assertIn("Happy birthday, Leonard Susskind!\nBorn 16 June 1940.", text["susskind"])
        self.assertIn("Born on this day: Joseph Polchinski (1954–2018)", text["polchinski"])
        for key, person in PEOPLE.items():
            if person.born:
                self.assertEqual("Happy birthday" in text[key], person.alive)

    def test_everybody_can_be_painted(self):
        self.assertEqual(set(PEOPLE), set(PORTRAITS))
        self.assertEqual(set(PEOPLE), set(FORMULAS))
        for key in PEOPLE:
            with self.subTest(person=key):
                paint = Paint(0)
                portrait(paint, 500 + 500j, 90, .1, .2, .2 + 0j, 0, key)
                for text in FORMULAS[key]:
                    formula(paint, text, 500 + 500j, 40, np.zeros(3))
                self.assertGreater(len(paint.L), 200)
                self.assertTrue(all(np.isfinite(line).all() for line in paint.L))


class PaintedSceneTests(unittest.TestCase):
    def test_every_scene_has_a_painter_and_a_ground(self):
        self.assertEqual(set(PAINTED_SCENES), set(PAINTERS) | set(TECHNIQUES))
        self.assertEqual(set(PAINTED_SCENES), set(GROUNDS) | set(TECHNIQUES))
        self.assertFalse(set(ARTISTS) & set(THINKERS))
        self.assertFalse(set(OWN) & (set(ARTISTS) | set(THINKERS) | set(HYPERREAL)))
        self.assertFalse(set(TECHNIQUES) & (set(PAINTERS) | set(GROUNDS)))   # artists share nothing with the house style

    def test_artists_are_portrayed_in_their_own_scenes(self):
        for person, scene in SIGNATURE.items():
            if scene in ARTISTS:
                self.assertEqual(person, {"starry": "vangogh"}.get(scene, scene))
        self.assertEqual(set(ARTISTS) - set(SIGNATURE.values()), {"bosch", "horndeski"})   # Sundays only
        self.assertLessEqual({*THINKERS, *HYPERREAL}, set(SIGNATURE.values()))

    def test_scenes_of_one_person_are_called_like_them(self):
        self.assertEqual(set(OWN), set(MOTION))
        self.assertLessEqual(set(OWN), set(PEOPLE))
        self.assertEqual({p: SIGNATURE[p] for p in OWN}, {p: p for p in OWN})
        files = {f[:-3] for f in os.listdir(os.path.dirname(own.__file__)) if f.endswith(".py")} - {"__init__"}
        self.assertEqual(files, set(OWN))                          # no file is forgotten in NAMES

    def test_life_follows_the_rules(self):
        board = np.zeros((8, 8), bool)
        board[3, 2:5] = True                                       # a blinker
        ages = life_steps(board, 3)
        self.assertEqual(set(zip(*map(tuple, np.nonzero(ages[1])))), {(2, 3), (3, 3), (4, 3)})
        np.testing.assert_array_equal(ages[2] > 0, board)
        self.assertEqual(ages[2][3, 3], 3)                         # the middle one never died

    def test_lettering_needs_no_font_of_this_computer(self):
        folder = os.path.dirname(own.__file__)
        for name in sorted(f for f in os.listdir(folder) if f.endswith(".py")):
            with open(os.path.join(folder, name), encoding="utf-8") as file:
                tree = ast.parse(file.read())
            for call in ast.walk(tree):
                if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "text" and len(call.args) > 6:
                    family = call.args[6]
                    if isinstance(family, ast.Constant):
                        with self.subTest(scene=name, family=family.value):
                            self.assertTrue(family.value in LETTERS or family.value.startswith(("DejaVu", "STIX")))

    def test_every_face_is_its_own(self):
        self.assertEqual(set(CHARACTER), set(LOOKS) - {"witten"})
        shape = lambda c: str([c.get(k) for k in ("thirds", "build", "eye_x", "eye_w", "nose", "mouth", "turn", "tilt")])
        self.assertEqual(len({shape(c) for c in CHARACTER.values()}), len(CHARACTER))
        self.assertFalse(set(PAINTED_SCENES) & set(gen.SCENE_WEIGHTS))

    def test_seeds_reproduce_and_vary(self):
        for name, build in PAINTED_SCENES.items():
            with self.subTest(scene=name):
                a, b, c = (build(np.random.default_rng(s)) for s in (5, 5, 6))
                same = lambda x, y: all(np.array_equal(x.vel[n], y.vel[n]) for n in x.vel) and x.kap == y.kap and str(x.pend) == str(y.pend)
                self.assertTrue(same(a, b))
                self.assertFalse(same(a, c))

    def check_scene(self, name):
        scene, result = simulate(name, t_max=.3, n_frames=4)
        self.assertTrue(all(np.isfinite(p).all() for p in result["pivots"]))
        person = "susskind" if name in {**BIRTHDAY_SCENES, **SIGNATURE_SCENES} else None
        stage = Stage(scene, result, person)
        start = np.array([p @ [1, 1j] for p in scene.pts])
        np.testing.assert_allclose(stage.node[:, 0], start, atol=1e-9)
        renderer = Renderer(name, scene, result, person, hat=True)
        frame = renderer.frame(3)
        self.assertEqual((frame.shape, frame.dtype), ((W, W, 3), np.uint8))
        self.assertGreater(frame.std(), 12)
        np.testing.assert_array_equal(frame, renderer.frame(3))


def _scene_test(name):
    return lambda self: self.check_scene(name)


class NobodyTests(unittest.TestCase):
    def test_birthday_scenes_work_without_a_portrait(self):
        for name in sorted(({*SUNDAYS} | {d.scene for d in DAYS.values() if not d.person}) & set(BIRTHDAY_SCENES) | {*SUNDAYS} & set(SIGNATURE_SCENES)):
            with self.subTest(scene=name):
                scene, result = simulate(name, t_max=.1, n_frames=2)
                self.assertGreater(Renderer(name, scene, result, None).frame(1).std(), 12)


for _name in PAINTED_SCENES:                 # one test each, so they can run side by side
    setattr(PaintedSceneTests, f"test_scene_{_name}", _scene_test(_name))


class DailyChoiceTests(unittest.TestCase):
    def run_main(self, *args):
        """main() with the simulation and both renderers replaced by stubs."""
        calls = {}

        def painted(scene, *a, **k):
            calls["painted"] = (scene, k)
            calls.setdefault("posts", []).append((scene, k["person"], a[2]))
            return "test.mp4"

        def network(*a, **k):
            calls["network"] = k
            calls.setdefault("ordinary", []).append(k["save_path"])
            return None, None, "test.mp4"

        with patch.dict(os.environ, {"TG_TOKEN": "", "TG_CHANNEL": ""}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_painted", side_effect=painted), \
             patch.object(gen, "animate_network", side_effect=network), \
             patch.object(gen, "greeting", wraps=greeting) as greet, \
             self.assertLogs("pendulum-bot", "INFO") as logs:
            self.assertEqual(gen.main(["--seed", "3", "--look", "classic", "-o", "test.mp4", *args]), 0)
        calls["greeted"] = greet.called
        return calls, "\n".join(logs.output)

    def test_birthday_replaces_the_random_scene(self):
        calls, log = self.run_main("--date", "2027-06-16")
        scene, options = calls["painted"]
        self.assertEqual(scene, "susskind")   # a scene of his own
        self.assertEqual((options["person"], options["hat"]), ("susskind", True))
        self.assertIn("Happy birthday, Leonard Susskind!", log)

    def test_no_party_hat_for_the_deceased(self):
        calls, log = self.run_main("--date", "2027-05-16")
        self.assertFalse(calls["painted"][1]["hat"])
        self.assertIn("Born on this day: Joseph Polchinski", log)

    def test_themes(self):
        self.assertLessEqual(set(THEMES), set(PEOPLE))
        for person, scene in SIGNATURE.items():
            self.assertIn(scene, {**BIRTHDAY_SCENES, **SIGNATURE_SCENES})
            drawn = {gen.select_for_occasion(np.random.default_rng(s), Occasion("birthday", person)) for s in range(20)}
            self.assertEqual(drawn, {scene})
        self.assertLessEqual(set(SIGNATURE_SCENES), set(SIGNATURE.values()))
        for person, scenes in THEMES.items():
            if person in SIGNATURE:
                continue
            self.assertLessEqual(set(scenes), set(BIRTHDAY_SCENES))
            self.assertTrue(PEOPLE[person].alive or "stars" not in scenes)
            drawn = [gen.select_for_occasion(np.random.default_rng(s), Occasion("birthday", person)) for s in range(200)]
            share = np.mean([d in scenes for d in drawn])
            self.assertTrue(.4 < share < .8, (person, share))
            self.assertGreaterEqual(len(set(drawn)), 8)

    def test_no_pentagrams_for_the_deceased(self):
        # as if neither had a scene of their own
        free = {k: v for k, v in SIGNATURE.items() if k not in ("polchinski", "witten")}
        for person, expected in (("polchinski", False), ("witten", True)):
            with patch("occasions.SIGNATURE", free):
                drawn = {gen.select_for_occasion(np.random.default_rng(s), Occasion("birthday", person)) for s in range(60)}
            self.assertEqual("stars" in drawn, expected)
            self.assertGreaterEqual(len(drawn), 4)

    def test_holidays(self):
        calls, log = self.run_main("--date", "2026-12-31")
        self.assertIn(calls["painted"][0], HOLIDAY_SCENES)
        self.assertIsNone(calls["painted"][1]["person"])
        self.assertIn("Happy holidays", log)

    def test_winter_scenes_take_turns(self):
        days = [date(2026, 12, 24) + timedelta(k) for k in range(15)]
        shown = [(day, o.scene) for day in days for o in occasions_for(day) if o.kind == "holiday"]
        self.assertEqual({scene for _, scene in shown}, set(HOLIDAY_SCENES))
        last = {}
        for day, scene in shown:
            self.assertGreaterEqual((day - last.get(scene, date.min)).days, 5)
            last[scene] = day

    def test_festival(self):
        calls, log = self.run_main("--date", "2027-10-31")
        self.assertEqual([post[:2] for post in calls["posts"]], [("hokusai", "hokusai"), ("pumpkin", None)])
        self.assertIn("Happy Halloween", log)

    def test_sunday_has_no_portrait(self):
        calls, log = self.run_main("--date", "2027-01-10")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"]),
                         (occasion_for(date(2027, 1, 10)).scene, None))
        self.assertIn("Happy Sunday", log)

    def test_themed_day_with_a_portrait(self):
        calls, log = self.run_main("--date", "2027-11-25")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"], calls["painted"][1]["hat"]),
                         ("wormhole", "einstein", False))
        self.assertIn("1915", log)

    def test_han_sleeps_in_the_hammock(self):
        calls, log = self.run_main("--date", "2027-03-19")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"]), ("hammock", "han"))
        self.assertIn("The Burnout Society", log)

    def test_birthday_differs_from_the_themed_day(self):
        for seed in range(30):                           # 13 May 2033 is a Friday
            with patch.dict(PEOPLE, {"witten": PEOPLE["witten"].__class__("W", date(1951, 5, 13), "")}):
                calls, _ = self.run_main("--date", "2033-05-13", "--seed", str(seed))
            scenes = [scene for scene, _, _ in calls["posts"]]
            self.assertEqual((len(scenes), scenes[1]), (2, "stars"))
            self.assertNotEqual(*scenes)

    def test_einstein_and_pi_day_get_a_post_each(self):
        calls, log = self.run_main("--date", "2027-03-14")
        self.assertEqual([(scene, person) for scene, person, _ in calls["posts"]][:3],
                         [("einstein", "einstein"), ("merleau", "merleau"), ("pi_day", None)])
        self.assertIn("Albert Einstein (1879–1955)", log)
        self.assertIn("Happy Pi Day", log)

    def test_two_birthdays_make_two_posts(self):
        calls, log = self.run_main("--date", "2027-07-18")
        self.assertEqual(calls["posts"], [("coils", "hooke", "test.mp4"), ("duckrabbit", "kuhn", "test.2.mp4")])
        self.assertIn("Robert Hooke", log)
        self.assertIn("Thomas Kuhn", log)
        for args in (("--person", "kuhn"), ("--scene", "duckrabbit")):
            calls, _ = self.run_main("--date", "2027-07-18", *args)
            self.assertEqual(calls["posts"], [("duckrabbit", "kuhn", "test.mp4")])

    def test_two_posts_of_a_day_differ(self):
        for seed in range(40):
            calls, _ = self.run_main("--date", "2027-01-18", "--seed", str(seed))
            (first, one, _), (second, two, _) = calls["posts"]
            self.assertEqual((one, two), ("nambu", "deleuze"))
            self.assertNotEqual(first, second)

    def test_all_are_sent_even_if_the_first_fails(self):
        with patch.dict(os.environ, {"TG_TOKEN": "t", "TG_CHANNEL": "c"}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_painted", side_effect=lambda *a, **k: a[3]), \
             patch.object(gen, "animate_network", side_effect=lambda *a, **k: (None, None, k["save_path"])), \
             patch.object(gen, "post_to_telegram", side_effect=[RuntimeError("down"), None, None]) as post, \
             self.assertLogs("pendulum-bot", "INFO"):
            self.assertEqual(gen.main(["--seed", "3", "--look", "classic", "-o", "test.mp4", "--date", "2027-10-15"]), 2)
        self.assertEqual([c.args[2] for c in post.call_args_list], ["test.mp4", "test.2.mp4", "test.3.mp4"])
        self.assertIn("Foucault", post.call_args_list[0].args[3])
        self.assertIn("Nietzsche", post.call_args_list[1].args[3])

    def test_special_days_have_an_ordinary_post_too(self):
        for day, painted in (("2027-06-16", 1), ("2027-07-18", 2), ("2027-10-31", 2), ("2027-01-10", 1),
                             ("2026-12-31", 1), ("2027-03-02", 0)):
            with self.subTest(day=day):
                calls, log = self.run_main("--date", day)
                name = f"test.{painted + 1}.mp4" if painted else "test.mp4"
                self.assertEqual((len(calls.get("posts", [])), calls["ordinary"]), (painted, [name]))
                _, alone = self.run_main("--date", day, "--no-occasions")
                self.assertEqual(log.split("Post caption:")[-1].split("INFO")[0],
                                 alone.split("Post caption:")[-1].split("INFO")[0])

    def test_an_asked_for_post_comes_alone(self):
        for args in (("--person", "kuhn"), ("--scene", "duckrabbit")):
            self.assertNotIn("network", self.run_main("--date", "2027-07-18", *args)[0])

    def test_a_crashed_painting_leaves_the_ordinary_post(self):
        with patch.dict(os.environ, {"TG_TOKEN": "", "TG_CHANNEL": ""}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_painted", side_effect=RuntimeError("no paint")), \
             patch.object(gen, "animate_network", return_value=(None, None, "test.2.mp4")) as network, \
             self.assertLogs("pendulum-bot", "ERROR"):
            self.assertEqual(gen.main(["--seed", "3", "--look", "classic", "-o", "test.mp4", "--date", "2027-06-16"]), 1)
        network.assert_called_once()

    def test_signature_scene_without_a_person_shows_its_owner(self):
        calls, _ = self.run_main("--date", "2027-03-02", "--scene", "television")
        self.assertEqual(calls["painted"][1]["person"], "baudrillard")

    def test_ordinary_days_keep_their_seeds(self):
        calls, ordinary = self.run_main("--date", "2027-03-02")
        self.assertIn("network", calls)
        self.assertFalse(calls["greeted"])
        _, ignored = self.run_main("--date", "2027-06-16", "--no-occasions")
        self.assertEqual(ordinary.split("Post caption:")[1].split("INFO")[0],
                         ignored.split("Post caption:")[1].split("INFO")[0])

    def test_explicit_person_and_scene(self):
        calls, log = self.run_main("--date", "2027-06-16", "--person", "vafa", "--scene", "ufo")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"], calls["painted"][1]["hat"]), ("ufo", "vafa", False))
        self.assertNotIn("Happy birthday", log)
        calls, _ = self.run_main("--date", "2027-06-16", "--scene", "mesh")
        self.assertIn("network", calls)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            gen.parse_args(["--person", "vafa", "--scene", "mesh"])


class PaintedVideoTests(unittest.TestCase):
    @unittest.skipIf(gen.__dict__.get("render_painted") is None or __import__("shutil").which("ffmpeg") is None, "needs ffmpeg")
    def test_writes_a_video(self):
        from painted_scenes import render
        scene, result = simulate("puppet", t_max=.1, n_frames=3)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x.mp4")
            render("puppet", scene, result, path)
            self.assertGreater(os.path.getsize(path), 1000)

    @unittest.skipIf(__import__("shutil").which("ffmpeg") is None, "needs ffmpeg")
    def test_busy_pictures_stay_under_the_telegram_limit(self):
        from painted_scenes import MAX_KBPS, W, encode
        self.assertLess(MAX_KBPS * 1000 / 8 * (15 + 1), 10e6)      # 15 s and a full buffer
        noise = np.random.default_rng(0).integers(0, 256, (W, W, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x.mp4")
            encode((np.roll(noise, 37 * f, 0) for f in range(48)), path)
            self.assertLess(os.path.getsize(path), 1.1 * MAX_KBPS * 1000 / 8 * (2 + 1))


if __name__ == "__main__":
    unittest.main()
