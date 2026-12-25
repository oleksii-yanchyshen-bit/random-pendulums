import contextlib
import io
import os
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np

import generate_pendulum_simulation as gen
from occasions import (FESTIVALS, PEOPLE, SHARED, SIGNATURE, THEMES, Occasion, greeting, occasions_for,
                       orthodox_easter, vyshyvanka_day)
from painted_scenes import (BIRTHDAY_SCENES, FESTIVAL_SCENES, FORMULAS, GROUNDS, HOLIDAY_SCENES, PAINTED_SCENES,
                            PAINTERS, SIGNATURE_SCENES, Renderer, Stage)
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
            with self.subTest(person=key):
                for year in (2027, 2028):
                    self.assertIn(Occasion("birthday", key, SHARED.get(key)),
                                  occasions_for(person.born.replace(year=year)))
        self.assertEqual(occasion_for(date(2027, 6, 16)).person, "susskind")
        self.assertEqual(occasion_for(date(2027, 8, 26)).person, "witten")

    def test_people_who_share_a_day_both_get_it(self):
        for (month, day), pair in {(1, 18): ("nambu", "deleuze"), (7, 18): ("hooke", "kuhn"),
                                   (10, 15): ("foucault", "nietzsche")}.items():
            for year in (2027, 2028):
                self.assertEqual([o.person for o in occasions_for(date(year, month, day))], list(pair))

    def test_a_festival_on_a_birthday_gets_its_own_post(self):
        for day, person, festival in ((date(2030, 5, 16), "polchinski", "vyshyvanka"),
                                      (date(2035, 4, 29), "poincare", "pysanka")):
            self.assertEqual(occasions_for(day), [Occasion("birthday", person), Occasion("festival", festival=festival)])
        for year in range(2026, 2060):
            for n in range(365):
                found = occasions_for(date(year, 1, 1) + timedelta(n))
                self.assertLessEqual(len(found), 2)
                self.assertEqual(len(set(found)), len(found))
        self.assertEqual(len(occasions_for(date(2027, 3, 14))), 1)   # Einstein is in the pie

    def test_a_year_has_all_birthdays_and_two_holiday_weeks(self):
        days = [occasion_for(date(2027, 1, 1) + timedelta(n)) for n in range(365)]
        self.assertEqual(sum(o is not None and o.kind == "birthday" for o in days),
                         len({(p.born.month, p.born.day) for p in PEOPLE.values()}))
        self.assertEqual(sum(o is not None and o.kind == "holiday" for o in days), 13)   # minus New Year and Newton
        self.assertEqual([o.festival for o in days if o and o.kind == "festival"],
                         ["new_year", "valentine", "shamrock", "april_fish", "cosmos", "pysanka", "vyshyvanka",
                          "kupala", "sunflower", "pumpkin", "mykolai"])   # Pi Day is Einstein's

    def test_orthodox_easter(self):
        for day in (date(2024, 5, 5), date(2025, 4, 20), date(2026, 4, 12), date(2027, 5, 2), date(2028, 4, 16)):
            self.assertEqual(orthodox_easter(day.year), day)
            self.assertEqual(occasion_for(day).festival, "pysanka")   # in 2026 it meets 12 April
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
        for day, kind in (((12, 23), None), ((12, 24), "holiday"), ((1, 7), "holiday"), ((1, 8), None)):
            found = occasion_for(date(2027, *day))
            self.assertEqual(found and found.kind, kind)

    def test_greetings(self):
        text = {k: greeting(Occasion("birthday", k), k) for k in PEOPLE}
        self.assertIn("Happy birthday, Leonard Susskind!\nBorn 16 June 1940.", text["susskind"])
        self.assertIn("Born on this day: Joseph Polchinski (1954–2018)", text["polchinski"])
        for key, person in PEOPLE.items():
            self.assertEqual("Happy birthday" in text[key], person.died is None)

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
        self.assertEqual(set(PAINTED_SCENES), set(PAINTERS))
        self.assertEqual(set(PAINTED_SCENES), set(GROUNDS))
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
            return None, None, "test.mp4"

        with patch.dict(os.environ, {"TG_TOKEN": "", "TG_CHANNEL": ""}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_painted", side_effect=painted), \
             patch.object(gen, "animate_network", side_effect=network), \
             patch.object(gen, "greeting", wraps=greeting) as greet, \
             self.assertLogs("pendulum-bot", "INFO") as logs:
            self.assertEqual(gen.main(["--seed", "3", "-o", "test.mp4", *args]), 0)
        calls["greeted"] = greet.called
        return calls, "\n".join(logs.output)

    def test_birthday_replaces_the_random_scene(self):
        calls, log = self.run_main("--date", "2027-06-16")
        scene, options = calls["painted"]
        self.assertIn(scene, BIRTHDAY_SCENES)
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
            self.assertFalse(PEOPLE[person].died and "stars" in scenes)
            drawn = [gen.select_for_occasion(np.random.default_rng(s), Occasion("birthday", person)) for s in range(200)]
            share = np.mean([d in scenes for d in drawn])
            self.assertTrue(.4 < share < .8, (person, share))
            self.assertGreaterEqual(len(set(drawn)), 8)

    def test_no_pentagrams_for_the_deceased(self):
        for person, expected in (("polchinski", False), ("witten", True)):
            drawn = {gen.select_for_occasion(np.random.default_rng(s), Occasion("birthday", person)) for s in range(60)}
            self.assertEqual("stars" in drawn, expected)
            self.assertGreaterEqual(len(drawn), 4)

    def test_holidays(self):
        calls, log = self.run_main("--date", "2026-12-31")
        self.assertIn(calls["painted"][0], HOLIDAY_SCENES)
        self.assertIsNone(calls["painted"][1]["person"])
        self.assertIn("Happy holidays", log)

    def test_festival(self):
        calls, log = self.run_main("--date", "2027-10-31")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"]), ("pumpkin", None))
        self.assertIn("Happy Halloween", log)

    def test_einstein_shares_pi_day(self):
        calls, log = self.run_main("--date", "2027-03-14")
        self.assertEqual((calls["painted"][0], calls["painted"][1]["person"]), ("pi_day", "einstein"))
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

    def test_both_are_sent_even_if_the_first_fails(self):
        with patch.dict(os.environ, {"TG_TOKEN": "t", "TG_CHANNEL": "c"}), \
             patch.object(gen, "simulate_network", return_value={}), \
             patch.object(gen, "render_painted", side_effect=lambda *a, **k: a[3]), \
             patch.object(gen, "post_to_telegram", side_effect=[RuntimeError("down"), None]) as post, \
             self.assertLogs("pendulum-bot", "INFO"):
            self.assertEqual(gen.main(["--seed", "3", "-o", "test.mp4", "--date", "2027-10-15"]), 2)
        self.assertEqual([c.args[2] for c in post.call_args_list], ["test.mp4", "test.2.mp4"])
        self.assertIn("Foucault", post.call_args_list[0].args[3])
        self.assertIn("Nietzsche", post.call_args_list[1].args[3])

    def test_signature_scene_without_a_person_shows_its_owner(self):
        calls, _ = self.run_main("--date", "2027-03-03", "--scene", "television")
        self.assertEqual(calls["painted"][1]["person"], "baudrillard")

    def test_ordinary_days_keep_their_seeds(self):
        calls, ordinary = self.run_main("--date", "2027-03-03")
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


if __name__ == "__main__":
    unittest.main()
