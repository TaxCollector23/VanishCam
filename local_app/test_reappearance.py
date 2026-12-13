import unittest
from types import SimpleNamespace

from local_app.reappearance import (ClosedFistHold, GestureHold, closed_fist_score, matching_reappearance_effect, start_reappearance)


def closed_hand(wrist=(0.5, 0.8)):
    points = [(0.5, 0.8)] * 21
    points[0] = wrist
    for base, x in ((5, 0.38), (9, 0.46), (13, 0.54), (17, 0.62)):
        points[base] = (x, 0.62)
        points[base + 1] = (x, 0.48)
        points[base + 2] = (x + 0.01, 0.59)
        points[base + 3] = (x + 0.01, 0.66)
    points[4] = (0.44, 0.63)
    return points


def open_hand():
    points = closed_hand()
    for base in (5, 9, 13, 17):
        x = points[base][0]
        points[base + 1] = (x, 0.43)
        points[base + 2] = (x, 0.34)
        points[base + 3] = (x, 0.23)
    points[4] = (0.22, 0.52)
    return points


class MatchingGestureTests(unittest.TestCase):
    def test_only_the_last_vanish_gesture_matches(self):
        for effect in ("normal", "naruto", "goku"):
            self.assertEqual(matching_reappearance_effect(effect, effect), effect)
            self.assertIsNone(matching_reappearance_effect(effect, "other"))
        self.assertIsNone(matching_reappearance_effect("unknown", "normal"))
        self.assertIsNone(matching_reappearance_effect("normal", None))

    def test_matching_gesture_must_persist_across_recognition_results(self):
        hold = GestureHold(hold_seconds=0.3, max_gap=0.4)
        self.assertFalse(hold.update(True, 1.0))
        self.assertFalse(hold.update(False, 1.1))
        self.assertFalse(hold.update(True, 1.2))
        self.assertTrue(hold.update(True, 1.31))
        self.assertFalse(hold.update(True, 1.4))

    def test_gesture_hold_resets_after_a_tracking_gap(self):
        hold = GestureHold(hold_seconds=0.3, max_gap=0.2)
        self.assertFalse(hold.update(True, 1.0))
        self.assertFalse(hold.update(False, 1.3))
        self.assertFalse(hold.update(True, 1.31))


class ClosedFistScoreTests(unittest.TestCase):
    def test_closed_fist_scores_as_closed(self):
        self.assertGreaterEqual(closed_fist_score(closed_hand()), 0.95)

    def test_open_hand_does_not_score_as_closed(self):
        self.assertLess(closed_fist_score(open_hand()), 0.95)

    def test_bad_landmarks_fail_closed(self):
        self.assertEqual(closed_fist_score([]), 0.0)
        self.assertEqual(closed_fist_score([(float("nan"), 0.0)] * 21), 0.0)


class ClosedFistHoldTests(unittest.TestCase):
    def test_fires_once_after_half_second(self):
        detector = ClosedFistHold()
        self.assertFalse(detector.update([closed_hand()], 1.0))
        self.assertFalse(detector.update([closed_hand((0.51, 0.8))], 1.25))
        self.assertTrue(detector.update([closed_hand((0.52, 0.8))], 1.5))
        self.assertFalse(detector.update([closed_hand((0.52, 0.8))], 1.6))

    def test_other_hand_counts_and_open_pose_reset_timer(self):
        detector = ClosedFistHold()
        fist = closed_hand()
        self.assertFalse(detector.update([fist], 0.0))
        self.assertFalse(detector.update([fist, fist], 0.3))
        self.assertFalse(detector.update([fist], 0.4))
        self.assertFalse(detector.update([open_hand()], 0.7))
        self.assertFalse(detector.update([fist], 1.0))

    def test_movement_and_tracking_gaps_restart_hold(self):
        detector = ClosedFistHold()
        self.assertFalse(detector.update([closed_hand()], 0.0))
        self.assertFalse(detector.update([closed_hand((0.60, 0.8))], 0.3))
        self.assertFalse(detector.update([closed_hand((0.60, 0.8))], 0.6))
        self.assertFalse(detector.update([closed_hand((0.60, 0.8))], 1.0))


class ReappearanceTransitionTests(unittest.TestCase):
    def test_each_effect_selects_its_own_return_animation(self):
        expected = {
            "normal": "reappearing",
            "naruto": "naruto_reappearing",
            "goku": "goku_reappearing",
        }
        for effect, phase in expected.items():
            with self.subTest(effect=effect):
                state = SimpleNamespace(phase="vanished", vanish_started=2.0)
                self.assertTrue(start_reappearance(state, effect, 5.0))
                self.assertEqual(state.phase, phase)
                self.assertEqual(state.vanish_started, 5.0)

    def test_transition_only_starts_from_vanished(self):
        state = SimpleNamespace(phase="ready", vanish_started=None)
        self.assertFalse(start_reappearance(state, "normal", 5.0))
        self.assertEqual(state.phase, "ready")
        self.assertIsNone(state.vanish_started)



class GestureReleaseTests(unittest.TestCase):
    def test_held_sign_survives_animation_and_a_single_dropout(self):
        from local_app.reappearance import GestureRelease

        release = GestureRelease()
        release.lock("normal")
        self.assertFalse(release.update("normal", 4.0))
        self.assertFalse(release.update(None, 4.1))
        self.assertFalse(release.update("normal", 4.3))
        self.assertFalse(release.update(None, 4.4))
        self.assertTrue(release.update(None, 4.55))
        self.assertTrue(release.update("normal", 4.6))


if __name__ == "__main__":
    unittest.main()
