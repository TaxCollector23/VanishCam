import unittest
from types import SimpleNamespace

from local_app.mac_input import TerminalKeys, normalize_key
from local_app.naruto_effect import JoinTracker


def upright_hand(center_x, center_y=0.6, size=0.12, up=True):
    """21 landmarks of a simple hand whose palm is centred near the given point."""
    direction = -1 if up else 1
    points = [SimpleNamespace(x=center_x, y=center_y) for _ in range(21)]
    points[0] = SimpleNamespace(x=center_x, y=center_y - direction * size * 0.8)
    for knuckle, offset in ((5, -0.3), (9, -0.1), (13, 0.1), (17, 0.3)):
        points[knuckle] = SimpleNamespace(
            x=center_x + offset * size, y=center_y + direction * size * 0.2)
    for knuckle in (5, 9, 13, 17):
        tip = points[knuckle]
        points[knuckle + 3] = SimpleNamespace(x=tip.x, y=tip.y + direction * size * 0.85)
    return points


class JoinTrackerTests(unittest.TestCase):
    def run_frames(self, frames):
        tracker = JoinTracker()
        return [tracker.update(hands, 1000, 1000, now) for now, hands in frames]

    def test_palms_that_merge_stay_detected_until_evidence_expires(self):
        pair = [upright_hand(0.42), upright_hand(0.58)]
        merged = [upright_hand(0.50)]
        result = self.run_frames([(0.0, pair), (0.1, merged), (0.2, merged), (0.3, merged), (0.4, merged), (0.8, merged)])
        self.assertEqual(result, [False, False, False, True, True, False])

    def test_one_hand_alone_never_triggers(self):
        self.assertNotIn(True, self.run_frames([(i / 10, [upright_hand(0.5)]) for i in range(20)]))

    def test_removing_one_hand_does_not_trigger(self):
        pair = [upright_hand(0.38), upright_hand(0.62)]
        result = self.run_frames([(0.0, pair)] + [(i / 10, [upright_hand(0.38)]) for i in range(1, 6)])
        self.assertNotIn(True, result)

    def test_hands_pointing_down_do_not_trigger(self):
        pair = [upright_hand(0.42, up=False), upright_hand(0.58, up=False)]
        merged = [upright_hand(0.50, up=False)]
        self.assertNotIn(True, self.run_frames([(0.0, pair), (0.1, merged), (0.3, merged)]))

    def test_old_pair_is_forgotten(self):
        pair = [upright_hand(0.42), upright_hand(0.58)]
        merged = [upright_hand(0.50)]
        self.assertNotIn(True, self.run_frames([(0.0, pair), (1.0, merged), (1.2, merged)]))


class KeyTests(unittest.TestCase):
    def test_caps_lock_letters_match(self):
        self.assertEqual(normalize_key(ord("R")), ord("r"))
        self.assertEqual(normalize_key(ord(" ")), ord(" "))
        self.assertEqual(normalize_key(255), 255)

    def test_terminal_keys_are_safe_without_a_terminal(self):
        keys = TerminalKeys()
        keys.close()
        self.assertEqual(keys.read(), 255)


if __name__ == "__main__":
    unittest.main()
