import unittest

from roi_events import RoiEvents


class RoiEventsTest(unittest.TestCase):
    def setUp(self):
        self.roi = RoiEvents((10, 10, 20, 20), dwell_seconds=0.5, fps=30)

    def test_each_event_is_emitted_once_per_visit(self):
        observations = [
            (0, 9, None),
            (1, 10, "enter"),
            (2, 15, None),
            (15, 15, None),
            (16, 15, "dwell"),
            (17, 15, None),
            (18, 20, None),
            (19, 21, "exit"),
            (20, 21, None),
            (21, 15, "enter"),
            (22, 21, "exit"),
        ]
        for frame, x, expected in observations:
            with self.subTest(frame=frame):
                self.assertEqual(self.roi.observe(7, x, 15, frame), expected)

    def test_track_ids_have_independent_visits(self):
        self.assertEqual(self.roi.observe(7, 15, 15, 0), "enter")
        self.assertEqual(self.roi.observe(8, 15, 15, 14), "enter")
        self.assertEqual(self.roi.observe(7, 15, 15, 15), "dwell")
        self.assertIsNone(self.roi.observe(8, 15, 15, 15))
        self.assertEqual(self.roi.observe(7, 15, 21, 16), "exit")
        self.assertEqual(self.roi.observe(8, 15, 15, 29), "dwell")


if __name__ == "__main__":
    unittest.main()
