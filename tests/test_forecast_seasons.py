from datetime import date, timedelta
from hashlib import sha256
import unittest

from simpilot.forecast_seasons import summarize


class SeasonalForecastTests(unittest.TestCase):
    def setUp(self):
        dates = [str(date(2012, 3, 13) + timedelta(days=i)) for i in range(9)]
        self.raw = ("dteday,cnt,season\n" + "".join(
            f"{d},{10 if i < 7 else 12},{1 if i < 8 else 2}\n" for i,d in enumerate(dates))).encode()
        self.saved = dict(protocol="daily-bike-v1", source_sha256=sha256(self.raw).hexdigest(),
                          train_end=dates[6], mae=dict(weekly=2, linear=2.5), predictions=[
                              dict(day=dates[i], origin=dates[i-1], actual=12, weekly=10, linear=i+2)
                              for i in (7,8)])

    def test_target_day_boundary_and_ties(self):
        stats = summarize(self.saved, self.raw)
        self.assertEqual(stats["1"]["weekly_wins"], 1)
        self.assertEqual(stats["2"]["ties"], 1)

    def test_rejects_missing_forecast_and_wrong_dataset(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            summarize(self.saved, self.raw+b"\n")
        self.saved["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "exactly once"):
            summarize(self.saved, self.raw)
