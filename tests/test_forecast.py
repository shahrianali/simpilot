from datetime import date, timedelta
import unittest

from simpilot.forecast import evaluate


class ForecastTests(unittest.TestCase):
    def series(self, change=None):
        rows = [f"{date(2020,1,1)+timedelta(days=i)},{(i%7)*10 + (900 if i==change else 0)}"
                for i in range(390)]
        return ("dteday,cnt\n"+"\n".join(rows)).encode()

    def test_alignment_and_future_boundary(self):
        base, shifted = (evaluate(self.series(change)) for change in (None, 370))
        self.assertEqual(base["mae"]["weekly"], 0.)
        self.assertEqual(base["coefficients"], shifted["coefficients"])
        for i in range(6):
            self.assertEqual(base["predictions"][i]["linear"], shifted["predictions"][i]["linear"])
        self.assertEqual(len(base["predictions"]), 25)
        self.assertEqual(base["training_examples"], 351)

    def test_reject_gap(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            evaluate(b"dteday,cnt\n2020-01-01,2\n2020-01-03,3\n")
