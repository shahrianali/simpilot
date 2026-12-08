from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from django.db import connections
from django.db.models import Sum
from django.test import TransactionTestCase

from .models import ObservationRequest, SyntheticReceipt
from .observations import observe, synthetic_measurement


class ObservationTests(TransactionTestCase):
    def test_lost_reply_after_charge(self):
        def lose_reply(request):
            synthetic_measurement(request)
            raise TimeoutError("provider committed before caller received the response")

        with patch("workbench.observations.synthetic_measurement", side_effect=lose_reply):
            with self.assertRaises(TimeoutError):
                observe("trial-7", 7)
        self.assertFalse(ObservationRequest.objects.get().settled)
        original = SyntheticReceipt.objects.get()
        connections.close_all()
        with patch("workbench.observations.synthetic_measurement", side_effect=AssertionError):
            for _ in range(2):
                recovered = observe("trial-7", 7)
                self.assertEqual((recovered.pk, recovered.value), (original.pk, 49))
        with self.assertRaisesRegex(ValueError, "another sample"):
            observe("trial-7", 8)
        self.assertTrue(ObservationRequest.objects.get().settled)
        self.assertEqual(SyntheticReceipt.objects.aggregate(total=Sum("label_units"))["total"], 1)
        self.assertNotEqual(observe("fresh-7", 7).pk, original.pk)

    def test_concurrent_retries(self):
        gate = Barrier(2)
        def submit():
            try:
                gate.wait(timeout=10)
                return observe("shared", 8).pk
            finally:
                connections.close_all()
        with ThreadPoolExecutor(max_workers=2) as workers:
            ids = list(workers.map(lambda _: submit(), range(2)))
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(SyntheticReceipt.objects.get().label_units, 1)
