from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from django.db import DatabaseError, connections, transaction
from django.test import TransactionTestCase

from .models import ObservationRequest, SyntheticReceipt
from .observation_protocol import balances, deliver, open_budget, reconcile, reserve, signal


class LifecycleTests(TransactionTestCase):
    def setUp(self):
        self.budget = open_budget("A", 4)

    def test_delayed_lost_and_repeated_measurements(self):
        reserve("A", "first", 7, estimate=2)
        signal("A", "first", "submit")
        self.assertEqual(reconcile("A", "first")["state"], "pending")
        signal("A", "first", "lost")
        unknown = reconcile("A", "first")
        self.assertEqual(unknown["state"], "unresolved")
        self.assertIsNone(unknown["charge"])
        self.assertEqual(unknown["budget"]["reserved"], 2)
        with self.assertRaises(ValueError):
            reserve("A", "second", 7, replicate=2)
        self.assertEqual(signal("A", "first", "acknowledge").state, "pending")
        first = deliver("A", "first", "completed", 2, 48)
        connections.close_all()
        self.assertEqual(reserve("A", "first", 7, estimate=2).pk, first.request_id)
        self.assertEqual(deliver("A", "first", "completed", 2, 48).pk, first.pk)
        self.assertEqual(reconcile("A", "first")["value"], 48)
        open_budget("B", 2)
        with self.assertRaises(ObservationRequest.DoesNotExist):
            reconcile("B", "first")
        with self.assertRaises(ValueError):
            deliver("A", "first", "completed", 2, 49)
        with self.assertRaises(DatabaseError), transaction.atomic():
            SyntheticReceipt.objects.filter(pk=first.pk).update(value=49)
        reserve("A", "second", 7, replicate=2)
        signal("A", "second", "submit")
        second = deliver("A", "second", "completed", 1, 50)
        self.assertNotEqual(first.pk, second.pk)
        self.assertEqual(reconcile("A", "second")["value"], 50)
        self.assertEqual(balances(self.budget)["spent"], 3)

    def test_cancellation_failure_and_overrun(self):
        reserve("A", "unused", 1)
        signal("A", "unused", "cancel")
        self.assertEqual(reconcile("A", "unused")["charge"], 0)
        for key, sample, outcome, cost, value in (
                ("early", 2, "cancelled", 1, None), ("late", 3, "completed", 1, 10),
                ("failure", 4, "failed", 3, None)):
            reserve("A", key, sample)
            signal("A", key, "submit")
            if key != "failure":
                signal("A", key, "cancel")
                self.assertIsNone(reconcile("A", key)["charge"])
            deliver("A", key, outcome, cost, value)
            result = reconcile("A", key)
            self.assertEqual(result["state"], outcome)
            self.assertEqual(result["charge"], cost)
            self.assertIsNone(result["value"])
        self.assertEqual(SyntheticReceipt.objects.get(request__request_key="late").value, 10)
        self.assertEqual(balances(self.budget)["overrun"], 1)
        self.assertEqual(balances(self.budget)["spent"], 5)
        with self.assertRaisesRegex(ValueError, "overrun"):
            reserve("A", "next", 6)

    def test_concurrent_reservations_cannot_overspend(self):
        gate = Barrier(2)
        def submit(sample):
            try:
                gate.wait(timeout=10)
                reserve("A", str(sample), sample, estimate=3)
                return True
            except ValueError:
                return False
            finally:
                connections.close_all()
        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertCountEqual(workers.map(submit, [3, 5]), [True, False])
        self.assertEqual(balances(self.budget)["reserved"], 3)
