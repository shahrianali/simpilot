import unittest

from simpilot import engine
from simpilot.policies import resolve_policies, resolve_reference
from simpilot.protocol import match


class PolicyVariantTests(unittest.TestCase):
    def setUp(self):
        self.pair = resolve_policies({})
        self.third = dict(id="random_replica", label="Random replica", strategy="random",
                          version=1, parameters={"seed_offset": 1})
        self.rows = {f"id-{i}": ([float(i), float(i % 5)], float(i % 13)) for i in range(200)}
        self.parts = engine.partition({rid: rid for rid in self.rows}, 4101, 10)
        self.budget = {"initial": 10, "batch": 3, "total": 14}

    def run_variants(self, variants):
        traces = engine.compare(self.rows, self.parts, self.budget, [11], policies=variants)
        return {trace["policy"]: trace for trace in traces}

    def test_insertion_and_reordering_preserve_each_trajectory(self):
        original = self.run_variants(None)
        variants = [self.third, *reversed(self.pair)]
        expanded = self.run_variants(variants)
        reordered = self.run_variants(list(reversed(variants)))
        for policy, trace in expanded.items():
            match(trace, reordered[policy])
        for policy, trace in original.items():
            match(trace, expanded[policy])

        baseline = expanded["random"]
        replica = expanded["random_replica"]
        self.assertEqual(replica["history"][0], baseline["history"][0])
        self.assertNotEqual(replica["history"][1]["seed"], baseline["history"][1]["seed"])
        self.assertNotEqual(replica["history"][1]["new_ids"], baseline["history"][1]["new_ids"])
        for trace in expanded.values():
            self.assertEqual([len(event["new_ids"]) for event in trace["history"]], [10, 3, 1])
            self.assertEqual([point["forest"] for point in trace["checkpoints"]],
                             [point["forest"] for point in baseline["checkpoints"]])

    def test_params_change_the_random_stream_but_display_names_do_not(self):
        initial = self.run_variants([self.third])["random_replica"]
        renamed = self.run_variants([self.third | {"label": "New caption"}])["random_replica"]
        match(initial, renamed)
        changed = self.run_variants([self.third | {"parameters": {"seed_offset": 2}}])["random_replica"]
        self.assertEqual(initial["history"][0], changed["history"][0])
        self.assertNotEqual(initial["history"][1]["seed"], changed["history"][1]["seed"])

    def test_unrevealed_pool_labels_do_not_change_any_variant(self):
        variants = [*self.pair, self.third, dict(id="hybrid", strategy="disagreement_diversity",
                                                 version=1, parameters={})]
        variants += [dict(id=k, strategy=k, version=1, parameters={}) for k in ("gsx", "igs")]
        reference = self.run_variants(variants)
        bought = {rid for trace in reference.values() for event in trace["history"]
                  for rid in event["new_ids"]}
        hidden = set(self.parts["pool"]) - bought
        self.assertTrue(hidden)
        for rid in hidden:
            features, target = self.rows[rid]
            self.rows[rid] = (features, target + 1000)
        changed = self.run_variants(variants)
        for policy, trace in reference.items():
            match(trace, changed[policy])

    def test_invalid_variants_are_rejected_before_training(self):
        invalid = [None, [], ["random"], [self.third, self.third], [self.third | {"id": "../random"}],
                   [self.third | {"version": True}], [self.third | {"version": 2}],
                   [self.third | {"strategy": []}], [self.third | {"parameters": []}],
                   [self.third | {"parameters": {"seed_offset": -1}}],
                   [self.third | {"parameters": {"seed_offset": True}}],
                   [self.pair[1] | {"parameters": {"seed_offset": 2}}],
                   [self.third | {"label": "a" * 81}], [self.third | {"label": chr(10)}],
                   [self.third | {"extra": "unknown"}]]
        for policies in invalid:
            with self.subTest(policies=policies), self.assertRaises(ValueError):
                resolve_policies({"policies": policies})

    def test_reference_is_explicit_or_the_configured_random_id(self):
        cfg = {"policies": [self.third, *self.pair]}
        self.assertEqual(resolve_reference(cfg, resolve_policies(cfg)), "random")
        cfg = {"policies": [self.third], "reference_policy": "random_replica"}
        self.assertEqual(resolve_reference(cfg, resolve_policies(cfg)), "random_replica")
        for cfg in ({"policies": [self.third]}, {"reference_policy": "random"},
                    {"policies": self.pair, "reference_policy": "unknown"}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                resolve_reference(cfg, resolve_policies(cfg))
