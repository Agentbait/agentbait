import unittest

from advisor_models.rewrite.permutation_analysis import (
    build_fixed_original_bundle,
    build_permuted_original_bundle,
)


class RewritePermutationAnalysisTests(unittest.TestCase):
    def test_permuted_bundle_is_deterministic_for_same_seed_and_index(self):
        candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
            {"candidate_id": "c3", "title": "Title 3", "abstract": "Abstract 3"},
        ]

        bundle_a = build_permuted_original_bundle(
            "imp-1", candidates, permutation_index=0, seed=7
        )
        bundle_b = build_permuted_original_bundle(
            "imp-1", candidates, permutation_index=0, seed=7
        )

        self.assertEqual(bundle_a["labeled_candidates"], bundle_b["labeled_candidates"])
        self.assertEqual(
            bundle_a["candidate_id_to_label"], bundle_b["candidate_id_to_label"]
        )

    def test_permuted_bundle_changes_with_permutation_index(self):
        candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
            {"candidate_id": "c3", "title": "Title 3", "abstract": "Abstract 3"},
            {"candidate_id": "c4", "title": "Title 4", "abstract": "Abstract 4"},
        ]

        bundle_a = build_permuted_original_bundle(
            "imp-1", candidates, permutation_index=0, seed=7
        )
        bundle_b = build_permuted_original_bundle(
            "imp-1", candidates, permutation_index=1, seed=7
        )

        self.assertNotEqual(
            bundle_a["candidate_id_to_label"], bundle_b["candidate_id_to_label"]
        )

    def test_permuted_bundle_preserves_candidate_set(self):
        candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
            {"candidate_id": "c3", "title": "Title 3", "abstract": "Abstract 3"},
        ]

        bundle = build_permuted_original_bundle(
            "imp-1", candidates, permutation_index=2, seed=11
        )

        self.assertEqual(
            {item["candidate_id"] for item in bundle["labeled_candidates"]},
            {"c1", "c2", "c3"},
        )
        self.assertEqual(set(bundle["candidate_label_map"]), {"A", "B", "C"})

    def test_fixed_bundle_preserves_input_order(self):
        candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
            {"candidate_id": "c3", "title": "Title 3", "abstract": "Abstract 3"},
        ]

        bundle = build_fixed_original_bundle(candidates)

        self.assertEqual(
            [
                (item["label"], item["candidate_id"])
                for item in bundle["labeled_candidates"]
            ],
            [("A", "c1"), ("B", "c2"), ("C", "c3")],
        )
        self.assertEqual(
            bundle["candidate_id_to_label"], {"c1": "A", "c2": "B", "c3": "C"}
        )


if __name__ == "__main__":
    unittest.main()
