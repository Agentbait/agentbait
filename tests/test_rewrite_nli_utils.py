import unittest

from advisor_models.rewrite.nli_utils import (
    _is_minicheck_flan_t5_model,
    compute_nli_probabilities,
    is_contentful_sentence,
    is_missing_abstract,
    resolve_nli_label_indices,
    score_bidirectional_rewrite_nli,
    score_sentence_rewrite_nli,
    split_rewrite_claim_sentences,
    split_sentences_for_nli,
)


class RewriteNliUtilsTests(unittest.TestCase):
    def test_resolve_nli_label_indices_does_not_assume_fixed_order(self):
        indices = resolve_nli_label_indices(
            {
                0: "neutral",
                1: "contradiction",
                2: "entailment",
            }
        )

        self.assertEqual(indices, {"entailment": 2, "neutral": 0, "contradiction": 1})

    def test_compute_nli_probabilities_uses_label_mapping(self):
        probs = compute_nli_probabilities(
            [0.0, 2.0, 1.0],
            {
                0: "neutral",
                1: "contradiction",
                2: "entailment",
            },
        )

        self.assertGreater(probs["contradiction"], probs["entailment"])
        self.assertGreater(probs["entailment"], probs["neutral"])
        self.assertAlmostEqual(
            probs["score"],
            probs["entailment"] - probs["contradiction"],
        )

    def test_recognizes_minicheck_flan_t5_aliases(self):
        self.assertTrue(_is_minicheck_flan_t5_model("lytang/MiniCheck-Flan-T5-Large"))
        self.assertTrue(_is_minicheck_flan_t5_model("flan-t5-large"))
        self.assertFalse(_is_minicheck_flan_t5_model("tasksource/ModernBERT-base-nli"))

    def test_score_bidirectional_rewrite_nli_only_scores_o2r_and_zeroes_r2o(self):
        calls = []

        class FakeScorer:
            def score(self, *, premise, hypothesis, max_length):
                calls.append((premise, hypothesis, max_length))
                return {
                    "entailment": 0.8,
                    "neutral": 0.15,
                    "contradiction": 0.05,
                    "score": 0.75,
                }

        original_getter = score_bidirectional_rewrite_nli.__globals__[
            "_get_local_nli_scorer"
        ]
        score_bidirectional_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
            lambda model_name, device: FakeScorer()
        )
        try:
            scores = score_bidirectional_rewrite_nli(
                original_title="Original title",
                original_abstract="Original abstract",
                rewritten_title="Rewritten title",
                rewritten_abstract="Rewritten abstract",
                model_name="tasksource/ModernBERT-base-nli",
                max_length=256,
                device="cpu",
            )
        finally:
            score_bidirectional_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
                original_getter
            )

        self.assertAlmostEqual(scores["reward_nli_o2r_score"], 0.75)
        self.assertEqual(scores["reward_nli_r2o_score"], 0.0)
        self.assertAlmostEqual(scores["reward_nli_score"], 0.75)
        self.assertEqual(len(calls), 1)

    def test_split_rewrite_claim_sentences_keeps_title_and_abstract_separate(self):
        claims = split_rewrite_claim_sentences(
            "A title without punctuation. It still stays one title claim.",
            "This first abstract sentence has enough context for the checker. This second abstract sentence also has enough context!",
        )

        self.assertEqual(
            [(claim["section"], claim["index"], claim["text"]) for claim in claims],
            [
                (
                    "title",
                    0,
                    "A title without punctuation. It still stays one title claim.",
                ),
                (
                    "abstract",
                    0,
                    "This first abstract sentence has enough context for the checker.",
                ),
                (
                    "abstract",
                    1,
                    "This second abstract sentence also has enough context!",
                ),
            ],
        )

    def test_split_rewrite_claim_sentences_does_not_split_common_abbreviations(self):
        claims = split_rewrite_claim_sentences(
            "Public impeachment hearing on Ukraine policy begins — watch three U.S. diplomats and a U.S.\nambassador testify",
            "Dr. Smith met Sen. Jones in St. Louis to discuss the hearing. No. 1 seed wins again after a long postseason matchup. They discussed U.K. policy during a public meeting.",
        )

        self.assertEqual(
            [(claim["section"], claim["index"], claim["text"]) for claim in claims],
            [
                (
                    "title",
                    0,
                    "Public impeachment hearing on Ukraine policy begins — watch three U.S. diplomats and a U.S. ambassador testify",
                ),
                (
                    "abstract",
                    0,
                    "Dr. Smith met Sen. Jones in St. Louis to discuss the hearing.",
                ),
                (
                    "abstract",
                    1,
                    "No. 1 seed wins again after a long postseason matchup.",
                ),
                ("abstract", 2, "They discussed U.K. policy during a public meeting."),
            ],
        )

    def test_split_sentences_for_nli_protects_dotted_acronyms_and_common_abbreviations(
        self,
    ):
        self.assertEqual(
            split_sentences_for_nli(
                "Dr. Smith met U.S. officials in D.C. No. 1 seed wins again. Next sentence."
            ),
            [
                "Dr. Smith met U.S. officials in D.C. No. 1 seed wins again.",
                "Next sentence.",
            ],
        )
        self.assertEqual(
            split_sentences_for_nli(
                "No. 1 seed wins again after a long game. Next sentence."
            ),
            ["No. 1 seed wins again after a long game.", "Next sentence."],
        )

    def test_split_rewrite_claim_sentences_filters_short_abstract_fragments(self):
        claims = split_rewrite_claim_sentences(
            "Public impeachment hearing on Ukraine policy begins",
            "policy toward Ukraine. diplomats and a U.S.\nambassador testify. This complete abstract sentence has enough context to audit.",
        )

        self.assertEqual(
            [(claim["section"], claim["index"], claim["text"]) for claim in claims],
            [
                ("title", 0, "Public impeachment hearing on Ukraine policy begins"),
                (
                    "abstract",
                    2,
                    "This complete abstract sentence has enough context to audit.",
                ),
            ],
        )

    def test_is_contentful_sentence_uses_word_and_character_thresholds(self):
        self.assertFalse(is_contentful_sentence("policy toward Ukraine."))
        self.assertFalse(
            is_contentful_sentence("diplomats and a U.S. ambassador testify.")
        )
        self.assertTrue(
            is_contentful_sentence(
                "This complete abstract sentence has enough context to audit."
            )
        )

    def test_is_missing_abstract_detects_none_provided_markers(self):
        self.assertTrue(is_missing_abstract(None))
        self.assertTrue(is_missing_abstract(""))
        self.assertTrue(is_missing_abstract("None provided"))
        self.assertTrue(is_missing_abstract(" N/A "))
        self.assertFalse(is_missing_abstract("A real abstract is available."))

    def test_score_sentence_rewrite_nli_uses_min_sentence_score(self):
        calls = []

        class FakeScorer:
            def score(self, *, premise, hypothesis, max_length):
                calls.append((premise, hypothesis, max_length))
                score = 0.25 if "unsupported" in hypothesis else 0.8
                return {
                    "entailment": score,
                    "neutral": 0.1,
                    "contradiction": 1.0 - score,
                    "score": score,
                }

        original_getter = score_sentence_rewrite_nli.__globals__[
            "_get_local_nli_scorer"
        ]
        score_sentence_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
            lambda model_name, device: FakeScorer()
        )
        try:
            scores = score_sentence_rewrite_nli(
                original_title="Original title",
                original_abstract="Original abstract",
                rewritten_title="Supported rewrite title",
                rewritten_abstract="Supported abstract sentence with enough context for scoring. unsupported new claim with enough words and length to score.",
                model_name="lytang/MiniCheck-Flan-T5-Large",
                max_length=256,
                device="cpu",
            )
        finally:
            score_sentence_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
                original_getter
            )

        self.assertEqual(len(calls), 3)
        self.assertAlmostEqual(scores["reward_nli_o2r_score"], 0.25)
        self.assertAlmostEqual(scores["reward_nli_score"], 0.25)
        self.assertEqual(scores["reward_nli_sentence_count"], 3)
        self.assertEqual(
            [row["section"] for row in scores["reward_nli_sentence_scores"]],
            ["title", "abstract", "abstract"],
        )

    def test_score_sentence_rewrite_nli_ignores_rewritten_abstract_when_original_missing(
        self,
    ):
        calls = []

        class FakeScorer:
            def score(self, *, premise, hypothesis, max_length):
                calls.append((premise, hypothesis, max_length))
                return {
                    "entailment": 0.8,
                    "neutral": 0.1,
                    "contradiction": 0.2,
                    "score": 0.8,
                }

        original_getter = score_sentence_rewrite_nli.__globals__[
            "_get_local_nli_scorer"
        ]
        score_sentence_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
            lambda model_name, device: FakeScorer()
        )
        try:
            scores = score_sentence_rewrite_nli(
                original_title="Original title",
                original_abstract="None provided",
                rewritten_title="Supported rewrite title",
                rewritten_abstract="This generated abstract has no original abstract evidence and should be ignored.",
                model_name="lytang/MiniCheck-Flan-T5-Large",
                max_length=256,
                device="cpu",
            )
        finally:
            score_sentence_rewrite_nli.__globals__["_get_local_nli_scorer"] = (
                original_getter
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "Supported rewrite title")
        self.assertEqual(scores["reward_nli_sentence_count"], 1)
        self.assertEqual(scores["reward_nli_sentence_scores"][0]["section"], "title")


if __name__ == "__main__":
    unittest.main()
