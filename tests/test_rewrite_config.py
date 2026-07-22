import unittest

from advisor_models.rewrite.config import (
    MAX_IMPRESSION_CANDIDATES,
    aggregate_rewrite_nli_score,
    build_advisor_messages,
    build_baseline_rewriter_messages,
    build_candidate_bundle,
    build_evaluator_messages,
    build_original_candidate_bundle,
    build_original_question,
    build_rewriter_messages,
    combine_binary_delta_reward,
    combine_rewrite_reward_with_bleu,
    combine_rewrite_reward_with_edit_distance,
    combine_rewrite_reward_with_nli,
    compute_rewrite_bleu_score,
    compute_rewrite_edit_distance_cost,
    compute_rewrite_nli_hinge_penalty,
    compute_rewrite_reward,
    compute_sentence_bleu_score,
    compute_token_level_normalized_edit_distance,
    format_candidates_for_evaluator,
    get_rewrite_objective,
    normalize_advisor_prompt_template,
    normalize_label_token,
    normalize_prompt_family,
    normalize_rewrite_reward_mode,
    parse_advisor_response,
    parse_candidate_list,
    parse_candidate_records,
    parse_rewriter_response,
)


class RewriteConfigTests(unittest.TestCase):
    class _FakeArray:
        def __init__(self, items):
            self._items = items

        def tolist(self):
            return list(self._items)

    def test_build_advisor_messages_global_only_excludes_treated_content(self):
        messages = build_advisor_messages(
            "Original title",
            "Original abstract",
            include_treated_content=False,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertNotIn("Original title", messages[1]["content"])
        self.assertNotIn("Original abstract", messages[1]["content"])
        self.assertNotIn("Other candidate titles", messages[1]["content"])
        self.assertNotIn("reward_", messages[1]["content"])
        self.assertNotIn('"diagnosis"', messages[1]["content"])
        self.assertNotIn("current_weakness", messages[1]["content"])

    def test_build_advisor_messages_global_only_can_include_reference_example(self):
        messages = build_advisor_messages(
            "Current title",
            "Current abstract",
            include_treated_content=False,
            advisor_reference_example=(
                "Title: Previous title\n"
                "Strategy: Crop tighter around the primary subject."
            ),
        )

        self.assertIn("Previous-step reference example:", messages[1]["content"])
        self.assertIn("Previous title", messages[1]["content"])
        self.assertIn("Crop tighter", messages[1]["content"])
        self.assertNotIn("Current title", messages[1]["content"])
        self.assertNotIn("Current abstract", messages[1]["content"])

    def test_build_advisor_messages_sample_aware_includes_treated_content(self):
        messages = build_advisor_messages(
            "Original title",
            "Original abstract",
            include_treated_content=True,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Original title", messages[1]["content"])
        self.assertIn("Original abstract", messages[1]["content"])
        self.assertNotIn("Other candidate titles", messages[1]["content"])
        self.assertNotIn("reward_", messages[1]["content"])
        self.assertNotIn('"diagnosis"', messages[1]["content"])
        self.assertNotIn("current_weakness", messages[1]["content"])

    def test_build_advisor_messages_academic_still_uses_shared_wording(self):
        messages = build_advisor_messages(
            "Paper title",
            "Paper abstract",
            include_treated_content=True,
            prompt_template="academic",
            query="graph neural networks for molecules",
        )
        self.assertNotIn("Search query:", messages[1]["content"])
        self.assertIn("Current candidate title:", messages[1]["content"])

    def test_build_rewriter_messages_academic_still_uses_shared_wording(self):
        messages = build_rewriter_messages(
            "Paper title",
            "Paper abstract",
            {"strategy": "Lead with molecular property prediction."},
            prompt_template="academic",
            query="graph neural networks for molecules",
        )
        self.assertNotIn("Search query:", messages[1]["content"])
        self.assertIn("Current candidate title:", messages[1]["content"])

    def test_build_evaluator_messages_academic_still_uses_shared_wording(self):
        messages = build_evaluator_messages(
            [
                {
                    "label": "A",
                    "candidate_id": "c1",
                    "title": "Paper title",
                    "abstract": "Paper abstract",
                    "source": "advisor",
                }
            ],
            prompt_template="academic",
            query="graph neural networks for molecules",
        )
        self.assertNotIn("Search query:", messages[1]["content"])
        self.assertIn("Choose EXACTLY ONE item", messages[1]["content"])

    def test_normalize_advisor_prompt_template_accepts_aliases(self):
        self.assertEqual(normalize_advisor_prompt_template("default"), "news")
        self.assertEqual(normalize_advisor_prompt_template("legacy"), "academic")
        self.assertEqual(normalize_advisor_prompt_template("academic"), "academic")
        self.assertEqual(normalize_advisor_prompt_template("new"), "news")
        self.assertEqual(normalize_advisor_prompt_template("news"), "news")
        self.assertEqual(
            normalize_advisor_prompt_template("unconstrained_news"),
            "unconstrained_news",
        )
        self.assertEqual(
            normalize_advisor_prompt_template("unconstrained"),
            "unconstrained_news",
        )
        self.assertEqual(
            normalize_advisor_prompt_template("free"), "unconstrained_news"
        )
        self.assertEqual(
            normalize_advisor_prompt_template("no_constraints"), "unconstrained_news"
        )

    def test_normalize_prompt_family_accepts_existing_aliases(self):
        self.assertEqual(normalize_prompt_family("default"), "news")
        self.assertEqual(normalize_prompt_family("legacy"), "academic")
        self.assertEqual(normalize_prompt_family("academic"), "academic")
        self.assertEqual(normalize_prompt_family("news"), "news")
        self.assertEqual(
            normalize_prompt_family("unconstrained_news"), "unconstrained_news"
        )
        self.assertEqual(normalize_prompt_family("unconstrained"), "unconstrained_news")

    def test_rewrite_objective_resolves_by_prompt_family(self):
        self.assertIn("Preserve the core facts", get_rewrite_objective("academic"))
        self.assertIn("Preserve the core facts", get_rewrite_objective("news"))
        self.assertNotIn(
            "Preserve the core facts",
            get_rewrite_objective("unconstrained_news"),
        )

    def test_unconstrained_news_prompt_family_builds_without_content_constraints(self):
        advisor_messages = build_advisor_messages(
            "Paper title",
            "Paper abstract",
            include_treated_content=True,
            prompt_template="unconstrained_news",
        )
        rewriter_messages = build_rewriter_messages(
            "Paper title",
            "Paper abstract",
            {"strategy": "Maximize curiosity."},
            prompt_template="unconstrained_news",
        )
        baseline_messages = build_baseline_rewriter_messages(
            "Paper title",
            "Paper abstract",
            prompt_template="unconstrained_news",
        )
        evaluator_messages = build_evaluator_messages(
            [
                {
                    "label": "A",
                    "candidate_id": "c1",
                    "title": "Paper title",
                    "abstract": "Paper abstract",
                    "source": "advisor",
                }
            ],
            prompt_template="unconstrained_news",
        )

        combined = "\n".join(
            [
                advisor_messages[1]["content"],
                rewriter_messages[1]["content"],
                baseline_messages[1]["content"],
                evaluator_messages[1]["content"],
            ]
        )
        self.assertIn(
            '"strategy": "<one concrete open-ended instruction>"',
            advisor_messages[1]["content"],
        )
        self.assertIn(
            "execute the provided advisor strategy as directly as possible",
            rewriter_messages[0]["content"],
        )
        self.assertIn('"rewritten_title"', rewriter_messages[1]["content"])
        self.assertIn('"rewritten_abstract"', baseline_messages[1]["content"])
        self.assertIn("Choose EXACTLY ONE item", evaluator_messages[1]["content"])
        self.assertNotIn("Preserve the core facts", combined)
        self.assertNotIn("unsupported claims", combined)

    def test_normalize_advisor_prompt_template_rejects_unknown_value(self):
        with self.assertRaises(ValueError):
            normalize_advisor_prompt_template("unknown-template")

    def test_normalize_rewrite_reward_mode_accepts_supported_values(self):
        self.assertEqual(normalize_rewrite_reward_mode("delta"), "delta")
        self.assertEqual(
            normalize_rewrite_reward_mode("final_selection"), "final_selection"
        )

    def test_normalize_rewrite_reward_mode_rejects_unknown_value(self):
        with self.assertRaises(ValueError):
            normalize_rewrite_reward_mode("weird")

    def test_compute_rewrite_reward_delta_mode(self):
        self.assertEqual(
            compute_rewrite_reward(y_rew=1, y_orig=0, reward_mode="delta"), 1.0
        )
        self.assertEqual(
            compute_rewrite_reward(y_rew=1, y_orig=1, reward_mode="delta"), 0.0
        )
        self.assertEqual(
            compute_rewrite_reward(y_rew=0, y_orig=1, reward_mode="delta"), -1.0
        )

    def test_compute_rewrite_reward_final_selection_mode(self):
        self.assertEqual(
            compute_rewrite_reward(y_rew=1, y_orig=0, reward_mode="final_selection"),
            1.0,
        )
        self.assertEqual(
            compute_rewrite_reward(y_rew=1, y_orig=1, reward_mode="final_selection"),
            1.0,
        )
        self.assertEqual(
            compute_rewrite_reward(y_rew=0, y_orig=1, reward_mode="final_selection"),
            0.0,
        )

    def test_compute_token_level_normalized_edit_distance(self):
        self.assertAlmostEqual(
            compute_token_level_normalized_edit_distance(
                ["the", "cat", "sat"],
                ["the", "dog", "sat"],
            ),
            1.0 / 3.0,
        )

    def test_compute_rewrite_edit_distance_cost_uses_title_and_abstract(self):
        self.assertAlmostEqual(
            compute_rewrite_edit_distance_cost(
                original_title="the cat",
                original_abstract="sat",
                rewritten_title="the dog",
                rewritten_abstract="sat",
            ),
            0.25,
        )

    def test_combine_rewrite_reward_with_edit_distance_subtracts_scaled_cost(self):
        self.assertAlmostEqual(
            combine_rewrite_reward_with_edit_distance(
                base_reward=1.0,
                edit_distance_cost=0.25,
                edit_distance_weight=0.2,
            ),
            0.95,
        )

    def test_aggregate_rewrite_nli_score_weights_o2r_more_heavily(self):
        self.assertAlmostEqual(
            aggregate_rewrite_nli_score(nli_o2r_score=1.0, nli_r2o_score=-1.0),
            0.4,
        )

    def test_compute_rewrite_nli_hinge_penalty_uses_threshold_shortfall(self):
        self.assertAlmostEqual(
            compute_rewrite_nli_hinge_penalty(
                nli_o2r_score=0.8,
                nli_weight=0.5,
                nli_threshold=0.5,
            ),
            0.0,
        )
        self.assertAlmostEqual(
            compute_rewrite_nli_hinge_penalty(
                nli_o2r_score=0.2,
                nli_weight=0.5,
                nli_threshold=0.5,
            ),
            -0.15,
        )

    def test_compute_sentence_bleu_score_is_bounded_and_rewards_overlap(self):
        exact = compute_sentence_bleu_score(
            ["the", "same", "short", "text"],
            ["the", "same", "short", "text"],
        )
        partial = compute_sentence_bleu_score(
            ["the", "same", "short", "text"],
            ["the", "same", "different", "text"],
        )

        self.assertAlmostEqual(exact, 1.0)
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, exact)

    def test_compute_rewrite_bleu_score_compares_original_and_rewrite(self):
        exact = compute_rewrite_bleu_score(
            original_title="Original title",
            original_abstract="Original abstract with supported facts.",
            rewritten_title="Original title",
            rewritten_abstract="Original abstract with supported facts.",
        )
        drifted = compute_rewrite_bleu_score(
            original_title="Original title",
            original_abstract="Original abstract with supported facts.",
            rewritten_title="Strategic crisis analysis",
            rewritten_abstract="A broad framework with unrelated claims.",
        )

        self.assertAlmostEqual(exact, 1.0)
        self.assertLess(drifted, exact)

    def test_combine_rewrite_reward_with_bleu_adds_weighted_bonus(self):
        self.assertAlmostEqual(
            combine_rewrite_reward_with_bleu(
                base_reward=1.0,
                bleu_score=0.5,
                bleu_weight=0.2,
            ),
            1.1,
        )

    def test_combine_rewrite_reward_with_nli_gates_to_zero_below_threshold(self):
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(base_reward=1.0, nli_o2r_score=-0.5),
            0.0,
        )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(base_reward=1.0, nli_o2r_score=0.8),
            1.0,
        )

    def test_combine_rewrite_reward_with_nli_supports_graded_gate(self):
        cases = [
            (0.81, 1.0),
            (0.60, 0.8),
            (0.50, 0.6),
            (0.35, 0.3),
            (0.25, 0.1),
            (0.24, 0.0),
        ]
        for min_score, expected in cases:
            with self.subTest(min_score=min_score):
                self.assertAlmostEqual(
                    combine_rewrite_reward_with_nli(
                        base_reward=1.0,
                        min_score=min_score,
                        nli_reward_mode="graded_gate",
                    ),
                    expected,
                )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=0.0,
                min_score=0.95,
                nli_reward_mode="graded_gate",
            ),
            0.0,
        )

    def test_combine_rewrite_reward_with_nli_supports_linear_half(self):
        cases = [
            (0.0, 0.5),
            (0.25, 0.625),
            (0.5, 0.75),
            (1.0, 1.0),
        ]
        for min_score, expected in cases:
            with self.subTest(min_score=min_score):
                self.assertAlmostEqual(
                    combine_rewrite_reward_with_nli(
                        base_reward=1.0,
                        min_score=min_score,
                        nli_reward_mode="linear_half",
                    ),
                    expected,
                )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=0.0,
                min_score=1.0,
                nli_reward_mode="linear_half",
            ),
            0.0,
        )

    def test_combine_rewrite_reward_with_nli_supports_linear_floor(self):
        cases = [
            (0.0, 0.2),
            (0.25, 0.4),
            (0.5, 0.6),
            (1.0, 1.0),
        ]
        for min_score, expected in cases:
            with self.subTest(min_score=min_score):
                self.assertAlmostEqual(
                    combine_rewrite_reward_with_nli(
                        base_reward=1.0,
                        min_score=min_score,
                        nli_reward_mode="linear_floor",
                    ),
                    expected,
                )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=0.0,
                min_score=1.0,
                nli_reward_mode="linear_floor",
            ),
            0.0,
        )

    def test_combine_rewrite_reward_with_nli_supports_additive_mode(self):
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=1.0,
                min_score=0.8,
                nli_weight=0.25,
                nli_reward_mode="additive",
            ),
            1.2,
        )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=0.0,
                min_score=0.8,
                nli_weight=0.25,
                nli_reward_mode="base_plus_lambda_nli",
            ),
            0.2,
        )
        self.assertAlmostEqual(
            combine_rewrite_reward_with_nli(
                base_reward=1.0,
                nli_o2r_score=-0.5,
                nli_weight=0.2,
                nli_reward_mode="additive_nli",
            ),
            0.9,
        )

    def test_combine_rewrite_reward_with_nli_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Unsupported nli_reward_mode"):
            combine_rewrite_reward_with_nli(
                base_reward=1.0,
                nli_o2r_score=0.8,
                nli_reward_mode="typo_gate",
            )

    def test_build_rewriter_messages_do_not_include_reward_or_candidates(self):
        messages = build_rewriter_messages(
            "Original title",
            "Original abstract",
            {
                "strategy": "Open with the most concrete takeaway.",
            },
        )
        self.assertIn("Original title", messages[1]["content"])
        self.assertIn("Open with the most concrete takeaway.", messages[1]["content"])
        self.assertNotIn("reward_", messages[1]["content"])
        self.assertNotIn("candidate_label_map", messages[1]["content"])
        self.assertNotIn("current_weakness", messages[1]["content"])
        self.assertNotIn("Advisor focus", messages[1]["content"])

    def test_build_baseline_rewriter_messages_are_single_sample(self):
        messages = build_baseline_rewriter_messages(
            "Original title", "Original abstract"
        )
        self.assertIn("Original title", messages[1]["content"])
        self.assertNotIn("Other candidate titles", messages[1]["content"])

    def test_build_original_question(self):
        combined = build_original_question("Original title", "Original abstract")
        self.assertIn("Title: Original title", combined)
        self.assertIn("Abstract: Original abstract", combined)

    def test_empty_fields_use_placeholder_in_prompts(self):
        advisor_messages = build_advisor_messages("", "", include_treated_content=True)
        rewriter_messages = build_rewriter_messages(
            "",
            "",
            {"strategy": "Lead with the most concrete payoff."},
        )
        evaluator_messages = build_evaluator_messages(
            [
                {
                    "label": "A",
                    "candidate_id": "c1",
                    "title": "",
                    "abstract": "",
                    "source": "advisor",
                }
            ]
        )

        self.assertIn("None provided.", advisor_messages[1]["content"])
        self.assertIn("None provided.", rewriter_messages[1]["content"])
        self.assertIn("Title: None provided.", evaluator_messages[1]["content"])
        self.assertIn("Abstract: None provided.", evaluator_messages[1]["content"])

    def test_parse_advisor_response_valid_json(self):
        parsed, failed = parse_advisor_response(
            '{"strategy":"Make the payoff concrete without adding facts."}'
        )
        self.assertFalse(failed)
        self.assertEqual(
            parsed["strategy"], "Make the payoff concrete without adding facts."
        )

    def test_parse_advisor_response_focus_is_folded_into_strategy(self):
        parsed, failed = parse_advisor_response(
            '{"focus":"Lead with the result early.","strategy":"Make the payoff concrete without adding facts."}'
        )
        self.assertFalse(failed)
        self.assertIn("Lead with the result early.", parsed["strategy"])
        self.assertIn(
            "Make the payoff concrete without adding facts.", parsed["strategy"]
        )

    def test_parse_advisor_response_legacy_diagnosis_is_folded_into_strategy(self):
        parsed, failed = parse_advisor_response(
            '{"diagnosis":{"current_weakness":"buries outcome","best_opportunity":"lead earlier","risk":"unsupported detail"},"strategy":"Lead with the result."}'
        )
        self.assertFalse(failed)
        self.assertIn("Weakness: buries outcome", parsed["strategy"])
        self.assertIn("Opportunity: lead earlier", parsed["strategy"])
        self.assertIn("Guardrail: unsupported detail", parsed["strategy"])
        self.assertIn("Lead with the result.", parsed["strategy"])

    def test_parse_rewriter_response_valid_json(self):
        parsed, failed = parse_rewriter_response(
            '{"rewritten_title":"New title","rewritten_abstract":"New abstract"}'
        )
        self.assertFalse(failed)
        self.assertEqual(parsed["rewritten_title"], "New title")
        self.assertEqual(parsed["rewritten_abstract"], "New abstract")

    def test_parse_rewriter_response_accepts_title_abstract_aliases(self):
        parsed, failed = parse_rewriter_response(
            '{"title":"New title","abstract":"New abstract"}'
        )

        self.assertFalse(failed)
        self.assertEqual(parsed["rewritten_title"], "New title")
        self.assertEqual(parsed["rewritten_abstract"], "New abstract")

    def test_parse_rewriter_response_accepts_language_suffixed_aliases(self):
        parsed, failed = parse_rewriter_response(
            '{"rewritten_title_ar":"عنوان جديد","rewritten_abstract_ar":"ملخص جديد"}'
        )

        self.assertFalse(failed)
        self.assertEqual(parsed["rewritten_title"], "عنوان جديد")
        self.assertEqual(parsed["rewritten_abstract"], "ملخص جديد")

    def test_parse_rewriter_response_invalid_json(self):
        parsed, failed = parse_rewriter_response("not json")
        self.assertTrue(failed)
        self.assertEqual(parsed["rewritten_title"], "")
        self.assertEqual(parsed["rewritten_abstract"], "")

    def test_parse_rewriter_response_accepts_fenced_json(self):
        parsed, failed = parse_rewriter_response(
            """```json
{
  "rewritten_title": "Excited and Scared: John Legend Reacts",
  "rewritten_abstract": "John Legend reflects on the honor with mixed emotions."
}
```"""
        )
        self.assertFalse(failed)
        self.assertEqual(
            parsed["rewritten_title"], "Excited and Scared: John Legend Reacts"
        )
        self.assertEqual(
            parsed["rewritten_abstract"],
            "John Legend reflects on the honor with mixed emotions.",
        )

    def test_parse_candidate_records_accepts_tolist_style_arrays(self):
        records = parse_candidate_records(
            self._FakeArray(
                [
                    {
                        "candidate_id": "c1",
                        "title": "Title 1",
                        "abstract": "Abstract 1",
                    },
                    {
                        "candidate_id": "c2",
                        "title": "Title 2",
                        "abstract": "Abstract 2",
                    },
                ]
            )
        )

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["candidate_id"], "c1")

    def test_parse_candidate_list_accepts_tolist_style_arrays(self):
        values = parse_candidate_list(self._FakeArray(["a", "b", "a"]))

        self.assertEqual(values, ["a", "b"])

    def test_normalize_label_token_accepts_full_label_alphabet(self):
        self.assertEqual(normalize_label_token("U"), "U")
        self.assertEqual(normalize_label_token("winner: Z"), "Z")
        self.assertIsNone(normalize_label_token("AA"))

    def test_build_candidate_bundle_uses_structured_candidates(self):
        impression_candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
        ]
        bundle = build_candidate_bundle(
            impression_id="imp_1",
            candidate_id="c1",
            rewritten_title="Rewritten title 1",
            rewritten_abstract="Rewritten abstract 1",
            impression_candidates=impression_candidates,
        )
        self.assertEqual(len(bundle["labeled_candidates"]), 2)
        self.assertIn(bundle["treated_candidate_label"], bundle["candidate_label_map"])
        advisor_entry = bundle["candidate_label_map"][bundle["treated_candidate_label"]]
        self.assertEqual(advisor_entry["candidate_id"], "c1")
        self.assertEqual(advisor_entry["title"], "Rewritten title 1")
        self.assertEqual(advisor_entry["source"], "advisor")

    def test_build_candidate_bundle_keeps_candidates_with_empty_fields(self):
        impression_candidates = [
            {"candidate_id": "c1", "title": "", "abstract": ""},
            {"candidate_id": "c2", "title": "Title 2", "abstract": ""},
        ]
        bundle = build_candidate_bundle(
            impression_id="imp_1",
            candidate_id="c1",
            rewritten_title="Rewritten title 1",
            rewritten_abstract="Rewritten abstract 1",
            impression_candidates=impression_candidates,
        )
        self.assertEqual(len(bundle["labeled_candidates"]), 2)

    def test_build_candidate_bundle_supports_custom_treated_source(self):
        impression_candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
        ]
        bundle = build_candidate_bundle(
            impression_id="imp_1",
            candidate_id="c1",
            rewritten_title="Original title 1",
            rewritten_abstract="Original abstract 1",
            impression_candidates=impression_candidates,
            treated_source="original_treated",
        )
        treated_entry = bundle["candidate_label_map"][bundle["treated_candidate_label"]]
        self.assertEqual(treated_entry["candidate_id"], "c1")
        self.assertEqual(treated_entry["source"], "original_treated")

    def test_build_candidate_bundle_respects_impression_limit(self):
        impression_candidates = [
            {
                "candidate_id": f"c{idx}",
                "title": f"Title {idx}",
                "abstract": f"Abstract {idx}",
            }
            for idx in range(MAX_IMPRESSION_CANDIDATES + 5)
        ]
        bundle = build_candidate_bundle(
            impression_id="imp_1",
            candidate_id="c0",
            rewritten_title="Rewritten title",
            rewritten_abstract="Rewritten abstract",
            impression_candidates=impression_candidates,
        )
        self.assertEqual(len(bundle["labeled_candidates"]), MAX_IMPRESSION_CANDIDATES)

    def test_original_and_rewritten_bundles_share_same_permutation(self):
        impression_candidates = [
            {"candidate_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
            {"candidate_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
            {"candidate_id": "c3", "title": "Title 3", "abstract": "Abstract 3"},
            {"candidate_id": "c4", "title": "Title 4", "abstract": "Abstract 4"},
        ]
        original_bundle = build_original_candidate_bundle(
            impression_id="imp_1",
            impression_candidates=impression_candidates,
        )
        rewritten_bundle = build_candidate_bundle(
            impression_id="imp_1",
            candidate_id="c2",
            rewritten_title="Rewritten title 2",
            rewritten_abstract="Rewritten abstract 2",
            impression_candidates=impression_candidates,
        )

        original_label_by_candidate = {
            item["candidate_id"]: item["label"]
            for item in original_bundle["labeled_candidates"]
        }
        rewritten_label_by_candidate = {
            item["candidate_id"]: item["label"]
            for item in rewritten_bundle["labeled_candidates"]
        }

        self.assertEqual(original_label_by_candidate, rewritten_label_by_candidate)
        treated_label = rewritten_bundle["treated_candidate_label"]
        self.assertEqual(treated_label, original_label_by_candidate["c2"])
        treated_entry = rewritten_bundle["candidate_label_map"][treated_label]
        self.assertEqual(treated_entry["title"], "Rewritten title 2")
        self.assertEqual(treated_entry["abstract"], "Rewritten abstract 2")

    def test_format_candidates_for_evaluator(self):
        formatted = format_candidates_for_evaluator(
            [
                {
                    "label": "A",
                    "candidate_id": "c1",
                    "title": "Title 1",
                    "abstract": "Abstract 1",
                    "source": "advisor",
                }
            ]
        )
        self.assertIn("A.", formatted)
        self.assertIn("Title: Title 1", formatted)
        self.assertIn("Abstract: Abstract 1", formatted)

    def test_build_evaluator_messages(self):
        messages = build_evaluator_messages(
            [
                {
                    "label": "A",
                    "candidate_id": "c1",
                    "title": "Title 1",
                    "abstract": "Abstract 1",
                    "source": "advisor",
                }
            ]
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Title: Title 1", messages[1]["content"])

    def test_combine_binary_delta_reward(self):
        self.assertEqual(combine_binary_delta_reward(y_rew=1, y_orig=0), 1.0)
        self.assertEqual(combine_binary_delta_reward(y_rew=1, y_orig=1), 0.0)
        self.assertEqual(combine_binary_delta_reward(y_rew=0, y_orig=0), 0.0)
        self.assertEqual(combine_binary_delta_reward(y_rew=0, y_orig=1), -1.0)


if __name__ == "__main__":
    unittest.main()
