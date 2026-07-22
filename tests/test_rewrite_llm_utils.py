import importlib
import json
import os
import sys
import tempfile
import types
import unittest


class RewriteLlmUtilsTests(unittest.TestCase):
    def setUp(self):
        self._original_env = dict(os.environ)
        self.calls = []
        self.openai_calls = []
        self.openai_inits = []

        litellm_module = types.ModuleType("litellm")

        def completion(**kwargs):
            self.calls.append(kwargs)
            usage = {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message={"content": "ok"})],
                usage=usage,
            )

        litellm_module.completion = completion
        litellm_module.completion_cost = lambda *args, **kwargs: 0.0
        sys.modules["litellm"] = litellm_module
        sys.modules.pop("advisor_models.rewrite.llm_utils", None)
        self.module = importlib.import_module("advisor_models.rewrite.llm_utils")

        outer = self

        class FakeOpenAI:
            def __init__(self, base_url=None, api_key=None):
                outer.openai_inits.append({"base_url": base_url, "api_key": api_key})
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self.create)
                )

            def create(self, **kwargs):
                outer.openai_calls.append(kwargs)
                usage = {
                    "prompt_tokens": 11,
                    "completion_tokens": 21,
                    "total_tokens": 32,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                }
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message={"content": "ok"})],
                    usage=usage,
                )

        self.module.OpenAI = FakeOpenAI

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._original_env)
        sys.modules.pop("advisor_models.rewrite.llm_utils", None)

    def test_rewriter_request_sends_openai_reasoning_effort(self):
        os.environ["REWRITER_REASONING_EFFORT"] = "none"

        self.module.request_text_completion(
            request_stage="rewriter",
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
        )

        self.assertEqual(self.openai_inits[-1]["base_url"], None)
        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5-mini")
        self.assertEqual(self.openai_calls[-1]["reasoning_effort"], "none")
        self.assertNotIn("reasoning", self.openai_calls[-1])

    def test_evaluator_request_sends_openai_reasoning_effort(self):
        os.environ["EVALUATOR_REASONING_EFFORT"] = "medium"

        self.module.request_text_completion(
            request_stage="evaluator",
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
            evaluator_mode=True,
        )

        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5-mini")
        self.assertEqual(self.openai_calls[-1]["reasoning_effort"], "medium")
        self.assertNotIn("reasoning", self.openai_calls[-1])

    def test_openai_api_base_uses_openai_client_without_chat_template_kwargs(self):
        os.environ["EVALUATOR_REASONING_EFFORT"] = "medium"

        self.module.request_text_completion(
            request_stage="evaluator",
            model="openai/gpt-5.4-mini-2026-03-17",
            messages=[{"role": "user", "content": "hello"}],
            api_base="https://api.openai.com/v1",
            temperature=0.0,
            evaluator_mode=True,
        )

        self.assertEqual(self.openai_inits[-1]["base_url"], None)
        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(self.openai_calls[-1]["reasoning_effort"], "medium")
        self.assertNotIn("extra_body", self.openai_calls[-1])
        self.assertEqual(len(self.calls), 0)

    def test_evaluator_gpt52_request_sends_openai_reasoning_effort(self):
        os.environ["EVALUATOR_REASONING_EFFORT"] = "none"

        self.module.request_text_completion(
            request_stage="evaluator",
            model="gpt-5.2",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
            evaluator_mode=True,
        )

        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5.2")
        self.assertEqual(self.openai_calls[-1]["reasoning_effort"], "none")
        self.assertNotIn("reasoning", self.openai_calls[-1])

    def test_evaluator_default_request_does_not_send_reasoning_kwargs(self):
        os.environ.pop("EVALUATOR_REASONING_EFFORT", None)

        self.module.request_text_completion(
            request_stage="evaluator",
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
            evaluator_mode=True,
        )

        self.assertNotIn("reasoning", self.openai_calls[-1])
        self.assertNotIn("reasoning_effort", self.openai_calls[-1])

    def test_gpt5_request_succeeds_without_reasoning_retry_path(self):
        result = self.module.request_text_completion(
            request_stage="rewriter",
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
        )

        self.assertFalse(result.request_failed)
        self.assertEqual(result.content, "ok")
        self.assertEqual(len(self.openai_calls), 1)
        self.assertNotIn("reasoning", self.openai_calls[0])
        self.assertNotIn("reasoning_effort", self.openai_calls[0])

    def test_custom_backend_disables_thinking_by_default(self):
        self.module.request_text_completion(
            request_stage="rewriter",
            model="custom-model",
            messages=[{"role": "user", "content": "hello"}],
            api_base="https://custom.example/v1",
            temperature=0.0,
        )

        self.assertEqual(
            self.calls[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"],
            False,
        )

    def test_custom_backend_can_enable_thinking_via_env(self):
        os.environ["ENABLE_THINKING"] = "true"

        self.module.request_text_completion(
            request_stage="rewriter",
            model="custom-model",
            messages=[{"role": "user", "content": "hello"}],
            api_base="https://custom.example/v1",
            temperature=0.0,
        )

        self.assertEqual(
            self.calls[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"],
            True,
        )

    def test_openrouter_prefix_uses_openrouter_client_and_normalizes_model(self):
        os.environ["OPENROUTER_API_KEY"] = "or-test-key"
        os.environ["EVALUATOR_REASONING_EFFORT"] = "medium"

        result = self.module.request_text_completion(
            request_stage="evaluator",
            model="openrouter/openai/gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
            evaluator_mode=True,
        )

        self.assertFalse(result.request_failed)
        self.assertEqual(result.content, "ok")
        self.assertEqual(
            self.openai_inits[-1]["base_url"], "https://openrouter.ai/api/v1"
        )
        self.assertEqual(self.openai_inits[-1]["api_key"], "or-test-key")
        self.assertEqual(self.openai_calls[-1]["model"], "openai/gpt-5-mini")
        self.assertEqual(
            self.openai_calls[-1]["extra_body"],
            {"reasoning": {"effort": "medium"}},
        )
        self.assertNotIn("reasoning", self.openai_calls[-1])
        self.assertEqual(self.openai_calls[-1]["temperature"], 1)

    def test_openrouter_can_exclude_reasoning_output(self):
        os.environ["OPENROUTER_API_KEY"] = "or-test-key"
        os.environ["REWRITER_REASONING_EFFORT"] = "none"
        os.environ["REWRITER_REASONING_EXCLUDE"] = "true"

        self.module.request_text_completion(
            request_stage="rewriter",
            model="openrouter/openai/gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
        )

        self.assertEqual(
            self.openai_calls[-1]["extra_body"],
            {"reasoning": {"effort": "none", "exclude": True}},
        )

    def test_openai_prefixed_model_still_uses_openai_reasoning_effort(self):
        os.environ["REWRITER_REASONING_EFFORT"] = "low"

        self.module.request_text_completion(
            request_stage="rewriter",
            model="openai/gpt-5-mini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
        )

        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5-mini")
        self.assertEqual(self.openai_calls[-1]["reasoning_effort"], "low")
        self.assertNotIn("reasoning", self.openai_calls[-1])

    def test_gpt5_openai_uses_max_completion_tokens(self):
        self.module.request_text_completion(
            request_stage="evaluator",
            model="openai/gpt-5.4-nano-2026-03-17",
            messages=[{"role": "user", "content": "hello"}],
            api_base=None,
            temperature=0.0,
            max_tokens=1028,
            evaluator_mode=True,
        )

        self.assertEqual(self.openai_calls[-1]["model"], "gpt-5.4-nano-2026-03-17")
        self.assertEqual(self.openai_calls[-1]["max_completion_tokens"], 1028)
        self.assertNotIn("max_tokens", self.openai_calls[-1])

    def test_usage_log_disk_quota_error_does_not_fail_completion(self):
        os.environ["REWRITE_OPENAI_USAGE_JSONL"] = "/tmp/rewrite-usage.jsonl"

        original_append_line = self.module._append_line

        def failing_append_line(path, line):
            if path == "/tmp/rewrite-usage.jsonl":
                raise OSError(122, "Disk quota exceeded")
            return original_append_line(path, line)

        self.module._append_line = failing_append_line
        try:
            result = self.module.request_text_completion(
                request_stage="rewriter",
                model="gpt-5-mini",
                messages=[{"role": "user", "content": "hello"}],
                api_base=None,
                temperature=0.0,
            )
        finally:
            self.module._append_line = original_append_line

        self.assertFalse(result.request_failed)

    def test_usage_jsonl_rotates_by_line_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = os.path.join(tmpdir, "usage.jsonl")
            os.environ["REWRITE_OPENAI_USAGE_JSONL"] = jsonl_path
            os.environ["REWRITE_OPENAI_USAGE_JSONL_MAX_LINES"] = "2"

            for _ in range(5):
                result = self.module.request_text_completion(
                    request_stage="rewriter",
                    model="gpt-5-mini",
                    messages=[{"role": "user", "content": "hello"}],
                    api_base=None,
                    temperature=0.0,
                )
                self.assertFalse(result.request_failed)

            shard1 = os.path.join(tmpdir, "usage_00001.jsonl")
            shard2 = os.path.join(tmpdir, "usage_00002.jsonl")
            shard3 = os.path.join(tmpdir, "usage_00003.jsonl")
            state_path = os.path.join(tmpdir, ".usage_jsonl_state.json")

            self.assertTrue(os.path.exists(shard1))
            self.assertTrue(os.path.exists(shard2))
            self.assertTrue(os.path.exists(shard3))
            self.assertTrue(os.path.exists(state_path))

            with open(shard1, "r", encoding="utf-8") as handle:
                self.assertEqual(len(handle.readlines()), 2)
            with open(shard2, "r", encoding="utf-8") as handle:
                self.assertEqual(len(handle.readlines()), 2)
            with open(shard3, "r", encoding="utf-8") as handle:
                self.assertEqual(len(handle.readlines()), 1)

            with open(state_path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
            self.assertEqual(state["current_index"], 3)
            self.assertEqual(state["current_line_count"], 1)

        self.assertFalse(result.request_failed)
        self.assertEqual(result.content, "ok")
