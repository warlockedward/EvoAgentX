import unittest

from evoagentx.models.openai_model import _extract_json_snippet, _split_reasoning_and_final


class TestThinkingOutputSplit(unittest.TestCase):
    def test_extract_json_fenced_code(self):
        s = "thought...\n```json\n{\"a\": 1}\n```\nmore"
        self.assertEqual(_extract_json_snippet(s), "{\"a\": 1}")

    def test_split_final_marker_english(self):
        reasoning = "step1...\nstep2...\nFinal: pong"
        r, final = _split_reasoning_and_final(reasoning)
        self.assertIn("step1", r)
        self.assertEqual(final, "pong")

    def test_split_final_marker_chinese(self):
        reasoning = "分析...\n最终答案：好的"
        _, final = _split_reasoning_and_final(reasoning)
        self.assertEqual(final, "好的")

    def test_split_fallback_last_line(self):
        reasoning = "分析...\n结论在最后\npong"
        _, final = _split_reasoning_and_final(reasoning)
        self.assertEqual(final, "pong")

