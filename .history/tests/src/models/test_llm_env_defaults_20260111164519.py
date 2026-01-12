import os
import unittest

from evoagentx.models.factory import build_openai_llm_from_env


class TestLLMEnvDefaults(unittest.TestCase):
    def test_default_timeout_and_max_tokens(self):
        prev = dict(os.environ)
        try:
            os.environ["OPENAI_API_KEY"] = "test"
            os.environ.pop("OPENAI_BASE_URL", None)
            os.environ["OPENAI_MODEL"] = "gpt-4o"
            os.environ.pop("OPENAI_TIMEOUT", None)
            os.environ.pop("WORKFLOW_LLM_TIMEOUT", None)
            os.environ.pop("OPENAI_MAX_TOKENS", None)
            os.environ.pop("WORKFLOW_LLM_MAX_TOKENS", None)

            llm = build_openai_llm_from_env(load_env=False, timeout=None, max_tokens=None, output_response=False)
            self.assertEqual(int(llm.config.timeout), 600)
            self.assertEqual(int(llm.config.max_tokens), 8192)
        finally:
            os.environ.clear()
            os.environ.update(prev)

