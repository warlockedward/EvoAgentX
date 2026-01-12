import unittest

from evoagentx.integrations.fastgpt import export_fastgpt_workflow


class TestFastGPTWorkflowExporterParams(unittest.TestCase):
    def test_include_user_guide_flag(self):
        evo = {
            "goal": "demo",
            "nodes": [{"name": "a", "agents": [{"prompt": "hi"}]}],
            "edges": [],
        }
        out = export_fastgpt_workflow(evo, include_user_guide=False, deterministic_ids=True)
        self.assertFalse(any(n.get("flowNodeType") == "userGuide" for n in out.get("nodes") or []))
        self.assertTrue(any(n.get("flowNodeType") == "workflowStart" for n in out.get("nodes") or []))

    def test_deterministic_ids(self):
        evo = {
            "goal": "demo",
            "nodes": [{"name": "a", "agents": [{"prompt": "hi"}]}, {"name": "b", "agents": [{"prompt": "yo"}]}],
            "edges": [{"source": "a", "target": "b"}],
        }
        out1 = export_fastgpt_workflow(evo, deterministic_ids=True)
        out2 = export_fastgpt_workflow(evo, deterministic_ids=True)

        def _by_name(out):
            return {n.get("name"): n.get("nodeId") for n in out.get("nodes") or [] if isinstance(n, dict) and n.get("name")}

        self.assertEqual(_by_name(out1), _by_name(out2))

    def test_default_model_override(self):
        evo = {
            "goal": "demo",
            "nodes": [{"name": "a", "agents": [{"prompt": "hi"}]}],
            "edges": [],
        }
        out = export_fastgpt_workflow(evo, default_model="gpt-4o-mini", deterministic_ids=True)
        a = next(n for n in out.get("nodes") or [] if n.get("name") == "a")
        model_inp = next((i for i in a.get("inputs") or [] if isinstance(i, dict) and i.get("key") == "model"), None)
        self.assertIsNotNone(model_inp)
        self.assertEqual(model_inp.get("value"), "gpt-4o-mini")


if __name__ == "__main__":
    unittest.main()

