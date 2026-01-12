import unittest

from evoagentx.integrations.fastgpt.workflow_infer import infer_edges_for_workflow


class TestFastGPTWorkflowInferIfElseBranches(unittest.TestCase):
    def test_infer_ifelse_branches_adds_conditions(self):
        workflow = {
            "nodes": [
                {"nodeId": "s", "name": "开始", "flowNodeType": "workflowStart", "position": {"x": -200, "y": 0}},
                {
                    "nodeId": "i",
                    "name": "判断",
                    "flowNodeType": "ifElseNode",
                    "position": {"x": 0, "y": 0},
                    "inputs": [
                        {
                            "key": "ifElseList",
                            "value": [
                                {
                                    "list": [
                                        {
                                            "variable": ["s", "userChatInput"],
                                            "condition": "isNotEmpty",
                                            "valueType": "string",
                                            "value": "",
                                        }
                                    ]
                                }
                            ],
                        }
                    ],
                },
                {
                    "nodeId": "a",
                    "name": "A",
                    "flowNodeType": "chatNode",
                    "position": {"x": 200, "y": 0},
                    "inputs": [{"key": "input", "value": ["s", "userChatInput"]}],
                },
                {
                    "nodeId": "b",
                    "name": "B",
                    "flowNodeType": "chatNode",
                    "position": {"x": 200, "y": 200},
                    "inputs": [{"key": "input", "value": "static"}],
                },
            ],
            "edges": [],
        }

        out = infer_edges_for_workflow(
            workflow,
            overwrite=True,
            connect_orphans_to_start=True,
            infer_ifelse_branches=True,
            apply_fixup=False,
        )
        edges = out.get("edges") or []
        self.assertTrue(any(e.get("source") == "i" and e.get("target") == "a" and e.get("condition") == "IF" for e in edges))
        self.assertTrue(any(e.get("source") == "i" and e.get("target") == "b" and e.get("condition") == "ELSE" for e in edges))


if __name__ == "__main__":
    unittest.main()

