import json
import unittest
from pathlib import Path

from evoagentx.integrations.fastgpt.workflow_fixup import fixup_fastgpt_workflow


class TestFastGPTWorkflowFixup(unittest.TestCase):
    def test_fixup_is_idempotent_on_exported_workflows(self):
        repo_root = Path(__file__).resolve().parents[3]
        exported = [
            repo_root / "Wonderful_workflow_corpus" / "电话开单.json",
            repo_root / "康乃馨【现场版】.json",
        ]
        for p in exported:
            obj = json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))
            once = fixup_fastgpt_workflow(json.loads(json.dumps(obj, ensure_ascii=False)))
            twice = fixup_fastgpt_workflow(json.loads(json.dumps(once, ensure_ascii=False)))
            self.assertEqual(json.dumps(once, sort_keys=True, ensure_ascii=False), json.dumps(twice, sort_keys=True, ensure_ascii=False))

    def test_fixup_fills_ifelse_handles(self):
        wf = {
            "nodes": [
                {
                    "nodeId": "if1",
                    "name": "cond",
                    "flowNodeType": "ifElseNode",
                    "inputs": [{"key": "ifElseList", "value": [{}, {}]}],
                },
                {"nodeId": "a", "name": "a", "flowNodeType": "answerNode"},
                {"nodeId": "b", "name": "b", "flowNodeType": "answerNode"},
            ],
            "edges": [
                {"source": "if1", "target": "a", "condition": "IF"},
                {"source": "if1", "target": "b", "condition": "ELSE"},
            ],
        }
        fixed = fixup_fastgpt_workflow(wf)
        e1, e2 = fixed["edges"]
        self.assertEqual(e1["sourceHandle"], "if1-source-IF")
        self.assertEqual(e1["targetHandle"], "a-target-left")
        self.assertEqual(e2["sourceHandle"], "if1-source-ELSE")
        self.assertEqual(e2["targetHandle"], "b-target-left")

    def test_fixup_fills_userselect_handles(self):
        wf = {
            "nodes": [
                {
                    "nodeId": "sel1",
                    "name": "sel",
                    "flowNodeType": "userSelect",
                    "inputs": [{"key": "userSelectOptions", "value": [{"key": "k1", "value": "v1"}, {"key": "k2", "value": "v2"}]}],
                },
                {"nodeId": "a", "name": "a", "flowNodeType": "answerNode"},
            ],
            "edges": [{"source": "sel1", "target": "a"}],
        }
        fixed = fixup_fastgpt_workflow(wf)
        self.assertEqual(fixed["edges"][0]["sourceHandle"], "sel1-source-k1")
        self.assertEqual(fixed["edges"][0]["targetHandle"], "a-target-left")

    def test_fixup_loop_parent_and_children_resolution(self):
        wf = {
            "nodes": [
                {
                    "nodeId": "loop_id",
                    "name": "loop",
                    "flowNodeType": "loop",
                    "inputs": [{"key": "childrenNodeIdList", "value": ["name:child"]}],
                },
                {"nodeId": "child_id", "name": "child", "flowNodeType": "loopStart", "parentNodeId": "name:loop"},
            ],
            "edges": [{"source": "loop_id", "target": "child_id"}],
        }
        fixed = fixup_fastgpt_workflow(wf)
        loop_node = next(n for n in fixed["nodes"] if n["nodeId"] == "loop_id")
        child_node = next(n for n in fixed["nodes"] if n["nodeId"] == "child_id")
        children = next(i for i in loop_node["inputs"] if i.get("key") == "childrenNodeIdList")["value"]
        self.assertEqual(children, ["child_id"])
        self.assertEqual(child_node["parentNodeId"], "loop_id")
