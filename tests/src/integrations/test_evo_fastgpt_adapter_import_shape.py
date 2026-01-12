import json
import os
import tempfile
import unittest
from pathlib import Path

from evoagentx.integrations.fastgpt.adapter import EvoToFastGPTAdapter


class TestEvoFastGPTAdapterImportShape(unittest.TestCase):
    def test_ifelse_and_userselect_handles(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "node_catalog.json"
            p.write_text(
                json.dumps(
                    {
                        "source": "test",
                        "templates": {
                            "ifElseNode": {"flowNodeType": "ifElseNode", "inputs": [{"key": "ifElseList", "value": [{}, {}]}], "outputs": []},
                            "userSelect": {
                                "flowNodeType": "userSelect",
                                "inputs": [{"key": "userSelectOptions", "value": [{"key": "k1", "value": "v1"}]}],
                                "outputs": [{"id": "selectResult", "key": "selectResult", "type": "static"}],
                            },
                            "answerNode": {"flowNodeType": "answerNode", "inputs": [{"key": "text", "value": ""}], "outputs": []},
                        },
                        "counts": {"ifElseNode": 1, "userSelect": 1, "answerNode": 1},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(p)

            evo = {
                "nodes": [
                    {"name": "cond", "flowNodeType": "ifElseNode"},
                    {"name": "sel", "flowNodeType": "userSelect"},
                    {"name": "a", "flowNodeType": "answerNode"},
                ],
                "edges": [
                    {"source": "cond", "target": "sel", "condition": "IF"},
                    {"source": "sel", "target": "a"},
                ],
            }
            out = EvoToFastGPTAdapter(evo).transform()
            by_name = {n["name"]: n for n in out["nodes"] if isinstance(n, dict) and "name" in n}
            cond_id = by_name["cond"]["nodeId"]
            sel_id = by_name["sel"]["nodeId"]
            a_id = by_name["a"]["nodeId"]

            e1 = next(e for e in out["edges"] if e["source"] == cond_id and e["target"] == sel_id)
            self.assertEqual(e1["sourceHandle"], f"{cond_id}-source-IF")
            self.assertEqual(e1["targetHandle"], f"{sel_id}-target-left")

            e2 = next(e for e in out["edges"] if e["source"] == sel_id and e["target"] == a_id)
            self.assertEqual(e2["sourceHandle"], f"{sel_id}-source-k1")
            self.assertEqual(e2["targetHandle"], f"{a_id}-target-left")

    def test_loop_parent_and_children(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "node_catalog.json"
            p.write_text(
                json.dumps(
                    {
                        "source": "test",
                        "templates": {
                            "loop": {"flowNodeType": "loop", "inputs": [{"key": "childrenNodeIdList", "value": []}], "outputs": []},
                            "loopStart": {"flowNodeType": "loopStart", "inputs": [], "outputs": []},
                            "loopEnd": {"flowNodeType": "loopEnd", "inputs": [], "outputs": []},
                        },
                        "counts": {"loop": 1, "loopStart": 1, "loopEnd": 1},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(p)

            evo = {
                "nodes": [
                    {"name": "loop_container", "flowNodeType": "loop"},
                    {"name": "start", "flowNodeType": "loopStart", "fastgpt_parent": "loop_container"},
                    {"name": "end", "flowNodeType": "loopEnd", "fastgpt_parent": "loop_container"},
                ],
                "edges": [{"source": "start", "target": "end"}],
            }
            out = EvoToFastGPTAdapter(evo).transform()
            by_name = {n["name"]: n for n in out["nodes"] if isinstance(n, dict) and "name" in n}
            loop_id = by_name["loop_container"]["nodeId"]
            start_id = by_name["start"]["nodeId"]
            end_id = by_name["end"]["nodeId"]

            self.assertEqual(by_name["start"].get("parentNodeId"), loop_id)
            self.assertEqual(by_name["end"].get("parentNodeId"), loop_id)
            children = next(i for i in by_name["loop_container"]["inputs"] if i.get("key") == "childrenNodeIdList")["value"]
            self.assertIn(start_id, children)
            self.assertIn(end_id, children)
