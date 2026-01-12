import unittest

from evoagentx.integrations.fastgpt.adapter import EvoToFastGPTAdapter


class TestFastGPTAdapterTransform(unittest.TestCase):
    def test_basic_linear_flow(self):
        evo_workflow = {
            "nodes": [
                {
                    "name": "node_a",
                    "description": "Start Node",
                    "outputs": [{"name": "result_a", "type": "string"}],
                },
                {
                    "name": "node_b",
                    "description": "End Node",
                    "inputs": [{"name": "input_b", "type": "string"}],
                    "agents": [{"prompt": "Process {{ result_a }}"}],
                },
            ],
            "edges": [{"source": "node_a", "target": "node_b"}],
        }

        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()

        self.assertTrue(any(n.get("flowNodeType") == "userGuide" for n in result["nodes"]))
        self.assertTrue(any(n.get("flowNodeType") == "workflowStart" for n in result["nodes"]))

        node_a = next(n for n in result["nodes"] if n.get("name") == "node_a")
        node_b = next(n for n in result["nodes"] if n.get("name") == "node_b")
        start_node = next(n for n in result["nodes"] if n.get("flowNodeType") == "workflowStart")

        self.assertLess(start_node["position"]["x"], node_a["position"]["x"])
        self.assertLess(node_a["position"]["x"], node_b["position"]["x"])

        node_a_id = node_a["nodeId"]
        expected_ref = f"{{{{{node_a_id}.answerText}}}}"
        system_prompt = next(inp["value"] for inp in node_b["inputs"] if inp.get("key") == "systemPrompt")
        self.assertIn(expected_ref, system_prompt)

        self.assertEqual(len(result["edges"]), 2)

    def test_nested_property_access(self):
        evo_workflow = {
            "nodes": [
                {"name": "api_node", "outputs": [{"name": "json_data", "type": "object"}]},
                {
                    "name": "process_node",
                    "agents": [
                        {"prompt": "Extract title: {{ json_data.title }} and id: {{ json_data.id }}"}
                    ],
                },
            ],
            "edges": [{"source": "api_node", "target": "process_node"}],
        }

        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()

        api_node = next(n for n in result["nodes"] if n.get("name") == "api_node")
        process_node = next(n for n in result["nodes"] if n.get("name") == "process_node")

        api_id = api_node["nodeId"]
        system_prompt = next(inp["value"] for inp in process_node["inputs"] if inp.get("key") == "systemPrompt")

        self.assertIn(f"{{{{{api_id}.answerText.title}}}}", system_prompt)
        self.assertIn(f"{{{{{api_id}.answerText.id}}}}", system_prompt)

    def test_branching_topology(self):
        evo_workflow = {
            "nodes": [{"name": "root"}, {"name": "child_1"}, {"name": "child_2"}],
            "edges": [
                {"source": "root", "target": "child_1"},
                {"source": "root", "target": "child_2"},
            ],
        }

        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()

        root = next(n for n in result["nodes"] if n.get("name") == "root")
        child_1 = next(n for n in result["nodes"] if n.get("name") == "child_1")
        child_2 = next(n for n in result["nodes"] if n.get("name") == "child_2")

        self.assertGreater(root["position"]["x"], 0)
        self.assertGreater(child_1["position"]["x"], root["position"]["x"])
        self.assertGreater(child_2["position"]["x"], root["position"]["x"])
        self.assertNotEqual(child_1["position"]["y"], child_2["position"]["y"])

    def test_cycle_handling(self):
        evo_workflow = {
            "nodes": [{"name": "node_a"}, {"name": "node_b"}],
            "edges": [
                {"source": "node_a", "target": "node_b"},
                {"source": "node_b", "target": "node_a"},
            ],
        }

        try:
            adapter = EvoToFastGPTAdapter(evo_workflow)
            result = adapter.transform()
            self.assertGreaterEqual(len(result["nodes"]), 3)
        except RecursionError:
            self.fail("Layout algorithm failed on cycle")


if __name__ == "__main__":
    unittest.main()

