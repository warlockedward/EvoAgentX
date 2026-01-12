
import unittest
import json
from evo_fastgpt_adapter import EvoToFastGPTAdapter

class TestEvoToFastGPTAdapter(unittest.TestCase):
    
    def test_basic_linear_flow(self):
        """
        Test a simple A -> B flow.
        """
        evo_workflow = {
            "nodes": [
                {
                    "name": "node_a",
                    "description": "Start Node",
                    "outputs": [{"name": "result_a", "type": "string"}]
                },
                {
                    "name": "node_b",
                    "description": "End Node",
                    "inputs": [{"name": "input_b", "type": "string"}],
                    "agents": [{"prompt": "Process {{ result_a }}"}]
                }
            ],
            "edges": [
                {"source": "node_a", "target": "node_b"}
            ]
        }
        
        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()
        
        # Check Node Count (Start Node + 2 Task Nodes)
        self.assertEqual(len(result["nodes"]), 3)
        # Check Edge Count (Start->A + A->B)
        self.assertEqual(len(result["edges"]), 2)
        
        # Check Layout (node_b should be to the right of node_a)
        start_node = next(n for n in result["nodes"] if n["flowNodeType"] == "workflowStart")
        node_a = next(n for n in result["nodes"] if n["name"] == "node_a")
        node_b = next(n for n in result["nodes"] if n["name"] == "node_b")
        
        self.assertLess(start_node["position"]["x"], node_a["position"]["x"])
        self.assertLess(node_a["position"]["x"], node_b["position"]["x"])
        
        # Check Variable Resolution
        # We expect {{ result_a }} to become {{ node_id_of_a.answerText }}
        node_a_id = node_a["nodeId"]
        expected_ref = f"{{{{{node_a_id}.answerText}}}}"
        
        system_prompt = next(inp["value"] for inp in node_b["inputs"] if inp["key"] == "systemPrompt")
        self.assertIn(expected_ref, system_prompt)

    def test_nested_property_access(self):
        """
        Test resolving {{ variable.property }} -> {{ nodeId.answer.property }}
        """
        evo_workflow = {
            "nodes": [
                {
                    "name": "api_node",
                    "outputs": [{"name": "json_data", "type": "object"}]
                },
                {
                    "name": "process_node",
                    "agents": [{"prompt": "Extract title: {{ json_data.title }} and id: {{ json_data.id }}"}]
                }
            ],
            "edges": [
                {"source": "api_node", "target": "process_node"}
            ]
        }
        
        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()
        
        api_node = next(n for n in result["nodes"] if n["name"] == "api_node")
        process_node = next(n for n in result["nodes"] if n["name"] == "process_node")
        
        api_id = api_node["nodeId"]
        system_prompt = next(inp["value"] for inp in process_node["inputs"] if inp["key"] == "systemPrompt")
        
        # Check regex replacement
        self.assertIn(f"{{{{{api_id}.answerText.title}}}}", system_prompt)
        self.assertIn(f"{{{{{api_id}.answerText.id}}}}", system_prompt)

    def test_branching_topology(self):
        """
        Test A -> B, A -> C layout.
        """
        evo_workflow = {
            "nodes": [
                {"name": "root"},
                {"name": "child_1"},
                {"name": "child_2"}
            ],
            "edges": [
                {"source": "root", "target": "child_1"},
                {"source": "root", "target": "child_2"}
            ]
        }
        
        adapter = EvoToFastGPTAdapter(evo_workflow)
        result = adapter.transform()
        
        root = next(n for n in result["nodes"] if n["name"] == "root")
        child_1 = next(n for n in result["nodes"] if n["name"] == "child_1")
        child_2 = next(n for n in result["nodes"] if n["name"] == "child_2")
        
        # Check X coordinates (Layers)
        # Start at 0, Root at > 0
        self.assertGreater(root["position"]["x"], 0)
        self.assertGreater(child_1["position"]["x"], root["position"]["x"])
        self.assertGreater(child_2["position"]["x"], root["position"]["x"])
        
        # Check Y coordinates (Spacing)
        # Children should not overlap in Y
        self.assertNotEqual(child_1["position"]["y"], child_2["position"]["y"])

    def test_cycle_handling(self):
        """
        Test that cycles don't crash the layout engine.
        A -> B -> A
        """
        evo_workflow = {
            "nodes": [
                {"name": "node_a"},
                {"name": "node_b"}
            ],
            "edges": [
                {"source": "node_a", "target": "node_b"},
                {"source": "node_b", "target": "node_a"}
            ]
        }
        
        # Should not raise RecursionError
        try:
            adapter = EvoToFastGPTAdapter(evo_workflow)
            result = adapter.transform()
            # Start Node + A + B = 3
            self.assertEqual(len(result["nodes"]), 3)
        except RecursionError:
            self.fail("Layout algorithm failed on cycle")

if __name__ == "__main__":
    unittest.main()
