import unittest

from evoagentx.core.base_config import Parameter
from evoagentx.workflow.workflow_graph import WorkFlowEdge, WorkFlowGraph, WorkFlowNode
from evoagentx.workflow.workflow_generator import WorkFlowGenerator
from evoagentx.agents.task_planner import TaskPlanner
from evoagentx.agents.agent_generator import AgentGenerator
from evoagentx.hitl.workflow_editor import MockLLM, MockLLMConfig


class TestFastGPTPlanningEdges(unittest.TestCase):
    def test_generate_agents_does_not_override_classify_branches(self):
        classify = WorkFlowNode(
            name="route",
            description="Route based on sufficiency",
            inputs=[Parameter(name="goal", type="string", required=True, description="goal")],
            outputs=[Parameter(name="route", type="string", required=True, description="route")],
            type="classify",
            agents=[{"key": "ok", "value": "ok", "label": "OK"}, {"key": "bad", "value": "bad", "label": "BAD"}],
        )
        wf = WorkFlowGraph(goal="x" * 20, nodes=[classify], edges=[])
        mock_llm = MockLLM(MockLLMConfig())
        gen = WorkFlowGenerator(
            llm=mock_llm,
            task_planner=TaskPlanner(llm=mock_llm),
            agent_generator=AgentGenerator(llm=mock_llm, tools=[]),
            workflow_reviewer=None,
        )
        out = gen.generate_agents(goal="x" * 20, workflow=wf)
        self.assertEqual(classify.agents, out.nodes[0].agents)

    def test_workflow_edge_condition_kept(self):
        e = WorkFlowEdge(source="a", target="b", condition="ok")
        self.assertEqual(e.condition, "ok")
