import unittest

from evoagentx.core.base_config import Parameter
from evoagentx.workflow.workflow_graph import WorkFlowEdge, WorkFlowGraph, WorkFlowNode
from evoagentx.workflow.workflow_generator import WorkFlowGenerator


class _StubAgentGenerator:
    agent_generation_action_name = "AgentGeneration"

    def execute(self, *args, **kwargs):
        raise AssertionError("agent_generator.execute should not be called for classify nodes")

class _StubTaskPlanner:
    pass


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
        gen = WorkFlowGenerator(llm=None, task_planner=_StubTaskPlanner(), agent_generator=_StubAgentGenerator(), workflow_reviewer=None)
        out = gen.generate_agents(goal="x" * 20, workflow=wf)
        self.assertEqual(classify.agents, out.nodes[0].agents)

    def test_workflow_edge_condition_kept(self):
        e = WorkFlowEdge(source="a", target="b", condition="ok")
        self.assertEqual(e.condition, "ok")
