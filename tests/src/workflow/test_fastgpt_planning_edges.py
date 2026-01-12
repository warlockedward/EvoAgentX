import unittest

from evoagentx.core.base_config import Parameter
from evoagentx.workflow.workflow_graph import WorkFlowEdge, WorkFlowGraph, WorkFlowNode
from evoagentx.workflow.workflow_generator import WorkFlowGenerator
from evoagentx.agents.task_planner import TaskPlanner
from evoagentx.agents.agent_generator import AgentGenerator
from evoagentx.models.base_model import BaseLLM
from evoagentx.models.model_configs import LLMConfig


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

        class _DummyLLMConfig(LLMConfig):
            llm_type: str = "DummyLLM"
            model: str = "dummy"

        class _DummyLLM(BaseLLM):
            def init_model(self):
                return None

            def formulate_messages(self, prompts, system_messages=None):
                return [[{"role": "user", "content": p}] for p in prompts]

            def single_generate(self, messages, **kwargs):
                raise AssertionError("LLM should not be called in this test")

            def batch_generate(self, batch_messages, **kwargs):
                raise AssertionError("LLM should not be called in this test")

        dummy_llm = _DummyLLM(_DummyLLMConfig())
        gen = WorkFlowGenerator(
            llm=dummy_llm,
            task_planner=TaskPlanner(llm=dummy_llm),
            agent_generator=AgentGenerator(llm=dummy_llm, tools=[]),
            workflow_reviewer=None,
        )
        out = gen.generate_agents(goal="x" * 20, workflow=wf)
        self.assertEqual(classify.agents, out.nodes[0].agents)

    def test_workflow_edge_condition_kept(self):
        e = WorkFlowEdge(source="a", target="b", condition="ok")
        self.assertEqual(e.condition, "ok")
