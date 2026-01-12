import json
import os

from evo_fastgpt_adapter import EvoToFastGPTAdapter


def main() -> None:
    evo_workflow = {
        "goal": "Zabbix Alert Handling",
        "nodes": [
            {
                "name": "rag_search",
                "description": "Search knowledge base for alert history and runbooks.",
                "type": "rag",
                "dataset_ids": ["dataset-placeholder-id"],
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "kb_context", "type": "string", "description": "KB context", "required": True}],
                "agents": [{"name": "rag_agent", "description": "KB Retriever", "prompt": "{{userChatInput}}"}],
            },
            {
                "name": "alert_analysis",
                "description": "Analyze alert with retrieved context and determine next steps.",
                "type": "chat",
                "inputs": [
                    {"name": "goal", "type": "string", "description": "User goal", "required": True},
                    {"name": "kb_context", "type": "string", "description": "KB context", "required": True},
                ],
                "outputs": [{"name": "analysis", "type": "string", "description": "Analysis", "required": True}],
                "agents": [
                    {
                        "name": "analyst",
                        "description": "Alert Analyst",
                        "prompt": "Alert: {{userChatInput}}\n\nKnowledge:\n{{kb_context}}\n\nProvide root cause analysis and what extra metrics might be needed.",
                    }
                ],
            },
            {
                "name": "check_completeness",
                "description": "Check whether information is sufficient to give a final solution.",
                "type": "classify",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [],
                "agents": [
                    {
                        "name": "classifier",
                        "description": "Classifier",
                        "prompt": "Based on the analysis below, decide if we have enough info.\n\n{{analysis}}",
                    },
                    {"key": "sufficient", "value": "sufficient", "label": "Sufficient"},
                    {"key": "insufficient", "value": "insufficient", "label": "Insufficient"},
                ],
            },
            {
                "name": "get_zabbix_item",
                "description": "Call Zabbix API tool to get additional metrics.",
                "type": "tool",
                "tool_name": "ZabbixGetItemValue",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "metric_value", "type": "string", "description": "Metric value", "required": True}],
                "agents": [
                    {
                        "name": "tool_runner",
                        "description": "Tool Runner",
                        "prompt": "Use the analysis to decide what item/metric to query.\n\n{{analysis}}",
                    }
                ],
            },
            {
                "name": "refine_analysis",
                "description": "Re-analyze with new metrics and produce the final solution.",
                "type": "chat",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "final_solution", "type": "string", "description": "Final solution", "required": True}],
                "agents": [
                    {
                        "name": "refiner",
                        "description": "Refining Analyst",
                        "prompt": "Previous analysis:\n{{analysis}}\n\nNew metric:\n{{metric_value}}\n\nNow provide final solution and concrete next actions.",
                    }
                ],
            },
            {
                "name": "generate_solution",
                "description": "Generate final solution when information is sufficient.",
                "type": "chat",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "final_solution", "type": "string", "description": "Final solution", "required": True}],
                "agents": [
                    {
                        "name": "solver",
                        "description": "Solution Generator",
                        "prompt": "Analysis:\n{{analysis}}\n\nProvide final solution and concrete next actions.",
                    }
                ],
            },
        ],
        "edges": [
            {"source": "rag_search", "target": "alert_analysis"},
            {"source": "alert_analysis", "target": "check_completeness"},
            {"source": "check_completeness", "target": "generate_solution", "condition": "sufficient"},
            {"source": "check_completeness", "target": "get_zabbix_item", "condition": "insufficient"},
            {"source": "get_zabbix_item", "target": "refine_analysis"},
        ],
    }

    fastgpt_json = EvoToFastGPTAdapter(evo_workflow).transform()

    out_path = os.path.abspath("zabbix_rag_workflow_regenerated.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
    print(out_path)


if __name__ == "__main__":
    main()

