
import json
import uuid
import sys
import os

# Add current directory to path to allow imports
sys.path.append(os.getcwd())

from evo_fastgpt_adapter import NodeFactory, EvoToFastGPTAdapter

def generate_id(prefix="node"):
    return f"{prefix}-{str(uuid.uuid4())[:8]}"

def create_classify_node(node_id, name, description, agents):
    """
    Manually create a FastGPT Classify Node
    """
    return {
        "nodeId": node_id,
        "name": name,
        "intro": description,
        "avatar": "/imgs/module/classify.png",
        "flowNodeType": "classifyNode",
        "inputs": [
            {"key": "model", "value": "gpt-4o", "type": "string", "label": "Model"},
            {"key": "systemPrompt", "value": "", "type": "string", "label": "System Prompt"},
            {"key": "history", "value": 6, "type": "number", "label": "History"},
            {"key": "userChatInput", "value": "", "type": "string", "label": "User Input"},
            {"key": "agents", "value": agents, "type": "custom", "label": "Classify Agents"}
        ],
        "outputs": [
            {"id": agent["key"], "key": agent["key"], "label": agent["label"], "type": "source"} 
            for agent in agents
        ]
    }

def main():
    nodes = []
    edges = []
    
    # 1. Start Node
    start_node_id = generate_id("start")
    start_node = {
        "nodeId": start_node_id,
        "name": "Zabbix 告警输入",
        "intro": "接收来自 Zabbix 的告警 JSON 数据",
        "avatar": "/imgs/workflow/start.png",
        "flowNodeType": "workflowStart",
        "position": {"x": 0, "y": 200},
        "inputs": [
            {"key": "userChatInput", "value": "", "type": "string", "label": "Alert JSON"}
        ],
        "outputs": [
            {"id": "userChatInput", "key": "userChatInput", "label": "Alert JSON", "type": "source"}
        ]
    }
    nodes.append(start_node)

    # 2. RAG Search Node (Knowledge Base)
    rag_node_id = generate_id("rag")
    # Assuming we have a dataset ID, using a placeholder
    dataset_ids = ["dataset-placeholder-id"] 
    rag_node = NodeFactory.create_dataset_search_node(
        rag_node_id, 
        "运维知识库检索", 
        "检索相关的运维处理历史和文档", 
        "{{start.userChatInput}}", # This needs to be resolved to reference start node
        dataset_ids
    )
    # Fix input reference manually
    for inp in rag_node["inputs"]:
        if inp["key"] == "userChatInput":
            inp["value"] = f"{{{{{start_node_id}.userChatInput}}}}"
    
    rag_node["position"] = {"x": 600, "y": 200}
    nodes.append(rag_node)

    # Edge: Start -> RAG
    edges.append({
        "source": start_node_id,
        "target": rag_node_id,
        "sourceHandle": f"{start_node_id}-source-userChatInput",
        "targetHandle": f"{rag_node_id}-target-userChatInput"
    })

    # 3. Preliminary Analysis Node (LLM)
    analysis_node_id = generate_id("analysis")
    analysis_prompt = """
    你是一个运维专家。请根据以下Zabbix告警信息和知识库检索结果，分析故障原因。
    
    告警信息:
    {{alert_info}}
    
    知识库参考:
    {{knowledge}}
    
    请判断当前信息是否足以给出确切的处理建议。
    如果信息不足，请列出需要查询的额外指标。
    """
    
    analysis_node = NodeFactory.create_chat_node(
        analysis_node_id,
        "初步故障分析",
        "结合知识库分析告警",
        analysis_prompt
    )
    
    # Resolve variables
    # {{alert_info}} -> Start Node
    # {{knowledge}} -> RAG Node
    resolved_prompt = analysis_prompt.replace("{{alert_info}}", f"{{{{{start_node_id}.userChatInput}}}}") \
                                     .replace("{{knowledge}}", f"{{{{{rag_node_id}.quote}}}}")
    
    # Update system prompt
    analysis_node["inputs"].append({
        "key": "systemPrompt",
        "value": resolved_prompt,
        "type": "string",
        "label": "System Prompt"
    })
    
    analysis_node["position"] = {"x": 1200, "y": 200}
    nodes.append(analysis_node)

    # Edge: RAG -> Analysis
    edges.append({
        "source": rag_node_id,
        "target": analysis_node_id,
        "sourceHandle": f"{rag_node_id}-source-quote",
        "targetHandle": f"{analysis_node_id}-target-systemPrompt" # Usually ChatNode triggers on input
    })

    # 4. Classify Node (Information Sufficient?)
    classify_node_id = generate_id("classify")
    classify_agents = [
        {"key": "sufficient", "value": "sufficient", "label": "信息充足"},
        {"key": "insufficient", "value": "insufficient", "label": "信息不全"}
    ]
    
    classify_node = create_classify_node(
        classify_node_id,
        "信息完整性判断",
        "判断是否需要回调Zabbix获取更多信息",
        classify_agents
    )
    
    # Set input for classification
    for inp in classify_node["inputs"]:
        if inp["key"] == "userChatInput":
            inp["value"] = f"{{{{{analysis_node_id}.answer}}}}"
        if inp["key"] == "systemPrompt":
            inp["value"] = "请根据分析结果，判断信息是否充足。如果明确提到需要额外指标或无法判断，则分类为'信息不全'。"

    classify_node["position"] = {"x": 1800, "y": 200}
    nodes.append(classify_node)

    # Edge: Analysis -> Classify
    edges.append({
        "source": analysis_node_id,
        "target": classify_node_id,
        "sourceHandle": f"{analysis_node_id}-source-answer",
        "targetHandle": f"{classify_node_id}-target-userChatInput"
    })

    # Branch A: Sufficient -> Final Output
    final_node_id = generate_id("final")
    final_node = NodeFactory.create_chat_node(
        final_node_id,
        "生成处理建议",
        "输出最终处理方案",
        "基于以上分析，给出详细的处理步骤和建议。\n\n分析内容: {{analysis}}"
    )
    
    # Resolve var
    final_prompt = final_node["_raw_prompt"].replace("{{analysis}}", f"{{{{{analysis_node_id}.answer}}}}")
    final_node["inputs"].append({
        "key": "systemPrompt",
        "value": final_prompt,
        "type": "string",
        "label": "System Prompt"
    })
    
    final_node["position"] = {"x": 2400, "y": 0} # Top branch
    nodes.append(final_node)

    # Edge: Classify (Sufficient) -> Final
    edges.append({
        "source": classify_node_id,
        "target": final_node_id,
        "sourceHandle": f"{classify_node_id}-source-sufficient",
        "targetHandle": f"{final_node_id}-target-systemPrompt"
    })

    # Branch B: Insufficient -> Zabbix Tool -> Second Analysis -> Final
    # 5. Tool Node (Zabbix Callback)
    tool_node_id = generate_id("tool")
    tool_node = NodeFactory.create_plugin_node(
        tool_node_id,
        "Zabbix 数据回调",
        "调用Zabbix API获取额外指标",
        "{{analysis_result}}",
        "ZabbixGetItemValue" # Plugin ID / Tool Name
    )
    
    # Resolve var
    # Input to tool is the analysis result which contains what to query
    for inp in tool_node["inputs"]:
        if inp["key"] == "input":
            inp["value"] = f"{{{{{analysis_node_id}.answer}}}}"
            
    tool_node["position"] = {"x": 2400, "y": 400} # Bottom branch
    nodes.append(tool_node)

    # Edge: Classify (Insufficient) -> Tool
    edges.append({
        "source": classify_node_id,
        "target": tool_node_id,
        "sourceHandle": f"{classify_node_id}-source-insufficient",
        "targetHandle": f"{tool_node_id}-target-input"
    })

    # 6. Second Analysis (Iterative Refinement)
    refine_node_id = generate_id("refine")
    refine_prompt = """
    这是补充的Zabbix监控数据:
    {{new_data}}
    
    结合之前的分析:
    {{prev_analysis}}
    
    请重新评估故障原因并给出最终建议。
    """
    
    refine_node = NodeFactory.create_chat_node(
        refine_node_id,
        "二次分析与建议",
        "结合新数据给出最终建议",
        refine_prompt
    )
    
    # Resolve vars
    # {{new_data}} -> Tool Node Result
    # {{prev_analysis}} -> Analysis Node Answer
    resolved_refine = refine_prompt.replace("{{new_data}}", f"{{{{{tool_node_id}.text}}}}") \
                                   .replace("{{prev_analysis}}", f"{{{{{analysis_node_id}.answer}}}}")
    
    refine_node["inputs"].append({
        "key": "systemPrompt",
        "value": resolved_refine,
        "type": "string",
        "label": "System Prompt"
    })
    
    refine_node["position"] = {"x": 3000, "y": 400}
    nodes.append(refine_node)

    # Edge: Tool -> Refine
    edges.append({
        "source": tool_node_id,
        "target": refine_node_id,
        "sourceHandle": f"{tool_node_id}-source-result",
        "targetHandle": f"{refine_node_id}-target-systemPrompt"
    })

    # Construct Final JSON
    workflow_json = {
        "nodes": nodes,
        "edges": edges
    }
    
    # Output
    output_path = "zabbix_rag_workflow.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(workflow_json, f, indent=2, ensure_ascii=False)
    
    print(f"Successfully generated workflow JSON at: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    main()
