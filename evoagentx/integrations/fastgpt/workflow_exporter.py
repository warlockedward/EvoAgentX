from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Union

from .adapter import EvoToFastGPTAdapter
from .workflow_fixup import fixup_fastgpt_workflow
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ...workflow.workflow_graph import WorkFlowGraph


def export_fastgpt_workflow(
    workflow: Union[WorkFlowGraph, Mapping[str, Any]],
    *,
    default_model: str = "gpt-4o",
    include_user_guide: bool = True,
    deterministic_ids: bool = True,
) -> Dict[str, Any]:
    """
    Export an EvoAgentX WorkFlowGraph to a FastGPT-compatible workflow JSON
    using the robust EvoToFastGPTAdapter strategy.
    
    Args:
        workflow: The WorkFlowGraph instance or its dict representation.
        default_model: The LLM model to set for ChatNodes (default: gpt-4o).
        include_user_guide: Whether to include the 'System Config' node (User Guide).
        deterministic_ids: If True, generates stable IDs based on node names.
        
    Returns:
        A dictionary representing the FastGPT workflow JSON.
    """
    # 1. Prepare raw dictionary
    evo_dict = workflow.to_dict() if hasattr(workflow, "to_dict") else dict(workflow)
    
    # 2. Initialize the robust adapter
    # Note: adapter.py Logic handles layout, edges, variable references, and node types (tool, rag, classify, loop)
    adapter = EvoToFastGPTAdapter(
        evo_dict,
        default_model=default_model,
        include_user_guide=include_user_guide,
        deterministic_ids=deterministic_ids,
    )
    
    # 3. Transform
    # The adapter returns {"nodes": [...], "edges": [...]}
    raw_export = adapter.transform()
    
    # 4. Apply fixups
    # (Optional: ensure 'edges' key exists, etc.)
    final_json = fixup_fastgpt_workflow(raw_export)
    
    return final_json
