# FastGPT Workflow Generation Fix Plan

I have identified the issues causing the "irrelevant JSON" and "missing capabilities" (loops/if-else). 
1. **Generator Gap**: The `WorkFlowGenerator` prompts were missing instructions for `loop` structures, so the LLM wouldn't generate them.
2. **Exporter Gap**: The new `workflow_exporter.py` I created was too simple and ignored the robust logic already present in the existing `evo_fastgpt_adapter.py`.
3. **Integration Issue**: The robust adapter (`evo_fastgpt_adapter.py`) was sitting in the root directory, disconnected from the `evoagentx.integrations` package.

## Execution Plan

### 1. Enhance WorkFlowGenerator Prompts
- **Action**: Update `evoagentx/workflow/workflow_generator.py`.
- **Change**: Add specific instructions to `FASTGPT_INSTRUCTIONS` for generating **Loop** nodes (using `type="loop"`) and **Branching** (using `type="classify"` with `agents` for options). This ensures the LLM plans these structures.

### 2. Integrate Robust Adapter
- **Action**: Move/Refactor `evo_fastgpt_adapter.py` (currently in root) into `evoagentx/integrations/fastgpt/adapter.py`.
- **Reason**: This file contains the complex logic for layout, `ifElse`, `loop`, `rag`, and `tool` nodes that you need.
- **Fix**: Ensure it imports `FastGPTNodeCatalog` correctly from its new location.

### 3. Update Exporter Entry Point
- **Action**: Update `evoagentx/integrations/fastgpt/workflow_exporter.py`.
- **Change**: Rewrite `export_fastgpt_workflow` to use the `EvoToFastGPTAdapter` (from step 2) instead of the simplified logic. This binds the LLM's output to the correct FastGPT schema conversion.

### 4. Verify with Minimal Example
- **Action**: Run the `minimal_fastgpt_workflow_example.py` script.
- **Expectation**: It should now produce a `fastgpt_workflow_export.json` that contains rich node types (if the goal requires them) and correct FastGPT structure.

This approach preserves your core paradigm (`WorkFlowGenerator` -> `Graph` -> `Exporter`) while ensuring the output is a high-quality, executable FastGPT JSON.