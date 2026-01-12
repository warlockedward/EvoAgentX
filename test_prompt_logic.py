
from evoagentx.prompts.task_planner import TASK_PLANNING_ACTION_PROMPT, FASTGPT_INSTRUCTIONS
from evoagentx.actions.task_planning import TaskPlanning

def test_prompt_formatting():
    # Initialize TaskPlanning action
    action = TaskPlanning(llm=None) # Mock LLM not needed for prompt check
    
    # Test Inputs
    inputs = {
        "goal": "Test Goal",
        "history": "",
        "suggestion": "",
        "platform_instructions": FASTGPT_INSTRUCTIONS
    }
    
    # Format Prompt manually as execute() does
    prompt_params_names = ["goal", "history", "suggestion", "platform_instructions"]
    prompt_params_values = {param: inputs.get(param, "") for param in prompt_params_names}
    formatted_prompt = action.prompt.format(**prompt_params_values)
    
    # Verify instructions are present
    if "For FastGPT Platform:" in formatted_prompt:
        print("SUCCESS: FastGPT instructions found in prompt.")
    else:
        print("FAILURE: FastGPT instructions NOT found.")
        
    if "node types" in formatted_prompt.lower():
         print("SUCCESS: Node type instructions found.")

if __name__ == "__main__":
    try:
        test_prompt_formatting()
    except Exception as e:
        print(f"Error: {e}")
