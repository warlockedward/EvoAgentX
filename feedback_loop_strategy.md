
# Feedback Loop Integration Strategy

## Overview
This document outlines the strategy for integrating FastGPT's user feedback mechanisms with EvoAgentX's optimization engine (`/optimize-prompt`).

## Architecture
The loop consists of three phases: **Capture**, **Optimize**, and **Deploy**.

### 1. Capture (FastGPT Side)
FastGPT needs to capture "Negative Feedback" (Thumb Down) events on specific Chat Nodes.

**Trigger Points**:
- User clicks "Thumb Down" on a message.
- Node execution throws an Error (System Log).

**Data Payload**:
When a trigger occurs, FastGPT should construct the following payload:
```json
{
  "nodeId": "node-uuid-1234",
  "current_system_prompt": "You are a helpful assistant...",
  "user_input": "Summarize this article",
  "ai_output": "I cannot do that.",
  "feedback_tag": "bad_response", 
  "feedback_text": "The summary is too short and missed key points."
}
```

### 2. Optimize (Evo-Service Side)
FastGPT calls the `POST /optimize-prompt` endpoint on Evo-Service.

**Optimization Logic (Simulated TextGrad)**:
- Evo-Service analyzes the `feedback_text` against the `current_system_prompt`.
- It applies a "gradient" update (meta-prompting) to adjust the prompt instructions.
- Example: If feedback says "too short", the optimizer adds "Ensure comprehensive coverage of all sections."

### 3. Deploy (Shadow Mode)
To ensure stability, we do NOT overwrite the production prompt immediately.

**Shadow Versioning**:
1. FastGPT receives the `optimized_prompt`.
2. FastGPT creates a **Shadow Copy** of the workflow (or just the node config).
3. The Shadow Version is tagged with `is_shadow=true`.
4. **Traffic Splitting**: 
   - 90% of requests go to the Main Version.
   - 10% of requests go to the Shadow Version (Canary).
5. **Promotion**:
   - If Shadow Version receives positive feedback > threshold, it promotes to Main.

## Implementation Checklist
- [ ] Add webhook trigger in FastGPT's feedback controller.
- [ ] Implement `ShadowWorkflow` schema in FastGPT database.
- [ ] Configure traffic splitting logic in FastGPT execution engine.
