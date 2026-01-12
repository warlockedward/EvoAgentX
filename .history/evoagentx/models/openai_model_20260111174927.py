import asyncio
import json
import os
import sys
import time
import re
from json import JSONDecoder
from tenacity import (
  retry,
  stop_after_attempt,
  wait_random_exponential,
)
from openai import OpenAI, Stream
from openai.types.chat import ChatCompletion
from typing import Optional, List, Tuple
from litellm import token_counter, cost_per_token
from ..core.registry import register_model
from .model_configs import OpenAILLMConfig
from .base_model import BaseLLM
from .model_utils import Cost, cost_manager, get_openai_model_cost 
from ..tools.tool import Toolkit
from ..core.logging import logger


_JSON_DECODER = JSONDecoder()


def _extract_json_snippet(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None

    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE):
        cand = (m.group(1) or "").strip()
        if not cand:
            continue
        try:
            _JSON_DECODER.raw_decode(cand)
            return cand
        except Exception:
            continue

    starts: List[int] = []
    for ch in ("{", "["):
        i = s.find(ch)
        while i != -1:
            starts.append(i)
            i = s.find(ch, i + 1)
    starts.sort()

    for i in starts[:200]:
        try:
            _, end = _JSON_DECODER.raw_decode(s[i:])
            return s[i : i + end]
        except Exception:
            continue
    return None


def _split_reasoning_and_final(reasoning: str) -> Tuple[str, str]:
    s = reasoning if isinstance(reasoning, str) else ""
    s = s.strip()
    if not s:
        return "", ""

    snippet = _extract_json_snippet(s)
    if snippet is not None:
        return s, snippet.strip()

    patterns = [
        r"(?:^|\n)\s*Final\s*:\s*(.+)\s*$",
        r"(?:^|\n)\s*Answer\s*:\s*(.+)\s*$",
        r"(?:^|\n)\s*最终答案\s*[:：]\s*(.+)\s*$",
        r"(?:^|\n)\s*结论\s*[:：]\s*(.+)\s*$",
        r"(?:^|\n)\s*最终结论\s*[:：]\s*(.+)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m and isinstance(m.group(1), str) and m.group(1).strip():
            return s, m.group(1).strip()

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return s, ""
    last = lines[-1]
    if len(last) <= 500:
        return s, last
    return s, ""


@register_model(config_cls=OpenAILLMConfig, alias=["openai_llm"])
class OpenAILLM(BaseLLM):

    def init_model(self):
        config: OpenAILLMConfig = self.config
        self._client = self._init_client(config) # OpenAI(api_key=config.openai_key)
        self._last_reasoning = ""
        self._default_ignore_fields = [
            "llm_type", "output_response", "openai_key", "deepseek_key", "anthropic_key", 
            "gemini_key", "meta_llama_key", "openrouter_key", "openrouter_base", "perplexity_key", 
            "groq_key", "openai_base_url"
        ] # parameters in OpenAILLMConfig that are not OpenAI models' input parameters 
        if self.config.model not in get_openai_model_cost():
            strict = (os.getenv("OPENAI_STRICT_MODEL_VALIDATION") or "").strip() in {"1", "true", "True"}
            if strict and (not self.config.openai_base_url):
                raise KeyError(f"'{self.config.model}' is not a valid OpenAI model name!")
            logger.warning(
                f"Unknown model name for cost estimation: {self.config.model}. "
                f"Proceeding without strict validation."
            )
    
    def _init_client(self, config: OpenAILLMConfig):
        if config.openai_base_url:
            client = OpenAI(api_key=config.openai_key, base_url=config.openai_base_url)
        else:
            client = OpenAI(api_key=config.openai_key)
        return client

    def formulate_messages(self, prompts: List[str], system_messages: Optional[List[str]] = None) -> List[List[dict]]:
        
        if system_messages:
            assert len(prompts) == len(system_messages), f"the number of prompts ({len(prompts)}) is different from the number of system_messages ({len(system_messages)})"
        else:
            system_messages = [None] * len(prompts)
        
        messages_list = [] 
        for prompt, system_message in zip(prompts, system_messages):
            messages = [] 
            if system_message:
                messages.append({"role": "system", "content": system_message})
            messages.append({"role": "user", "content": prompt})
            messages_list.append(messages)

        return messages_list

    def update_completion_params(self, params1: dict, params2: dict) -> dict:
        config_params: list = self.config.get_config_params()
        for key, value in params2.items():
            if key in self._default_ignore_fields:
                continue
            if key not in config_params:
                continue
            params1[key] = value
        return params1

    def get_completion_params(self, **kwargs):
        completion_params = self.config.get_set_params(ignore=self._default_ignore_fields)
        completion_params = self.update_completion_params(completion_params, kwargs)
        return completion_params
    
    def get_stream_output(self, response: Stream, output_response: bool=True) -> str:
        """
        Process stream response and return the complete output.

        Args:
            response: The stream response from OpenAI
            output_response: Whether to print the response in real-time
            
        Returns:
            str: The complete output text
        """
        output = ""
        for chunk in response:
            content = chunk.choices[0].delta.content
            if content:
                if output_response:
                    print(content, end="", flush=True)
                output += content
        if output_response:
            print("")
        return output
    
    async def get_stream_output_async(self, response, output_response: bool = False) -> str:
        """
        Process async stream response and return the complete output.
        
        Args:
            response (AsyncIterator[ChatCompletionChunk]): The async stream response from OpenAI
            output_response (bool): Whether to print the response in real-time
            
            
        Returns:
            str: The complete output text
        """
        output = ""
        async for chunk in response:
            content = chunk.choices[0].delta.content
            if content:
                if output_response:
                    print(content, end="", flush=True)
                output += content
        if output_response:
            print("")
        return output

    def get_completion_output(self, response: ChatCompletion, output_response: bool=True) -> str:
        msg = response.choices[0].message
        output = msg.content
        reasoning = getattr(msg, "reasoning_content", None)

        if isinstance(reasoning, str) and reasoning.strip():
            reasoning_text, final_text = _split_reasoning_and_final(reasoning)
            self._last_reasoning = reasoning_text
            if (os.getenv("OPENAI_OUTPUT_REASONING") or os.getenv("WORKFLOW_OUTPUT_REASONING") or "").strip() in {"1", "true", "True"}:
                print(reasoning_text, file=sys.stderr, flush=True)
            if output is None:
                output = final_text
        if output is None:
            output = ""
        if output_response:
            print(output)
        return output

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(5))
    def single_generate(self, messages: List[dict], **kwargs) -> str:

        stream = kwargs["stream"] if "stream" in kwargs else self.config.stream
        output_response = kwargs["output_response"] if "output_response" in kwargs else self.config.output_response
        toolkits = kwargs.pop("toolkits", None)
        max_tool_rounds = int(kwargs.pop("max_tool_rounds", 6))
        toolcall_trace = kwargs.pop("toolcall_trace", None)
        if toolcall_trace is None:
            toolcall_trace = (os.getenv("WORKFLOW_TOOLCALL_TRACE") or "").strip() in {"1", "true", "True"}
        toolcall_trace_verbose = (os.getenv("WORKFLOW_TOOLCALL_TRACE_VERBOSE") or "").strip() in {"1", "true", "True"}

        try:
            completion_params = self.get_completion_params(**kwargs)
            tools = None
            tool_map = None
            if toolkits:
                if not isinstance(toolkits, list):
                    toolkits = [toolkits]
                tool_map = {}
                tools = []
                for tk in toolkits:
                    if isinstance(tk, Toolkit):
                        for t in tk.get_tools():
                            tool_map[t.name] = t
                        tools.extend(tk.get_tool_schemas())

            if tools and stream:
                raise ValueError("Tool calling is not supported with stream=True")

            response = self._client.chat.completions.create(messages=messages, tools=tools, **completion_params) if tools else self._client.chat.completions.create(messages=messages, **completion_params)

            if tools:
                rounds = 0
                while rounds < max_tool_rounds:
                    msg = response.choices[0].message
                    tool_calls = getattr(msg, "tool_calls", None)
                    if not tool_calls:
                        break

                    assistant_payload = msg.model_dump() if hasattr(msg, "model_dump") else {"role": "assistant", "content": getattr(msg, "content", "")}
                    messages.append(assistant_payload)

                    for tc in tool_calls:
                        fn = tc.function
                        name = fn.name
                        args_raw = fn.arguments or "{}"
                        if toolcall_trace:
                            ts = time.strftime("%Y-%m-%d %H:%M:%S")
                            print(f"[{ts}] toolcall.round={rounds+1} call={tc.id} tool={name} args={args_raw}", flush=True)
                        try:
                            args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                        except Exception:
                            args = {}

                        tool = tool_map.get(name) if tool_map else None
                        if tool is None:
                            tool_result = {"error": f"Tool not found: {name}"}
                        else:
                            try:
                                tool_result = tool(**args)
                            except Exception as e:
                                tool_result = {"error": f"{type(e).__name__}: {e}"}

                        content = tool_result if isinstance(tool_result, str) else json.dumps(tool_result, ensure_ascii=False)
                        if toolcall_trace:
                            ts = time.strftime("%Y-%m-%d %H:%M:%S")
                            if toolcall_trace_verbose:
                                preview = content[:800]
                                print(f"[{ts}] toolcall.round={rounds+1} call={tc.id} result_preview={preview}", flush=True)
                            else:
                                print(f"[{ts}] toolcall.round={rounds+1} call={tc.id} result_len={len(content)}", flush=True)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": content,
                            }
                        )

                    response = self._client.chat.completions.create(messages=messages, tools=tools, **completion_params)
                    rounds += 1
                if toolcall_trace:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{ts}] toolcall.done rounds={rounds}", flush=True)

            if stream:
                output = self.get_stream_output(response, output_response=output_response)
                try:
                    cost = self._stream_cost(messages=messages, output=output)
                except Exception:
                    cost = None
            else:
                output: str = self.get_completion_output(response=response, output_response=output_response)
                try:
                    cost = self._completion_cost(response) # calculate completion cost
                except Exception:
                    cost = None
            if cost is not None:
                self._update_cost(cost=cost)
        except Exception as e:
            raise RuntimeError(f"Error during single_generate of OpenAILLM: {str(e)}")
        
        return output
        
    def batch_generate(self, batch_messages: List[List[dict]], **kwargs) -> List[str]:
        return [self.single_generate(messages=one_messages, **kwargs) for one_messages in batch_messages]

    async def single_generate_async(self, messages: List[dict], **kwargs) -> str:

        stream = kwargs.get("stream", self.config.stream)
        output_response = kwargs.get("output_response", self.config.output_response)

        try:
            # Create a completely new client instance to avoid thread-local storage issues
            # This is a more aggressive approach than using a lock
            # isolated_client = OpenAI(api_key=self.config.openai_key)
            isolated_client = self._init_client(self.config)
            completion_params = self.get_completion_params(**kwargs)

            # Use synchronous client in async context to avoid issues
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, 
                lambda: isolated_client.chat.completions.create(
                    messages=messages, 
                    **completion_params
                )
            )

            if stream:
                if hasattr(response, "__aiter__"):
                    output = await self.get_stream_output_async(response, output_response=output_response)
                else:
                    output = self.get_stream_output(response, output_response=output_response)
                cost = self._stream_cost(messages=messages, output=output)
            else:
                output: str = self.get_completion_output(response=response, output_response=output_response)
                cost = self._completion_cost(response) # calculate completion cost
            self._update_cost(cost=cost)
        
        except Exception as e:
            raise RuntimeError(f"Error during single_generate_async of OpenAILLM: {str(e)}")

        return output
    
    def _completion_cost(self, response: ChatCompletion) -> Cost:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        return self._compute_cost(input_tokens=input_tokens, output_tokens=output_tokens)

    def _stream_cost(self, messages: List[dict], output: str) -> Cost:
        model: str = self.config.model
        try:
            input_tokens = token_counter(model=model, messages=messages)
        except Exception:
            input_tokens = 0
        try:
            output_tokens = token_counter(model=model, text=output)
        except Exception:
            output_tokens = 0
        return self._compute_cost(input_tokens=input_tokens, output_tokens=output_tokens)
    
    def _compute_cost(self, input_tokens: int, output_tokens: int) -> Cost:
        try:
            input_cost, output_cost = cost_per_token(
                model=self.config.model,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
            )
        except Exception:
            input_cost, output_cost = 0.0, 0.0
        cost = Cost(input_tokens=input_tokens, output_tokens=output_tokens, input_cost=input_cost, output_cost=output_cost)
        return cost
    
    def _update_cost(self, cost: Cost):
        cost_manager.update_cost(cost=cost, model=self.config.model)
    
