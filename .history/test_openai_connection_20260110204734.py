
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI
from evoagentx.models import OpenAILLM, OpenAILLMConfig

# Load environment variables
load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
api_base = os.getenv("OPENAI_API_BASE") # Check this too just in case

# Compatibility fix for test
if not base_url and api_base:
    print(f"Notice: Found OPENAI_API_BASE ({api_base}) but no OPENAI_BASE_URL. Using API_BASE as BASE_URL.")
    base_url = api_base
    os.environ["OPENAI_BASE_URL"] = api_base

print(f"Loaded configuration:")
print(f"OPENAI_API_KEY: {api_key[:8]}...{api_key[-4:] if api_key else 'None'}")
print(f"OPENAI_BASE_URL: {base_url}")
print(f"OPENAI_API_BASE: {api_base}")

if not api_key:
    print("Error: OPENAI_API_KEY not found in environment variables.")
    sys.exit(1)

print("\n--- Test 1: Direct OpenAI Client ---")
try:
    # OpenAI client automatically uses OPENAI_BASE_URL env var if set
    client = OpenAI(api_key=api_key)
    print(f"Client base_url: {client.base_url}")
    
    response = client.chat.completions.create(
        model="gpt-4o-mini", # Use a cheap/standard model
        messages=[{"role": "user", "content": "Hello, simply reply 'Connection Successful!'"}],
    )
    print(f"Response: {response.choices[0].message.content}")
    print("Test 1 Passed!")
except Exception as e:
    print(f"Test 1 Failed: {e}")

print("\n--- Test 2: EvoAgentX OpenAILLM ---")
try:
    config = OpenAILLMConfig(
        model="gpt-4o-mini",
        openai_key=api_key,
        # Note: OpenAILLMConfig doesn't have base_url, relies on env var or OpenAI default
    )
    llm = OpenAILLM(config=config)
    # Check internal client base_url
    print(f"Internal Client base_url: {llm._client.base_url}")
    
    response = llm.generate(prompt="Hello from EvoAgentX, simply reply 'EvoAgentX Connection Successful!'")
    print(f"Response: {response}")
    print("Test 2 Passed!")
except Exception as e:
    print(f"Test 2 Failed: {e}")
