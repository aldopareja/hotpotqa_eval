from typing import Any, List, Tuple, Dict
import asyncio
import json

import openai
from openai import AsyncOpenAI
from openai.types.responses import Response, ResponseOutputMessage, ResponseFunctionToolCall
from tenacity import retry, retry_if_exception_type, stop_any, stop_after_delay, stop_after_attempt, wait_random

from tools import ToolNotFoundError, execute_tool


# Global cache for vLLM server info
_vllm_model_name = None
_vllm_max_model_len = None
_client = None
_client_loop = None


async def _init_vllm_server_info(
    base_url="http://localhost:8000/v1",
) -> Tuple[str, int, AsyncOpenAI]:
    """Query vLLM server for model name and max length, cache globally."""
    global _vllm_model_name, _vllm_max_model_len, _client, _client_loop
    loop = asyncio.get_running_loop()
    # TODO: check that the client is still valid and reinitialize if not
    if (
        _vllm_model_name is not None
        and _vllm_max_model_len is not None
        and _client is not None
        and _client_loop is loop
    ):

        return _vllm_model_name, _vllm_max_model_len, _client

    _client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=1800)
    _client_loop = loop

    # Query /v1/models endpoint
    models = await _client.models.list()
    model_data = models.data[0]

    _vllm_model_name = model_data.id
    _vllm_max_model_len = model_data.max_model_len

    return _vllm_model_name, _vllm_max_model_len, _client


@retry(
    stop=stop_any(stop_after_delay(1800), stop_after_attempt(5)),
    wait=wait_random(min=10, max=60),
    retry=retry_if_exception_type(openai.BadRequestError),
    reraise=True,
)
async def _make_vllm_responses_call(
    conversation: List[Dict[str, Any]], 
    tools: List[Dict[str, Any]],
    reasoning_effort: str = 'low',
    base_url="http://localhost:8000/v1", 
):
    model_name, max_model_len, client = await _init_vllm_server_info(base_url)
    try:
        response: Response = await client.responses.create(
                    model=model_name,
                    input=conversation,
                    tools=tools,
                    reasoning={'effort': reasoning_effort},
                    max_output_tokens=max_model_len-10
                )
        return response.output
    except openai.BadRequestError as e:
        # from ipdb import set_trace; set_trace()
        should_print = [
            'unexpected tokens remaining in message header' not in str(e),
            "'NoneType' object has no attribute 'startswith'" not in str(e),
        ]
        if all(should_print):
            import traceback
            traceback.print_exc()
            print("=" * 80)
            print("EXCEPTION OCCURRED:")
            print("=" * 80)
            print(str(e))
            print("=" * 80)
        if 'max_tokens must be at least 1, got' in str(e):
            raise ValueError('max_tokens must be at least 1, got ' + str(e))
        raise e

@retry(
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((ToolNotFoundError)),
)
async def call_llm_with_tools(
    conversation: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    reasoning_effort: str = 'low',
    base_url="http://localhost:8000/v1",
):
    output = await _make_vllm_responses_call(conversation, tools, reasoning_effort, base_url)
    done = False
    for item in output:
        conversation.append(item.model_dump(exclude_unset=True))
        if isinstance(item, ResponseFunctionToolCall):
            try:
                result = await execute_tool(item.name, item.arguments)
            except ToolNotFoundError as e:
                conversation.append({'role': 'user', 'content': f"tool {item.name} is not available"})
                continue
            except json.JSONDecodeError as e:
                conversation.append({'role': 'user', 'content': f"error parsing tool arguments: you called the tool {item.name} with arguments {item.arguments}, but the arguments are not valid JSON: {e}"})
                continue
            except Exception as e:
                conversation.append({'role': 'user', 'content': f"error executing tool {item.name}: {e}"})
                print(f"Error executing tool {item.name}: {e}")
                continue
            tool_output_item = {
                'type': 'function_call_output',
                'call_id': item.call_id,
                'output': json.dumps(result)
            }
            conversation.append(tool_output_item)
        elif isinstance(item, ResponseOutputMessage):
            done = True
    return conversation, done
