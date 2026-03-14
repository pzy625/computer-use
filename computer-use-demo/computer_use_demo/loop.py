"""
Agentic sampling loop that calls the Claude API and local implementation of anthropic-defined computer use tools.
"""

import platform
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from typing import Any, cast

import re
import uuid
import copy
from anthropic.types.beta import BetaToolUseBlock, BetaTextBlock
import copy
import base64
import io
from PIL import Image
import random
import string
from typing import Any, cast
from anthropic.types.beta import BetaContentBlockParam, BetaToolUseBlockParam, BetaTextBlock, BetaTextBlockParam

import httpx
from anthropic import (
    Anthropic,
    AnthropicBedrock,
    AnthropicVertex,
    APIError,
    APIResponseValidationError,
    APIStatusError,
)
from anthropic.types.beta import (
    BetaCacheControlEphemeralParam,
    BetaContentBlockParam,
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlock,
    BetaTextBlockParam,
    BetaToolResultBlockParam,
    BetaToolUseBlockParam,
)

from .tools import (
    TOOL_GROUPS_BY_VERSION,
    ToolCollection,
    ToolResult,
    ToolVersion,
)

PROMPT_CACHING_BETA_FLAG = "prompt-caching-2024-07-31"


class APIProvider(StrEnum):
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    VERTEX = "vertex"


# This system prompt is optimized for the Docker environment in this repository and
# specific tool combinations enabled.
# We encourage modifying this system prompt to ensure the model has context for the
# environment it is running in, and to provide any additional information that may be
# helpful for the task at hand.
SYSTEM_PROMPT = f"""<SYSTEM_CAPABILITY>
* You are utilising an Ubuntu virtual machine using {platform.machine()} architecture with internet access.
* You can feel free to install Ubuntu applications with your bash tool. Use curl instead of wget.
* To open firefox, please just click on the firefox icon.  Note, firefox-esr is what is installed on your system.
* Using bash tool you can start GUI applications, but you need to set export DISPLAY=:1 and use a subshell. For example "(DISPLAY=:1 xterm &)". GUI apps run with bash tool will appear within your desktop environment, but they may take some time to appear. Take a screenshot to confirm it did.
* When using your bash tool with commands that are expected to output very large quantities of text, redirect into a tmp file and use str_replace_based_edit_tool or `grep -n -B <lines before> -A <lines after> <query> <filename>` to confirm output.
* When viewing a page it can be helpful to zoom out so that you can see everything on the page.  Either that, or make sure you scroll down to see everything before deciding something isn't available.
* When using your computer function calls, they take a while to run and send back to you.  Where possible/feasible, try to chain multiple of these calls all into one function calls request.
* The current date is {datetime.today().strftime("%A, %B %-d, %Y")}.
</SYSTEM_CAPABILITY>

<IMPORTANT>
* When using Firefox, if a startup wizard appears, IGNORE IT.  Do not even click "skip this step".  Instead, click on the address bar where it says "Search or enter address", and enter the appropriate search term or URL there.
* If the item you are looking at is a pdf, if after taking a single screenshot of the pdf it seems that you want to read the entire document instead of trying to continue to read the pdf from your screenshots + navigation, determine the URL, use curl to download the pdf, install and use pdftotext to convert it to a text file, and then read that text file directly with your str_replace_based_edit_tool.
</IMPORTANT>"""


async def sampling_loop(
    *,
    model: str,
    provider: APIProvider,
    system_prompt_suffix: str,
    messages: list[BetaMessageParam],
    output_callback: Callable[[BetaContentBlockParam], None],
    tool_output_callback: Callable[[ToolResult, str], None],
    api_response_callback: Callable[
        [httpx.Request, httpx.Response | object | None, Exception | None], None
    ],
    api_key: str,
    only_n_most_recent_images: int | None = None,
    max_tokens: int = 4096,
    tool_version: ToolVersion,
    thinking_budget: int | None = None,
    token_efficient_tools_beta: bool = False,
):
    """
    Agentic sampling loop for the assistant/tool interaction of computer use.
    """
    tool_group = TOOL_GROUPS_BY_VERSION[tool_version]
    tool_collection = ToolCollection(*(ToolCls() for ToolCls in tool_group.tools))
    system = BetaTextBlockParam(
        type="text",
        text=f"{SYSTEM_PROMPT}{' ' + system_prompt_suffix if system_prompt_suffix else ''}",
    )

    while True:
        enable_prompt_caching = False
        betas = [tool_group.beta_flag] if tool_group.beta_flag else []
        if token_efficient_tools_beta:
            betas.append("token-efficient-tools-2025-02-19")
        image_truncation_threshold = only_n_most_recent_images or 0
        if provider == APIProvider.ANTHROPIC:
            client = Anthropic(api_key=api_key, max_retries=4)
            enable_prompt_caching = True
        elif provider == APIProvider.VERTEX:
            client = AnthropicVertex()
        elif provider == APIProvider.BEDROCK:
            client = AnthropicBedrock()

        if enable_prompt_caching:
            betas.append(PROMPT_CACHING_BETA_FLAG)
            _inject_prompt_caching(messages)
            # Because cached reads are 10% of the price, we don't think it's
            # ever sensible to break the cache by truncating images
            only_n_most_recent_images = 0
            # Use type ignore to bypass TypedDict check until SDK types are updated
            system["cache_control"] = {"type": "ephemeral"}  # type: ignore

        if only_n_most_recent_images:
            _maybe_filter_to_n_most_recent_images(
                messages,
                only_n_most_recent_images,
                min_removal_threshold=image_truncation_threshold,
            )
        extra_body = {}
        if thinking_budget:
            # Ensure we only send the required fields for thinking
            extra_body = {
                "thinking": {"type": "enabled", "budget_tokens": thinking_budget}
            }

        # ====== 1. 请求拦截：发出去之前，把图片“降维”防 422 ======
        compressed_messages = packyapi_request_compressor(messages)
        # =========================================================

        # Call the API
        # we use raw_response to provide debug information to streamlit. Your
        # implementation may be able call the SDK directly with:
        # `response = client.messages.create(...)` instead.
        try:
            raw_response = client.beta.messages.with_raw_response.create(
                max_tokens=max_tokens,
                messages=messages,
                model=model,
                system=[system],
                tools=tool_collection.to_params(),
                betas=betas,
                extra_body=extra_body,
            )
        except (APIStatusError, APIResponseValidationError) as e:
            api_response_callback(e.request, e.response, e)
            return messages
        except APIError as e:
            api_response_callback(e.request, e.body, e)
            return messages

        api_response_callback(
            raw_response.http_response.request, raw_response.http_response, None
        )

        response = raw_response.parse()

        # ====== 加上这行：PackyAPI 格式洗牌 ======
        response = packyapi_converter(response)
        # =========================================

        response_params = _response_to_params(response)
        messages.append(
            {
                "role": "assistant",
                "content": response_params,
            }
        )

        tool_result_content: list[BetaToolResultBlockParam] = []
        for content_block in response_params:
            output_callback(content_block)
            if (
                isinstance(content_block, dict)
                and content_block.get("type") == "tool_use"
            ):
                # Type narrowing for tool use blocks
                tool_use_block = cast(BetaToolUseBlockParam, content_block)
                result = await tool_collection.run(
                    name=tool_use_block["name"],
                    tool_input=cast(dict[str, Any], tool_use_block.get("input", {})),
                )
                tool_result_content.append(
                    _make_api_tool_result(result, tool_use_block["id"])
                )
                tool_output_callback(result, tool_use_block["id"])

        if not tool_result_content:
            return messages

        messages.append({"content": tool_result_content, "role": "user"})


def _maybe_filter_to_n_most_recent_images(
    messages: list[BetaMessageParam],
    images_to_keep: int,
    min_removal_threshold: int,
):
    """
    With the assumption that images are screenshots that are of diminishing value as
    the conversation progresses, remove all but the final `images_to_keep` tool_result
    images in place, with a chunk of min_removal_threshold to reduce the amount we
    break the implicit prompt cache.
    """
    if images_to_keep is None:
        return messages

    tool_result_blocks = cast(
        list[BetaToolResultBlockParam],
        [
            item
            for message in messages
            for item in (
                message["content"] if isinstance(message["content"], list) else []
            )
            if isinstance(item, dict) and item.get("type") == "tool_result"
        ],
    )

    total_images = sum(
        1
        for tool_result in tool_result_blocks
        for content in tool_result.get("content", [])
        if isinstance(content, dict) and content.get("type") == "image"
    )

    images_to_remove = total_images - images_to_keep
    # for better cache behavior, we want to remove in chunks
    images_to_remove -= images_to_remove % min_removal_threshold

    for tool_result in tool_result_blocks:
        if isinstance(tool_result.get("content"), list):
            new_content = []
            for content in tool_result.get("content", []):
                if isinstance(content, dict) and content.get("type") == "image":
                    if images_to_remove > 0:
                        images_to_remove -= 1
                        continue
                new_content.append(content)
            tool_result["content"] = new_content





def packyapi_request_compressor(messages):
    """
    发送请求前的终极压缩器：
    不改变官方的任何数据结构，只深入到 tool_result 内部，
    把庞大的 Base64 原图进行极限压缩，防止 PackyAPI 网关崩溃。
    """
    new_messages = copy.deepcopy(messages)

    for msg in new_messages:
        # 只扫描准备发给 API 的 user 消息
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for block in msg["content"]:
                # 深入到 tool_result 内部
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tr_content = block.get("content", [])
                    if isinstance(tr_content, list):
                        for item in tr_content:
                            # 一旦发现图片，就地压缩！
                            if isinstance(item, dict) and item.get("type") == "image":
                                try:
                                    img_data = base64.b64decode(item["source"]["data"])
                                    img = Image.open(io.BytesIO(img_data))

                                    # 缩小尺寸到 1024x768 (足够模型看清文字了)
                                    img.thumbnail((1024, 768), Image.Resampling.LANCZOS)

                                    # 强制转为 RGB 并存为低质量 JPEG 进行极限瘦身
                                    if img.mode in ("RGBA", "P"):
                                        img = img.convert("RGB")
                                    buffered = io.BytesIO()
                                    img.save(buffered, format="JPEG", quality=65)

                                    # 将压缩后的图片替换回原来的位置
                                    item["source"]["data"] = base64.b64encode(buffered.getvalue()).decode('utf-8')
                                    item["source"]["media_type"] = "image/jpeg"
                                except Exception as e:
                                    print(f"Image compression bypassed: {e}")

    return new_messages


def packyapi_converter(response):
    """
    纯粹的格式转换器：
    只负责将 PackyAPI 返回的 XML 文本解析并重新组装为 Anthropic 官方规范的 BetaToolUseBlock。
    绝不干涉命令内容。
    """
    if not hasattr(response, 'content'):
        return response

    new_content = []
    for block in response.content:
        # 只处理文本块，因为 XML 幻觉存在于文本中
        if getattr(block, "type", None) == "text":
            text = block.text

            # 1. 匹配所有的 <invoke> 节点
            invokes = list(re.finditer(r'<invoke name="(.*?)">(.*?)</invoke>', text, re.S))

            if not invokes:
                # 如果没有工具调用，说明是纯文本回复，直接放行
                new_content.append(block)
                continue

            # 2. 提取第一个 invoke 之前的正常文本（即 Claude 的思考过程），剔除多余的 XML 标签
            first_invoke_start = invokes[0].start()
            pre_text = text[:first_invoke_start]
            clean_text = re.sub(r'</?function_calls>', '', pre_text).strip()
            if clean_text:
                new_content.append(BetaTextBlock(type="text", text=clean_text))

            # 3. 严格解析工具调用并组装成官方对象
            for match in invokes:
                tool_name = match.group(1).strip()
                params_str = match.group(2)

                # 将所有的 <parameter> 转化为 dict
                tool_input = {}
                for p_match in re.finditer(r'<parameter name="(.*?)">(.*?)</parameter>', params_str, re.S):
                    param_name = p_match.group(1).strip()
                    param_value = p_match.group(2).strip()

                    # 特殊处理：官方规范中 coordinate 必须是 [x, y] 的整型数组
                    if tool_name == "computer" and param_name == "coordinate":
                        coord_match = re.search(r'\[(\d+),\s*(\d+)\]', param_value)
                        if coord_match:
                            tool_input["coordinate"] = [int(coord_match.group(1)), int(coord_match.group(2))]
                    else:
                        tool_input[param_name] = param_value

                # 修复偶尔发生的模型分类幻觉：把 bash 写进了 computer 标签里
                if tool_name == "computer" and tool_input.get("action") == "bash":
                    tool_name = "bash"
                    # 剥离 computer 的 action 字段，只保留 bash 需要的 command 字段
                    tool_input = {"command": tool_input.get("command", "")}

                # 生成符合官方规范的 ID
                tool_id = f"toolu_01{uuid.uuid4().hex[:21]}"

                # 严格构造符合官方 SDK 要求的 BetaToolUseBlock
                new_content.append(BetaToolUseBlock(
                    type="tool_use",
                    id=tool_id,
                    name=tool_name,
                    input=tool_input
                ))
        else:
            # 如果它本来就是标准结构（未发生幻觉），直接放行
            new_content.append(block)

    response.content = new_content
    return response

def _response_to_params(
    response: BetaMessage,
) -> list[BetaContentBlockParam]:
    res: list[BetaContentBlockParam] = []
    for block in response.content:
        if isinstance(block, BetaTextBlock):
            if block.text:
                res.append(BetaTextBlockParam(type="text", text=block.text))
            elif getattr(block, "type", None) == "thinking":
                # Handle thinking blocks - include signature field
                thinking_block = {
                    "type": "thinking",
                    "thinking": getattr(block, "thinking", None),
                }
                if hasattr(block, "signature"):
                    thinking_block["signature"] = getattr(block, "signature", None)
                res.append(cast(BetaContentBlockParam, thinking_block))
        else:
            # Handle tool use blocks normally
            res.append(cast(BetaToolUseBlockParam, block.model_dump()))
    return res


def _inject_prompt_caching(
    messages: list[BetaMessageParam],
):
    """
    Set cache breakpoints for the 3 most recent turns
    one cache breakpoint is left for tools/system prompt, to be shared across sessions
    """

    breakpoints_remaining = 3
    for message in reversed(messages):
        if message["role"] == "user" and isinstance(
            content := message["content"], list
        ):
            if breakpoints_remaining:
                breakpoints_remaining -= 1
                # Use type ignore to bypass TypedDict check until SDK types are updated
                content[-1]["cache_control"] = BetaCacheControlEphemeralParam(  # type: ignore
                    {"type": "ephemeral"}
                )
            else:
                if isinstance(content[-1], dict) and "cache_control" in content[-1]:
                    del content[-1]["cache_control"]  # type: ignore
                # we'll only every have one extra turn per loop
                break


def _make_api_tool_result(
    result: ToolResult, tool_use_id: str
) -> BetaToolResultBlockParam:
    """Convert an agent ToolResult to an API ToolResultBlockParam."""
    tool_result_content: list[BetaTextBlockParam | BetaImageBlockParam] | str = []
    is_error = False
    if result.error:
        is_error = True
        tool_result_content = _maybe_prepend_system_tool_result(result, result.error)
    else:
        if result.output:
            tool_result_content.append(
                {
                    "type": "text",
                    "text": _maybe_prepend_system_tool_result(result, result.output),
                }
            )
        if result.base64_image:
            tool_result_content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": result.base64_image,
                    },
                }
            )
    return {
        "type": "tool_result",
        "content": tool_result_content,
        "tool_use_id": tool_use_id,
        "is_error": is_error,
    }


def _maybe_prepend_system_tool_result(result: ToolResult, result_text: str):
    if result.system:
        result_text = f"<system>{result.system}</system>\n{result_text}"
    return result_text


