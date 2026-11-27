"""Anthropic `/v1/messages` <-> OpenAI `/v1/chat/completions` protocol adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator
import uuid


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return ""


def anthropic_to_openai_request(body: dict[str, Any], target_model: str) -> dict[str, Any]:
    """Convert an Anthropic `/v1/messages` request payload into OpenAI `/v1/chat/completions`."""
    oai_messages: list[dict[str, Any]] = []

    sys_text = _extract_text_blocks(body.get("system"))
    if sys_text:
        oai_messages.append({"role": "system", "content": sys_text})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        text_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append({"type": "text", "text": str(block.get("text") or "")})
            elif btype == "image":
                src = block.get("source") or {}
                if isinstance(src, dict) and src.get("type") == "base64":
                    media_type = src.get("media_type") or "image/png"
                    data = src.get("data") or ""
                    text_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{data}"},
                        }
                    )
            elif btype == "tool_use":
                call_id = str(block.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                name = str(block.get("name") or "tool")
                inp = block.get("input")
                args_str = inp if isinstance(inp, str) else json.dumps(inp or {})
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
            elif btype == "tool_result":
                tool_use_id = str(block.get("tool_use_id") or "")
                res_content = block.get("content")
                res_text = (
                    res_content
                    if isinstance(res_content, str)
                    else _extract_text_blocks(res_content) or json.dumps(res_content or "")
                )
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": res_text,
                    }
                )

        if role == "assistant":
            only_text = (
                "\n".join(p["text"] for p in text_parts if p.get("type") == "text")
                if text_parts
                else None
            )
            entry: dict[str, Any] = {"role": "assistant", "content": only_text}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            oai_messages.append(entry)
        else:
            if text_parts:
                if all(p.get("type") == "text" for p in text_parts):
                    joined = "\n".join(p["text"] for p in text_parts)
                    oai_messages.append({"role": role, "content": joined})
                else:
                    oai_messages.append({"role": role, "content": text_parts})
            oai_messages.extend(tool_results)

    payload: dict[str, Any] = {
        "model": target_model,
        "messages": oai_messages,
        "stream": bool(body.get("stream")),
    }
    if "max_tokens" in body and body["max_tokens"] is not None:
        payload["max_tokens"] = int(body["max_tokens"])
    if "temperature" in body and body["temperature"] is not None:
        payload["temperature"] = float(body["temperature"])
    if "top_p" in body and body["top_p"] is not None:
        payload["top_p"] = float(body["top_p"])
    if body.get("stop_sequences"):
        payload["stop"] = list(body["stop_sequences"])

    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        oai_tools: list[dict[str, Any]] = []
        for t in tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description") or ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if oai_tools:
            payload["tools"] = oai_tools
            tc = body.get("tool_choice")
            if isinstance(tc, dict):
                tc_type = tc.get("type")
                if tc_type == "any":
                    payload["tool_choice"] = "required"
                elif tc_type == "auto":
                    payload["tool_choice"] = "auto"
                elif tc_type == "tool" and tc.get("name"):
                    payload["tool_choice"] = {
                        "type": "function",
                        "function": {"name": str(tc["name"])},
                    }

    return payload


def _map_stop_reason(finish_reason: str | None, has_tools: bool) -> str:
    if has_tools or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def openai_to_anthropic_response(oai: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Convert an OpenAI `chat.completion` JSON dict into an Anthropic `message` response."""
    choices = oai.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = first.get("message") or {}
    finish_reason = first.get("finish_reason")

    blocks: list[dict[str, Any]] = []
    text = msg.get("content")
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})

    raw_tool_calls = msg.get("tool_calls") or []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError:
            parsed_args = {"raw": str(raw_args)}
        blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or "tool"),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            }
        )

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    usage = oai.get("usage") or {}
    return {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": blocks,
        "stop_reason": _map_stop_reason(finish_reason, bool(raw_tool_calls)),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


async def openai_stream_to_anthropic_sse(
    lines: AsyncIterator[str],
    requested_model: str,
) -> AsyncIterator[bytes]:
    """Translate an OpenAI SSE line stream (`data: ...`) into Anthropic Messages SSE events."""
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    text_block_open = False
    next_index = 0
    text_block_idx = 0
    tool_block_indices: dict[int, int] = {}
    finish_reason: str | None = None
    has_tools = False
    output_tokens = 0

    async for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            chunk = json.loads(payload_str)
        except ValueError:
            continue

        usage = chunk.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
            output_tokens = int(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}

        content_piece = delta.get("content")
        if isinstance(content_piece, str) and content_piece:
            if not text_block_open:
                text_block_idx = next_index
                next_index += 1
                text_block_open = True
                yield _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_block_idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            output_tokens += 1
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_block_idx,
                    "delta": {"type": "text_delta", "text": content_piece},
                },
            )

        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            has_tools = True
            tc_idx = int(tc.get("index") or 0)
            fn = tc.get("function") or {}
            if tc_idx not in tool_block_indices:
                if text_block_open:
                    yield _sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": text_block_idx},
                    )
                    text_block_open = False
                blk_idx = next_index
                next_index += 1
                tool_block_indices[tc_idx] = blk_idx
                yield _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                            "name": str(fn.get("name") or "tool"),
                            "input": {},
                        },
                    },
                )
            arg_piece = fn.get("arguments")
            if isinstance(arg_piece, str) and arg_piece:
                yield _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": tool_block_indices[tc_idx],
                        "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                    },
                )

    if text_block_open:
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": text_block_idx},
        )
    for blk_idx in tool_block_indices.values():
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": blk_idx},
        )

    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": _map_stop_reason(finish_reason, has_tools),
                "stop_sequence": None,
            },
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})
