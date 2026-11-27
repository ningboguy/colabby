"""Unified OpenAI & Anthropic gateway package."""

from .proxy import create_gateway_router

__all__ = ["create_gateway_router"]
