"""
BizRouter LLM wrapper for MoAgent.

This module provides a custom LLM wrapper that interfaces with the BizRouter API,
compatible with the LangChain chat model interface (invoke method).
"""

import os
import requests
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


DEFAULT_BIZROUTER_BASE_URL = "https://bizrouter.ai/api/v1"


def normalize_bizrouter_base_url(base_url: Optional[str] = None) -> str:
    """Return the OpenAI-compatible BizRouter base URL.

    Accepts either the base URL or the full chat-completions endpoint so callers
    can override old configs without worrying about the exact shape.
    """
    value = (
        base_url
        or os.environ.get("BIZROUTER_BASE_URL")
        or os.environ.get("BIZROUTER_API_BASE")
        or DEFAULT_BIZROUTER_BASE_URL
    )
    return value.rstrip("/")


def bizrouter_chat_completions_url(base_url: Optional[str] = None) -> str:
    value = normalize_bizrouter_base_url(base_url)
    if value.endswith("/chat/completions"):
        return value
    return f"{value}/chat/completions"


def normalize_bizrouter_model(model: str) -> str:
    """Add BizRouter provider prefixes for common bare model names."""
    value = model.strip()
    if "/" in value:
        return value

    lower = value.lower()
    if lower.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
        return f"openai/{value}"
    if lower.startswith("claude-"):
        return f"anthropic/{value}"
    if lower.startswith("gemini-"):
        return f"google/{value}"
    if lower.startswith("grok-"):
        return f"x-ai/{value}"
    return value


@dataclass
class BizRouterResponse:
    """Response object to mimic LangChain response structure."""
    content: str


@dataclass
class BizRouterLLM:
    """Custom LLM wrapper for BizRouter API.
    
    Implements the same interface as LangChain chat models (invoke method).
    
    Args:
        model: Model identifier (default: "x-ai/grok-3-mini")
        temperature: Sampling temperature (default: 0.0)
        api_key: BizRouter API key (can also use BIZROUTER_API_KEY env var)
        base_url: OpenAI-compatible API base URL. Defaults to
            BIZROUTER_BASE_URL or https://bizrouter.ai/api/v1.
    
    Example:
        >>> llm = BizRouterLLM(
        ...     model="x-ai/grok-3-mini",
        ...     temperature=0.1,
        ...     api_key="your-api-key"
        ... )
        >>> response = llm.invoke("What is your name?")
        >>> print(response.content)
    """
    model: str = "x-ai/grok-3-mini"
    temperature: float = 0.0
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    
    def __post_init__(self):
        # Get API key from environment if not provided
        if self.api_key is None:
            self.api_key = os.environ.get("BIZROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "BizRouter API key not found. Set BIZROUTER_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self.model = normalize_bizrouter_model(self.model)
        self.base_url = bizrouter_chat_completions_url(self.base_url)
    
    def invoke(self, prompt: str) -> BizRouterResponse:
        """Invoke the BizRouter API with the given prompt.
        
        Args:
            prompt: The prompt string to send to the model.
            
        Returns:
            BizRouterResponse object with content attribute.
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": self.temperature
        }
        
        import time
        
        time.sleep(5)
        
        for attempt in range(5):
            try:
                response = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=300  # 5 minute timeout for long responses
                )
                response.raise_for_status()
                
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                return BizRouterResponse(content=content)
                
            except requests.HTTPError as e:
                if attempt == 4:
                    status = e.response.status_code if e.response is not None else "unknown"
                    body = e.response.text[:500] if e.response is not None else ""
                    raise RuntimeError(
                        f"BizRouter API request failed after 5 attempts: "
                        f"HTTP {status} for {self.base_url}. Response: {body}"
                    ) from e
                time.sleep(10)
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"BizRouter API request failed after 5 attempts: {e}")
                time.sleep(10)
        
        raise RuntimeError("BizRouter API request failed (unreachable)")
