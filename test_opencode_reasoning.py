"""OpenAI-Responses Go models reject bare `thinking` — use reasoning_effort."""
from __future__ import annotations

import providers


def test_luna_minimal_uses_reasoning_effort_none():
    extra = providers._openai_reasoning_extra("minimal", "gpt-5.6-luna")
    assert extra == {"reasoning_effort": "none"}
    assert "thinking" not in extra


def test_luna_high_uses_reasoning_effort_only():
    extra = providers._openai_reasoning_extra("high", "gpt-5.6-luna")
    assert extra == {"reasoning_effort": "high"}


def test_deepseek_still_sends_thinking():
    off = providers._openai_reasoning_extra("minimal", "deepseek-v4-pro")
    assert off == {"thinking": {"type": "disabled"}}
    on = providers._openai_reasoning_extra("high", "deepseek-v4-pro")
    assert on == {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}


def test_merge_strips_thinking_for_luna():
    body = {"messages": [], "thinking": {"type": "enabled"}, "max_tokens": 16}
    out = providers._merge_reasoning(body, "minimal", "gpt-5.6-luna")
    assert "thinking" not in out
    assert out["reasoning_effort"] == "none"


def test_haiku_uses_effort_only():
    extra = providers._openai_reasoning_extra("minimal", "claude-haiku-5-5")
    assert extra == {"reasoning_effort": "none"}
    body = {"messages": [], "thinking": {"type": "disabled"}}
    out = providers._merge_reasoning(body, "high", "claude-haiku-5-5")
    assert "thinking" not in out
    assert out["reasoning_effort"] == "high"


def test_haiku_max_tokens_clamped():
    assert providers._clamp_max_tokens("claude-haiku-5-5", 131072) == 128000
    assert providers._clamp_max_tokens("deepseek-v4-pro", 131072) == 131072


def test_argon_uses_effort_only():
    assert providers._openai_reasoning_extra("minimal", "gemini-4-argon") == {
        "reasoning_effort": "none",
    }
    assert providers._openai_reasoning_extra("high", "gemini-4-argon") == {
        "reasoning_effort": "high",
    }
    assert "thinking" not in (providers._openai_reasoning_extra("high", "gemini-4-argon") or {})
