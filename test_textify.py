"""Text-only flattening for multimodal MOA/judge calls."""
from __future__ import annotations

import providers


def test_textify_image_blocks():
    content = [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]
    assert providers._textify_content(content) == "look\n[image]"


def test_text_only_messages_preserves_roles():
    msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "http://x"}},
        ]},
        {"role": "assistant", "content": "ok"},
    ]
    out = providers._text_only_messages(msgs)
    assert out[0]["content"] == "hi\n[image]"
    assert out[1]["content"] == "ok"


def test_split_system_flattens_lists():
    system, conv = providers._split_system([
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [
            {"type": "text", "text": "q"},
            {"type": "image_url", "image_url": {"url": "x"}},
        ]},
    ])
    assert system == "sys"
    assert conv == [{"role": "user", "content": "q\n[image]"}]
