"""OpenCode Go requires x-opencode-session on every request."""
from __future__ import annotations

import providers


def test_session_id_from_messages_stable():
    msgs = [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "again"},
    ]
    a = providers.session_id_from_messages(msgs)
    b = providers.session_id_from_messages(msgs)
    assert a == b
    assert a.startswith("ses_")
    assert len(a) == 4 + 32


def test_resolve_prefers_client_header():
    sid = providers.resolve_opencode_session(
        {"X-Opencode-Session": "client-sess-1"},
        [{"role": "user", "content": "hi"}],
    )
    assert sid == "client-sess-1"


def test_provider_headers_include_session_for_opencode():
    providers.set_opencode_session("ses_testaffinity")
    hdr = providers._provider_headers("opencode")
    assert hdr[providers.OPENCODE_SESSION_HEADER] == "ses_testaffinity"
    assert hdr["User-Agent"].startswith("moa-proxy/")
    zai = providers._provider_headers("zai")
    assert providers.OPENCODE_SESSION_HEADER not in zai


def test_openai_extra_headers_only_for_opencode():
    providers.set_opencode_session("ses_extra")
    assert providers._openai_extra_headers("zai") is None
    assert providers._openai_extra_headers("opencode")["x-opencode-session"] == "ses_extra"
