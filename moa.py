"""Mixture-of-Agents orchestration. Protocol details live in `providers.py`."""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, List, Optional, Tuple

import config
import providers

log = logging.getLogger("moa")


def build_aggregation_messages(messages: List[dict], proposals: List[str]) -> List[dict]:
    """Combine the original conversation with candidate responses into the
    message list given to the aggregator (or to the next proposer layer).
    Shared with `bench.py`."""
    refs = "\n\n".join(f"[Candidate {i + 1}]\n{c}" for i, c in enumerate(proposals))
    agg_block = f"{config.AGGREGATOR_SYSTEM_PROMPT}\n\n{refs}"

    system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    rest = [m for m in messages if m.get("role") != "system"]
    combined_system = ("\n\n".join(system_parts) + "\n\n" + agg_block) if system_parts else agg_block

    return [{"role": "system", "content": combined_system}, *rest]


async def _propose(model_key: str, messages: List[dict]) -> Tuple[str, Optional[str]]:
    """Run one proposer; a failure returns None so a dead upstream is skipped."""
    try:
        text = await providers.complete(
            model_key, messages, config.PROPOSER_TEMPERATURE,
            config.PROPOSER_MAX_TOKENS, config.PROPOSER_REASONING,
        )
        return model_key, (text or None)
    except Exception as e:  # noqa: BLE001
        log.warning("proposer %s failed: %s", model_key, e)
        return model_key, None


async def _run_proposer_layers(messages: List[dict]) -> List[str]:
    proposers = [p for p in config.PROPOSERS if p in providers.MODELS]
    if not proposers:
        return []

    current_inputs = messages
    proposals: List[str] = []
    for layer in range(max(1, config.LAYERS)):
        results = await asyncio.gather(*[_propose(k, current_inputs) for k in proposers])
        proposals = [text for _, text in results if text]
        log.info("layer %d/%d: %d/%d proposers responded", layer + 1, config.LAYERS, len(proposals), len(proposers))
        if not proposals:
            break
        current_inputs = build_aggregation_messages(messages, proposals)

    return proposals


async def run_moa(messages: List[dict]) -> str:
    """Non-streaming: returns the final synthesized answer."""
    proposals = await _run_proposer_layers(messages)
    if not proposals:
        log.warning("all proposers failed; falling back to a direct aggregator call")
        return await providers.complete(
            config.AGGREGATOR, messages, config.AGGREGATOR_TEMPERATURE,
            config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
        )
    agg_messages = build_aggregation_messages(messages, proposals)
    return await providers.complete(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
    )


async def run_moa_stream(messages: List[dict]) -> AsyncIterator[str]:
    """Streaming: proposer layers run first, then the aggregator answer streams."""
    proposals = await _run_proposer_layers(messages)
    agg_messages = build_aggregation_messages(messages, proposals) if proposals else messages
    async for delta in providers.stream(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
    ):
        yield delta
