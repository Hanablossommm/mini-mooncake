"""M1 local handoff on one idle, eager, single-GPU engine."""
import torch

from .kv_transfer import export_prompt_kv, import_prompt_kv
from .sequence import Sequence, SequenceStatus


@torch.inference_mode()
def generate_with_handoff(engine, prompt, params):
    config = engine.config
    scheduler = engine.scheduler
    manager = scheduler.block_manager
    if not engine.is_finished() or manager.used_block_ids:
        raise ValueError("M1 requires an idle engine without active KV pages")
    if config.tensor_parallel_size != 1 or config.enable_prefix_cache or not config.enforce_eager:
        raise ValueError("M1 requires TP=1, eager execution, and prefix caching disabled")
    if not prompt or any(not 0 <= token < config.hf_config.vocab_size for token in prompt):
        raise ValueError("expected a nonempty prompt with valid token IDs")
    context_length = len(prompt) + params.max_tokens - 1
    if context_length > config.max_model_len:
        raise ValueError("prompt and output budget must fit the model context")

    source = Sequence(prompt, params)
    destination = Sequence(prompt, params)
    destination_pages = []
    source_pages = []
    first_decode_pages = []
    kv_equal = None
    packed_bytes = 0
    result = source
    if not manager.can_allocate(source):
        raise ValueError("insufficient KV capacity for prefill")

    try:
        scheduler.add(source)
        engine.step_tokens()
        if not source.is_finished:
            source_pages = list(source.block_table)
            # Every other free page exercises scatter into non-contiguous pages.
            destination_pages = list(manager.free_block_ids)[::2][:len(source_pages)]
            if len(destination_pages) != len(source_pages):
                raise ValueError("insufficient free KV pages for the M1 handoff")
            required_pages = (context_length + manager.block_size - 1) // manager.block_size
            if required_pages > len(manager.blocks):
                raise ValueError("insufficient KV capacity for decode")

            manager.allocate_uncached(destination, destination_pages)
            cache = engine.model_runner.kv_cache
            packed = export_prompt_kv(cache, source_pages, len(prompt))
            import_prompt_kv(cache, destination_pages, packed)
            kv_equal = torch.equal(packed, export_prompt_kv(cache, destination_pages, len(prompt)))
            if not kv_equal:
                raise RuntimeError("imported KV differs from exported KV")
            packed_bytes = packed.numel() * packed.element_size()
            del packed

            destination.append_token(source.last_token)
            destination.status = SequenceStatus.RUNNING
            scheduler.running.remove(source)
            manager.deallocate(source)
            scheduler.running.append(destination)
            result = destination
            engine.step_tokens()
            first_decode_pages = list(destination.block_table)
            while not destination.is_finished:
                engine.step_tokens()
    finally:
        scheduler.waiting.clear()
        scheduler.running.clear()
        for seq in (source, destination):
            if seq.block_table:
                manager.deallocate(seq)

    return {
        "token_ids": result.completion_token_ids,
        "finish_reason": result.finish_reason,
        "kv_tokens": len(prompt) if destination_pages else 0,
        "packed_bytes": packed_bytes,
        "source_pages": source_pages,
        "destination_pages": destination_pages,
        "first_decode_pages": first_decode_pages,
        "kv_equal": kv_equal,
        "free_pages_after": len(manager.free_block_ids),
    }
