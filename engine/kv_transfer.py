"""Pack prompt KV in logical block order and restore it into local pages."""
import torch


def _valid_pages(cache, block_table, token_count):
    block_size = cache.shape[3]
    expected_blocks = (token_count + block_size - 1) // block_size
    if token_count <= 0 or len(block_table) != expected_blocks:
        raise ValueError("block table does not cover the valid KV tokens")
    for logical_id, physical_id in enumerate(block_table):
        valid = min(block_size, token_count - logical_id * block_size)
        yield cache[:, :, physical_id, :valid]


def export_prompt_kv(cache, block_table, token_count):
    """Return an independent [2, layers, tokens, kv_heads, head_dim] tensor."""
    return torch.cat(list(_valid_pages(cache, block_table, token_count)), dim=2)


def import_prompt_kv(cache, block_table, packed):
    if (packed.ndim != 5 or packed.shape[:2] != cache.shape[:2]
            or packed.shape[3:] != cache.shape[4:] or packed.dtype != cache.dtype):
        raise ValueError("incompatible packed KV layout or dtype")
    offset = 0
    for page in _valid_pages(cache, block_table, packed.shape[2]):
        #返回 destination_pages对应的KV cache物理位置
        end = offset + page.shape[2]
        page.copy_(packed[:, :, offset:end])
        #把source KV cache拷贝进 destination_pages的KV cache
        offset = end
