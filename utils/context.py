from dataclasses import dataclass
import torch


@dataclass
class Context:
    is_prefill: bool = False # 用于区分推理的阶段 Attenion会根据不同的阶段选择算子 和 对 KV cache的操作
    cu_seqlens_q: torch.Tensor | None = None # 数组：当前batch中 每个请求的q的开始位置
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None # 数组： 写入KV cache--每一个token的 KV 对应 KV cache的物理槽位slot
    context_lens: torch.Tensor | None = None # 数组： 当前batch中 每个请求在Attention计算中有效的KV序列长度
    block_tables: torch.Tensor | None = None # 数组： 读取KV cache--读取当前请求KVcache在的block

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
