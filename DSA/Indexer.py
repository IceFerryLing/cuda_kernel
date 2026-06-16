import torch

class Indexer(torch.nn.Module):
    """
    为每个 query 位置生成轻量级的 attention 索引候选。

    该模块会把 query/key 投影到较小的索引空间，对位置相关部分应用 RoPE，
    将激活量化为 FP8，并返回最可能被完整 attention 使用的 top-k key 位置。
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        # 索引 attention 的基础维度配置。`n_local_heads` 用于张量并行布局，
        # 虽然后续索引选择结果会在各 rank 之间广播。
        self.dim: int = args.dim
        self.n_heads: int = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.head_dim: int = args.index_head_dim
        self.rope_head_dim: int = args.qk_rope_head_dim
        self.index_topk: int = args.index_topk
        self.q_lora_rank: int = args.q_lora_rank

        # 仅供 indexer 使用的 query/key 投影。query 输入 `qr` 已经是低秩表示，
        # key 则由隐藏状态 `x` 生成。
        self.wq_b = Linear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.wk = Linear(self.dim, self.head_dim)
        self.k_norm = LayerNorm(self.head_dim)

        # 按 token/head 生成权重，在进入 FP8 索引 kernel 前缩放 query block，
        # 与 attention 中的 softmax 缩放约定保持一致。
        self.weights_proj = Linear(self.dim, self.n_heads, dtype=torch.get_default_dtype())
        self.softmax_scale = self.head_dim ** -0.5
        self.scale_fmt = args.scale_fmt

        # 量化后索引 key 的 KV cache。scale cache 为每个 FP8 量化 block 保存
        # 一个 scale，使自回归解码时可以复用旧 token 的 key，避免重复计算。
        self.register_buffer("k_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.head_dim, dtype=torch.float8_e4m3fn), persistent=False)
        self.register_buffer("k_scale_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.head_dim // block_size, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, freqs_cis:torch.Tensor, mask: Optional[torch.Tensor]):
        """返回每个 batch、token 和 head 对应的 top-k 缓存 key 位置。"""

        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen

        # 将低秩 query 状态投影成按 head 划分的索引 query。
        q = self.wq_b(qr)
        q = rearrange(q, 'b s (h d) -> b s h d', d=self.head_dim)

        # 只对位置相关的子维度应用 RoPE；其余维度保持不旋转，
        # 最后再拼回完整的索引向量。
        q_pe, q_nope = torch.split(q, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        q = torch.cat([q_pe, q_nope], dim=-1)

        # 为每个 token 构造并归一化一个共享 key 向量，
        # 再使用与 query 相同的位置维度划分方式。
        k = self.wk(x)
        k = self.k_norm(k)
        k_pe, k_nope = torch.split(k, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis).squeeze(2)
        k = torch.cat([k_pe, k_nope], dim=-1)

        # 旋转到 FP8 索引 kernel 期望的布局，然后对当前 query/key 按 block 量化。
        q = rotate_activation(q)
        k = rotate_activation(k)
        q_fp8, q_scale = act_quant(q, block_size, self.scale_fmt)
        k_fp8, k_scale = act_quant(k, block_size, self.scale_fmt)

        # 将当前 step 的量化 key 追加到滚动 cache 中。
        self.k_cache[:bsz, start_pos:end_pos] = k_fp8
        self.k_scale_cache[:bsz, start_pos:end_pos] = k_scale

        # 计算每个 head 的 query 权重，并把所有标量缩放合并到 FP8 score kernel
        # 的输入里，避免 matmul 之后再做额外处理。
        weights = self.weights_proj(x) * self.n_heads ** -0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale

        # 用当前 query 对截至 `end_pos` 的全部缓存 key 打分。
        index_score = fp8_index(q_fp8.contiguous(), weights, self.k_cache[:bsz, :end_pos].contiguous(), self.k_scale_cache[:bsz, :end_pos].contiguous())
        if mask is not None:
            index_score += mask

        # 只保留最可能被下游 attention 使用的 key 位置。
        topk_indices = index_score.topk(min(self.index_topk, end_pos), dim=-1)[1]

        # 所有 rank 必须对选中的索引保持一致。这里以 rank 0 为准，
        # 通过断言捕获潜在的数值分歧。
        topk_indices_ = topk_indices.clone()
        dist.broadcast(topk_indices_, src=0)
        assert torch.all(topk_indices == topk_indices_), f"{topk_indices=} {topk_indices_=}"
        return topk_indices
