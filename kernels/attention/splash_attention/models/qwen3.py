from ..sa_xla import _BaseSplashAttentionWrapper
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from ..sa_kernel import SplashAttentionConfig, splash_attention
from ..._compat import resolve_cache, update_cache
import torch.nn as nn
from typing import Optional
import torch


class Qwen3SplashAttention(_BaseSplashAttentionWrapper):
    def __init__(
            self,
            original_attention: nn.Module,
            config: SplashAttentionConfig,
            logits_soft_cap: Optional[float] = None,
    ):
        super().__init__(
            original_attention=original_attention,
            config=config,
            logits_soft_cap=logits_soft_cap,
            rotatry_func=apply_rotary_pos_emb,
        )
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache=None,
        past_key_values=None,
        past_key_value=None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        cache = resolve_cache(cache, past_key_values, past_key_value)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.original_attention.q_norm(self.original_attention.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.original_attention.k_norm(self.original_attention.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.original_attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        key_states, value_states = update_cache(
            cache, key_states, value_states, self.layer_idx, sin, cos, cache_position
        )

        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

        query_states = query_states * self.scaling

        attn_output = splash_attention(
            query_states,
            key_states,
            value_states,
            self.config.to_json(),
            decoder_segment_ids=None,
            attn_logits_soft_cap=self.logits_soft_cap,
        )

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.original_attention.o_proj(attn_output)

        return attn_output, None



