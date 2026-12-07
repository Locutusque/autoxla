from ..sa_xla import _BaseSplashAttentionWrapper
import torch.nn as nn
import torch
from ..sa_kernel import SplashAttentionConfig, splash_attention
from ..._compat import resolve_cache, update_cache
from typing import Optional, Tuple, Unpack
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv
from transformers import Cache

class MistralSplashAttention(_BaseSplashAttentionWrapper):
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
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional["Cache"] = None,
        past_key_values: Optional["Cache"] = None,
        past_key_value: Optional["Cache"] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cache = resolve_cache(cache, past_key_values, past_key_value)
        bsz, q_len, _ = hidden_states.size()

        # Compute Q, K, V
        query_states = self.original_attention.q_proj(hidden_states)
        key_states = self.original_attention.k_proj(hidden_states)
        value_states = self.original_attention.v_proj(hidden_states)

        
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        
        cos, sin = position_embeddings
        query_states, key_states = self.rotatry_func(query_states, key_states, cos, sin)

        # Handle KV cache
        key_states, value_states = update_cache(
            cache, key_states, value_states, self.layer_idx, sin, cos, cache_position
        )
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

        # Scale query states
        query_states = query_states * self.scaling  ## query_states /= math.sqrt(self.head_dim)

        attn_output = splash_attention(
            query_states,
            key_states,
            value_states,
            self.config.to_json(),
            decoder_segment_ids=None,
            attn_logits_soft_cap=self.logits_soft_cap,
        )

        # Reshape output and apply output projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        attn_output = self.original_attention.o_proj(attn_output)

        return attn_output, None
