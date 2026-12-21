import torch
import torch.nn as nn
import torch.nn.functional as F

from configuration import LlamaConfig
from utils import KVCache, create_causal_mask

from typing import Tuple


class LLamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float=1e-6) -> None:
        super().__init__()        
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        rms = torch.sqrt(torch.pow(hidden_states, 2).mean(dim=-1, keepdim=True) + self.variance_eps)
        hidden_states = hidden_states / rms
        hidden_states = hidden_states * self.weight        
        return hidden_states.to(input_dtype)


def build_rope(
    hidden_states: torch.tensor,
    position_ids: torch.tensor,
    head_dim: int,
    base=10000,
):
    pair_positions = torch.arange(start=0, end=head_dim, step=2, device=hidden_states.device, dtype=torch.float32)
    inverse_frequencies = 1.0 / (base ** (pair_positions / head_dim))

    angles = position_ids.to(hidden_states.device).unsqueeze(dim=-1).float() * inverse_frequencies[None, None, :]
    # [batch, sequence_length, 1] * [1, 1, head_dim / 2]  → [batch, sequence_length, head_dim / 2]
    angles = torch.cat([angles, angles], dim=-1)

    return (angles.cos().unsqueeze(dim=1).to(hidden_states.dtype),
            angles.sin().unsqueeze(dim=1).to(hidden_states.dtype))

def rotate_half(x: torch.tensor):
    first_half, second_half = x.chunk(chunks=2, dim=-1)
    x_rotated = torch.cat([-second_half, first_half], dim=-1)
    return x_rotated

def apply_rotary_pos_emb(
    queries: torch.Tensor,
    keys: torch.Tensor,
    cos_angles: torch.tensor,
    sin_angles: torch.tensor):
    q = (cos_angles * queries) + (rotate_half(queries) * sin_angles)
    k = (cos_angles * keys) + (rotate_half(keys) * sin_angles)
    return q, k


class LlamaMLP(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj =nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)

    def forward(self, x):
        gate = self.gate_proj(x)
        value = self.up_proj(x)
        output = F.silu(gate) * value
        proj = self.down_proj(output)
        return proj



class LlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout

        # A linear layer with bias computes Wx + b. The bias adds the same learned offset 
        # for every input token. Removing it means the projection can only transform the 
        # token’s existing features; it cannot add a constant offset of its own. In Llama 
        # attention, that is a reasonable simplification because the projections sit 
        # inside a larger network with token embeddings, normalization, residual 
        # connections, and other learned layers. The model has other ways to shape its 
        # representations. Dropping four sets of attention biases also saves parameters, 
        # though the saving is small compared with the projection weights.
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

    def forward(
        self, 
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor]  | None = None,
        kv_cache: KVCache | None = None
    ) -> Tuple[torch.tensor, torch.Tensor]:
        # hidden_states shape is [batch_size, seq_len, hidden_dim]
        batch_size, seq_len, hidden_dim = hidden_states.shape

        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        queries = queries.reshape(batch_size, seq_len, -1, self.head_dim).transpose(1, 2)   # out -> [batch_size, num_attention_heads, seq_len, head_dim]
        keys = keys.reshape(batch_size, seq_len, -1, self.head_dim).transpose(1, 2)         # out -> [batch_size, num_key_value_heads, seq_len, head_dim]
        values = values.reshape(batch_size, seq_len, -1, self.head_dim).transpose(1, 2)     # out -> [batch_size, num_key_value_heads, seq_len, head_dim]

        if position_embeddings is not None:
            cos_angles, sin_angles = position_embeddings
            queries, keys = apply_rotary_pos_emb(queries, keys, cos_angles, sin_angles)

        if kv_cache is not None:
            keys, values = kv_cache.update(keys, values, self.layer_idx)

        # group query attention (GQA)
        # Repeat the key and values to match the number of heads of the query
        if self.num_key_value_groups > 1:
            keys = torch.repeat_interleave(keys, repeats=self.num_key_value_groups, dim=1)
            values = torch.repeat_interleave(values, repeats=self.num_key_value_groups, dim=1)

        # Perform the calculation as usual, Q * K^T / sqrt(head_dim).
        scores = queries @ keys.transpose(-2, -1)
        scores = scores * self.scaling

        # Here, attention_mask is an additive mask: allowed positions contain 0, and blocked positions 
        # contain a very large negative number (-inf).
        # It has 0 where attention is allowed and a very negative value where attention is blocked.
        # Adding it leaves allowed scores alone and makes blocked scores effectively zero after softmax.
        # masked_fill could do the same job, but it would need a Boolean mask and a fill value, which would 
        # require more memory and computation. Adding the mask is more efficient.        
        if attention_mask is not None:
            scores = scores + attention_mask

        # Compute attention weights and apply dropout.
        attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(queries.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)

         # Apply the attention weights to the values. The result is a weighted sum of the values.
        attn_out = attn_weights @ values
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, -1).contiguous()
        attn_out = self.o_proj(attn_out)

        return attn_out, attn_weights
        


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LLamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LLamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, 
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        kv_cache: KVCache,        
    ) -> torch.Tensor:
        # hidden_states is [batch_size, seq_len, hidden_dim]
        residule = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states, attention_mask, position_embeddings, kv_cache)
        hidden_states = residule + hidden_states

        residule = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residule + hidden_states

        return hidden_states



class LlamaModel(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config   
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        self.embed_tokens = nn.Embedding(num_embeddings=self.vocab_size, 
                                         embedding_dim=config.hidden_size, 
                                         padding_idx=self.padding_idx)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = LLamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)        

    def forward(
        self,                 
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        input_embeds: torch.Tensor | None = None,
    ):
        if position_ids is None:
            raise ValueError("position_ids must be provided")

        if input_embeds is None:
            raise ValueError("input_embeds must be provided")        

        if kv_cache is None:
            kv_cache = KVCache()

        # input_embeds shape is [batch_size, sequence_length, hidden_dim]
        hidden_states = input_embeds

        causal_mask = create_causal_mask(
            seq_len=hidden_states.size(1),
            past_len=kv_cache.num_items(),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        combined_mask = causal_mask
        if attention_mask is not None:
            # attention_mask marks which keys contain tokens (1) or padding (0). It must include
            # both cached and current tokens so padded keys can be blocked alongside future keys.
            if attention_mask.shape != (hidden_states.size(0), kv_cache.num_items() + hidden_states.size(1)):
                raise ValueError("attention_mask must cover every cached and current key")

            padding_mask = torch.zeros(
                (hidden_states.size(0), 1, 1, attention_mask.size(1)),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            padding_mask = padding_mask.masked_fill(attention_mask[:, None, None, :] == 0, float("-inf"))
            combined_mask = causal_mask + padding_mask

        position_embeddings = build_rope(
            hidden_states,
            position_ids=position_ids,
            head_dim=self.config.head_dim,
            base=self.config.rope_theta,
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=combined_mask,                
                position_embeddings=position_embeddings,
                kv_cache=kv_cache,
                )

        hidden_states = self.norm(hidden_states)

        return hidden_states, kv_cache
