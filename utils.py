import torch
from typing import List, Tuple



def create_causal_mask(seq_len: int, past_len: int, device: torch.device, dtype=torch.dtype):
    # past_len=0 is the prefill call, when the model processes the prompt.
    # past_len>0 is a cached decoding call, when it processes new token(s)    
    #
    # Prefill example: past_len=0, seq_len=3. Prompt tokens A B C have
    # positions 0, 1, 2. Both queries and keys contain all three tokens:
    #
    #     queries: A B C -> positions [0, 1, 2]
    #     keys:    A B C -> positions [0, 1, 2]
    #
    # A query can read a key when key_position <= query_position:
    #
    #                keys
    #                A     B     C
    #     query A    0   -inf  -inf
    #     query B    0     0   -inf
    #     query C    0     0      0
    #
    # A reads A; B reads A and B; C reads A, B, and C.
    #
    # Cached decoding example: past_len=3, seq_len=1. A B C are cached,
    # and this call processes D at position 3:
    #
    #     queries: D       -> position  [3]
    #     keys:    A B C D -> positions [0, 1, 2, 3]
    #
    # All four key positions are <= 3, so the mask has one all-zero row:
    #
    #                A  B  C  D
    #     query D    0  0  0  0
    #
    # There are no future keys to block. The cache supplies A, B, and C
    # as keys without recomputing their queries.

    # Queries come only from the tokens in the current call. Their 
    # positions start at past_len.
    # Keys contain the cached tokens plus the current tokens. Their 
    # positions start at 0 and end at past_len + seq_len - 1
    query_positions = past_len + torch.arange(seq_len, device=device)
    key_positions = torch.arange(past_len + seq_len, device=device)

    # A query cannot read a key at a later position.
    blocked = key_positions[None, :] > query_positions[:, None]

    mask = torch.zeros(
        size=(seq_len, past_len + seq_len),
        device=device,
        dtype=dtype,
    )
    mask = mask.masked_fill(blocked, float("-inf"))

    # Broadcast across batch size and attention heads.
    return mask[None, None, :, :]


class KVCache():

    def __init__(self) -> None:
        # The cache has two lists, with one entry in each list for every decoder layer.
        # Each layer computes its own keys and values, so it must reuse its own saved
        # tensors on the next generation call.
        # list index i belongs to decoder layer i
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

    def num_items(self) -> int:
        if len(self.key_cache) == 0:
            return 0
        else:
            # Read the cache sequence length from layer 0's keys.
            # This uses layer 0 only to measure the cached sequence length.
            # After a complete forward pass, every decoder layer has processed
            # the same number of tokens, so their key caches should have the
            # same length.
            # Shape: [batch, kv_heads, cached_tokens, head_dim]
            return self.key_cache[0].shape[-2]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        if len(self.key_cache) <= layer_idx:
            # Store the first chunk for this layer. Layers must be added in order.
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            # Append new tokens along the sequence dimension of both tnesors.
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
