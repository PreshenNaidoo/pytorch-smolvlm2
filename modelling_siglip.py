import torch
import torch.nn as nn
import torch.nn.functional as F

from configuration import SmolVLMVisionConfig


class SmolVLM2VisionEmbeddings(nn.Module):
    """
    Images of variable size are split into patches and then embedded. The resulting sequence of embedded patches is the input to the transformer.
    """

    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv2d(in_channels=config.num_channels,
                                         out_channels=self.embed_dim,
                                         kernel_size=self.patch_size,
                                         stride=self.patch_size,
                                         padding="valid") # valid means no padding

        self.num_patches_per_side = self.image_size // self.patch_size
        self.num_patches = self.num_patches_per_side ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(num_embeddings=self.num_positions, embedding_dim=self.embed_dim)

    def forward(self, pixel_values: torch.Tensor, patch_attention_mask: torch.BoolTensor) -> torch.Tensor:
        """
        Important:
        If the image content fills only 16 patch rows, assigning learned rows 0–15 would 
        tell the model that the entire image occupies the top half of the position table. 
        Spreading those rows across 0, 2, …, 30 tells it that they span the image’s full height. 
        That keeps the meaning of “near the top,” “middle,” and “near the bottom” more consistent 
        across image sizes.
        The goal is preserving relative positions across image sizes.
        A patch halfway down the image should use a position embedding from halfway down the 
        learned table, even if the image occupies only the top half of a padded tensor.

        """
        
        # pixel_values has shape [batch_size, channels, height, width].
        # The convolution creates a patch embedding at every patch position in
        # that tensor. patch_attention_mask has one True/False value per position.
        #
        # For example, a 512 x 512 tensor produces 32 x 32 patch embeddings.
        # If only its top 256 x 512 pixels contain image data, the mask is still
        # 32 x 32: its first 16 rows are True and its last 16 rows are False.
        # The code below uses that mask to choose position IDs for the patches
        # containing image data.
        #
        # The fractional_coords and bucketize code is a general way to choose position IDs 
        # when the patch attention mask marks only part of the image tensor as containing image content.
        #
        # With the 500M checkpoint's default processor, each image/tile passed to this
        # function is 512 x 512 pixels. It produces 32 x 32 patches, and every
        # patch_attention_mask value is True. The position IDs are therefore simply
        # 0 through 1023. The code below also handles padded inputs, where some
        # mask values are False, but that case does not occur in this default path.    


        # pixel_values is shape [batch_size, channels, height, width]
        # patch_attention_mask has shape [batch_size, patch_rows, patch_columns]
        batch_size, _, height, width = pixel_values.shape

        patch_embeds = self.patch_embedding(pixel_values)   # -> [batch_size, embed_dim, height // patch_size, width // patch_size]
        embeddings = patch_embeds.flatten(2)                # -> [batch_size, embed_dim, patch_rows * patch_columns]
        embeddings = embeddings.transpose(1, 2)             # -> [batch_size, number_of_patches, embed_dim] where number_of_patches = patch_rows * patch_columns

        max_num_patches_height, max_num_patches_width = height // self.patch_size, width // self.patch_size
        # These should always be equal.
        # max_num_patches_height == patch_embeds.shape[2]
        # max_num_patches_width == patch_embeds.shape[3]

        boundaries = torch.arange(start=1.0 / self.num_patches_per_side,
                                  end=1.0,
                                  step=1.0 / self.num_patches_per_side,
                                  device=pixel_values.device)
        position_ids = torch.full(size=(batch_size, max_num_patches_height * max_num_patches_width),
                                  fill_value=0,
                                  device=pixel_values.device)

        # Count the True rows using the first column, and the True columns using
        # the first row. This assumes valid patches occupy a rectangle starting 
        # at the top-left, with any padding at the bottom or right:
        # counts valid rows in the first column:
        nb_patches_h = patch_attention_mask[:, :, 0].sum(dim=1)    # (batch_size,)
        # counts valid columns in the first row:
        nb_patches_w = patch_attention_mask[:, 0, :].sum(dim=1)    # (batch_size,)

        # fractional_coords gives each current patch a location between 0 and 1
        # Divide each row and column index by the corresponding True count.
        # In the example, the unmasked row locations are 0, 1/16, ..., 15/16;
        # the column locations are 0, 1/32, ..., 31/32.        
        step_h = 1.0 / nb_patches_h    # (batch_size,)
        step_w = 1.0 / nb_patches_w    # (batch_size,)
        max_patches_h = patch_attention_mask.size(1)
        max_patches_w = patch_attention_mask.size(2)
        h_indices = torch.arange(max_patches_h, device=pixel_values.device, dtype=torch.float32)
        w_indices = torch.arange(max_patches_w, device=pixel_values.device, dtype=torch.float32)        
        fractional_coords_h = h_indices[None, :] * step_h[:, None]
        fractional_coords_w = w_indices[None, :] * step_w[:, None]
        fractional_coords_h =torch.clamp(fractional_coords_h, max=(1.0 - 1e-6))
        fractional_coords_w =torch.clamp(fractional_coords_w, max=(1.0 - 1e-6))

        # boundaries divides the learned position table into rows (or columns).
        # bucketize counts how many boundaries each fractional coordinate has
        # reached. With boundaries [0.25, 0.50, 0.75] and right=True:
        # coordinate 0.00 -> index 0; coordinate 0.50 -> index 2.
        # We use that index as the row or column in the position table.
        # torch.bucketize answers: “How many boundary values have I reached or passed?” That count becomes the row or column number.
        # The purpose is to make a smaller image use positions spread across the whole learned table.
        # With right=True, torch.bucketize returns the number of boundaries that are less than or equal to the location.
        bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries=boundaries, right=True)
        bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries=boundaries, right=True)

        # Convert each (row, column) pair into one position ID:
        # row * 32 + column. Masked patch positions keep ID 0.
        pos_ids = bucket_coords_h[:, :, None] * self.num_patches_per_side + bucket_coords_w[:, None, :]  # [batch_size, max_num_patches_height, max_num_patches_width]
        pos_ids = pos_ids.reshape(batch_size, -1)  # [batch_size, max_num_patches_height * max_num_patches_width]

        # torch.where(...) gives padded patch positions ID 0.
        position_ids = torch.where(patch_attention_mask.view(batch_size, -1), pos_ids, position_ids)  # [batch_size, max_num_patches_height * max_num_patches_width]

        embeddings = embeddings + self.position_embedding(position_ids)

        return embeddings



class SmolVLM2VisionAttention(nn.Module):
    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads

        if self.embed_dim % self.num_heads != 0:
            raise ValueError(f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads}).")

        self.scale = self.head_dim ** -0.5
        self.dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self, 
        hidden_states: torch.Tensor, 
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # hidden_states is shape [batch_size, num_patches, embed_dim]
        batch_size, num_patches, embed_dim = hidden_states.shape
        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        queries = queries.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        keys = keys.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        values = values.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = queries @ keys.transpose(-2, -1)
        scores = scores * self.scale

        if attention_mask is not None:            
            # The last scores dimension identifies the patch being attended to.
            # False mask entries must receive no attention from any patch or head.
            scores = scores.masked_fill(~attention_mask[:, None, None, :], float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float).to(queries.dtype)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_out = attn_weights @ values
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(batch_size, num_patches, -1).contiguous()
        attn_out = self.out_proj(attn_out)

        return attn_out, attn_weights



class SmolVLM2VisionMLP(nn.Module):
    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states is shape [batch_size, num_patches, embed_dim]
        hidden_states = self.fc1(hidden_states)
        hidden_states = F.gelu(hidden_states, approximate=("tanh"))
        hidden_states = self.fc2(hidden_states)
        return hidden_states
    

class SmolVLM2EncoderLayer(nn.Module):
    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.self_attn = SmolVLM2VisionAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SmolVLM2VisionMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # hidden_states is shape [batch_size, num_patches, embed_dim]
        residule = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states, attention_mask)
        hidden_states = residule + hidden_states

        residule = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residule + hidden_states

        return hidden_states


class SmolVLM2Encoder(nn.Module):
    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([SmolVLM2EncoderLayer(config) for _ in range(config.num_hidden_layers)])        

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states, attention_mask)

        return hidden_states
    

class SmolVLM2VisionTransformer(nn.Module):
    def __init__(self, config: SmolVLMVisionConfig) -> None:
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SmolVLM2VisionEmbeddings(config)
        self.encoder = SmolVLM2Encoder(config)
        self.patch_size = config.patch_size
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(self, pixel_values, patch_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # pixel values is shape [batch_size, channels, height, width]
        batch_size = pixel_values.size(0)

        if patch_attention_mask is None:
            # One boolean per image patch: True means the patch contains image data.
            # For a 2 x 3 patch grid with padding in the last column, a mask is:
            # [[True, True, False],
            #  [True, True, False]]
            # With no mask supplied, assume every patch is valid.
            patch_attention_mask = torch.ones(size=[batch_size, 
                                                    pixel_values.size(2) // self.patch_size,    # patch_rows
                                                    pixel_values.size(3) // self.patch_size])   # patch cols
            patch_attention_mask  = patch_attention_mask.to(dtype=torch.bool, device=pixel_values.device)

        hidden_states = self.embeddings(pixel_values, patch_attention_mask) # [batch_size, num_patches, embed_dim]
        patch_attention_mask = patch_attention_mask.view(batch_size, -1) # [batch_size, patch_rows, patch_cols]  -> [batch_size, num_patches]
        hidden_states = self.encoder(inputs_embeds=hidden_states, attention_mask=patch_attention_mask)
        hidden_states = self.post_layernorm(hidden_states)
        return hidden_states



