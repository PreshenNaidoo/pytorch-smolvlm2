import torch
import torch.nn as nn
import torch.nn.functional as F

from configuration import SmolVLMConfig
from modelling_siglip import SmolVLM2VisionTransformer
from modelling_llama import LlamaModel
from utils import KVCache


# Example: one 700 x 400 RGB image (width x height), using the 500M checkpoint.
#
# 1. This checkpoint's preprocessor_config.json sets size.longest_edge = 2048
#    and max_image_size.longest_edge = 512. The processor first resizes the
#    700 x 400 image so its longest side is 2048: about 2048 x 1170. It then
#    rounds both sides up to multiples of 512, giving 2048 x 1536. Splitting
#    that image makes 4 columns x 3 rows = 12 tiles of 512 x 512 pixels.
#    The processor also adds one 512 x 512 view of the entire image for global
#    context. That is 12 tiles + 1 whole-image view = 13 visual inputs.
#    Pixel masks mark real image pixels, and the processor puts matching image
#    placeholders into the text prompt.
#    Pixel tensor: [1 sample, 13 tiles/views, 3 channels, 512, 512].
#
# 2. Before the vision encoder, the model folds sample and tile dimensions
#    together: [1, 13, 3, 512, 512] -> [13, 3, 512, 512]. It keeps track of
#    which tiles came from the sample. The vision encoder cuts each 512 x 512
#    input into 16 x 16 patches: 32 x 32 = 1024 patches per input. Its output
#    is [13, 1024, 768]. Vision self-attention mixes patches within each tile,
#    but cannot directly mix patches from different tiles because those tiles
#    occupy separate entries in the vision encoder's batch dimension.
#
# 3. The connector groups each 4 x 4 patch block (scale_factor = 4). That
#    changes [13, 32, 32, 768] into [13, 8, 8, 12288], or [13, 64, 12288]
#    after flattening the grid. A linear projection maps the last dimension
#    to the text model's width: [13, 64, 960]. Across 13 visual inputs, this
#    gives 13 x 64 = 832 visual token embeddings for this sample.
#
# 4. The model replaces the prompt's 832 image-placeholder embeddings with
#    those visual embeddings, in the processor's image order. Text and visual
#    embeddings now form one sequence of width 960 for the Llama decoder.
#    Decoder attention is causal: each position can attend to earlier positions,
#    including earlier tiles, but not later ones. Later tiles can use earlier
#    tile information, but earlier tiles cannot read later ones. Answer tokens
#    come after the prompt, so they can attend to all visual and text tokens.
#
# This describes the default processor path.


class SmolVLM2SimpleMLP(nn.Module):
    def __init__(self, config: SmolVLMConfig):
        super().__init__()
        input_size = config.vision_config.hidden_size * (config.scale_factor**2)
        output_size = config.text_config.hidden_size
        self.proj = nn.Linear(input_size, output_size, bias=False)

    def forward(self, x) -> torch.Tensor:
        return self.proj(x)
    

class SmolVLM2Connector(nn.Module):
    def __init__(self, config: SmolVLMConfig):
        super().__init__()
        self.scale_factor = config.scale_factor
        self.modality_projection = SmolVLM2SimpleMLP(config)

    def pixel_shuffle(self, x, scale_factor=2):
        batch_size, seq_len, embed_dim = x.shape                    # eg. x: [13, 1024, 768]
        height = width = int(seq_len**0.5)                          # height = width = 32
        x = x.view(batch_size, height, width, embed_dim)            # [13, 32, 32, 768]
        x = x.view(batch_size, height, int(width / scale_factor), embed_dim * scale_factor)  # [13, 32, 8, 3072]
        x = x.permute(0, 2, 1, 3)  # [13, 8, 32, 3072]
        x = x.reshape(batch_size, int(width / scale_factor), int(height / scale_factor), embed_dim * (scale_factor**2))  # [13, 8, 8, 12288]
        x = x.permute(0, 2, 1, 3)  # [13, 8, 8, 12288]
        x = x.reshape(batch_size, int(seq_len / (scale_factor**2)), embed_dim * (scale_factor**2))  # [13, 64, 12288]
        return x

    def forward(self, images_hidden_states) -> torch.Tensor:
        images_hidden_states = self.pixel_shuffle(images_hidden_states, self.scale_factor)
        images_hidden_states = self.modality_projection(images_hidden_states)
        return images_hidden_states
    

class SmolVLM2Model(nn.Module):
    def __init__(self, config: SmolVLMConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.text_config.pad_token_id
        self.vocab_size = config.text_config.vocab_size

        self.vision_model = SmolVLM2VisionTransformer(config.vision_config)
        self.connector = SmolVLM2Connector(config)
        self.text_model = LlamaModel(config.text_config)

        #Example for 500M: (512 // 16)**2 / 4**2 = 1024 / 16 = 64
        self.image_seq_len = int(
            ((config.vision_config.image_size // config.vision_config.patch_size)**2) / (config.scale_factor**2)
        )
        self.image_token_id = config.image_token_id

    def get_input_embeddings(self):
        return self.text_model.embed_tokens

    def set_input_embeddings(self, value):
        # value should be an nn.Embedding with dimensions matching 
        # the text model’s vocabulary size and hidden size.
        self.text_model.embed_tokens = value

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.LongTensor | None = None,            
    ) -> list[torch.Tensor]:
        # pixel_values is shape [batch_size, num_images, num_channels, height, width]
        # pixel_attention_mask is the mask indicating padded regions in the image
        # and has shape [batch_size, num_images, height, width].

        batch_size, num_images, num_channels, height, width = pixel_values.shape
        pixel_values = pixel_values.to(dtype=self.vision_model.embeddings.patch_embedding.weight.dtype)
        pixel_values = pixel_values.view(batch_size * num_images, *pixel_values.shape[2:]) # [batch_size * num_images, num_channels, height, width]

        # Remove padded images, whose pixel values are all zero.
        nb_values_per_image = pixel_values.shape[1:].numel()  # num_channels * height * width
        # For each image, this counts zeros across channels, height, and width.
        # The resultant shape has [batch_size * num_images] i.e count per image.
        # Comparing each count with the total values in one image produces a Boolean mask: 
        # True if that image has at least one nonzero value, False if it is entirely 
        # zero padding. The next indexing operation uses that mask to keep the real images
        real_image_inds = (pixel_values == 0.0).sum(dim=(-1, -2, -3)) != nb_values_per_image

        # If every image in the batch is all zeros, keep the first one so the vision
        # encoder still receives one image. Otherwise, leave the existing True values alone.
        # |= means OR then assign: a |= b is the same as a = a | b. When any image is real,
        # the right side is False and the first value stays as it was. Otherwise it becomes True.
        # same as real_image_inds[0] = real_image_inds[0] | ~torch.any(real_image_inds)
        real_image_inds[0] |= ~torch.any(real_image_inds)
        # Restore [batch_size, num_images], then count the kept images in each sample.
        num_real_images_per_batch = real_image_inds.view(batch_size, num_images).sum(dim=1) # -> shape is [batch_size]

        # Filter pixel_values which gives [N, num_channels, height, width]
        pixel_values = pixel_values[real_image_inds].contiguous() 

        #Handle the vision attention mask
        if pixel_attention_mask is None:
            pixel_attention_mask = torch.ones(
                size=[pixel_values.size(0), height, width],
                dtype=torch.bool,
                device=pixel_values.device,
            )
        else:
            # Remove padding images from the mask
            pixel_attention_mask = pixel_attention_mask.view(batch_size * num_images, height, width)
            pixel_attention_mask = pixel_attention_mask[real_image_inds].contiguous()

        # for example, lets say pixel_attention_mask is [N, 512, 512], one mask per kept image.
        # For example, in the 500M model, each 512 x 512 image is divided into 16 x 16 pixel patches.
        patch_size = self.config.vision_config.patch_size  # 16
        # Group the mask's rows into 32 groups of 16 rows. N is the number of kept images.
        patches_subgrid = pixel_attention_mask.unfold(dimension=1, size=patch_size, step=patch_size)  # [N, 32, 512, 16]
        # Group the columns too, leaving one 16 x 16 mask for each image patch.
        patches_subgrid = patches_subgrid.unfold(dimension=2, size=patch_size, step=patch_size)  # [N, 32, 32, 16, 16]
        # A patch is valid if at least one of its 256 pixels is valid in the pixel mask.
        patch_attention_mask = (patches_subgrid.sum(dim=(-1, -2)) > 0).bool()  # [N, 32, 32]

        # Get sequence from vision encoder:
        image_hidden_states = self.vision_model(
            pixel_values=pixel_values, patch_attention_mask=patch_attention_mask
        ) # -> [N, num_patches, hidden_size]

        # Projection and resampling
        image_features = self.connector(image_hidden_states)
        # At this point, image_features has shape [N, 64, 960] for the 500M model: 
        # N kept images, 64 output tokens per image, and 960 values per token.
        pooler_output = [
            f.reshape(-1, f.shape[-1]) for f in image_features.split(num_real_images_per_batch.tolist())
        ]
        # Example:
        # Suppose the batch has two samples. The first has 2 kept images and the second has 1.
        # image_features.split([2, 1]) produces two tensors, with shapes [2, 64, 960] and 
        # [1, 64, 960]. Each tensor belongs to one sample. The reshape(-1, f.shape[-1]) 
        # merges its image and token dimensions:
        # sample 1: [2, 64, 960] → [128, 960]
        # sample 2: [1, 64, 960] → [ 64, 960]
        # pooler_output is a list with one tensor per batch sample. Each tensor contains that sample’s image tokens in sequence.

        return pooler_output

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        kv_cache: KVCache | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_attention_mask: torch.BoolTensor | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        if input_ids is None:
            raise ValueError("input_ids must be provided")

        # Start with the text token embeddings, including embeddings for image placeholders.
        inputs_embeds = self.get_input_embeddings()(input_ids)  # [batch_size, seq_len, hidden_size]
        image_token_mask = input_ids == self.image_token_id  # [batch_size, seq_len]

        if pixel_values is not None:
            # Each list entry contains the image features for one sample: [num_image_tokens, hidden_size].
            image_features_list = self.get_image_features(pixel_values, pixel_attention_mask)
            if len(image_features_list) != input_ids.size(0):
                raise ValueError("pixel_values and input_ids must have the same batch size")

            for sample_idx, features in enumerate(image_features_list):
                num_image_tokens = image_token_mask[sample_idx].sum().item()
                if num_image_tokens != features.size(0):
                    raise ValueError(
                        f"image_token_mask[{sample_idx}] has {num_image_tokens} image tokens, "
                        f"but image_features_list[{sample_idx}] has {features.size(0)} image tokens"
                    )

            # Replace each image placeholder with the corresponding image feature.
            # Each sample can have a different number of image tokens, so multiplying 
            # batch_size by one num_image_tokens would be misleading.
            all_image_features = torch.cat(image_features_list, dim=0).to(inputs_embeds)  # [total_image_tokens_across_batch, hidden_size]
            # masked_scatter replaces values wherever a Boolean mask is True, 
            # taking replacement values from a source tensor in order
            inputs_embeds = inputs_embeds.masked_scatter(image_token_mask.unsqueeze(-1), all_image_features)  # [batch_size, seq_len, hidden_size]
        elif image_token_mask.any():
            raise ValueError("input_ids contains image tokens but pixel_values was not provided")

        if position_ids is None:
            past_len = kv_cache.num_items() if kv_cache is not None else 0
            position_ids = torch.arange(
                past_len, past_len + input_ids.size(1), device=input_ids.device
            ).unsqueeze(0).expand(input_ids.size(0), -1)

        return self.text_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
            input_embeds=inputs_embeds,
        )

class SmolVLM2ForConditionalGeneration(nn.Module):
    def __init__(self, config:SmolVLMConfig):
        super().__init__()
        self.config = config
        self.model = SmolVLM2Model(config)
        self.image_token_id = config.image_token_id
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.vocab_size = config.text_config.vocab_size

    def get_input_embeddings(self):
            return self.model.text_model.embed_tokens
    
    def set_input_embeddings(self, value):
        # value should be an nn.Embedding with dimensions matching 
        # the text model’s vocabulary size and hidden size.
        self.model.text_model.embed_tokens = value

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        return self.model.get_image_features(pixel_values, pixel_attention_mask)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        kv_cache: KVCache | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_attention_mask: torch.BoolTensor | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        
        hidden_states, kv_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
        )
        logits = self.lm_head(hidden_states)  # [batch_size, seq_len, vocab_size]
        return logits, kv_cache
