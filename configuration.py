
import json


# These defaults in the dict.get() are currently set up for the 500M checkpoint. 

# Vision configuration by checkpoint.
#
# Field                 256M            500M            2.2B
# hidden_size           768             768             1152
# intermediate_size     3072            3072            4304
# num_hidden_layers     12              12              27
# num_attention_heads   12              12              16
# image_size            512             512             384
# patch_size            16              16              14
#
class SmolVLMVisionConfig:
    def __init__(self, config: dict):
        self.hidden_size = config.get("hidden_size", 768)
        self.num_attention_heads = config.get("num_attention_heads", 12)
        self.image_size = config.get("image_size", 512)
        self.patch_size = config.get("patch_size", 16)

        # These are omitted from the 500M checkpoint's vision_config.
        self.intermediate_size = config.get("intermediate_size", 3072)
        self.num_hidden_layers = config.get("num_hidden_layers", 12)
        self.num_channels = config.get("num_channels", 3)
        self.hidden_act = config.get("hidden_act", "gelu_pytorch_tanh")
        self.layer_norm_eps = config.get("layer_norm_eps", 1e-6)
        self.attention_dropout = config.get("attention_dropout", 0.0)
        self.initializer_range = config.get("initializer_range", 0.02)


# Text configuration by checkpoint.
#
# Field                    256M           500M           2.2B
# vocab_size               49280          49280          49280
# hidden_size              576            960            2048
# intermediate_size        1536           2560           8192
# num_hidden_layers        30             32             24
# num_attention_heads      9              15             32
# num_key_value_heads      3              5              32
# head_dim                 64             64             64
# max_position_embeddings  8192           8192           8192
# rms_norm_eps             1e-5           1e-5           1e-5
# rope_theta               100000         100000         130000
# pad_token_id             2              2              2
#
class LlamaConfig:
    def __init__(self, config: dict):
        self.vocab_size = config.get("vocab_size", 49280)
        self.hidden_size = config.get("hidden_size", 960)
        self.intermediate_size = config.get("intermediate_size", 2560)
        self.num_hidden_layers = config.get("num_hidden_layers", 32)
        self.num_attention_heads = config.get("num_attention_heads", 15)
        self.num_key_value_heads = config.get("num_key_value_heads", 5)
        self.head_dim = config.get("head_dim", 64)
        self.max_position_embeddings = config.get("max_position_embeddings", 8192)
        self.rms_norm_eps = config.get("rms_norm_eps", 1e-5)
        self.rope_theta = config.get("rope_theta", 100000)
        self.rope_interleaved = config.get("rope_interleaved", False)
        self.pad_token_id = config.get("pad_token_id", 2)
        self.attention_bias = config.get("attention_bias", False)
        self.mlp_bias = config.get("mlp_bias", False)

        # These are omitted from the 500M checkpoint's text_config.
        self.hidden_act = config.get("hidden_act", "silu")
        self.attention_dropout = config.get("attention_dropout", 0.0)
        self.initializer_range = config.get("initializer_range", 0.02)


# Outer configuration by checkpoint.
#
# Field           256M  500M  2.2B
# scale_factor    4     4     3
#
class SmolVLMConfig:
    def __init__(self, config: dict):
        self.vision_config = SmolVLMVisionConfig(config.get("vision_config", {}))
        self.text_config = LlamaConfig(config.get("text_config", {}))
        self.image_token_id = config.get("image_token_id", 49190)
        self.scale_factor = config.get("scale_factor", 4)
        self.pad_token_id = config.get("pad_token_id", 128002)
        self.tie_word_embeddings = config.get("tie_word_embeddings", False)
        self.use_cache = config.get("use_cache", False)

