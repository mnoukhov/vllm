# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 the HuggingFace Team
# Adapted from the Apache-2.0 Olmicro configuration by the Allen Institute for AI.

import math

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig


@strict
class OlmicroConfig(PreTrainedConfig):
    model_type = "olmicro"
    vocab_size: int = 100352

    hidden_size: int = 640
    intermediate_size: int = 5120
    num_hidden_layers: int = 10
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = 100277
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 100257
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: int | float | None = 0.0
    layer_types: list[str] | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_a_log_min: float = 0.0
    linear_a_log_max: float = 16.0
    linear_dt_min: float = 0.001
    linear_dt_max: float = 0.1
    linear_dt_init_floor: float = 1e-4
    linear_conv_kernel_dim: int = 4
    linear_allow_neg_eigval: bool = True

    embed_scale: float | None = None
    embedding_norm_eps: float = 1e-6
    use_attention_gate: bool = True
    use_head_qk_norm: bool = True
    head_dim: int = 128

    def __post_init__(self, **kwargs):
        if self.num_hidden_layers < 2:
            raise ValueError("Olmicro requires at least two decoder layers.")
        if self.layer_types is None:
            # Default: 4 GDN layers + 1 full attention, repeating (4:1 ratio)
            self.layer_types = ["linear_attention"] * int(self.num_hidden_layers)
            for i in range(int(self.num_hidden_layers)):
                if i % 5 == 4:
                    self.layer_types[i] = "full_attention"
            # Ensure at least one full attention layer
            if "full_attention" not in self.layer_types:
                self.layer_types[-1] = "full_attention"

        if self.embed_scale is None:
            self.embed_scale = math.sqrt(self.hidden_size)

        if self.linear_num_key_heads is None:
            self.linear_num_key_heads = self.num_attention_heads
        if self.linear_num_value_heads is None:
            self.linear_num_value_heads = self.num_attention_heads
        if self.linear_key_head_dim is None:
            self.linear_key_head_dim = self.head_dim
        if self.linear_value_head_dim is None:
            self.linear_value_head_dim = 2 * self.linear_key_head_dim

        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if (
            self.layer_types is None
            or len(self.layer_types) != self.num_hidden_layers
            or set(self.layer_types) != {"linear_attention", "full_attention"}
        ):
            raise ValueError("Olmicro requires a hybrid layer type for every layer.")
        if (
            not self.use_head_qk_norm
            or self.attention_bias
            or self.hidden_act != "silu"
        ):
            raise ValueError(
                "Native Olmicro requires per-head QK normalization, bias-free "
                "attention, and SiLU activation."
            )
        if self.rope_parameters and self.rope_parameters.get("rope_theta") is not None:
            raise ValueError("Native Olmicro expects a checkpoint without RoPE.")

    def convert_rope_params_to_dict(self, **kwargs):
        # NoPE model: skip RoPE parameter standardization entirely to prevent
        # Transformers from filling in default rope_theta/rope_type values.
        return kwargs
