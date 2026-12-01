# SPDX-FileCopyrightText: 2026 Maksim Popkov
# SPDX-FileCopyrightText: 2025 The Qwen Team and The HuggingFace Inc. team
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only prefill for the pinned FRIDA checkpoint."""

from typing import List

import torch
from torch import Tensor, nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
    l2norm,
)
from transformers.vision_utils import _interpolation_axis_taps_weights

TEXT_INPUTS = ("input_ids", "attention_mask")
IMAGE_INPUTS = (*TEXT_INPUTS, "pixel_values", "image_grid_thw")
OUTPUTS = ("sentence_embedding", "multivector_embeddings")


@torch.jit.script
def delta_scan(
    query: Tensor, key: Tensor, value: Tensor, decay: Tensor, beta: Tensor
) -> Tensor:
    # Adapted from Transformers' torch_recurrent_gated_delta_rule (Apache-2.0).
    # TorchScript preserves the sequence loop as a dynamic ONNX operator.
    state = value.new_zeros((value.size(0), value.size(2), key.size(3), value.size(3)))
    outputs = torch.jit.annotate(List[Tensor], [])
    for i in range(value.size(1)):
        k = key.select(1, i).unsqueeze(-1)
        state = state * decay.select(1, i)
        prediction = k.transpose(-2, -1) @ state
        correction = (value.select(1, i).unsqueeze(-2) - prediction) * beta.select(1, i)
        state = state + k @ correction
        outputs.append((query.select(1, i).unsqueeze(-2) @ state).select(-2, 0))
    return torch.stack(outputs, dim=1)


def recurrent_prefill(query, key, value, g, beta, **kwargs):
    # FRIDA has equal key and value head counts and starts with an empty state.
    q = l2norm(query.float()) * query.size(-1) ** -0.5
    k = l2norm(key.float())
    return delta_scan(
        q,
        k,
        value.float(),
        g.float().exp()[..., None, None],
        beta.float()[..., None, None],
    ).to(query.dtype), None


def causal_convolution(hidden_states, weight, bias=None, activation=None, **kwargs):
    # Conv attributes must be static in ONNX. These are weight dimensions, independent of input length.
    channels, kernel = int(weight.size(0)), int(weight.size(1))
    output = nn.functional.conv1d(
        hidden_states, weight.unsqueeze(1), bias, padding=kernel - 1, groups=channels
    )
    return nn.functional.silu(output[..., : hidden_states.size(-1)])


def single_image_attention(
    self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs
):
    # The upstream attention splits by frame using tolist(). A single image has one frame.
    q, k, v = (
        self.qkv(hidden_states)
        .reshape(-1, 3, self.num_heads, self.head_dim)
        .unbind(dim=1)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    output, _ = eager_attention_forward(
        self, q, k, v, attention_mask=None, scaling=self.scaling
    )
    return self.proj(output.reshape_as(hidden_states))


def patch_positions(patch_count, height, width, merge, device):
    # The processor packs each merge×merge spatial block contiguously.
    index = torch.arange(patch_count, device=device)
    block = index // (merge * merge)
    blocks_w = width // merge
    row = block // blocks_w * merge + index // merge % merge
    col = block % blocks_w * merge + index % merge
    return row, col


def interpolation(row, col, height, width, side):
    h_ids, h_weights = _interpolation_axis_taps_weights(
        row, height, side, "bilinear", True
    )
    w_ids, w_weights = _interpolation_axis_taps_weights(
        col, width, side, "bilinear", True
    )
    indices = (h_ids[:, :, None] * side + w_ids[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices, weights


def image_positions(attention_mask, is_image, height, width, merge):
    # A single contiguous image span advances text positions by max(H, W) after spatial merging.
    real_positions = attention_mask.cumsum(dim=1) - 1
    image_index = is_image.long().cumsum(dim=1)
    offset = (
        (image_index == 0)
        .logical_and(attention_mask.bool())
        .long()
        .sum(dim=1, keepdim=True)
    )
    merged_h, merged_w = height // merge, width // merge
    suffix_shift = torch.maximum(merged_h, merged_w) - merged_h * merged_w
    text_positions = real_positions + (image_index > 0).long() * suffix_shift
    image_offset = (image_index - 1).clamp(min=0)
    vision = torch.stack(
        (
            offset.expand_as(image_offset),
            offset + image_offset // merged_w,
            offset + image_offset % merged_w,
        )
    )
    positions = torch.where(is_image, vision, text_positions.unsqueeze(0))
    return positions.masked_fill(attention_mask == 0, 0), image_offset


class FridaPrefill(nn.Module):
    def __init__(self, backbone, heads):
        super().__init__()
        self.backbone = backbone
        self.heads = heads

    def vision_features(self, pixel_values, image_grid_thw):
        vision = self.backbone.visual
        height, width = image_grid_thw[0, 1], image_grid_thw[0, 2]
        row, col = patch_positions(
            pixel_values.size(0),
            height,
            width,
            vision.spatial_merge_size,
            pixel_values.device,
        )
        indices, weights = interpolation(
            row, col, height, width, vision.num_grid_per_side
        )
        return vision(
            pixel_values,
            grid_thw=image_grid_thw,
            interp_indices=indices,
            interp_weights=weights,
            position_ids=torch.stack((row, col), dim=-1),
        ).pooler_output

    def forward(
        self, input_ids, attention_mask, pixel_values=None, image_grid_thw=None
    ):
        sequence = torch.arange(input_ids.size(1), device=input_ids.device)
        visible = (sequence[:, None] >= sequence) & attention_mask[
            :, None, None, :
        ].bool()
        hidden = self.backbone.get_input_embeddings()(input_ids)
        masks = {
            "full_attention": torch.zeros(
                (), dtype=hidden.dtype, device=hidden.device
            ).masked_fill(~visible, torch.finfo(hidden.dtype).min),
            "linear_attention": attention_mask,
        }
        positions = None
        if pixel_values is not None:
            image = self.vision_features(pixel_values, image_grid_thw)
            is_image = input_ids == self.backbone.config.image_token_id
            height, width = image_grid_thw[0, 1], image_grid_thw[0, 2]
            positions, image_offset = image_positions(
                attention_mask,
                is_image,
                height,
                width,
                self.backbone.visual.spatial_merge_size,
            )
            hidden = torch.where(is_image.unsqueeze(-1), image[image_offset], hidden)

        output = self.backbone.language_model(
            inputs_embeds=hidden,
            attention_mask=masks,
            position_ids=positions,
            use_cache=False,
        )
        features = self.heads(
            {
                "token_embeddings": output.last_hidden_state,
                "attention_mask": attention_mask,
            }
        )
        return tuple(features[name] for name in OUTPUTS)
