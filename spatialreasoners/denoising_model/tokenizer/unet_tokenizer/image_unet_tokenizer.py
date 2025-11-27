from dataclasses import dataclass
from typing import TypeVar

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from spatialreasoners.denoising_model.denoiser.unet.type_extensions import (
    UNetModelInputs,
    UNetModelOutput,
)

from ...type_extensions import TokenizerOutputs
from .. import register_tokenizer
from .unet_tokenizer import UNetTokenizer, UNetTokenizerCfg

from .text_encoder import DualTextEncoder, OpenCLIPTextEncoderCfg, CLIPTextEncoderCfg

@dataclass(frozen=True, kw_only=True)
class ImageConditionedUNetTokenizerCfg(UNetTokenizerCfg):
    image_channels: int = 3  # Number of channels in the conditioning image
    use_text_conditioning: bool = True
    openclip_model: str = "ViT-G-14"
    openclip_pretrained: str = "laion2b_s12b_b42k"
    clip_model: str = "openai/clip-vit-large-patch14"
    freeze_text_encoders: bool = True
    device="cuda"


T_CFG = TypeVar("T_CFG", bound=ImageConditionedUNetTokenizerCfg)


@register_tokenizer("image_conditioned_unet", ImageConditionedUNetTokenizerCfg)
class ImageConditionedUNetTokenizer(UNetTokenizer[T_CFG]):
    """
    UNet tokenizer with image conditioning.
    Extends UNetTokenizer to accept fixed_conditioning_fields with image tensors.
    """

    #rishi
    def __init__(self, cfg: T_CFG, variable_mapper, predict_uncertainty, predict_variance):
        super().__init__(cfg, variable_mapper, predict_uncertainty, predict_variance)
        
        # Initialize text encoder if text conditioning is enabled
        if cfg.use_text_conditioning:
            self.text_encoder = DualTextEncoder(
                OpenCLIPTextEncoderCfg(
                    model_name=cfg.openclip_model,
                    pretrained=cfg.openclip_pretrained,
                    freeze=cfg.freeze_text_encoders
                ),
                CLIPTextEncoderCfg(
                    model_name=cfg.clip_model,
                    freeze=cfg.freeze_text_encoders
                )
            )
            self.text_encoder = self.text_encoder.to(cfg.device)
        else:
            self.text_encoder = None
    #rishi

    def variables_to_model_inputs(
        self,
        z_t: Float[Tensor, "batch time num_variables dim"],
        t: Float[Tensor, "batch time num_variables"],
        should_denoise: Bool[Tensor, "batch time num_variables"] | None = None,
        mask: Float[Tensor, "batch num_variables"] | None = None,
        x_masked: Float[Tensor, "batch num_variables dim"] | None = None,
        label: Int[Tensor, "batch"] | None = None,
        label_mask: Bool[Tensor, "batch"] | None = None,
        fixed_conditioning_fields: dict[str, Tensor] | None = None,
    ) -> UNetModelInputs:
        batch_size, time, num_variables, dim = z_t.shape

        # Remove time dimension
        z_t = z_t.flatten(0, 1)
        t = t.flatten(0, 1)

        if label is not None:
            label = label.repeat_interleave(time, dim=1)

            if label_mask is not None:
                label_mask = label_mask.repeat_interleave(time, dim=1)

        # Move to image format
        z_t_image = self.variable_mapper.variables_tensor_to_unstructured(z_t)
        t_image = self.variable_mapper.mask_variables_tensor_to_unstructured(t)

        # Handle image conditioning
        if fixed_conditioning_fields is not None and "image" in fixed_conditioning_fields:
            image_tensor = fixed_conditioning_fields["image"]
            image_tensor = self.variable_mapper.variables_tensor_to_unstructured(image_tensor)
            # Ensure image tensor has the right shape and repeat for time dimension
            if len(image_tensor.shape) == 4:  # [batch, channels, height, width]
                image_tensor = image_tensor.repeat_interleave(time, dim=0)
            else:
                raise ValueError(f"Image tensor must have 4 dimensions, got {len(image_tensor.shape)}")
            
            # Concatenate image tensor with z_t_image
            z_t_image = torch.cat([z_t_image, image_tensor], dim=1)

        #rishi
        text_embeddings, text_embeddings_mask = None, None
        if (self.cfg.use_text_conditioning and 
            self.text_encoder is not None and 
            fixed_conditioning_fields is not None and 
            "text" in fixed_conditioning_fields):
            
            texts = fixed_conditioning_fields["text"]
            if isinstance(texts, list):
                # Repeat texts for time dimension
                texts = [text for text in texts for _ in range(time)]
                text_embeddings, text_embeddings_mask = self.text_encoder.encode_text(texts)
            else:
                # Single text for all samples
                text_embeddings, text_embeddings_mask = self.text_encoder.encode_text([texts] * batch_size * time)
        #rishi

        if self.cfg.concat_mask:
            assert mask is not None and x_masked is not None, "mask and x_masked must be provided if concat_mask is True"
            mask = mask.repeat_interleave(time, dim=0)
            mask = self.variable_mapper.mask_variables_tensor_to_unstructured(mask)

            x_masked = x_masked.repeat_interleave(time, dim=0)
            x_masked = self.variable_mapper.variables_tensor_to_unstructured(x_masked)

            z_t_image = torch.cat([z_t_image, mask, x_masked], dim=1)  # concat in channel dimension

        return UNetModelInputs(
            z_t=z_t_image,
            t=t_image,
            label=label,
            label_mask=label_mask,
            text_embeddings=text_embeddings if text_embeddings is not None else None,
            text_embeddings_mask=text_embeddings_mask if text_embeddings_mask is not None else None
        )

    @property
    def in_channels(self) -> int:
        num_channels = self.variable_mapper.num_image_channels

        # Add image conditioning channels
        num_channels += self.cfg.image_channels

        if self.cfg.concat_mask:
            # For concat_mask, we need to double the total channels (including image channels) for x_masked
            num_channels *= 2  # x_masked
            num_channels += 1  # mask

        return num_channels

    @property
    def out_channels(self) -> int:
        num_channels = self.variable_mapper.num_image_channels
        
        if self.predict_variance:
            num_channels *= 2  # output, v
        
        if self.predict_uncertainty:
            num_channels += 1
       
        return num_channels
    
    #rishi
    def encode_text(self, texts: list[str]) -> Float[Tensor, "batch seq_len embed_dim"] | None:
        if self.text_encoder is None:
            return None
        
        return self.text_encoder.encode_text(texts)
    #rishi