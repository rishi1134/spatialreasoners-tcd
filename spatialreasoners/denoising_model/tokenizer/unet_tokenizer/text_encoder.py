"""
Text Encoder Module for SDXL-style conditioning
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Tuple
from jaxtyping import Float
from torch import Tensor

import open_clip
from transformers import CLIPTextModel, AutoTokenizer

@dataclass(frozen=True, kw_only=True)
class OpenCLIPTextEncoderCfg:
    """Configuration for OpenCLIP text encoder."""
    model_name: str = "ViT-G-14"  # OpenCLIP model
    pretrained: str = "laion2b_s12b_b42k"  # OpenCLIP pretrained weights
    max_length: int = 77
    freeze: bool = True  # Freeze text encoder during training


@dataclass(frozen=True, kw_only=True)
class CLIPTextEncoderCfg:
    """Configuration for CLIP text encoder (second encoder in SDXL)."""
    model_name: str = "openai/clip-vit-large-patch14"
    max_length: int = 77
    freeze: bool = True


class OpenCLIPTextEncoder(nn.Module):
    """OpenCLIP text encoder for SDXL-style conditioning."""
    
    def __init__(self, cfg: OpenCLIPTextEncoderCfg):
        super().__init__()
        self.cfg = cfg
        
        # Load OpenCLIP model
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.model_name, 
            pretrained=cfg.pretrained
        )
        
        self.model = self.model.to("cuda")
        # Extract text encoder
        self.text_encoder = self.model.encode_text
        self.tokenizer = open_clip.get_tokenizer(cfg.model_name)
        
        # Get text embedding dimension
        self.text_embed_dim = self.model.text_projection.shape[1]
        
        if cfg.freeze:
            self.freeze()
    
    def freeze(self):
        """Freeze text encoder parameters."""
        for param in self.parameters():
            param.requires_grad = False
    
    def encode_text(self, texts: List[str]) -> Float[Tensor, "batch seq_len embed_dim"]:
        # Tokenize texts
        tokens = self.tokenizer(texts)
        tokens = tokens.to("cuda")
        
        # Move to same device as model
        if hasattr(self.model, 'parameters'):
            device = next(self.model.parameters()).device
            tokens = tokens.to(device)
        
        # Encode
        with torch.no_grad() if self.cfg.freeze else torch.enable_grad():
            text_features = self.text_encoder(tokens)
        
        return text_features
    
    @property
    def embed_dim(self) -> int:
        return self.text_embed_dim


class CLIPTextEncoder(nn.Module):
    """CLIP text encoder (second encoder in SDXL)."""
    
    def __init__(self, cfg: CLIPTextEncoderCfg):
        super().__init__()
        self.cfg = cfg
        
        # Load CLIP text model
        self.text_encoder = CLIPTextModel.from_pretrained(cfg.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        # self.tokenizer = open_clip.get_tokenizer("ViT-L-14")  # Compatible tokenizer
        
        # Get text embedding dimension
        self.text_embed_dim = self.text_encoder.config.hidden_size
        
        if cfg.freeze:
            self.freeze()
    
    def freeze(self):
        """Freeze text encoder parameters."""
        for param in self.parameters():
            param.requires_grad = False
    
    def encode_text(self, texts: List[str]) -> Tuple[Tensor, Tensor]:
        # Tokenize texts
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt")
        
        # Move to same device as model
        if hasattr(self.text_encoder, 'parameters'):
            device = next(self.text_encoder.parameters()).device
            input_ids = tokens['input_ids'].to(device)
            attention_mask = tokens['attention_mask'].to(device)
        else:
            input_ids = tokens['input_ids']
            attention_mask = tokens['attention_mask']
        
        # Encode
        with torch.no_grad() if self.cfg.freeze else torch.enable_grad():
            outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            text_features = outputs.last_hidden_state
        
        return text_features, attention_mask.bool()  # Bool for masking
    
    @property
    def embed_dim(self) -> int:
        return self.text_embed_dim


class DualTextEncoder(nn.Module):
    """Dual text encoder combining OpenCLIP and CLIP (SDXL style)."""
    
    def __init__(
        self, 
        openclip_cfg: OpenCLIPTextEncoderCfg,
        clip_cfg: CLIPTextEncoderCfg
    ):
        super().__init__()
        
        # self.openclip_encoder = OpenCLIPTextEncoder(openclip_cfg)
        self.clip_encoder = CLIPTextEncoder(clip_cfg)
        
        # Projection to combine both encoders
        # self.projection = nn.Linear(
        #     self.openclip_encoder.embed_dim + self.clip_encoder.embed_dim,
        #     self.openclip_encoder.embed_dim  # Use OpenCLIP dimension as output
        # )
    
    def encode_text(self, texts: List[str]) -> Tuple[Tensor, Tensor]:
        # Encode with both encoders
        # openclip_features = self.openclip_encoder.encode_text(texts)
        clip_features, attention_mask = self.clip_encoder.encode_text(texts)

        # Combine features
        # combined_features = torch.cat([openclip_features, clip_features], dim=-1)
        
        # Project to final dimension
        # final_features = self.projection(combined_features)
        
        return clip_features, attention_mask
    
    @property
    def embed_dim(self) -> int:
        return self.openclip_encoder.embed_dim


def create_sdxl_text_encoder(
    openclip_model: str = "ViT-G-14",
    openclip_pretrained: str = "laion2b_s12b_b42k",
    clip_model: str = "openai/clip-vit-large-patch14",
    freeze: bool = True
) -> DualTextEncoder:
    openclip_cfg = OpenCLIPTextEncoderCfg(
        model_name=openclip_model,
        pretrained=openclip_pretrained,
        freeze=freeze
    )
    
    clip_cfg = CLIPTextEncoderCfg(
        model_name=clip_model,
        freeze=freeze
    )
    
    return DualTextEncoder(openclip_cfg, clip_cfg)


