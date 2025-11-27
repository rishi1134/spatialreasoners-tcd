#rishi

from dataclasses import dataclass, fields

import torch
from torch import Tensor
import torch.nn as nn
from typing import Optional, Tuple
from jaxtyping import Float, Bool, Int64
from diffusers.models.attention import BasicTransformerBlock

@dataclass
class CrossAttentionCfg:
    cross_attention_dim: int = 2048 #(Dual Encoder : 768 + 1280)
    dropout: float = 0.1
    heads: int = 8
    dim_head: int = 32

class CrossAttention(nn.Module):
    """Cross-attention block for text conditioning"""
    
    def __init__(
        self,
        query_dim: int,
        cross_attention_dim: int,
        heads: int = 8,
        dim_head: int = 32,
        dropout: float = 0.1,
        use_norm: bool = True
    ):
        super().__init__()
        
        inner_dim = dim_head * heads
        if query_dim % heads != 0 or inner_dim > query_dim:
            raise ValueError(f"query_dim ({query_dim}) must be divisible by heads ({heads}) and inner_dim ({inner_dim}) must not exceed query_dim")
        if cross_attention_dim % heads != 0 or inner_dim > cross_attention_dim:
            raise ValueError(f"cross_attention_dim ({cross_attention_dim}) must be divisible by heads ({heads}) and inner_dim ({inner_dim}) must not exceed cross_attention_dim")
        
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.norm = nn.LayerNorm(query_dim) if use_norm else nn.Identity()
        
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(cross_attention_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(cross_attention_dim, inner_dim, bias=False)
        
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
    
    @classmethod
    def from_config(
        cls: type["CrossAttention"], 
        config: CrossAttentionCfg,
        query_dim: int
    ) -> "CrossAttention":
        return cls(query_dim, **{f.name: getattr(config, f.name) for f in fields(config)})
    
    def forward(
        self,
        x: Float[Tensor, "batch seq_len query_dim"],
        context: Optional[Float[Tensor, "batch context_seq_len cross_attention_dim"]] = None,
        context_mask: Optional[Bool[Tensor, "batch context_seq_len"]] = None
    ) -> Float[Tensor, "batch seq_len query_dim"]:
        if context is None:
            return x  # Skip cross-attn if no conditioning (residual add)
        
        x = self.norm(x)
        
        h = self.heads
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        # Reshape for multi-head attention: [bs, h, seq, dim_head]
        q = q.view(q.shape[0], -1, h, self.to_q.out_features // h).transpose(1, 2)
        k = k.view(k.shape[0], -1, h, self.to_k.out_features // h).transpose(1, 2)
        v = v.view(v.shape[0], -1, h, self.to_v.out_features // h).transpose(1, 2)
        
        # Compute attention scores: [bs, h, q_seq, k_seq]
        sim = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        if context_mask is not None:
            # Broadcast mask to [bs, 1, 1, context_seq_len] and apply to keys dim
            attn_mask = context_mask.unsqueeze(1).unsqueeze(2)  # [bs, 1, 1, k_seq]
            sim = sim.masked_fill(~attn_mask, float('-inf'))  # ~ for bool inversion
        
        attn = sim.softmax(dim=-1)
        
        # Apply attention to values: [bs, h, q_seq, dim_head]
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        
        # Reshape and project: [bs, q_seq, query_dim]
        out = out.transpose(1, 2).contiguous().view(out.shape[0], -1, self.to_q.out_features)
        out = self.to_out(out)
        
        return out + x  # Residual connection