from torch import Tensor
from torch.nn import Sequential

from .res_block import ResBlock
from .upsample import Upsample
from .cross_attention import CrossAttention


class EmbedSequential(Sequential):
    """A sequential module that passes timestep embeddings to the children that
    support it as an extra input.

    Modified from
    https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/unet.py#L35
    """

    def forward(
        self, 
        x: Tensor, 
        t: Tensor,
        c_emb: Tensor | None = None,
        shape: tuple[int, int] | None = None,
        text_embeddings: Tensor | None = None,
        text_embeddings_mask: Tensor | None = None
    ) -> Tensor:
        for layer in self:
            if isinstance(layer, ResBlock):
                x = layer(x, t, c_emb)
            elif isinstance(layer, Upsample):
                x = layer(x, shape)
            #rishi    
            elif isinstance(layer, CrossAttention):
                b, c, h, w = x.shape
                x_flat = x.view(b, c, h * w).transpose(1, 2)
                x_attended = layer(x_flat, text_embeddings, text_embeddings_mask)
                x = x_attended.transpose(1, 2).view(b, c, h, w)
            else:
                x = layer(x)
        return x
