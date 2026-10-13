"""V-JEPA 2 as the RGB model: a frozen self-supervised video encoder plus a small trained probe.

V-JEPA 2 (Assran et al., 2025) is a ViT trained on unlabelled video to predict the features of
masked regions. Following the paper's own evaluation protocol the encoder stays frozen and only
an attentive probe (one cross-attention block and a linear layer) is trained on its tokens.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VJEPA2_NAME = "facebook/vjepa2-vitl-fpc64-256"
RESOLUTION = 256
# ImageNet statistics, as used by the V-JEPA 2 video processor
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def load_vjepa2_encoder(name=VJEPA2_NAME):
    from transformers import AutoModel
    return AutoModel.from_pretrained(name).encoder.eval()


@torch.no_grad()
def encode(encoder, frames, pool=4):
    """uint8 frames (B, T, H, W, 3) -> tokens (B, T/2 * pool * pool, D).

    The encoder returns one token per 2-frame x 16x16-pixel tubelet; they are averaged down to a
    `pool` x `pool` spatial grid per time step to keep the cached features small.
    """
    p = next(encoder.parameters())
    x = frames.to(p.device).permute(0, 1, 4, 2, 3).to(p.dtype) / 255.0
    x = (x - MEAN.to(x)) / STD.to(x)
    tokens = encoder(pixel_values_videos=x).last_hidden_state            # (B, t*h*w, D)
    b, _, dim = tokens.shape
    t, h, w = frames.shape[1] // 2, frames.shape[2] // 16, frames.shape[3] // 16
    tokens = tokens.view(b * t, h, w, dim).permute(0, 3, 1, 2).float()
    tokens = F.adaptive_avg_pool2d(tokens, pool)                         # (B*t, D, pool, pool)
    return tokens.flatten(2).transpose(1, 2).reshape(b, t * pool * pool, dim)


class AttentiveProbe(nn.Module):
    """A learned query cross-attends over the frozen tokens; a linear layer classifies the result.

    The attention is written out by hand: nn.MultiheadAttention with a single expanded query
    crashes on MPS ("buffer is not large enough").
    """

    def __init__(self, num_classes, dim=1024, heads=16, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.norm_in = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, tokens):
        x = self.norm_in(tokens.float())
        b, n, dim = x.shape
        h = self.heads
        q = self.q(self.query).view(1, h, 1, dim // h)
        k, v = self.kv(x).view(b, n, 2, h, dim // h).permute(2, 0, 3, 1, 4)      # each (B, h, N, d)
        attn = (q @ k.transpose(-2, -1)) * (dim // h) ** -0.5                   # (B, h, 1, N)
        attn = self.drop(attn.softmax(-1))
        pooled = self.proj((attn @ v).transpose(1, 2).reshape(b, dim))
        pooled = pooled + self.mlp(self.norm_mlp(pooled))
        return self.fc(self.norm_out(pooled))
