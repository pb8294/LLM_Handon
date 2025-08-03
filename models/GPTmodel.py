import torch
import torch.nn as nn

from models.utils import LayerNorm
from models.transformer import Transformer

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.token_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.posit_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])

        self.trf_block = nn.Sequential(
            *[Transformer(cfg) for _ in range(cfg["n_layers"])]
        )

        self.layer_norm = LayerNorm(cfg["emb_dim"])
        self.output = nn.Linear(cfg["emb_dim"], cfg["vocab_size"])

    def forward(self, in_idx):
        b, t = in_idx.shape
        tok_embed = self.token_emb(in_idx)
        pos_embed = self.posit_emb(torch.arange(t, device=in_idx.device))
        x = tok_embed + pos_embed
        x = self.drop(x)
        x = self.trf_block(x)
        x = self.layer_norm(x)
        x = self.output(x)
        return x