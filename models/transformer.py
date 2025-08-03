import torch
import torch.nn as nn
from models.attention import MultiHeadAttention
from models.linear import FeedForward
from models.utils import *

class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = MultiHeadAttention(
            din = cfg["emb_dim"],
            dout = cfg["emb_dim"],
            context_length= cfg["context_length"],
            dropout = cfg["drop_rate"],
            num_heads= cfg["n_heads"],
            qkv_bias= cfg["qkv_bias"]
        )
        
        self.feedforward = FeedForward(cfg)
        self.ln1 = LayerNorm(cfg["emb_dim"])
        self.ln2 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])
        
    def forward(self, x):
        shortcut = x
        x = self.ln1(x)
        x = self.attention(x)
        x = self.drop(x)
        x = x + shortcut
        
        shortcut = x
        x = self.ln2(x)
        x = self.feedforward(x)
        x = self.drop(x)
        x = shortcut + x
        return x