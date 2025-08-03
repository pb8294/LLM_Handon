import torch
import torch.nn as nn
from torch.nn import functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, din, dout, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert dout % num_heads == 0, "output dimension must be divisible by number of heads"
        
        self.din, self.dout = din, dout
        self.num_heads = num_heads
        self.head_dim = self.dout // self.num_heads
        self.context_length = context_length
        
        self.K = nn.Linear(self.din, self.dout, bias=qkv_bias)
        self.Q = nn.Linear(self.din, self.dout, bias=qkv_bias)
        self.V = nn.Linear(self.din, self.dout, bias=qkv_bias)
        self.output = nn.Linear(self.dout, self.dout)
        self.dropout = nn.Dropout(dropout)
        
        self.register_buffer('mask', torch.triu(torch.ones(self.context_length, self.context_length), diagonal=1))
        
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        
        # Shape: (b, num_tokens, d_out)
        keys = self.K(x)
        queries = self.Q(x)
        values = self.V(x)
        
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_score = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attention_score.masked_fill_(mask_bool, -torch.inf)
        
        attention_weights = torch.softmax(
            attention_score / keys.shape[-1] ** 0.5, dim = -1
        )
        attention_weights = self.dropout(attention_weights)
        
        context_vector = (attention_weights @ values).transpose(1, 2)
        context_vector = context_vector.contiguous().view(b, num_tokens, self.dout)
        
        return context_vector
        
        