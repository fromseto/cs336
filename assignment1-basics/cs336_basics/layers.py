from einops import einsum, rearrange

import torch.nn as nn
import torch


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        self.std = (2/(in_features + out_features))**0.5
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(
                torch.empty((out_features, in_features), device=device, dtype=dtype),
                mean=0.0,
                std=self.std,
                a=-3.0 * self.std,
                b=3.0 * self.std,
            )
        )

    
    def forward(self, x: torch.tensor) -> torch.tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(
                torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype),
                mean=0.0,
                std=1.0,
                a=-3.0,
                b=3.0,
            )
        )
    
    def forward(self, x: torch.tensor) -> torch.tensor:
        return self.weight[x]

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
    
    def forward(self, x: torch.tensor) -> torch.tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        result = x / (torch.sum(x**2, dim=-1, keepdim=True) / self.d_model + self.eps)**0.5 * self.weight
        return result.to(in_dtype)

def silu(in_features: torch.tensor):
    return in_features * torch.sigmoid(in_features)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
    
    def forward(self, x: torch.tensor) -> torch.tensor:
        silu_out= silu(self.w1(x))
        linear_out = self.w3(x)
        tmp= einsum(silu_out, linear_out, "... d_ff, ... d_ff -> ... d_ff")
        return self.w2(tmp)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        
        dim_indices = torch.arange(0, d_k, 2)
        inv_freq = 1.0 / self.theta**(dim_indices / self.d_k)
        positions = torch.arange(max_seq_len)
        angle = einsum(positions, inv_freq, "seq_len, d_k_half -> seq_len d_k_half")
        self.register_buffer("cos_cache", torch.cos(angle), persistent=False)
        self.register_buffer("sin_cache", torch.sin(angle), persistent=False)
    
    def forward(self, x: torch.tensor, token_positions: torch.tensor) -> torch.tensor:
        if token_positions is None:
            token_positions = torch.arange(x.shape[-2], device=self.device)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rot = torch.stack((-x_odd, x_even), dim=-1)
        x_rot = x_rot.flatten(-2)
        
        cos_sliced = self.cos_cache[token_positions]
        sin_sliced = self.sin_cache[token_positions]
        cos = cos_sliced.repeat_interleave(2, dim=-1)
        sin = sin_sliced.repeat_interleave(2, dim=-1)
        
        return x * cos + x_rot * sin

def softmax(x: torch.tensor, dim: int = -1):
    max_c = torch.max(x, dim=dim, keepdim=True)[0]
    x = x - max_c
    exps = torch.exp(x)
    return exps / torch.sum(exps, dim=dim, keepdim=True)


def scaled_dot_product_attention(Q: torch.tensor, K: torch.tensor, V: torch.tensor, mask: torch.tensor = None):
    raw_scores = einsum(Q, K, " ... queries d_k, ... keys d_k -> ... queries keys") / Q.shape[-1]**0.5
    if mask is not None:
        raw_scores = torch.where(mask == 0, float("-inf"), raw_scores)
    scores = softmax(raw_scores)
    return einsum(scores, V, "... queries keys, ... keys d_v -> ... queries d_v")

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope_theta: float| None = None, max_seq_len: int| None = None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.rope_theta = rope_theta
        self.d_k = self.d_model // self.num_heads
        self.d_v = self.d_k
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        if rope_theta is not None:
            self.rope = RotaryPositionalEmbedding(rope_theta, self.d_k, max_seq_len, device=device)

    def forward(self, x: torch.tensor, token_positions: torch.tensor = None):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = rearrange(q, " ... sequence_length (h d) -> ... h sequence_length d", h=self.num_heads, d=self.d_k)
        k = rearrange(k, " ... sequence_length (h d) -> ... h sequence_length d", h=self.num_heads, d=self.d_k)
        v = rearrange(v, " ... sequence_length (h d) -> ... h sequence_length d", h=self.num_heads, d=self.d_v)

        sequence_length = x.shape[-2]
        if self.rope_theta:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1)
        mask = ~mask
        out = scaled_dot_product_attention(q, k, v, mask)
        out = rearrange(out, "... h sequence_length d -> ... sequence_length (h d)")
        return self.output_proj(out)
