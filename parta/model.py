import math
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_softmax(tensor, dim):
    max_val = tensor.max(dim=dim, keepdim=True).values
    exp_tensor = torch.exp(tensor - max_val)
    return exp_tensor / exp_tensor.sum(dim=dim, keepdim=True)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len=2048, attn_mode="standard", tau=1.0, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.attn_mode = attn_mode
        self.tau = tau
        self.scale = 1.0 / math.sqrt(self.d_head)
        assert d_model % n_heads == 0

        self.WQ = nn.Linear(d_model, d_model, bias=False)
        self.WK = nn.Linear(d_model, d_model, bias=False)
        self.WV = nn.Linear(d_model, d_model, bias=False)
        self.WO = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Pre-compute causal mask ONCE here, NOT in forward
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer('causal_mask', causal_mask)

    def forward(self, x, attention_mask=None):
        B, T, _ = x.shape

        q_prime = self.WQ(x)
        k_prime = self.WK(x)
        v_prime = self.WV(x)

        Q = q_prime.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = k_prime.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = v_prime.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        S = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        if self.attn_mode in ("tanh_clipped", "tanh-clipped"):
            S = self.tau * torch.tanh(S)

        S = S.masked_fill(self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), float('-inf'))

        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            S = S.masked_fill(pad_mask, float('-inf'))

        attn_weights = safe_softmax(S, dim=-1)
        attn_weights = attn_weights.masked_fill(torch.isnan(attn_weights), 0.0)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.resid_dropout(self.WO(out))


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.0, use_swiglu=False):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.use_swiglu = use_swiglu
        if use_swiglu:
            self.gate_proj = nn.Linear(d_model, d_ff)
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.use_swiglu:
            return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
        return self.dropout(self.down_proj(F.gelu(self.up_proj(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, max_seq_len=2048,
                 attn_mode='standard', tau=1.0, dropout=0.0, use_swiglu=False):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, max_seq_len, attn_mode, tau, dropout)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout, use_swiglu)

    def forward(self, x, attention_mask=None):
        z1 = x + self.attention(self.ln1(x), attention_mask)
        # Implementing feed-forward logic with batching
        z2 = z1 + self.ff(self.ln2(z1))
        return z2


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=2048):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class LanguageModel(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        vocab_size = config['vocab_size']
        d_model = config['d_model']
        n_heads = config['n_heads']
        n_layers = config['n_layers']
        max_seq_len = config.get('max_seq_len', 2048)
        d_ff = config.get('d_ff', 4 * d_model)
        attn_mode = config.get('mode', 'standard')
        tau = config.get('tau', 1.0)
        dropout = config.get('dropout', 0.0)
        use_swiglu = config.get('use_swiglu', False)

        self.d_model = d_model

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        self.emb_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_seq_len, attn_mode, tau, dropout, use_swiglu)
            for _ in range(n_layers)
        ])

        self.final_ln = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying done in train_model.py, NOT here (so Part A set_weights works)

    def set_weights(self, weights: Dict[str, Any]):
        """For Part A: load TA weight dictionary."""
        with torch.no_grad():
            self.token_embedding.weight.copy_(weights["W_vocab"].T)
            self.lm_head.weight.copy_(weights["W_devocab"].T)
            self.final_ln.gamma.copy_(weights["gamma_final"])
            self.final_ln.beta.copy_(weights["beta_final"])

            for l, layer in enumerate(self.layers):
                li = l + 1
                layer.ln1.gamma.copy_(weights[f"gamma_{li}_1"])
                layer.ln1.beta.copy_(weights[f"beta_{li}_1"])
                layer.ln2.gamma.copy_(weights[f"gamma_{li}_2"])
                layer.ln2.beta.copy_(weights[f"beta_{li}_2"])

                layer.ff.up_proj.weight.copy_(weights[f"W_{li}_up"].T)
                layer.ff.up_proj.bias.copy_(weights[f"b_{li}_up"])
                layer.ff.down_proj.weight.copy_(weights[f"W_{li}_down"].T)
                layer.ff.down_proj.bias.copy_(weights[f"b_{li}_down"])

                layer.attention.WO.weight.copy_(weights[f"W_{li}_O"].T)

                n_heads = self.config['n_heads']
                WQ_heads = []
                WK_heads = []
                WV_heads = []
                for h in range(1, n_heads + 1):
                    WQ_heads.append(weights[f"W_{li}_Q_{h}"])
                    WK_heads.append(weights[f"W_{li}_K_{h}"])
                    WV_heads.append(weights[f"W_{li}_V_{h}"])

                layer.attention.WQ.weight.copy_(torch.cat(WQ_heads, dim=0).T)
                layer.attention.WK.weight.copy_(torch.cat(WK_heads, dim=0).T)
                layer.attention.WV.weight.copy_(torch.cat(WV_heads, dim=0).T)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(input_ids)
        x = self.positional_encoding(x)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, attention_mask)
        x = self.final_ln(x)
        logits = self.lm_head(x)
        return logits


def load_model(config: Dict[str, Any], weights: Dict[str, Any]):
    model = LanguageModel(config)
    model.set_weights(weights)
    return model


def collate_fn(batch: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
    PAD_ID = 0
    input_ids_list = batch["input_ids"]
    attention_mask_list = batch["attention_mask"]
    max_len = max(t.size(0) for t in input_ids_list)
    padded_input_ids = []
    padded_attention_masks = []
    for ids, mask in zip(input_ids_list, attention_mask_list):
        pad_len = max_len - ids.size(0)
        padded_ids = F.pad(ids, (0, pad_len), value=PAD_ID)
        padded_mask = F.pad(mask, (0, pad_len), value=0)
        padded_input_ids.append(padded_ids)
        padded_attention_masks.append(padded_mask)
    return {
        "input_ids": torch.stack(padded_input_ids),
        "attention_mask": torch.stack(padded_attention_masks),
    }