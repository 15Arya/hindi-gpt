import math

import torch
import torch.nn as nn
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

def safe_softmax(tensor,dim):
    max_val=tensor.max(dim=dim,keepdim=True).values
    exp_tensor=torch.exp(tensor-max_val)
    return exp_tensor/tensor.sum(dim=dim,keepdim=True)

# Component -1 Layer Normalization

class LayerNorm(nn.Module):
    def __init__(self,d_model,eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps=eps

    def forward(self,x):
        mean=x.mean(dim=-1,keepdim=True)
        std=x.std(dim=-1,keepdim=True,unbiased=False)
        return self.gamma * (x-mean)/(std+self.eps)+self.beta

# Multi-Head Self-Attention with Causal + Padding Masking

class CausalSelfAttention(nn.Module):
    def __init__(self,d_model,n_heads,attn_mode="standard",tau=1.0):
        super().__init__()
        self.d_model=d_model
        self.n_heads=n_heads
        self.d_head=d_model//n_heads
        self.attn_mode=attn_mode
        self.tau=tau
        assert d_model % n_heads == 0

        self.WQ = nn.Linear(d_model,d_model,bias=False)
        self.WK = nn.Linear(d_model,d_model,bias=False)
        self.WV = nn.Linear(d_model,d_model,bias=False)
        self.WO = nn.Linear(d_model,d_model,bias=False)

    def forward(self,x,attention_mask=None):

        B ,T ,_ = x.shape

        q_prime=self.WQ(x)
        k_prime=self.WK(x)
        v_prime=self.WV(x)

        Q=q_prime.view(B, T,self.n_heads,self.d_head).transpose(1, 2)
        K=k_prime.view(B, T,self.n_heads,self.d_head).transpose(1, 2)
        V=v_prime.view(B, T,self.n_heads,self.d_head).transpose(1, 2)

        S= torch.matmul(Q,K.transpose(-2,-1))/ math.sqrt(self.d_head)


        if self.attn_mode in ("tanh_clipped", "tanh-clipped"):
            S=self.tau * torch.tanh(S)

        causal_mask = torch.triu(
            torch.ones(T,T,device=x.device,dtype=torch.bool) ,diagonal=1
        )

        S=S.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0),float("-inf"))

        if attention_mask is not None:
            pad_mask=(attention_mask == 0).unsqueeze(1).unsqueeze(2)
            S=S.masked_fill_(pad_mask,float("-inf"))

        attn_weights=safe_softmax(S,dim=-1)

        attn_weights=attn_weights.masked_fill(torch.isnan(attn_weights),0.0)

        out=torch.matmul(attn_weights,V)

        out=out.transpose(1,2).contiguous().view(B,T,self.d_model)

        return self.WO(out)


# COMPONENT 3: Feed-Forward Network

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))

# COMPONENT 4: Single Transformer Block  (Pre-LN architecture)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, attn_mode='standard', tau=1.0):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, attn_mode, tau)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff)

    def forward(self, x, attention_mask=None):
        # Sub-layer 1: Attention with residual connection
        z1 = x + self.attention(self.ln1(x), attention_mask)

        # Implementing feed-forward logic with batching
        z2 = z1 + self.ff(self.ln2(z1))

        return z2

# COMPONENT 5: Sinusoidal Positional Encoding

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
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_seq_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]



class LanguageModel(nn.Module):
    """
    This is a stub class for the assignment.
    Feel free to change the function signatures (including that of __init__, forward) as you need them.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Build the LanguageModel based on the config.
        """
        self.config = config
        super().__init__()

    def set_weights(self, weights: Dict[str, Any]):
            """
            Manually assign weights from the TA's dictionary to the PyTorch parameters.
            """

            raise NotImplementedError("Implement set_weights as described in assignment document")


    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Implement the forward pass of the model. The output should be a tensor of shape (T, |Vocab|).

        Parameters:
            - input_ids: A tensor of shape (batch_size, sequence_len) containing token IDs.
            - attention_mask: A tensor of shape (batch_size, sequence_len) containing 1s for valid tokens and 0s for padding.

        Returns:
            - A tensor of shape (batch_size, sequence_len, vocab_size) containing the logits for each token in the vocabulary.
            Logits are the raw, unnormalized scores output by the model, which can be converted to probabilities using a softmax function.
        """
        raise NotImplementedError("Implement forward as described in assignment document")



def load_model(config: Dict[str, Any], weights: Dict[str, Any]):
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function inputs config and weights and outputs a nn.Module derived object.
    """

    model = LanguageModel(config)
    model.set_weights(weights)

    return model


def collate_fn(batch: Dict[str, List[torch.tensor]]) -> Dict[str, torch.Tensor]:
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function takes in a batch of data and outputs a dictionary of tensors ready to be fed into the model.
    """
    PAD_ID = 0  # Assume 0 is the padding token ID
    raise NotImplementedError("Implement collate_fn as described in assignment document")
