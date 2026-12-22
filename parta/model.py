import math

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

def safe_softmax(tensor,dim):
    max_val=tensor.max(dim=dim,keepdim=True).values
    exp_tensor=torch.exp(tensor-max_val)
    return exp_tensor / exp_tensor.sum(dim=dim, keepdim=True)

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
    def __init__(self,d_model,n_heads,attn_mode="standard",tau=1.0,dropout=0.0):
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
        self.attn_dropout = nn.Dropout(dropout)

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

        # Kept as a local variable so it is not saved in checkpoints
        S = S.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        if attention_mask is not None:
            pad_mask=(attention_mask == 0).unsqueeze(1).unsqueeze(2)
            S=S.masked_fill_(pad_mask,float("-inf"))

        attn_weights=safe_softmax(S,dim=-1)

        attn_weights=attn_weights.masked_fill(torch.isnan(attn_weights),0.0)

        attn_weights=self.attn_dropout(attn_weights)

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
    def __init__(self, d_model, n_heads, d_ff=None, attn_mode='standard', tau=1.0, dropout=0.0):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, attn_mode, tau, dropout)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        # Sub-layer 1: Attention with residual connection
        z1 = x + self.resid_dropout(self.attention(self.ln1(x), attention_mask))

        # Implementing feed-forward logic with batching
        z2 = z1 + self.resid_dropout(self.ff(self.ln2(z1)))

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
        vocab_size = config['vocab_size']
        d_model = config['d_model']
        n_heads = config['n_heads']
        n_layers = config['n_layers']
        max_seq_len = config.get('max_seq_len', 2048)
        d_ff = config.get('d_ff', 4 * d_model)
        attn_mode = config.get('mode', 'standard')
        tau = config.get('tau', 1.0)
        dropout = config.get('dropout', 0.0)

        self.d_model = d_model

        # Token embedding: integer ID -> dense vector
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        self.embedding_dropout = nn.Dropout(dropout)

        # Stack of transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, attn_mode, tau, dropout)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.final_ln = LayerNorm(d_model)

        # Output head: d_model -> vocab_size
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def set_weights(self, weights: Dict[str, Any]):
            """
            Manually assign weights from the TA's dictionary to the PyTorch parameters.
            """

            with torch.no_grad():


                # W_vocab is (vocab_size, d_model), which matches nn.Embedding exactly.
                self.token_embedding.weight.copy_(weights["W_vocab"].T)

                # W_devocab is (d_model, vocab_size) but nn.Linear wants (vocab_size, d_model). We transpose (.T).
                self.lm_head.weight.copy_(weights["W_devocab"].T)

                # Final Layer Norm
                self.final_ln.gamma.copy_(weights["gamma_final"])
                self.final_ln.beta.copy_(weights["beta_final"])


                for l, layer in enumerate(self.layers):
                    layer_idx = l + 1

                    # --- Layer Norms ---
                    layer.ln1.gamma.copy_(weights[f"gamma_{layer_idx}_1"])
                    layer.ln1.beta.copy_(weights[f"beta_{layer_idx}_1"])
                    layer.ln2.gamma.copy_(weights[f"gamma_{layer_idx}_2"])
                    layer.ln2.beta.copy_(weights[f"beta_{layer_idx}_2"])

                    # --- Feed Forward Network ---
                    # PyTorch nn.Linear expects (out_features, in_features), so we transpose the TA's weights
                    layer.ff.up_proj.weight.copy_(weights[f"W_{layer_idx}_up"].T)
                    layer.ff.up_proj.bias.copy_(weights[f"b_{layer_idx}_up"])
                    layer.ff.down_proj.weight.copy_(weights[f"W_{layer_idx}_down"].T)
                    layer.ff.down_proj.bias.copy_(weights[f"b_{layer_idx}_down"])

                    # --- Multi-Head Attention ---

                    layer.attention.WO.weight.copy_(weights[f"W_{layer_idx}_O"].T)


                    n_heads = self.config['n_heads']
                    WQ_heads = []
                    WK_heads = []
                    WV_heads = []

                    for h in range(1, n_heads + 1):
                        WQ_heads.append(weights[f"W_{layer_idx}_Q_{h}"])
                        WK_heads.append(weights[f"W_{layer_idx}_K_{h}"])
                        WV_heads.append(weights[f"W_{layer_idx}_V_{h}"])

                    # Concatenate vertically (dim=0) because weights are (d_head, d_model)
                    WQ_concat = torch.cat(WQ_heads, dim=0)
                    WK_concat = torch.cat(WK_heads, dim=0)
                    WV_concat = torch.cat(WV_heads, dim=0)

                    layer.attention.WQ.weight.copy_(WQ_concat.T)
                    layer.attention.WK.weight.copy_(WK_concat.T)
                    layer.attention.WV.weight.copy_(WV_concat.T)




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

        x = self.token_embedding(input_ids)

        x = self.embedding_dropout(self.positional_encoding(x))

        for layer in self.layers:
            x = layer(x, attention_mask)

        x = self.final_ln(x)

        logits = self.lm_head(x)

        return logits
        # raise NotImplementedError("Implement forward as described in assignment document")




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
    input_ids_list = batch["input_ids"]
    attention_mask_list = batch["attention_mask"]

    # Find the longest sequence in this batch
    max_len = max(t.size(0) for t in input_ids_list)

    padded_input_ids = []
    padded_attention_masks = []

    for ids, mask in zip(input_ids_list, attention_mask_list):
        pad_len = max_len - ids.size(0)

        # Pad on the right side
        padded_ids = F.pad(ids, (0, pad_len), value=PAD_ID)
        padded_mask = F.pad(mask, (0, pad_len), value=0)

        padded_input_ids.append(padded_ids)
        padded_attention_masks.append(padded_mask)

    return {
        "input_ids": torch.stack(padded_input_ids),
        "attention_mask": torch.stack(padded_attention_masks),
    }
    # raise NotImplementedError("Implement collate_fn as described in assignment document")