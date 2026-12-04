import torch.nn as nn
import torch.nn.functional as F
from .layers import Linear

class MultiHeadedAttention(nn.Module):
    def __init__(self,embedding_dim,num_heads,casual=True):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.casual = casual

        self.query = Linear(embedding_dim,embedding_dim)
        self.key = Linear(embedding_dim,embedding_dim)
        self.value = Linear(embedding_dim,embedding_dim)
        self.proj = Linear(embedding_dim,embedding_dim)

    def split_heads(self,x):
        B, T, D = x.shape
        x = x.reshape(B, T, self.num_heads, self.head_dim)
        return x.transpose(1,2)

    def combine_heads(self, x):
        B, H, T, D = x.shape
        return x.transpose(1, 2).reshape(B, T, H * D)

    def forward(self, x):
        Q = self.split_heads(self.query(x))
        K = self.split_heads(self.key(x))
        V = self.split_heads(self.value(x))

        context = F.scaled_dot_product_attention(Q, K, V,is_causal=self.casual,dropout_p=0.0)

        return self.proj(self.combine_heads(context))