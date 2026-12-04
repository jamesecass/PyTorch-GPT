import torch
import torch.nn as nn
import torch.nn.functional as F

class EmbeddingLayer(nn.Module):
    def __init__(self,vocab_size,embedding_dim):
        super().__init__()

        self.embeddings = nn.Parameter(torch.randn(vocab_size,embedding_dim) * 0.02)

    def forward(self,inputs):
        return self.embeddings[inputs]

class Linear(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()

        self.weights = nn.Parameter(torch.randn(input_dim,output_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, inputs):
        return F.linear(inputs,self.weights.T,self.bias)

class LayerNorm(nn.Module):
    def __init__(self,embedding_dim,eps=1e-5):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(embedding_dim))
        self.beta = nn.Parameter(torch.zeros(embedding_dim))

        self.eps = eps

    def forward(self,inputs):
        return F.layer_norm(inputs,(self.gamma.numel(),),self.gamma,self.beta,self.eps)

class Positional_Encodings(nn.Module):
    def __init__(self,max_seq_len,embedding_dim):
        super().__init__()

        self.positional_encodings = nn.Parameter(torch.randn(max_seq_len,embedding_dim) * 0.02)

    def forward(self,x):
        T = x.shape[1]
        return x + self.positional_encodings[0:T,:] 