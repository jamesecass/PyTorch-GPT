import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import MultiHeadedAttention
from .layers import *

class FeedForward(nn.Module):
    def __init__(self,embedding_dim):
        super().__init__()
        self.linear1 = Linear(embedding_dim,embedding_dim * 4)
        self.activation = nn.ReLU()
        self.linear2 = Linear(embedding_dim* 4,embedding_dim)

    def forward(self,inputs):
        x = self.linear1.forward(inputs)
        x = self.activation.forward(x)
        x = self.linear2.forward(x)

        return x

class TransformerBlock(nn.Module):
    def __init__(self,embedding_dim,num_heads,ln_position='pre'):
        super().__init__()
        self.ln_position = ln_position

        self.attention = MultiHeadedAttention(embedding_dim,num_heads)

        self.layerNorm1 = LayerNorm(embedding_dim)
        self.layerNorm2 = LayerNorm(embedding_dim)

        self.ffn = FeedForward(embedding_dim)

    def forward(self,inputs):
        if self.ln_position == 'post':
            out = inputs + self.attention(inputs)
            out = self.layerNorm1(out)

            out = out + self.ffn(out)
            out = self.layerNorm2(out)

        else:
            out = inputs + self.attention(self.layerNorm1(inputs))
            out = out + self.ffn(self.layerNorm2(out))
        return out

class GPT(nn.Module):
    def __init__(self,vocab_size,blocks,num_heads,dim_model,ln_position='pre',max_seq_len=256):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.embedding_decoder = EmbeddingLayer(vocab_size,dim_model)
        self.positional_encodings = Positional_Encodings(max_seq_len,dim_model)
        self.decoder_block = nn.ModuleList([TransformerBlock(dim_model, num_heads, ln_position)for _ in range(blocks)])

        self.layernorm = LayerNorm(dim_model)

    def forward(self,x):
        out_d = self.embedding_decoder(x)
        out_d = self.positional_encodings(out_d)

        for decoder in self.decoder_block:
            out_d = decoder(out_d)

        out = self.layernorm(out_d)
        return F.linear(out,self.embedding_decoder.embeddings)

    @torch.no_grad()
    def generate(self, x, max_new_tokens,temperature=0.8, top_k=50,eos_token=None, tokenizer=None):
        for _ in range(max_new_tokens):
            context = x[:, -self.max_seq_len:]

            logits = self(context)
            logits = logits[:, -1, :] / temperature

            values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))

            logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))

            probabilities = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(probabilities, num_samples=1)

            x = torch.cat((x, next_token), dim=1)

            if eos_token is not None:
                if (next_token == eos_token).all():
                    break

            if tokenizer is not None:
                text = tokenizer.decode([next_token[0].item()])
                print(text, end="", flush=True) 
        return x