# Custom PyTorch GPT 500M parameters

A lightweight decoder-only transformer (GPT) implemented in scratch in PyTorch

## Project Structure

```text
my_gpt_project/
├── checkpoints/
│   ├── gpt500_inference.pt   # Trained model weights & config
│   └── tokenizer.json        # Trained Hugging Face tokenizer
├── model/
│   ├── __init__.py
│   ├── layers.py             # Embeddings, Linear, LayerNorm, Positional Encodings
│   ├── attention.py          # Causal Multi-Headed Attention
│   └── transformer.py        # FeedForward, TransformerBlock, GPT
├── generate.py               # Interactive CLI text generation script
├── requirements.txt          # Python dependencies
└── README.md
```

**Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
