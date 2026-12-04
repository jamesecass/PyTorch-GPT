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
├── generate.py               # text generation script
├── requirements.txt          # Python dependencies
└── README.md
```

**Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Example Output (TinyStories)

> **Prompt:** *Once upon a time, a little robot*
>
> **Generated:** *Once upon a time, a little robot named Robby lived in a small house. Robby had a toy car that he loved very much. One day, Robby's toy car broke. Robby was very sad.Robby's friend, a little girl named Lily, saw Robby's broken toy car. Lily wanted to help Robby fix his toy car. They went to find some tools to fix Robby's toy car.Lily found a small screwdriver. She used the screwdriver to fix Robby's toy car. Robby was very happy to*
