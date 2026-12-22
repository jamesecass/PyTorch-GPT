# Custom PyTorch GPT 135M parameters

A lightweight decoder-only transformer (GPT) implemented from scratch in PyTorch

## Project Structure

```text
my_gpt_project/
├── checkpoints/
│   ├── gpt135_inference.pt   # Trained model weights & config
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

## Example Output (FineWeb-Edu | CodeParrot Clean)

>***Enter prompt:
>Code a function in python which takes in a list of numbers and returns a list of all the even numbers in that list
>
>Assistant: 
>Here is a simple Python function to perform a function in Python:

>```python
>def find_even_numbers(numbers):
>    return [num for num in numbers if num % 2 == 0]
>```
