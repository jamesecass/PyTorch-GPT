import torch
import os 
import sys
from model.transformer import GPT
from tokenizers import Tokenizer

if __name__ == "__main__":
    CHECKPOINT_PATH = "checkpoints\\gpt500_inference.pt"
    TOKENIZER_PATH = "checkpoints\\tokenizer.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPT(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])

    del checkpoint

    if device.type == "cuda":
        model = model.to(device, dtype=torch.float32)
    else:
        model = model.to(device)

    model.eval()

    print("Model loaded successfully!")
    print("Device:", device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    prompt = input("\nEnter prompt: ")

    sys.stdout.flush()
    os.system("cls" if os.name == "nt" else "clear")

    tokens = torch.tensor(tokenizer.encode(prompt).ids,dtype=torch.long,device=device).unsqueeze(0)
    print(prompt, end="", flush=True)

    generated = model.generate(
            tokens,
            temperature=0.7,
            top_k=50,
            max_new_tokens=300,
            eos_token=tokenizer.token_to_id("<EOS>"),
            tokenizer=tokenizer
        )
    print('\n')
