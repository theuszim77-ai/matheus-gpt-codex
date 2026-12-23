"""Generate Python code from Matheus GPT 6.3 Astra Opus."""
import sys

import torch

from model import Config, GPT

CKPT = "model/matheus-gpt-6.3-astra-opus.pt"
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = Config(**ckpt["config"])
model = GPT(cfg)
model.load_state_dict(ckpt["model"])
model.eval()

chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

prompt = sys.argv[1] if len(sys.argv) > 1 else "def "
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
ids = [stoi[c] for c in prompt if c in stoi]
x = torch.tensor([ids], dtype=torch.long)
out = model.generate(x, max_new_tokens=n, temperature=temp, top_k=40)
print(decode := "".join(itos[i] for i in out[0].tolist()))
