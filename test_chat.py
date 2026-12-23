"""Quick local test of chat and code generation with the saved model."""
import torch

from model import Config, GPT

ckpt = torch.load("model/matheus-gpt-6.3-astra-opus.pt", map_location="cpu", weights_only=False)
cfg = Config(**ckpt["config"])
model = GPT(cfg)
model.load_state_dict(ckpt["model"])
model.eval()
chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
nl = stoi["\n"]

def ask(q, temp=0.4, n=80):
    prompt = f"Usuário: {q}\nMatheus:" if "Usuário:" not in q else q
    ids = [stoi[c] for c in prompt if c in stoi][-128:]
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=n, temperature=temp, top_k=40, stop_ids={nl})
    return "".join(itos[i] for i in out[0].tolist()[len(ids):])

print("eval step", ckpt["step"], "val_loss", round(ckpt["val_loss"], 4))
for q in ["oi", "tudo bem?", "olá", "qual é a capital do Brasil?", "o que é uma lista?",
          "quanto é 2 + 2?", "quanto é 7 vezes 8?", "obrigado", "quem é você?",
          "o que é python?", "como criar uma lista em python?", "qual é a previsão do tempo?"]:
    print(f"Q: {q}\n   -> {ask(q)}")

print("CODE:")
print(ask("def ", temp=0.7, n=80))
