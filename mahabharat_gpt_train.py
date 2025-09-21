from model import GPT, GPTConfig
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# 1️⃣ GPT configuration (lightweight for low compute)
# ---------------------------
config = GPTConfig(
    block_size=128,   # context length
    vocab_size=1000,  # will be updated dynamically
    n_layer=4,
    n_head=4,
    n_embd=256,
    dropout=0.1,
    bias=True
)

# initialize model
model = GPT(config)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# ---------------------------
# 2️⃣ Load Mahabharata Hindi text
# ---------------------------
with open("mahabharata_hindi.txt", "r", encoding="utf-8") as f:
    text = f.read()

# ---------------------------
# 3️⃣ Character-level tokenizer
# ---------------------------
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# update model vocab size
model.config.vocab_size = len(chars)
model.lm_head = torch.nn.Linear(config.n_embd, len(chars), bias=False)
model.lm_head.weight = model.transformer.wte.weight  # weight tying

# ---------------------------
# 4️⃣ Batch generation function
# ---------------------------
def get_batch(batch_size=1, block_size=128):
    start_idx = torch.randint(0, len(data)-block_size-1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in start_idx])
    y = torch.stack([data[i+1:i+block_size+1] for i in start_idx])
    return x.to(device), y.to(device)

# ---------------------------
# 5️⃣ Optimizer
# ---------------------------
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# ---------------------------
# 6️⃣ Training loop
# ---------------------------
epochs = 200  # increase for better results
for epoch in range(epochs):
    x_batch, y_batch = get_batch()
    optimizer.zero_grad()
    logits, loss = model(x_batch, targets=y_batch)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# ---------------------------
# 7️⃣ Generate text
# ---------------------------
start_str = "धृतराष्ट्र"  # starting seed
start_tokens = torch.tensor([[stoi[c] for c in start_str]], device=device)

generated = model.generate(start_tokens, max_new_tokens=200, temperature=0.8)

# convert token IDs back to Hindi characters
gen_text = ''.join([itos[t.item()] for t in generated[0]])
print("\nGenerated Hindi text:\n", gen_text)
