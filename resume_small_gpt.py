from model import GPT, GPTConfig
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# GPT configuration
# ---------------------------
config = GPTConfig(
    block_size=128,  # shorter context since resume is small
    vocab_size=50304,  # GPT-2 vocab
    n_layer=4,        # enough capacity for small text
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
# Prepare dataset
# ---------------------------
with open("resume.txt", "r", encoding="utf-8") as f:
    text = f.read()

# character-level tokenizer (simple for small text)
chars = sorted(list(set(text)))
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# function to get batches
def get_batch(batch_size=1, block_size=128):
    start_idx = torch.randint(0, len(data)-block_size-1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in start_idx])
    y = torch.stack([data[i+1:i+block_size+1] for i in start_idx])
    return x.to(device), y.to(device)

# ---------------------------
# Optimizer
# ---------------------------
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# ---------------------------
# Training loop
# ---------------------------
epochs = 100
for epoch in range(epochs):
    x_batch, y_batch = get_batch()
    optimizer.zero_grad()
    logits, loss = model(x_batch, targets=y_batch)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# ---------------------------
# Generate text
# ---------------------------
# start with "Himanshu"
start_tokens = torch.tensor([[stoi[c] for c in "Himanshu"]], device=device)
generated = model.generate(start_tokens, max_new_tokens=100, temperature=0.8)

# convert token IDs back to characters
gen_text = ''.join([itos[t.item()] for t in generated[0]])
print("\nGenerated text:\n", gen_text)
