from model import GPT, GPTConfig
import torch

# lightweight GPT config
config = GPTConfig(
    block_size=256,
    vocab_size=50304,
    n_layer=6,
    n_head=8,
    n_embd=512,
    dropout=0.1,
    bias=True
)

# initialize model
model = GPT(config)

# forward pass with random tokens
x = torch.randint(0, config.vocab_size, (1, config.block_size))
logits, loss = model(x, targets=x)

print("Forward pass successful ✅")
print("Logits shape:", logits.shape)
print("Loss:", loss.item())

# simple text generation
start_tokens = torch.tensor([[1, 2, 3]])
generated = model.generate(start_tokens, max_new_tokens=20)
print("\nGenerated token IDs:")
print(generated.tolist())

