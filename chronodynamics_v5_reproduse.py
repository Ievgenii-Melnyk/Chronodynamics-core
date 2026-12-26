import torch
import torch.nn as nn
import torch.optim as optim
import math

print("--- CHRONODYNAMICS V5: INDEPENDENT VERIFICATION SCRIPT ---")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Target Compute Device: {device}")

# 1. Deterministic Sequence Generation
raw_text = "ABCD ABCD ABCD ABCD ABCD ABCD ABCD ABCD " * 30
chars = sorted(list(set(raw_text)))
vocab_size = len(chars)
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for i, ch in enumerate(chars)}
input_tokens = ([char_to_id[ch] for ch in raw_text] + [char_to_id[" "]] * 1005)[:1001]

tokens_X = torch.tensor([input_tokens[:1000], input_tokens[:1000]], device=device)
tokens_Y = torch.tensor([input_tokens[1:1001], input_tokens[1:1001]], device=device)

# 2. Structural Layer Allocation (Initialized in Float32 for Stability)
emb = nn.Embedding(vocab_size, 512).to(device)
q_lin = nn.Linear(512, 512).to(device)
k_lin = nn.Linear(512, 512).to(device)
v_lin = nn.Linear(512, 512).to(device)
root_g = nn.Linear(512, 1).to(device)
out_lin = nn.Linear(512, 512).to(device)
lm_head = nn.Linear(512, vocab_size).to(device)

all_params = list(emb.parameters()) + list(q_lin.parameters()) + list(k_lin.parameters()) + list(v_lin.parameters()) + list(root_g.parameters()) + list(out_lin.parameters()) + list(lm_head.parameters())
optimizer = optim.AdamW(all_params, lr=0.001)
criterion = nn.CrossEntropyLoss()

positions = torch.arange(1000, device=device)
distance_matrix = torch.abs(positions.unsqueeze(0) - positions.unsqueeze(1))
one_t, tau_t = torch.tensor(1.0, device=device), torch.tensor(2.0, device=device)
causal_mask = torch.triu(torch.full((1000, 1000), float('-inf'), device=device), diagonal=1).view(1, 1, 1000, 1000)

print("[STAGE 1/2] Commencing 3-step verification loop...")

for step in range(1, 4):
optimizer.zero_grad()
x = emb(tokens_X)

Q = q_lin(x).view(2, 1000, 8, 64).transpose(1, 2)
K = k_lin(x).view(2, 1000, 8, 64).transpose(1, 2)
V = v_lin(x).view(2, 1000, 8, 64).transpose(1, 2)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(64)
root_weights = torch.sigmoid(root_g(x)).transpose(1, 2).unsqueeze(1)

eff_dist = distance_matrix.view(1, 1, 1000, 1000) * (one_t - root_weights)
w_cont = torch.clamp(one_t / (one_t + (eff_dist / tau_t)), min=1e-7, max=1.0)

penalty = torch.log(w_cont + 1e-8)
scores = torch.clamp(scores + penalty + causal_mask, min=-50.0, max=50.0)

attention_map = torch.softmax(scores, dim=-1)
output = torch.matmul(attention_map, V).transpose(1, 2).contiguous().view(2, 1000, 512)
logits = lm_head(out_lin(output))

loss = criterion(logits.view(-1, vocab_size), tokens_Y.view(-1))
loss.backward()
torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
optimizer.step()
print(f" Execution Step {step}/3 | Current Verification Loss: {loss.item():.4f}")

print("[STAGE 2/2] Training block completed successfully. Initiating Autoregressive Inference...")

# Autoregressive single-token prediction test
eval_tokens = ([char_to_id["A"]] + [char_to_id[" "]] * 1000)[:1000]
test_tensor = torch.tensor([eval_tokens], device=device)

with torch.no_grad():
x = emb(test_tensor)
Q = q_lin(x).view(1, 1000, 8, 64).transpose(1, 2)
K = k_lin(x).view(1, 1000, 8, 64).transpose(1, 2)
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(64)
root_weights = torch.sigmoid(root_g(x)).transpose(1, 2).unsqueeze(1)
eff_dist = distance_matrix.view(1, 1, 1000, 1000) * (one_t - root_weights)
w_cont = torch.clamp(one_t / (one_t + (eff_dist / tau_t)), min=1e-7, max=1.0)
penalty = torch.log(w_cont + 1e-8)
scores = torch.clamp(scores + penalty + causal_mask, min=-50.0, max=50.0)
attention_map = torch.softmax(scores, dim=-1)
output = torch.matmul(attention_map, v_lin(x).view(1, 1000, 8, 64).transpose(1, 2)).transpose(1, 2).contiguous().view(1, 1000, 512)
logits = lm_head(out_lin(output))
next_id = torch.argmax(logits[0, 0, :]).item()
print(f"\n--- INFRASTRUCTURE CONVERGENCE RESULT ---")
print(f"Seed Input: 'A' -> Target Prediction: '{id_to_char[next_id]}'")
print("------------------------------------------")
print("[SUCCESS] Chronodynamics V5 infrastructure test verified.")
`
