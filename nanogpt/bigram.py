import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path
from datetime import datetime

BATCH_SIZE = 64
BLOCK_SIZE = 256
N_EMBD = 384
N_LAYER = 6
N_HEADS = 6

MAX_ITERS = 5000
LEARNING_RATE = 3e-4
DROPOUT = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EVAL_INTERVAL = 500
EVAL_ITERS = 200

START_TIME = datetime.now()

torch.manual_seed(1337)

# Read the dataset
cdir = Path.cwd()
filedir = cdir.joinpath("nanogpt", "tinyshakespeare.txt")
text = open(filedir, "r", encoding="utf-8").read()
# Extract all different chars
chars = sorted(list(set(text)))
vocab_size = len(chars)
# Create char mapping. define encode / decode
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE, ))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B,T,C = x.shape
        q = self.query(x)
        k = self.query(x)
        wei = q @ k.transpose(-1, -2) *C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf")) #type:ignore
        wei = F.softmax(wei, -1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList((Head(head_size) for _ in range(num_heads)))
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        out = self.net(x)
        return out

class Block(nn.Module):

    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# Very simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, n_head=N_HEADS) for _ in range(N_LAYER)]
        )
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
        
    def forward(self, idx, targets=None):
        B,T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(idx)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x) #type:ignore
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel()
m = model.to(DEVICE)

# Create a PyTorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

timestamps = [datetime.now()]

for iter in range(MAX_ITERS):

    if iter % EVAL_INTERVAL == 0:
        t = datetime.now()
        rtm, rts = divmod((t - timestamps[0]).total_seconds(), 60)
        itm, its = divmod((t - timestamps[-1]).total_seconds(), 60)
        timestamps.append(t)
        est_losses = estimate_loss()
        print(f"After {iter} iterations: Train loss: {est_losses["train"]:.4f} Val loss: {est_losses["val"]:.4f}")
        print(f"Current Runtime: {rtm}min {rts}s   Current Iteration: {itm}min {its}s")

    xb, yb = get_batch("train")

    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)

print(decode(m.generate(context, max_new_tokens=300)[0].tolist()))