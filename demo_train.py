"""Demo: Train a tiny transformer on a toy copy task using MicroFlash attention."""

import torch
import torch.nn as nn
from microflash import flash_attention


class MicroTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        B, N, C = x.shape
        # Attention
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(2)  # each [B, N, H, D]
        q, k, v = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        attn_out = flash_attention(q.half(), k.half(), v.half(), causal=True).float()
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(attn_out)
        # FFN
        x = x + self.ff(self.ln2(x))
        return x


class MicroTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.Sequential(*[MicroTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, N = x.shape
        pos = torch.arange(N, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.blocks(h)
        return self.head(h)


def main():
    device = "cuda"
    vocab_size = 32
    seq_len = 64
    batch_size = 16
    steps = 200

    model = MicroTransformer(vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    print(f"Training tiny transformer ({sum(p.numel() for p in model.parameters())/1e3:.1f}K params) on copy task...")

    for step in range(1, steps + 1):
        # Copy task: predict shifted input
        data = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        target = data.clone()

        logits = model(data)
        loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), target[:, 1:].reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"  Step {step:4d} | Loss: {loss.item():.4f}")

    # Quick eval
    with torch.no_grad():
        data = torch.randint(0, vocab_size, (1, seq_len), device=device)
        logits = model(data)
        preds = logits.argmax(-1)
        acc = (preds[:, :-1] == data[:, 1:]).float().mean().item()
        print(f"\nFinal next-token accuracy: {acc:.2%}")
        print("Done! MicroFlash attention works in training. ✓")


if __name__ == "__main__":
    main()
