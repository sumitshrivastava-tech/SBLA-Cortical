"""
SBLA-Cortical (v0.9) — Publication-Grade Held-Out Validation Benchmark
Dataset: TinyShakespeare (90% Train / 10% Held-Out Validation, GPT-2 BPE V=50,257)
Arms:
  1. SBLA-Cortical-v0.9 (18.93M params, 10.48 MB deployed RAM, 72 KB O(1) state)
  2. Standard Dense Transformer (29.94M params, Paper Baseline)
  3. Weight-Tied Dense Transformer (17.07M params, Parameter-Matched Strong Baseline)
Protocol: 500 Steps, 3 Random Seeds (42, 1337, 2026), Identical AdamW + Cosine Schedule
"""

import json
import math
import os
import time
import statistics
import urllib.request
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from modeling_sbla_cortical import SBLACorticalLMV9, CorticalEnglishTokenizer


class DenseTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class DenseTransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 256, n_heads: int = 8, n_layers: int = 4, tie_weights: bool = False):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(4096, d_model)
        self.blocks = nn.ModuleList([DenseTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.lm_head(self.norm(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss


def load_tinyshakespeare_tokens(tokenizer: CorticalEnglishTokenizer) -> torch.Tensor:
    filepath = "tinyshakespeare.txt"
    if not os.path.exists(filepath):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str, generator: torch.Generator):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate_heldout(model, val_data: torch.Tensor, batch_size: int, seq_len: int, device: str, is_sbla: bool, eval_batches: int = 20):
    model.eval()
    eval_gen = torch.Generator().manual_seed(999)
    total_ce = 0.0
    spikes, routes = [], []
    for _ in range(eval_batches):
        x, y = get_batch(val_data, batch_size, seq_len, device, eval_gen)
        if is_sbla:
            logits, _, _, stats = model(x, targets=None)
            spikes.append(stats["ternary_spike_firing_rate"])
            routes.append(stats["avg_routed_token_fraction"])
        else:
            logits, _ = model(x, targets=None)
        total_ce += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
    return (
        total_ce / eval_batches,
        statistics.mean(spikes) if spikes else 1.0,
        statistics.mean(routes) if routes else 1.0,
    )


def run_arm(arm_key: str, train_data: torch.Tensor, val_data: torch.Tensor, seed: int, steps: int, batch_size: int, seq_len: int, lr: float, device: str):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    is_sbla = (arm_key == "sbla_v09")
    if is_sbla:
        model = SBLACorticalLMV9(vocab_size=50257, d_sensory=64, d_model=256, n_layers=4).to(device)
    elif arm_key == "dense_untied":
        model = DenseTransformerLM(vocab_size=50257, d_model=256, n_heads=8, n_layers=4, tie_weights=False).to(device)
    else:
        model = DenseTransformerLM(vocab_size=50257, d_model=256, n_heads=8, n_layers=4, tie_weights=True).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)
    train_gen = torch.Generator().manual_seed(seed)

    history = {"steps": [], "val_ce": [], "spikes": [], "routed": []}
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_data, batch_size, seq_len, device, train_gen)
        optimizer.zero_grad()

        if is_sbla:
            _, loss, _, _ = model(x, targets=y)
        else:
            _, loss = model(x, targets=y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 50 == 0 or step == steps:
            val_ce, spk, rt = evaluate_heldout(model, val_data, batch_size, seq_len, device, is_sbla)
            history["steps"].append(step)
            history["val_ce"].append(round(val_ce, 4))
            history["spikes"].append(round(spk * 100, 2))
            history["routed"].append(round(rt * 100, 2))
            print(
                f"[{arm_key:<12} | Seed {seed}] Step {step:3d}/{steps} ({time.time()-t0:6.1f}s) | "
                f"Val CE: {val_ce:.4f} (PPL: {math.exp(min(12.0, val_ce)):6.2f}) | "
                f"Spikes: {spk*100:5.1f}% | Routed: {rt*100:5.1f}%",
                flush=True
            )

    return history


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    steps, batch_size, seq_len, lr = 500, 8, 64, 3e-3
    seeds = [42, 1337, 2026]
    arms = ["sbla_v09", "dense_untied", "dense_tied"]

    tokenizer = CorticalEnglishTokenizer(vocab_size=50257)
    tokens = load_tinyshakespeare_tokens(tokenizer)
    split_idx = int(0.9 * len(tokens))
    train_data, val_data = tokens[:split_idx], tokens[split_idx:]
    print(f"TinyShakespeare BPE | Total: {len(tokens):,} | Train: {len(train_data):,} | Val: {len(val_data):,}\n", flush=True)

    results = {arm: {} for arm in arms}
    for seed in seeds:
        print(f"================ SEED {seed} ================", flush=True)
        for arm in arms:
            results[arm][str(seed)] = run_arm(arm, train_data, val_data, seed, steps, batch_size, seq_len, lr, device)

    # Save raw JSON results to /kaggle/working
    out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    json_path = os.path.join(out_dir, "kaggle_benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print final summary & plot learning curves
    print("\n================================================================================")
    print("  KAGGLE PRO HELD-OUT SUMMARY (TinyShakespeare 90/10, 500 Steps, 3 Seeds)       ")
    print("================================================================================")
    plt.figure(figsize=(8, 5))
    labels = {
        "sbla_v09": "SBLA-Cortical-v0.9 (18.9M, 10.48 MB RAM, 72 KB O(1))",
        "dense_untied": "Dense Transformer Untied (29.9M, 57.11 MB RAM)",
        "dense_tied": "Dense Transformer Tied (17.1M, 32.56 MB RAM)"
    }

    for arm in arms:
        final_ces = [results[arm][str(s)]["val_ce"][-1] for s in seeds]
        mean_ce, std_ce = statistics.mean(final_ces), statistics.stdev(final_ces)
        print(f"{arm:<14} | Final Val CE: {mean_ce:.4f} ± {std_ce:.4f} | Val PPL: {math.exp(mean_ce):.2f}")

        # Average curve across 3 seeds
        eval_steps = results[arm][str(seeds[0])]["steps"]
        mean_curve = [statistics.mean(results[arm][str(s)]["val_ce"][i] for s in seeds) for i in range(len(eval_steps))]
        plt.plot(eval_steps, mean_curve, marker="o", linewidth=2, label=labels[arm])

    plt.title("Held-Out Validation Loss (TinyShakespeare 90/10, 3-Seed Mean)")
    plt.xlabel("Training Steps")
    plt.ylabel("Pure Validation Cross-Entropy Loss (Lower is Better)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(out_dir, "heldout_validation_curves.png")
    plt.savefig(plot_path, dpi=200)
    print(f"\nSaved JSON to {json_path} and Plot to {plot_path}")


if __name__ == "__main__":
    main()
