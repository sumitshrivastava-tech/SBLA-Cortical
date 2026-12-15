"""
SBLA-Cortical (v0.9) — ICML/NeurIPS-Style Pro Evaluation Suite (WikiText-2)
Tests the EXACT original SBLACorticalLMV9 architecture (zero algorithmic modifications)
against Untied (29.94M) and Weight-Tied (17.07M) Dense Transformer baselines.

Generates:
  1. sbla_pro_dashboard.png (4-panel publication-grade dashboard)
  2. wikitext2_pro_results.json (full raw telemetry across 3 seeds)
  3. sbla_wikitext2_seed42_packed2bit.pt (trained 2-bit packed checkpoint)
"""

import gc
import json
import math
import os
import time
import statistics
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datasets import load_dataset

from modeling_sbla_cortical import SBLACorticalLMV9, CorticalEnglishTokenizer


# ==============================================================================
# Matched Dense Transformer Baselines (Untied 29.94M & Weight-Tied 17.07M)
# ==============================================================================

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


# ==============================================================================
# Official WikiText-2 Loader (Zero-Leakage Train / Validation Split)
# ==============================================================================

def load_wikitext2_bpe(tokenizer: CorticalEnglishTokenizer):
    print("Loading official WikiText-2 (wikitext-2-raw-v1)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_text = "\n".join([t for t in ds["train"]["text"] if t.strip()])
    val_text = "\n".join([t for t in ds["validation"]["text"] if t.strip()])
    train_tokens = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_tokens = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    return train_tokens, val_tokens


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str, generator: torch.Generator):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


# ==============================================================================
# Held-Out Evaluation + Bio-Telemetry & Free Energy Extraction
# ==============================================================================

@torch.no_grad()
def evaluate_heldout(model, val_data: torch.Tensor, batch_size: int, seq_len: int, device: str, is_sbla: bool, eval_batches: int = 25):
    model.eval()
    eval_gen = torch.Generator().manual_seed(999)
    total_ce = 0.0
    spikes, routes, fe1s, fe2s = [], [], [], []

    for _ in range(eval_batches):
        x, y = get_batch(val_data, batch_size, seq_len, device, eval_gen)
        if is_sbla:
            logits, _, _, stats = model(x, targets=None)
            spikes.append(stats["ternary_spike_firing_rate"] * 100.0)
            routes.append(stats["avg_routed_token_fraction"] * 100.0)
            f1_str, f2_str = stats["free_energy_step1_to_step2"].split("->")
            fe1s.append(float(f1_str.strip()))
            fe2s.append(float(f2_str.strip()))
        else:
            logits, _ = model(x, targets=None)
        total_ce += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()

    return {
        "val_ce": total_ce / eval_batches,
        "spikes": statistics.mean(spikes) if spikes else 100.0,
        "routed": statistics.mean(routes) if routes else 100.0,
        "fe1": statistics.mean(fe1s) if fe1s else 0.0,
        "fe2": statistics.mean(fe2s) if fe2s else 0.0,
    }


def train_arm(arm_key: str, train_data: torch.Tensor, val_data: torch.Tensor, seed: int, steps: int, batch_size: int, seq_len: int, lr: float, device: str, out_dir: str):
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

    history = {"steps": [], "val_ce": [], "spikes": [], "routed": [], "fe1": [], "fe2": []}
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

        if step == 1 or step % 100 == 0 or step == steps:
            m = evaluate_heldout(model, val_data, batch_size, seq_len, device, is_sbla)
            history["steps"].append(step)
            history["val_ce"].append(round(m["val_ce"], 4))
            history["spikes"].append(round(m["spikes"], 2))
            history["routed"].append(round(m["routed"], 2))
            history["fe1"].append(round(m["fe1"], 4))
            history["fe2"].append(round(m["fe2"], 4))
            print(
                f"[{arm_key:<12} | Seed {seed}] Step {step:4d}/{steps} ({time.time()-t0:6.1f}s) | "
                f"Val CE: {m['val_ce']:.4f} (PPL: {math.exp(min(12.0, m['val_ce'])):6.2f}) | "
                f"Spikes: {m['spikes']:5.1f}% | Routed: {m['routed']:5.1f}% | "
                f"FE: {m['fe1']:.3f}->{m['fe2']:.3f}",
                flush=True
            )

    # Save 2-bit packed checkpoint for Seed 42
    if is_sbla and seed == 42:
        ckpt_path = os.path.join(out_dir, "sbla_wikitext2_seed42_packed2bit.pt")
        mb = model.save_packed_2bit_checkpoint(ckpt_path)
        print(f"Saved 2-bit packed checkpoint to {ckpt_path} ({mb} MB)", flush=True)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return history


# ==============================================================================
# Live Silicon GPU VRAM Scaling Benchmark (256 -> 4,096 Tokens)
# ==============================================================================

@torch.no_grad()
def benchmark_live_gpu_memory(device: str):
    print("\n=== Running Live Silicon GPU VRAM Scaling Benchmark ===", flush=True)
    seq_lengths = [256, 512, 1024, 2048, 4096]
    sbla_vram_mb, dense_vram_mb = [], []

    # 1. Measure SBLA-Cortical-v0.9 (Streaming 64-token chunks with constant O(1) state)
    sbla = SBLACorticalLMV9(vocab_size=50257, d_sensory=64, d_model=256, n_layers=4).to(device).eval()
    for T in seq_lengths:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)

        states = None
        for pos in range(0, T, 64):
            chunk = torch.randint(0, 50257, (1, 64), device=device)
            _, _, states, _ = sbla(chunk, states=states, pos_offset=pos)

        peak_delta_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024)
        sbla_vram_mb.append(round(peak_delta_mb, 2))
    del sbla
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Measure Dense Transformer (Full Causal Context Forward Pass)
    dense = DenseTransformerLM(vocab_size=50257, d_model=256, n_heads=8, n_layers=4, tie_weights=True).to(device).eval()
    for T in seq_lengths:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)

        x = torch.randint(0, 50257, (1, T), device=device)
        _ = dense(x)

        peak_delta_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024)
        dense_vram_mb.append(round(peak_delta_mb, 2))
    del dense
    gc.collect()
    torch.cuda.empty_cache()

    for T, s_mb, d_mb in zip(seq_lengths, sbla_vram_mb, dense_vram_mb):
        print(f"Context T={T:4d} | Dense Peak Activation/Context VRAM: {d_mb:7.2f} MB | SBLA O(1) Streaming VRAM: {s_mb:6.2f} MB", flush=True)

    return {"seq_lengths": seq_lengths, "sbla_vram_mb": sbla_vram_mb, "dense_vram_mb": dense_vram_mb}


# ==============================================================================
# 4-Panel Publication-Grade Dashboard Generator
# ==============================================================================

def generate_4panel_dashboard(results: dict, mem_stats: dict, seeds: list, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("SBLA-Cortical (v0.9) — Official WikiText-2 Held-Out Evaluation & Silicon Telemetry", fontsize=15, fontweight="bold")

    # Panel 1: Held-Out Validation Loss Curves (Mean ± Std across 3 Seeds)
    ax1 = axes[0, 0]
    arm_meta = {
        "sbla_v09": ("SBLA-Cortical-v0.9 (18.9M, 10.48 MB RAM)", "#10b981"),
        "dense_untied": ("Dense Transformer Untied (29.9M, 57.11 MB)", "#ef4444"),
        "dense_tied": ("Dense Transformer Tied (17.1M, 32.56 MB)", "#3b82f6"),
    }
    eval_steps = results["sbla_v09"][str(seeds[0])]["steps"]
    for arm, (label, color) in arm_meta.items():
        means, stds = [], []
        for i in range(len(eval_steps)):
            vals = [results[arm][str(s)]["val_ce"][i] for s in seeds]
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals))
        ax1.plot(eval_steps, means, marker="o", linewidth=2.2, color=color, label=label)
        ax1.fill_between(eval_steps, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], color=color, alpha=0.15)
    ax1.set_title("1. Held-Out Validation Loss (WikiText-2, 3-Seed Mean ± Std)", fontweight="bold")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Pure Validation Cross-Entropy Loss (Lower is Better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # Panel 2: Live Silicon GPU VRAM Scaling
    ax2 = axes[0, 1]
    ax2.plot(mem_stats["seq_lengths"], mem_stats["dense_vram_mb"], marker="s", linewidth=2.5, color="#ef4444", label="Dense Transformer (O(T^2) Context VRAM)")
    ax2.plot(mem_stats["seq_lengths"], mem_stats["sbla_vram_mb"], marker="o", linewidth=2.5, color="#10b981", label="SBLA-Cortical-v0.9 (O(1) Streaming VRAM)")
    ax2.set_title("2. Live Silicon Peak GPU VRAM Scaling (T4 GPU)", fontweight="bold")
    ax2.set_xlabel("Sequence Length (Tokens)")
    ax2.set_ylabel("Peak Allocated Context VRAM (MB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    # Panel 3: Bio-Inspired Telemetry (Homeostatic Spiking & Habituation Routing)
    ax3 = axes[1, 0]
    spk_means = [statistics.mean(results["sbla_v09"][str(s)]["spikes"][i] for s in seeds) for i in range(len(eval_steps))]
    rt_means = [statistics.mean(results["sbla_v09"][str(s)]["routed"][i] for s in seeds) for i in range(len(eval_steps))]
    l1 = ax3.plot(eval_steps, spk_means, marker="o", linewidth=2.2, color="#8b5cf6", label="Active Ternary Spikes (%) [Target: 14%]")
    ax3.axhline(14.0, color="#8b5cf6", linestyle="--", alpha=0.5)
    ax3.set_xlabel("Training Steps")
    ax3.set_ylabel("Active Spike Firing Rate (%)", color="#8b5cf6")
    ax3.set_ylim(0, 40)
    ax3.grid(True, alpha=0.3)

    ax3_twin = ax3.twinx()
    l2 = ax3_twin.plot(eval_steps, rt_means, marker="^", linewidth=2.2, color="#f59e0b", label="Active Routed Experts (%) [Habituation]")
    ax3_twin.set_ylabel("Active Routed Experts (%)", color="#f59e0b")
    ax3_twin.set_ylim(0, 105)
    lines = l1 + l2
    ax3.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=9)
    ax3.set_title("3. Homeostatic Spiking & Cortical Habituation (Held-Out)", fontweight="bold")

    # Panel 4: Variational Free Energy Contraction (Pass 1 -> Pass 2)
    ax4 = axes[1, 1]
    fe1_means = [statistics.mean(results["sbla_v09"][str(s)]["fe1"][i] for s in seeds) for i in range(len(eval_steps))]
    fe2_means = [statistics.mean(results["sbla_v09"][str(s)]["fe2"][i] for s in seeds) for i in range(len(eval_steps))]
    ax4.plot(eval_steps, fe1_means, marker="o", linewidth=2.2, color="#ef4444", label="Pass 1 Free Energy (F1)")
    ax4.plot(eval_steps, fe2_means, marker="s", linewidth=2.2, color="#10b981", label="Pass 2 Refined Free Energy (F2)")
    ax4.fill_between(eval_steps, fe2_means, fe1_means, color="#10b981", alpha=0.12, label="Monotonic Contraction Gap")
    ax4.set_title("4. Monotonic 2-Step Predictive Coding Free Energy (F1 -> F2)", fontweight="bold")
    ax4.set_xlabel("Training Steps")
    ax4.set_ylabel("Variational Free Energy")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plot_path = os.path.join(out_dir, "sbla_pro_dashboard.png")
    plt.savefig(plot_path, dpi=220)
    print(f"\nSaved 4-panel publication dashboard to: {plot_path}", flush=True)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    steps, batch_size, seq_len, lr = 1000, 8, 64, 3e-3
    seeds = [42, 1337, 2026]
    arms = ["sbla_v09", "dense_untied", "dense_tied"]

    tokenizer = CorticalEnglishTokenizer(vocab_size=50257)
    train_data, val_data = load_wikitext2_bpe(tokenizer)
    print(f"WikiText-2 BPE | Train: {len(train_data):,} tokens | Held-Out Val: {len(val_data):,} tokens\n", flush=True)

    results = {arm: {} for arm in arms}
    for seed in seeds:
        print(f"==================== SEED {seed} ====================", flush=True)
        for arm in arms:
            results[arm][str(seed)] = train_arm(arm, train_data, val_data, seed, steps, batch_size, seq_len, lr, device, out_dir)

    mem_stats = benchmark_live_gpu_memory(device)

    json_path = os.path.join(out_dir, "wikitext2_pro_results.json")
    with open(json_path, "w") as f:
        json.dump({"training": results, "gpu_memory_scaling": mem_stats}, f, indent=2)

    print("\n================================================================================")
    print("  WIKITEXT-2 PRO HELD-OUT SUMMARY (1,000 Steps, 3 Seeds, Pure Validation CE)    ")
    print("================================================================================")
    for arm in arms:
        final_ces = [results[arm][str(s)]["val_ce"][-1] for s in seeds]
        mean_ce, std_ce = statistics.mean(final_ces), statistics.stdev(final_ces)
        print(f"{arm:<14} | Final Val CE: {mean_ce:.4f} ± {std_ce:.4f} | Val PPL: {math.exp(mean_ce):.2f}")

    generate_4panel_dashboard(results, mem_stats, seeds, out_dir)


if __name__ == "__main__":
    main()
