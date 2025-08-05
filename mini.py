#!/usr/bin/env python3
"""
Mini LLM sanity-check script:

- Matches your excerpt's setup (device, tokenizer, encode/decode helpers, MASTER_CONFIG).
- Adds a tiny Transformer-based causal LM (no external weights).
- Builds a small in-script toy dataset (no internet needed).
- Trains for a few steps to verify the full pipeline.

You can point --tokenizer to a local folder (e.g., ./llama3) or a HF name (e.g., gpt2).
"""

import os
import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


# ----------------------------
# Args & Config
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Mini LLM sanity-check")
    p.add_argument("--tokenizer", default="./llama3", help="Tokenizer path or HF name (e.g., ./llama3 or gpt2)")
    p.add_argument("--device", default=None, help="Override device: cpu | cuda | cuda:0, etc.")
    p.add_argument("--seed", type=int, default=8855)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--context-window", type=int, default=32)
    p.add_argument("--d-model", type=int, default=288)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--compile", action="store_true", help="Use torch.compile() if available")
    return p.parse_args()


# ----------------------------
# Tiny dataset (in-script)
# ----------------------------
TOY_TEXT = """
Hello, I am a specifically designed long sentence to make sure this is working
not only adequately, but good enough for our batch functions. The printing press
changed the world by accelerating the spread of ideas, standardizing knowledge,
and lowering the cost of sharing text. Great models learn token by token.
Transformers predict the next token from context, repeatedly, to generate text.
"""


def make_toy_tokens(tokenizer, ctx_len: int, min_blocks: int = 512):
    """
    Tokenize the in-script TOY_TEXT, repeat until we have at least `min_blocks * ctx_len` tokens,
    and return a single 1D tensor of token ids. This keeps things offline and deterministic.
    """
    ids = tokenizer.encode(TOY_TEXT, add_special_tokens=True)
    if len(ids) < ctx_len:
        # if extremely short, pad by repeating
        reps = math.ceil((ctx_len * min_blocks) / max(1, len(ids)))
        ids = (ids * reps)[: ctx_len * min_blocks]
    else:
        # still ensure we have enough
        reps = math.ceil((ctx_len * min_blocks) / len(ids))
        ids = (ids * reps)[: ctx_len * min_blocks]
    return torch.tensor(ids, dtype=torch.long)


def batchify(sequence_ids: torch.Tensor, batch_size: int):
    """
    Turn a 1D tensor of token ids into batch_size columns (B, T) style streams.
    Classic PTB/WikiText batchify.
    """
    n_batches = sequence_ids.size(0) // batch_size
    trimmed = sequence_ids[: n_batches * batch_size]
    batched = trimmed.view(batch_size, n_batches).contiguous()
    return batched


def get_batch(batched_ids: torch.Tensor, i: int, ctx_len: int):
    """
    From (B, N) batched ids, take a slice for inputs/targets of length ctx_len.
    """
    seq_len = batched_ids.size(1)
    i = i % (seq_len - ctx_len - 1)
    x = batched_ids[:, i : i + ctx_len]
    y = batched_ids[:, i + 1 : i + ctx_len + 1]
    return x, y


# ----------------------------
# Model: Tiny Causal LM
# ----------------------------
class CausalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, hidden_dim, ctx_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights (optional; helps small models a bit)
        self.head.weight = self.tok_emb.weight

        # Register a causal mask buffer for max ctx_len
        self.register_buffer("causal_mask", torch.triu(torch.ones(ctx_len, ctx_len), diagonal=1).bool(), persistent=False)

    def forward(self, x):
        """
        x: (B, T) token ids
        returns logits: (B, T, vocab_size)
        """
        B, T = x.size()
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)  # (1, T)

        h = self.tok_emb(x) + self.pos_emb(pos)  # (B, T, d_model)
        # causal mask for self-attention: shape (T, T), True means masked
        attn_mask = self.causal_mask[:T, :T]

        h = self.blocks(h, mask=attn_mask)
        h = self.ln_f(h)
        logits = self.head(h)
        return logits


# ----------------------------
# Train / Eval helpers
# ----------------------------
@torch.no_grad()
def evaluate(model, batched_ids, ctx_len, device, steps=20):
    model.eval()
    total_loss, n = 0.0, 0
    for i in range(steps):
        x, y = get_batch(batched_ids, i * ctx_len, ctx_len)
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
        n += 1
    return total_loss / max(1, n)


# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()

    # Device selection
    if args.device:
        device = args.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.cuda.set_device(device)
        cap = torch.cuda.get_device_capability()
        print(f"PyTorch: {torch.__version__}")
        print(f"Device: {device} capability={cap}")
    else:
        print(f"PyTorch: {torch.__version__}")
        print(f"Device: {device}")

    # Tokenizer (like your excerpt)
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    # Ensure pad token exists (as in the excerpt)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    vocab = tokenizer.vocab if hasattr(tokenizer, "vocab") else None
    vocab_size = len(tokenizer) if vocab is None else len(vocab)
    print(f"Vocab Size: {vocab_size}")

    # Encode/Decode helpers (as in excerpt)
    def encode(text: str) -> torch.Tensor:
        return torch.tensor(tokenizer.encode(text, add_special_tokens=True), dtype=torch.long)

    def decode(ids: torch.Tensor) -> str:
        if ids.ndim > 1:
            ids = ids[0]
        return tokenizer.batch_decode(
            ids.unsqueeze(0),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )[0]

    # Quick round-trip check
    rt = decode(encode("Hello from the tiny LLM sanity check."))
    print("Round-trip decode:", rt.replace("\n", " "))

    # MASTER_CONFIG (close to your excerpt)
    MASTER_CONFIG = {
        "vocab_size": vocab_size,
        "batch_size": args.batch_size,
        "context_window": args.context_window,
        "d_model": args.d_model,
        "hidden_dim": args.hidden_dim,
        "epochs": args.epochs,
        "log_interval": args.log_interval,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "lr": args.lr,
    }
    print("MASTER_CONFIG:", MASTER_CONFIG)

    # Build toy data, batchify
    full_ids = make_toy_tokens(tokenizer, ctx_len=args.context_window, min_blocks=256)
    batched_ids = batchify(full_ids, args.batch_size)

    # Model
    model = CausalTransformer(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        hidden_dim=args.hidden_dim,
        ctx_len=args.context_window,
    ).to(device)

    if args.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("Using torch.compile()")
        except Exception as e:
            print(f"torch.compile failed, continuing without it: {e}")

    # Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training loop (short)
    print("Starting training...")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        x, y = get_batch(batched_ids, (epoch - 1) * args.context_window, args.context_window)
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if epoch % args.log_interval == 0 or epoch == 1 or epoch == args.epochs:
            val_loss = evaluate(model, batched_ids, args.context_window, device)
            tok_per_step = args.batch_size * args.context_window
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:4d} | train_loss {loss.item():.4f} | val_loss {val_loss:.4f} "
                f"| toks/step {tok_per_step} | elapsed {elapsed:.1f}s"
            )

    # Sample a short continuation
    model.eval()
    with torch.no_grad():
        prompt = "The printing press"
        x = tokenizer.encode(prompt, add_special_tokens=True)
        x = torch.tensor(x, dtype=torch.long, device=device)[None, :]
        x = x[:, -args.context_window :]  # clip to context window

        for _ in range(40):  # generate ~40 tokens
            logits = model(x)
            next_logits = logits[:, -1, :]
            # simple sampling: temperature-free argmax
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            x = torch.cat([x, next_id], dim=1)
            x = x[:, -args.context_window :]

        out = decode(x[0].to("cpu"))
        print("\n=== SAMPLE ===")
        print(out)


if __name__ == "__main__":
    main()
