"""Plot selective-MoE VRAM/PPL and throughput from L40S result JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "selective_moe_l40s.png"

LABELS = {
    "bf16": "BF16",
    "uniform_w8a8": "W8A8",
    "uniform_w4": "uniform W4",
    "uniform_w2": "uniform W2",
    "selective_w4_int8": "sel W4+INT8",
    "selective_w2_int8": "sel W2+INT8",
    "selective_w2_quant_router_shared": "W2 +quant router/shared",
}
OFFSETS = {
    "bf16": (-8, 10),
    "uniform_w8a8": (8, 8),
    "uniform_w4": (-8, -14),
    "uniform_w2": (10, -10),
    "selective_w4_int8": (10, -4),
    "selective_w2_int8": (10, 12),
    "selective_w2_quant_router_shared": (10, 6),
}
COLORS = {
    "bf16": "#4c4c4c",
    "uniform_w8a8": "#7a7a7a",
    "uniform_w4": "#c47b2b",
    "uniform_w2": "#b23a48",
    "selective_w4_int8": "#2a6f97",
    "selective_w2_int8": "#1b7f4e",
    "selective_w2_quant_router_shared": "#6b3fa0",
}


def _load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _by_scheme(payload: dict) -> dict[str, dict]:
    return {row["scheme"]: row for row in payload["results"]}


def _left(ax, selective: dict) -> None:
    rows = _by_scheme(selective)
    for scheme, row in rows.items():
        ax.scatter(
            row["peak_vram_gb"], row["perplexity"], s=46, color=COLORS.get(scheme, "#333"),
            zorder=3, label=LABELS.get(scheme, scheme),
        )
        dx, dy = OFFSETS.get(scheme, (6, 6))
        ax.annotate(
            LABELS.get(scheme, scheme),
            (row["peak_vram_gb"], row["perplexity"]),
            textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#222",
            ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
        )
    rescue = rows["uniform_w2"]["perplexity"] / rows["selective_w2_int8"]["perplexity"]
    ax.annotate(
        f"{rescue:.0f}x PPL rescue\nprotect shared + router",
        xy=(rows["selective_w2_int8"]["peak_vram_gb"], rows["selective_w2_int8"]["perplexity"]),
        xytext=(0.58, 0.70), textcoords="axes fraction",
        fontsize=8, color="#1b7f4e",
        arrowprops=dict(arrowstyle="->", color="#1b7f4e", lw=1.0),
    )
    ax.set_yscale("log")
    ax.set_xlabel("Peak VRAM (GB)")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.set_title("Quality vs memory")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.set_xlim(5.5, 32)
    ax.set_ylim(6, 6000)


def _right_decode(ax_pre, ax_dec, decode: dict) -> None:
    arms = list(dict.fromkeys(row["arm"] for row in decode["results"]))
    batches = list(dict.fromkeys(row["batch"] for row in decode["results"]))
    lookup = {(row["arm"], row["batch"]): row for row in decode["results"]}
    width = 0.13
    xs = list(range(len(batches)))
    palette = ["#8d99ae", "#4c4c4c", "#2a6f97", "#1b7f4e", "#c47b2b", "#b23a48"]
    for ax, key, title in (
        (ax_pre, "prefill_tok_per_sec", "Prefill (128-tok prompt)"),
        (ax_dec, "decode_tok_per_sec", "KV-cache decode (64 steps)"),
    ):
        for i, arm in enumerate(arms):
            heights = [lookup[(arm, b)][key] for b in batches]
            offset = (i - (len(arms) - 1) / 2) * width
            ax.bar([x + offset for x in xs], heights, width=width, label=arm, color=palette[i % len(palette)])
        ax.set_xticks(xs, [f"batch={b}" for b in batches])
        ax.set_ylabel("Tokens / s")
        ax.set_title(title)
        ax.legend(fontsize=7.5, frameon=False)
        ax.grid(True, axis="y", ls=":", alpha=0.45)


def _right_prefill(ax, selective: dict, grouped: dict, fused: dict | None) -> None:
    unfused = _by_scheme(selective)
    grouped_rows = _by_scheme(grouped)
    fused_rows = _by_scheme(fused) if fused else {}
    schemes = ["bf16", "selective_w4_int8", "selective_w2_int8"]
    stages = [("Unfused", unfused), ("Per-expert", fused_rows or unfused), ("Grouped", grouped_rows)]
    width = 0.24
    xs = list(range(len(schemes)))
    palette = ["#8d99ae", "#2a6f97", "#1b7f4e"]
    bf16 = grouped_rows.get("bf16", unfused["bf16"])["tokens_per_second"]
    for i, (label, table) in enumerate(stages):
        heights = []
        for scheme in schemes:
            row = table.get(scheme) or unfused.get(scheme) or grouped_rows.get(scheme)
            heights.append(row["tokens_per_second"] if row else 0.0)
        offset = (i - 1) * width
        ax.bar([x + offset for x in xs], heights, width=width, label=label, color=palette[i])
    ax.axhline(bf16, color="#4c4c4c", ls="--", lw=1.0, label=f"BF16 {bf16:.0f} tok/s")
    ax.set_xticks(xs, [LABELS[s] for s in schemes])
    ax.set_ylabel("Prefill tokens / s")
    ax.set_title("Unfused → per-expert → grouped")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, axis="y", ls=":", alpha=0.45)


def main() -> None:
    selective = _load("moe_selective_l40s.json")
    grouped = _load("moe_grouped_l40s.json")
    if selective is None or grouped is None:
        raise SystemExit("need results/moe_selective_l40s.json and results/moe_grouped_l40s.json")
    decode = _load("moe_decode_l40s.json")
    fused = _load("moe_fused_l40s.json")

    if decode is not None:
        fig, (left, mid, right) = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
        _left(left, selective)
        _right_decode(mid, right, decode)
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=180)
        _left(left, selective)
        _right_prefill(right, selective, grouped, fused)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
