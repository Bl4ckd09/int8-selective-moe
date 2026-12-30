"""Render benchmark result files as Markdown tables."""

import argparse
import json

from .provenance import validate
from pathlib import Path


TRACK_A = (
    ("M", "m", "d"), ("N", "n", "d"), ("K", "k", "d"),
    ("Method", "method", "s"), ("Latency (ms)", "latency_ms", ".3f"),
    ("Speedup", "speedup", ".3f"), ("TFLOPS", "tflops", ".2f"),
    ("Max abs error", "max_abs_err", ".5f"), ("Relative L2", "rel_l2_err", ".5f"),
    ("Cosine", "cosine_sim", ".6f"),
)
TRACK_B = (
    ("Scheme", "scheme", "s"), ("Perplexity", "perplexity", ".2f"),
    ("Tokens/s", "tokens_per_second", ".1f"), ("Peak VRAM (GB)", "peak_vram_gb", ".3f"),
    ("Effective bits/weight", "effective_bits", ".3f"),
    ("Packed weights (GB)", "packed_weight_gb", ".3f"),
    ("BF16 weights (GB)", "bf16_weight_gb", ".3f"),
)
TRACK_C = (
    ("M", "m", "d"), ("N", "n", "d"), ("K", "k", "d"), ("Bits", "bits", "d"),
    ("Method", "method", "s"), ("Latency (ms)", "latency_ms", ".3f"),
    ("Speedup vs BF16", "speedup_vs_bf16", ".3f"),
    ("Speedup vs PyTorch dequant", "speedup_vs_pytorch_dequant", ".3f"),
    ("Max abs error", "max_abs_err", ".5f"), ("Effective GB/s", "effective_gb_s", ".2f"),
)
TRACK_D = (
    ("Arm", "arm", "s"), ("Batch", "batch", "d"),
    ("Prefill tok/s", "prefill_tok_per_sec", ".1f"),
    ("Decode tok/s", "decode_tok_per_sec", ".1f"),
    ("ms/step", "ms_per_step", ".3f"),
    ("Peak VRAM (GB)", "peak_vram_gb", ".3f"),
)


def _table(columns, rows):
    if columns in (TRACK_B, TRACK_D):
        columns = (*columns, ("Expert path", "expert_path", "s"))
        rows = (dict(row, expert_path=row.get("expert_path") or "unverified") for row in rows)
    yield "| " + " | ".join(label for label, _, _ in columns) + " |"
    yield "| " + " | ".join("---" if spec == "s" else "---:" for _, _, spec in columns) + " |"
    for row in rows:
        yield "| " + " | ".join(format(row[key], spec) for _, key, spec in columns) + " |"


def _load(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "provenance" in payload or "sha256" in payload or path.parent.parent.name == "runs":
        validate(payload)
        if path.parent.parent.name == "runs" and path.parent.name != payload["provenance"]["source"]["run_id"]:
            raise ValueError("Different run directory")
    return payload


def _label(path, payload):
    source = payload.get("provenance", {}).get("source")
    identity = source["run_id"] if source else "legacy unverified"
    return identity + (", smoke" if payload.get("smoke") else "")


def render_report(directory: Path) -> str:
    sections = []
    for title, pattern, columns in (
        ("Track A — Dynamic INT8", "int8_bench_*.json", TRACK_A),
        ("Track B — Selective MoE", "moe_selective_*.json", TRACK_B),
        ("Track B — MoE with grouping requested", "moe_grouped_*.json", TRACK_B),
        ("Track B — OLMoE", "moe_olmoe_*.json", TRACK_B),
        ("Track C — Fused W4A16/W2A16", "lowbit_bench_*.json", TRACK_C),
        ("Track D — KV-cache decode", "moe_decode_*.json", TRACK_D),
    ):
        for path in sorted(directory.glob(pattern)):
            payload = _load(path)
            sections.append("\n".join([
                f"## {title} (`{path.name}`, {_label(path, payload)})", "", *_table(columns, payload["results"]),
            ]))
    seen = {path.name for pattern in (
        "moe_selective_*.json", "moe_grouped_*.json", "moe_olmoe_*.json", "moe_decode_*.json",
    ) for path in directory.glob(pattern)}
    for path in sorted(directory.glob("moe_*.json")):
        if path.name in seen:
            continue
        payload = _load(path)
        rows = payload.get("results") or []
        if rows and "scheme" in rows[0] and "perplexity" in rows[0]:
            sections.append("\n".join([
                f"## Track B — Selective MoE (`{path.name}`, {_label(path, payload)})", "", *_table(TRACK_B, rows),
            ]))
    return "\n\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = render_report(args.directory)
    if not report:
        parser.error(f"no matching benchmark JSON files in {args.directory}")
    print(report)


if __name__ == "__main__":
    main()
