"""CUDA KV-cache prefill and autoregressive decode throughput for Qwen MoE."""

import argparse
import gc
from . import provenance
from pathlib import Path

MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
ARMS = (
    "bf16_seq", "bf16_grouped", "selective_w4_int8", "selective_w2_int8",
    "selective_w4_bf16", "selective_w2_bf16",
)
ARM_SCHEME = {
    "bf16_seq": ("bf16", False),
    "bf16_grouped": ("bf16", True),
    "selective_w4_int8": ("selective_w4_int8", True),
    "selective_w2_int8": ("selective_w2_int8", True),
    "selective_w4_bf16": ("selective_w4_bf16", True),
    "selective_w2_bf16": ("selective_w2_bf16", True),
}


def _decode_step(model, next_tok, past_key_values):
    out = model(input_ids=next_tok, past_key_values=past_key_values, use_cache=True)
    return out.logits[:, -1:].argmax(-1), out.past_key_values


def _measure(model, input_ids, decode_steps):
    import torch

    from .selective_moe import observe_expert_path

    def prefill():
        out = model(input_ids=input_ids, use_cache=True)
        return out.logits[:, -1:].argmax(-1), out.past_key_values

    def warmup_decode():
        token, cache = next_tok, past
        for _ in range(4):
            token, cache = _decode_step(model, token, cache)

    expert_path, (next_tok, past) = observe_expert_path(model, prefill)
    decode_path, _ = observe_expert_path(model, warmup_decode)
    if decode_path != expert_path:
        raise ValueError("Expert path changed between prefill and decode")
    del next_tok, past
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    next_tok, past = prefill()
    end.record()
    torch.cuda.synchronize()
    prefill_s = start.elapsed_time(end) / 1000

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(decode_steps):
        next_tok, past = _decode_step(model, next_tok, past)
    end.record()
    torch.cuda.synchronize()
    decode_s = start.elapsed_time(end) / 1000

    batch, prompt_len = input_ids.shape
    return {
        "expert_path": expert_path,
        "prefill_seconds": prefill_s,
        "decode_seconds": decode_s,
        "prefill_tok_per_sec": batch * prompt_len / prefill_s,
        "decode_tok_per_sec": batch * decode_steps / decode_s,
        "ms_per_step": decode_s * 1000 / decode_steps,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON output path")
    parser.add_argument("--arms", nargs="+", metavar="ARM", help="arms to evaluate (default: all)")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32], metavar="B")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--smoke", action="store_true", help="batches 1 and 8, 8 decode steps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")


    import torch

    from .selective_moe import apply_moe_quantization

    arms = args.arms or list(ARMS)
    for arm in arms:
        if arm not in ARM_SCHEME:
            parser.error(f"unknown arm {arm!r}; choose from {', '.join(ARMS)}")
    if len(set(arms)) != len(arms) or len(set(args.batches)) != len(args.batches):
        parser.error("Duplicate arms or batches")
    if args.prompt_len <= 0 or args.decode_steps <= 0 or any(b <= 0 for b in args.batches):
        parser.error("prompt length, decode steps, and batch sizes must be positive")
    if not torch.cuda.is_available():
        parser.error("decode benchmark requires a CUDA GPU")

    evidence = provenance.begin("decode", args)
    torch.manual_seed(args.seed)
    from transformers import AutoModelForCausalLM

    revision = provenance.pin_model(MODEL_ID, evidence)
    batches = [1, 8] if args.smoke else args.batches
    decode_steps = 8 if args.smoke else args.decode_steps
    prompt_len = args.prompt_len
    results = []
    device = torch.cuda.current_device()
    for i, arm in enumerate(arms):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=revision,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            local_files_only=i > 0,
        ).eval()
        try:
            provenance.check_model(model, revision)
            scheme, grouped = ARM_SCHEME[arm]
            with torch.inference_mode():
                stats = apply_moe_quantization(model, scheme, grouped_moe=grouped)
                vocab = model.config.vocab_size
                for batch in batches:
                    generator = torch.Generator(device="cuda").manual_seed(args.seed)
                    input_ids = torch.randint(
                        0, vocab, (batch, prompt_len), generator=generator, device="cuda",
                    )
                    prompt_hash = provenance.digest(input_ids.tolist())
                    metrics = _measure(model, input_ids, decode_steps)
                    results.append({"arm": arm, "batch": batch, "prompt_sha256": prompt_hash, **stats, **metrics})
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "model": MODEL_ID,
        "device": torch.cuda.get_device_name(device),
        "smoke": args.smoke,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "batches": batches,
        "arms": arms,
        "throughput_scope": "CUDA-event-timed prefill of prompt_len tokens and greedy decode of decode_steps tokens with use_cache=True, excluding warmup.",
        "peak_vram_scope": "Peak CUDA allocated GB during timed prefill and decode, excluding load, quantization, and warmup.",
        "results": results,
    }
    provenance.write(args.output, report, evidence)


if __name__ == "__main__":
    main()
