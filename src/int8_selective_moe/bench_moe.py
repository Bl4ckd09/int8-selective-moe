"""CUDA perplexity, forward throughput, memory, and generation for Qwen MoE."""

import argparse
import gc
from . import provenance
import math
from pathlib import Path

MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
DATASET_ID = "wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
CHUNK_SIZE = 512
PROBES = {
    "math": "What is 17 times 24? Show your calculation and give the result.",
    "code": "Write a Python function that returns the largest element of a non-empty list.",
    "factual": "What is the capital of Japan? Answer in one sentence.",
}


def _evaluate(model, chunks):
    import torch
    from torch.nn.functional import cross_entropy

    from .selective_moe import observe_expert_path

    def warmup():
        for chunk in chunks:
            model(input_ids=chunk, use_cache=False)

    expert_path, _ = observe_expert_path(model, warmup)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    timings = []
    nll = torch.zeros((), dtype=torch.float64, device=chunks.device)
    for chunk in chunks:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        logits = model(input_ids=chunk, use_cache=False).logits
        end.record()
        timings.append((start, end))
        nll += cross_entropy(logits[0, :-1].float(), chunk[0, 1:], reduction="sum")
        del logits

    total_nll = nll.item()
    seconds = sum(start.elapsed_time(end) for start, end in timings) / 1000
    return {
        "expert_path": expert_path,
        "forward_seconds": seconds,
        "perplexity": math.exp(total_nll / (chunks.numel() - len(chunks))),
        "tokens_per_second": chunks.numel() / seconds,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def _generate_probes(model, tokenizer):
    from transformers import GenerationConfig

    pad_id = tokenizer.pad_token_id
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=64,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.eos_token_id if pad_id is None else pad_id,
    )
    probes = {}
    for name, prompt in PROBES.items():
        if getattr(tokenizer, "chat_template", None):
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
        else:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        output = model.generate(**inputs, generation_config=config)
        completion = tokenizer.decode(output[0, inputs.input_ids.size(1):], skip_special_tokens=True)
        probes[name] = {"prompt": prompt, "completion": completion}
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON output path")
    parser.add_argument("--schemes", nargs="+", metavar="SCHEME", help="schemes to evaluate (default: all presets)")
    parser.add_argument("--smoke", action="store_true", help="evaluate 4 chunks instead of 32")
    parser.add_argument("--grouped", action="store_true", help="group BF16/W2/W4 experts where supported (W8A8 stays sequential)")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face MoE model id")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")


    import torch

    from .selective_moe import PRESETS, apply_moe_quantization

    schemes = args.schemes or list(PRESETS)
    if len(set(schemes)) != len(schemes):
        parser.error("Duplicate schemes")
    for scheme in schemes:
        if scheme not in PRESETS:
            parser.error(f"unknown scheme {scheme!r}; choose from {', '.join(PRESETS)}")
    if not torch.cuda.is_available():
        parser.error("Track B requires a CUDA GPU")

    from datasets import load_dataset
    evidence = provenance.begin("moe", args)
    torch.manual_seed(args.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Hugging Face uses the configured cache (HF_HOME and related variables).
    revision = provenance.pin_model(args.model, evidence)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    data = load_dataset(DATASET_ID, DATASET_CONFIG, split="test")
    chunk_count = 4 if args.smoke else 32
    token_count = chunk_count * CHUNK_SIZE
    tokens = tokenizer(
        "\n\n".join(data["text"]),
        add_special_tokens=False,
        truncation=True,
        max_length=token_count,
        return_tensors="pt",
    ).input_ids
    if tokens.numel() != token_count:
        raise ValueError(f"WikiText-2 supplied {tokens.numel()} tokens, expected {token_count}")
    evidence["token_ids_sha256"] = provenance.digest(tokens.tolist())
    chunks = tokens.view(chunk_count, 1, CHUNK_SIZE).to("cuda")

    results = []
    device = torch.cuda.current_device()
    for i, scheme in enumerate(schemes):
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=revision,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            local_files_only=i > 0,
        ).eval()
        try:
            provenance.check_model(model, revision)
            with torch.inference_mode():
                stats = apply_moe_quantization(model, scheme, grouped_moe=args.grouped)
                metrics = _evaluate(model, chunks)
                probes = _generate_probes(model, tokenizer)
            results.append({"scheme": scheme, **stats, **metrics, "probes": probes})
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(device),
        "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "dataset_split": "test",
        "smoke": args.smoke,
        "grouped": args.grouped,
        "chunk_count": chunk_count,
        "chunk_size": CHUNK_SIZE,
        "input_tokens": token_count,
        "scored_tokens": token_count - chunk_count,
        "throughput_scope": "Input tokens per CUDA-event-timed forward second, excluding warmup, loss, and probes.",
        "peak_vram_scope": "Peak CUDA allocated GB during evaluation, including resident model, inputs, forwards, "
        "and loss; excluding load, quantization, warmup, and probes.",
        "results": results,
    }
    provenance.write(args.output, report, evidence)


if __name__ == "__main__":
    main()
